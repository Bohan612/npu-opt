#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef VEC_LANES
#define VEC_LANES 32
#endif
#ifndef DMA_LATENCY_CYCLES
#define DMA_LATENCY_CYCLES 0
#endif
#ifndef DMA_BYTES_PER_CYCLE
#define DMA_BYTES_PER_CYCLE 64
#endif

#define TILE_M 16
#define TILE_N 16
#define TILE_K 16
#define CUBE_TILE_CYCLES 16
#define CUBE_PEAK_FLOPS_PER_CYCLE 512.0

#define D_MODEL 64
#define N_HEADS 4
#ifndef BATCH_SIZE
#define BATCH_SIZE 1
#endif
#ifndef N_KV_HEADS
#define N_KV_HEADS 4
#endif
#define D_HEAD  16
#define D_FFN   256

static inline int64_t max64(int64_t a, int64_t b) { return a > b ? a : b; }

static int64_t dma_free_cycle = 0;
static int64_t mma_free_cycle = 0;
static int64_t vec_free_cycle = 0;

static int64_t dma_busy_cycles = 0;
static int64_t mma_busy_cycles = 0;
static int64_t vec_busy_cycles = 0;
static int64_t total_flops     = 0;
static int flash_mode          = 0;

static void reset_sim(void) {
    dma_free_cycle = mma_free_cycle = vec_free_cycle = 0;
    dma_busy_cycles = mma_busy_cycles = vec_busy_cycles = 0;
    total_flops = 0;
}

static int64_t sim_dma(int64_t elems, int64_t dep_cycle) {
    int64_t bytes = elems * 2; // FP16
    int64_t dur = DMA_LATENCY_CYCLES + (bytes + DMA_BYTES_PER_CYCLE - 1) / DMA_BYTES_PER_CYCLE;
    int64_t start = max64(dma_free_cycle, dep_cycle);
    int64_t finish = start + dur;
    dma_free_cycle = finish;
    dma_busy_cycles += dur;
    return finish;
}

// In decode (M=1), the hardware still issues a 16x16x16 Cube tile (16 cycles),
// but only 2 * 1 * N * K are *useful* model FLOPs.
static int64_t sim_cube_gemv_tile(int64_t useful_flops, int64_t dep_a, int64_t dep_b) {
    int64_t start = max64(mma_free_cycle, max64(dep_a, dep_b));
    int64_t finish = start + CUBE_TILE_CYCLES;
    mma_free_cycle = finish;
    mma_busy_cycles += CUBE_TILE_CYCLES;
    total_flops += useful_flops;
    return finish;
}

static int64_t sim_vec(int64_t elems, int64_t ops_per_elem, int64_t dep_cycle) {
    int64_t dur = (elems * ops_per_elem + VEC_LANES - 1) / VEC_LANES;
    int64_t start = max64(vec_free_cycle, dep_cycle);
    int64_t finish = start + dur;
    vec_free_cycle = finish;
    vec_busy_cycles += dur;
    return finish;
}

// Single-token GEMV: [1 x K] * [K x N]
// Streams the full [K x N] weight matrix over DMA every decode step!
static int64_t sim_gemv(int K, int N, int64_t act_ready, int64_t vec_ops_per_elem) {
    int tk = (K + TILE_K - 1) / TILE_K;
    int tn = (N + TILE_N - 1) / TILE_N;
    int64_t last_done = act_ready;

    for (int j = 0; j < tn; ++j) {
        int64_t acc_ready = 0;
        for (int k = 0; k < tk; ++k) {
            int64_t w_ready = sim_dma(TILE_K * TILE_N, 0);
            int64_t a_ready = (j == 0) ? sim_dma(BATCH_SIZE * TILE_K, act_ready) : act_ready;
            // Useful FLOPs for B tokens in a single 16x16x16 tile: 2 * B * TILE_K * TILE_N
            acc_ready = sim_cube_gemv_tile(2LL * BATCH_SIZE * TILE_K * TILE_N, a_ready, w_ready);
        }
        if (vec_ops_per_elem > 0)
            last_done = max64(last_done, sim_vec(BATCH_SIZE * TILE_N, vec_ops_per_elem, acc_ready));
        else
            last_done = max64(last_done, acc_ready);
    }
    return last_done;
}

static void run_decode_step(int kv_len) {
    reset_sim();

    // 1. Pre-Attention RMSNorm (1 x d_model)
    int64_t x_ready = sim_dma(BATCH_SIZE * D_MODEL, 0);
    int64_t rms1_done = sim_vec(BATCH_SIZE * D_MODEL, 3, x_ready);

    // 2. Q, K, V projections (full weights loaded every step!)
    int64_t q_done = sim_gemv(D_MODEL, D_MODEL, rms1_done, 0);
    int kv_dim = N_KV_HEADS * D_HEAD;
    int64_t k_done = sim_gemv(D_MODEL, kv_dim, rms1_done, 0);
    int64_t v_done = sim_gemv(D_MODEL, kv_dim, rms1_done, 0);

    // Append new K, V token to KV-cache in DDR
    int64_t kv_append = max64(sim_dma(BATCH_SIZE * kv_dim, k_done), sim_dma(BATCH_SIZE * kv_dim, v_done));
    int64_t qkv_done = max64(q_done, kv_append);

    // 3. Multi-Head Attention against growing KV cache [kv_len x d_head]
    int64_t attn_done = 0;
    int group_size = N_HEADS / N_KV_HEADS;
    int kv_tiles = (kv_len + TILE_N - 1) / TILE_N;
    for (int g = 0; g < N_KV_HEADS; ++g) {
        int64_t k_tiles_ready[128];
        int64_t v_tiles_ready[128];
        // Load K-cache and V-cache ONCE per KV group (shared across group_size Q heads)
        for (int t = 0; t < kv_tiles; ++t)
            k_tiles_ready[t] = sim_dma(BATCH_SIZE * TILE_N * D_HEAD, kv_append);
        for (int t = 0; t < kv_tiles; ++t)
            v_tiles_ready[t] = sim_dma(BATCH_SIZE * TILE_K * D_HEAD, kv_append);

        for (int q = 0; q < group_size; ++q) {
            if (!flash_mode) {
                int64_t qk_done = qkv_done;
                for (int t = 0; t < kv_tiles; ++t)
                    qk_done = max64(qk_done, sim_cube_gemv_tile(2LL * BATCH_SIZE * TILE_N * D_HEAD, q_done, k_tiles_ready[t]));

                int64_t sm_done = sim_vec(BATCH_SIZE * kv_len, 4, qk_done);

                int64_t pv_done = sm_done;
                for (int t = 0; t < kv_tiles; ++t)
                    pv_done = max64(pv_done, sim_cube_gemv_tile(2LL * BATCH_SIZE * TILE_K * D_HEAD, sm_done, v_tiles_ready[t]));
                attn_done = max64(attn_done, pv_done);
            } else {
                // FlashAttention-style tiled online Softmax:
                // pipeline QK^T -> online Softmax -> PV per KV tile
                // Software-pipelined FlashAttention (1-tile lookahead):
                // Issue QK^T(t+1) BEFORE PV(t) so online Softmax(t) overlaps with QK^T(t+1)
                int64_t sm_prev = 0;
                int64_t pv_done = qkv_done;
                for (int t = 0; t < kv_tiles; ++t) {
                    int64_t qk_t = sim_cube_gemv_tile(2LL * BATCH_SIZE * TILE_N * D_HEAD, q_done, k_tiles_ready[t]);
                    int64_t sm_t = sim_vec(BATCH_SIZE * TILE_N, 4, qk_t);
                    if (t > 0) {
                        int64_t pv_prev = sim_cube_gemv_tile(2LL * BATCH_SIZE * TILE_K * D_HEAD, sm_prev, v_tiles_ready[t - 1]);
                        pv_done = max64(pv_done, pv_prev);
                    }
                    sm_prev = sm_t;
                }
                if (kv_tiles > 0) {
                    int64_t pv_last = sim_cube_gemv_tile(2LL * BATCH_SIZE * TILE_K * D_HEAD, sm_prev, v_tiles_ready[kv_tiles - 1]);
                    pv_done = max64(pv_done, pv_last);
                }
                attn_done = max64(attn_done, pv_done);
            }
        }
    }

    // 4. Output Projection + Residual Add 1
    int64_t res1_done = sim_gemv(D_MODEL, D_MODEL, attn_done, 1);

    // 5. Pre-FFN RMSNorm
    int64_t rms2_done = sim_vec(BATCH_SIZE * D_MODEL, 3, res1_done);

    // 6. SwiGLU FFN: gate (SiLU) + up (Mul) + W_down (Residual Add 2)
    int64_t gate_done = sim_gemv(D_MODEL, D_FFN, rms2_done, 2);
    int64_t up_done   = sim_gemv(D_MODEL, D_FFN, rms2_done, 1);
    int64_t swiglu_done = max64(gate_done, up_done);
    int64_t res2_done = sim_gemv(D_FFN, D_MODEL, swiglu_done, 1);

    // Write output token back to DDR
    sim_dma(BATCH_SIZE * D_MODEL, res2_done);
}

int main(int argc, char **argv) {
    int kv_len = 64;
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] == '-' && argv[i][1] == '-') {
            flash_mode = 1;
        } else {
            kv_len = atoi(argv[i]);
        }
    }
    run_decode_step(kv_len);

    int64_t total_cycles = max64(max64(dma_free_cycle, mma_free_cycle), vec_free_cycle);
    double mfu = 100.0 * ((double)total_flops / (double)total_cycles) / CUBE_PEAK_FLOPS_PER_CYCLE;
    double dma_share = 100.0 * (double)dma_busy_cycles / (double)total_cycles;

    printf("Total cycles:     %ld\n", (long)total_cycles);
    printf("DMA busy cycles:  %ld (%.1f%% of total)\n", (long)dma_busy_cycles, dma_share);
    printf("MMA busy cycles:  %ld\n", (long)mma_busy_cycles);
    printf("Vec busy cycles:  %ld\n", (long)vec_busy_cycles);
    printf("Useful FLOPs:     %ld\n", (long)total_flops);
    printf("Model FLOPs Util: %.2f%%\n", mfu);
    return 0;
}
