#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

#define SEQ_LEN 64
#define D_MODEL 64
#define N_HEADS 4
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

static void reset_sim(void) {
    dma_free_cycle = mma_free_cycle = vec_free_cycle = 0;
    dma_busy_cycles = mma_busy_cycles = vec_busy_cycles = 0;
    total_flops = 0;
}

static int64_t sim_dma(int64_t elems, int64_t dep_cycle) {
    int64_t bytes = elems * 2;
    int64_t dur = DMA_LATENCY_CYCLES + (bytes + DMA_BYTES_PER_CYCLE - 1) / DMA_BYTES_PER_CYCLE;
    int64_t start = max64(dma_free_cycle, dep_cycle);
    int64_t finish = start + dur;
    dma_free_cycle = finish;
    dma_busy_cycles += dur;
    return finish;
}

static int64_t sim_cube_mma(int64_t dep_a, int64_t dep_b) {
    int64_t start = max64(mma_free_cycle, max64(dep_a, dep_b));
    int64_t finish = start + CUBE_TILE_CYCLES;
    mma_free_cycle = finish;
    mma_busy_cycles += CUBE_TILE_CYCLES;
    total_flops += 2LL * TILE_M * TILE_N * TILE_K;
    return finish;
}

static int64_t sim_vec(int64_t cycles, int64_t dep_cycle) {
    int64_t start = max64(vec_free_cycle, dep_cycle);
    int64_t finish = start + cycles;
    vec_free_cycle = finish;
    vec_busy_cycles += cycles;
    return finish;
}

// GEMM with optional per-tile Vector epilogue overlap (vec_cycles_per_tile > 0)
static int64_t sim_gemm_vec(int M, int K, int N, int64_t act_ready,
                            int64_t vec_cycles_per_tile, int pipelined) {
    int tm = M / TILE_M;
    int tk = K / TILE_K;
    int tn = N / TILE_N;
    int64_t last_mma = act_ready;
    int64_t last_vec = act_ready;

    for (int i = 0; i < tm; ++i) {
        for (int j = 0; j < tn; ++j) {
            int64_t acc_ready = 0;
            for (int k = 0; k < tk; ++k) {
                int64_t w_ready = sim_dma(TILE_K * TILE_N, 0);
                int64_t a_ready = (j == 0) ? sim_dma(TILE_M * TILE_K, act_ready) : act_ready;
                acc_ready = sim_cube_mma(a_ready, w_ready);
            }
            last_mma = max64(last_mma, acc_ready);

            // Pipelined: launch epilogue immediately on this tile while Cube runs next tile!
            if (pipelined && vec_cycles_per_tile > 0) {
                last_vec = max64(last_vec, sim_vec(vec_cycles_per_tile, acc_ready));
            }
        }
    }

    // Non-pipelined: wait for entire GEMM before issuing all tile epilogues
    if (!pipelined && vec_cycles_per_tile > 0) {
        for (int t = 0; t < tm * tn; ++t) {
            last_vec = max64(last_vec, sim_vec(vec_cycles_per_tile, last_mma));
        }
    }

    return (vec_cycles_per_tile > 0) ? last_vec : last_mma;
}

static void run_transformer_64x64(int pipelined) {
    reset_sim();
    int m_tiles = SEQ_LEN / TILE_M;

    // 1. Pre-Attention RMSNorm
    int64_t rms1_done = 0;
    for (int i = 0; i < m_tiles; ++i) {
        int64_t x_ready = sim_dma(TILE_M * D_MODEL, 0);
        rms1_done = max64(rms1_done, sim_vec((16 * D_MODEL * 3) / VEC_LANES, x_ready));
    }

    // 2. Q, K, V Projections
    int64_t q_done = sim_gemm_vec(SEQ_LEN, D_MODEL, D_MODEL, rms1_done, 0, pipelined);
    int64_t k_done = sim_gemm_vec(SEQ_LEN, D_MODEL, D_MODEL, rms1_done, 0, pipelined);
    int64_t v_done = sim_gemm_vec(SEQ_LEN, D_MODEL, D_MODEL, rms1_done, 0, pipelined);
    int64_t qkv_done = max64(q_done, max64(k_done, v_done));

    // 3. Multi-Head Attention: QK^T -> Softmax -> PV
    int64_t attn_done = 0;
    for (int h = 0; h < N_HEADS; ++h) {
        int64_t qk_done = sim_gemm_vec(SEQ_LEN, D_HEAD, SEQ_LEN, qkv_done, 0, pipelined);
        int64_t sm_done = 0;
        for (int i = 0; i < m_tiles; ++i) {
            sm_done = max64(sm_done, sim_vec((16 * SEQ_LEN * 4) / VEC_LANES, qk_done));
        }
        int64_t pv_done = sim_gemm_vec(SEQ_LEN, SEQ_LEN, D_HEAD, max64(sm_done, v_done), 0, pipelined);
        attn_done = max64(attn_done, pv_done);
    }

    // 4. Output Projection + Residual Add 1 (pipelined tile-by-tile!)
    int64_t res1_done = sim_gemm_vec(SEQ_LEN, D_MODEL, D_MODEL, attn_done,
                                     (16 * 16) / VEC_LANES, pipelined);

    // 5. Pre-FFN RMSNorm
    int64_t rms2_done = 0;
    for (int i = 0; i < m_tiles; ++i) {
        rms2_done = max64(rms2_done, sim_vec((16 * D_MODEL * 3) / VEC_LANES, res1_done));
    }

    // 6. SwiGLU FFN: gate = X * W_gate (pipelined SiLU), up = X * W_up (pipelined Mul)
    int64_t gate_done = sim_gemm_vec(SEQ_LEN, D_MODEL, D_FFN, rms2_done,
                                     (32 * 16) / VEC_LANES, pipelined);
    int64_t up_done   = sim_gemm_vec(SEQ_LEN, D_MODEL, D_FFN,
                                     pipelined ? rms2_done : gate_done,
                                     (16 * 16) / VEC_LANES, pipelined);
    int64_t swiglu_done = max64(gate_done, up_done);

    // 7. W_down + Residual Add 2 (pipelined tile-by-tile!) + DMA Store
    int64_t res2_done = sim_gemm_vec(SEQ_LEN, D_FFN, D_MODEL, swiglu_done,
                                     (16 * 16) / VEC_LANES, pipelined);
    sim_dma(SEQ_LEN * D_MODEL, res2_done);
}

int main(int argc, char **argv) {
    int pipelined = (argc > 1 && strcmp(argv[1], "--pipelined") == 0);
    run_transformer_64x64(pipelined);

    int64_t total_cycles = max64(max64(dma_free_cycle, mma_free_cycle), vec_free_cycle);
    double mfu = 100.0 * ((double)total_flops / (double)total_cycles) / CUBE_PEAK_FLOPS_PER_CYCLE;

    printf("Total cycles:     %ld\n", (long)total_cycles);
    printf("DMA busy cycles:  %ld\n", (long)dma_busy_cycles);
    printf("MMA busy cycles:  %ld\n", (long)mma_busy_cycles);
    printf("Vec busy cycles:  %ld\n", (long)vec_busy_cycles);
    printf("Model FLOPs Util: %.2f%%\n", mfu);
    return 0;
}
