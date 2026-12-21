# Transformer & KV-Cache Benchmarks (`npu-opt`)

Cycle-accurate modeling for a decoupled NPU (**DMA**, **16x16x16 Cube MMA** at 16 cycles/tile / 512 FLOPs/cycle peak, and **FP16 Vector unit**) running a Llama-style pre-norm Transformer block (`d_model=64, n_heads=4, d_head=16, d_ffn=256`, SwiGLU FFN).

## Build & Run

```bash
# 1. Prefill (64x64 SwiGLU FFN)
gcc -O2 -DVEC_LANES=32 -DDMA_LATENCY_CYCLES=0 -DDMA_BYTES_PER_CYCLE=64 benchmarks/run_transformer_64x64.c -lm -o /tmp/run_transformer_swiglu
/tmp/run_transformer_swiglu --async
/tmp/run_transformer_swiglu --pipelined

# 2. Decode (GQA + continuous batching + software-pipelined FlashAttention)
gcc -O2 -DVEC_LANES=32 -DN_KV_HEADS=1 -DBATCH_SIZE=16 -DDMA_LATENCY_CYCLES=0 -DDMA_BYTES_PER_CYCLE=256 benchmarks/run_decode_kv_cache.c -lm -o /tmp/run_decode_flash
/tmp/run_decode_flash 1024          # serial Softmax barrier
/tmp/run_decode_flash 1024 --flash  # 1-tile lookahead online Softmax
```

## Prefill Results (`64x64`, `64 B/cyc`, `VEC_LANES=32`)

| Workload | Mode | Total Cycles | DMA Busy | MMA Busy | Vec Busy | MFU% | Primary Limiter |
|---|---|---|---|---|---|---|---|
| 2-layer MLP | `--async` | 18,664 | 9,216 | 14,336 | 4,096 | 76.81% | Cube->Vector serialization |
| 2-layer MLP | `--pipelined` | 17,416 | 9,216 | 14,336 | 4,096 | 82.32% | Standalone barrier ops |
| SwiGLU | `--async` | 23,280 | 9,216 | 18,432 | 4,608 | 79.18% | Cube->Vector serialization |
| **SwiGLU** | **`--pipelined`** | **21,504** | **9,216** | **18,432** | **4,608** | **85.71%** | `RMSNorm` / `Softmax` barriers |

## Decode Optimization Ladder (`KV_LEN=1024`, SwiGLU)

| Step | `KV_HD` | `BATCH` | `BW (B/cyc)` | `VEC_LANES` | Mode | Total Cycles | DMA Busy | MMA Busy | Vec Busy | MFU% |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline (MHA) | 4 | 1 | 64 | 32 | serial | 12,837 | 6,192 | 12,288 | 564 | 5.98% |
| + GQA | 1 | 1 | 64 | 32 | serial | 12,451 | 2,926 | 11,904 | 564 | 5.98% |
| + Batch (MHA) | 4 | 16 | 64 | 32 | serial | 70,024 | 68,032 | 12,288 | 8,832 | 17.55% |
| + GQA + Batch | 1 | 16 | 64 | 32 | serial | 32,728 | 18,640 | 11,904 | 8,832 | 36.37% |
| + 128 B/cyc | 1 | 16 | 128 | 32 | serial | 24,480 | 9,320 | 11,904 | 8,832 | 48.63% |
| + 256 B/cyc | 1 | 16 | 256 | 32 | serial | 21,380 | 4,660 | 11,904 | 8,832 | 55.68% |
| + 64-lane Vec | 1 | 16 | 256 | 64 | serial | 17,176 | 4,660 | 11,904 | 4,416 | 69.31% |
| + 128-lane Vec | 1 | 16 | 256 | 128 | serial | 15,586 | 4,660 | 11,904 | 2,208 | 76.38% |
| **+ `--flash` (32L)** | **1** | **16** | **256** | **32** | **`--flash`** | **14,308** | **4,660** | **11,904** | **8,832** | **83.20%** |
| **+ `--flash` (128L)** | **1** | **16** | **256** | **128** | **`--flash`** | **14,050** | **4,660** | **11,904** | **2,208** | **84.73%** |

### Key Takeaways
- **GQA (`4 -> 1` KV head)** cuts batched (`B=16`) KV-cache DMA traffic by **3.65x** (`68,032 -> 18,640` cycles), preventing memory bandwidth from choking the Cube array.
- **Continuous batching (`B=1 -> 16`)** breaks the `1/16` (`6.25%`) systolic tile padding wall by reusing weight reads across 16 concurrent requests.
- **Software-pipelined `--flash` (1-tile lookahead)** issues `QK^T(t+1)` before `PV(t)`, hiding ~97% of the Softmax vector barrier behind the Cube array and hitting **83.20% MFU** with just **32 vector lanes**.
