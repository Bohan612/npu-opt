# Transformer & KV-Cache Benchmarks (`npu-opt`)

Cycle-accurate modeling for a decoupled NPU (**DMA**, **16x16x16 Cube MMA** at 16 cycles/tile / 512 FLOPs/cycle peak, and **FP16 Vector unit**) running a Llama-style pre-norm Transformer block (`d_model=64, n_heads=4, d_head=16, d_ffn=256`, SwiGLU FFN).

## Build & Run

```bash
# 1. Prefill (64x64 SwiGLU FFN)
gcc -O2 -DVEC_LANES=32 -DDMA_LATENCY_CYCLES=0 -DDMA_BYTES_PER_CYCLE=64 benchmarks/run_transformer_64x64.c -lm -o /tmp/run_transformer_swiglu
/tmp/run_transformer_swiglu --async
/tmp/run_transformer_swiglu --pipelined

# 2. Decode (seq_len=1 with KV-cache)
gcc -O2 -DVEC_LANES=32 -DDMA_LATENCY_CYCLES=0 -DDMA_BYTES_PER_CYCLE=64 benchmarks/run_decode_kv_cache.c -lm -o /tmp/run_decode_kv_cache
/tmp/run_decode_kv_cache 64
/tmp/run_decode_kv_cache 1024
```

## Key Sweep Results (`64 B/cyc`, `VEC_LANES=32`)

| Workload | Mode / Context | Total Cycles | DMA Busy | MMA Busy | Vec Busy | MFU% | Primary Limiter |
|---|---|---|---|---|---|---|---|
| Prefill (`64x64`, 2-layer MLP) | `--async` | 18,664 | 9,216 | 14,336 | 4,096 | 76.81% | Cube->Vector serialization |
| Prefill (`64x64`, 2-layer MLP) | `--pipelined` | 17,416 | 9,216 | 14,336 | 4,096 | 82.32% | Standalone barrier ops |
| Prefill (`64x64`, SwiGLU) | `--async` | 23,280 | 9,216 | 18,432 | 4,608 | 79.18% | Cube->Vector serialization |
| **Prefill (`64x64`, SwiGLU)** | **`--pipelined`** | **21,504** | **9,216** | **18,432** | **4,608** | **85.71%** | `RMSNorm` / `Softmax` barriers |
| Decode (`seq_len=1`, SwiGLU) | `KV_LEN=64` | 4,677 | 2,352 | 4,608 | 84 | 6.16% | `1/16` systolic tile padding |
| Decode (`seq_len=1`, SwiGLU) | `KV_LEN=1024` | 12,837 | 6,192 | 12,288 | 564 | 5.98% | `1/16` padding + KV-cache scan |
