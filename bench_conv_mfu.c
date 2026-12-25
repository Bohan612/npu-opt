#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void npu_perf_reset(void);
extern uint64_t npu_perf_total_cycles(void);
extern uint64_t npu_perf_dma_stalls(void);
extern uint64_t npu_perf_mfu_bps(void);

extern void conv_graph(
    void *in_alloc, void *in_align, int64_t in_off,
    int64_t in_s0, int64_t in_s1, int64_t in_s2, int64_t in_s3,
    int64_t in_st0, int64_t in_st1, int64_t in_st2, int64_t in_st3,
    void *out_alloc, void *out_align, int64_t out_off,
    int64_t out_s0, int64_t out_s1, int64_t out_s2, int64_t out_s3,
    int64_t out_st0, int64_t out_st1, int64_t out_st2, int64_t out_st3);

int main(void) {
  float *in  = (float *)calloc(1 * 4 * 8 * 8, sizeof(float));
  float *out = (float *)calloc(1 * 8 * 6 * 6, sizeof(float));

  npu_perf_reset();
  conv_graph(
      in,  in,  0, 1, 4, 8, 8, 256, 64, 8, 1,
      out, out, 0, 1, 8, 6, 6, 288, 36, 6, 1);

  uint64_t total = npu_perf_total_cycles();
  uint64_t stalls = npu_perf_dma_stalls();
  uint64_t mfu_bps = npu_perf_mfu_bps();

  printf("conv_graph | total_cycles=%llu | dma_wait_stalls=%llu | simulated_mfu=%llu.%02llu%%\n",
         (unsigned long long)total,
         (unsigned long long)stalls,
         (unsigned long long)(mfu_bps / 100u),
         (unsigned long long)(mfu_bps % 100u));

  free(in);
  free(out);
  return 0;
}
