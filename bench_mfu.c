#include <stdint.h>
#include <stdio.h>

extern int baremetal_run(void);
extern uint64_t npu_perf_total_cycles(void);
extern uint64_t npu_perf_mfu_bps(void);
extern uint64_t npu_perf_dma_stalls(void);

int main(void) {
  int rc = baremetal_run();
  uint64_t total_cycles = npu_perf_total_cycles();
  uint64_t dma_stalls = npu_perf_dma_stalls();
  uint64_t mfu_bps = npu_perf_mfu_bps();

  printf("rc=%d | total_cycles=%llu | dma_wait_stalls=%llu | simulated_mfu=%llu.%02llu%%\n",
         rc,
         (unsigned long long)total_cycles,
         (unsigned long long)dma_stalls,
         (unsigned long long)(mfu_bps / 100u),
         (unsigned long long)(mfu_bps % 100u));
  return rc;
}
