// RUN: npu-opt --npu-pipeline-mlp --npu-assign-events="num-events=8" %s | FileCheck %s --check-prefix=PIPE
// RUN: npu-opt --npu-pipeline-mlp --npu-assign-events="num-events=8" --convert-npu-to-llvm %s | FileCheck %s --check-prefix=LLVM

// PIPE-LABEL: func.func @swiglu_mlp_tile
// PIPE:       npu.vec_rmsnorm
// PIPE:       linalg.matmul
// PIPE:       %[[E0:.*]] = npu.event_signal <event_id = 0>
// PIPE:       linalg.matmul
// PIPE:       %[[E1:.*]] = npu.event_signal <event_id = 1>
// PIPE:       npu.event_wait %[[E0]] <event_id = 0>
// PIPE:       npu.vec_silu
// PIPE:       npu.event_wait %[[E1]] <event_id = 1>
// PIPE:       npu.vec_mul
// PIPE:       %[[E2:.*]] = npu.event_signal <event_id = 2>
// PIPE:       npu.event_wait %[[E2]] <event_id = 2>
// PIPE:       linalg.matmul
// PIPE:       npu.vec_add

// LLVM-LABEL: func.func @swiglu_mlp_tile
// LLVM:       llvm.call @npu_vec_rmsnorm_c_harness
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @hw_event_signal(%{{.*}})
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @hw_event_signal(%{{.*}})
// LLVM:       llvm.call @hw_event_wait(%{{.*}})
// LLVM:       llvm.call @npu_vec_silu_c_harness
// LLVM:       llvm.call @hw_event_wait(%{{.*}})
// LLVM:       llvm.call @npu_vec_mul_c_harness
// LLVM:       llvm.call @hw_event_signal(%{{.*}})
// LLVM:       llvm.call @hw_event_wait(%{{.*}})
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @npu_vec_add_c_harness

// Paste the body of /tmp/test_swiglu_mlp.mlir below here.
func.func @swiglu_mlp_tile(%x: memref<16x16xf16, 1>,
                           %gamma: memref<16xf16, 1>,
                           %w_gate: memref<16x16xf16, 1>,
                           %w_up: memref<16x16xf16, 1>,
                           %w_down: memref<16x16xf16, 1>,
                           %gate_buf: memref<16x16xf16, 1>,
                           %up_buf: memref<16x16xf16, 1>,
                           %out: memref<16x16xf16, 1>) {
  // 1. Pre-norm
  npu.vec_rmsnorm %x, %gamma, 16, 1.000000e-05 : memref<16x16xf16, 1>, memref<16xf16, 1>
  // 2. gate_proj and up_proj
  linalg.matmul ins(%x, %w_gate : memref<16x16xf16, 1>, memref<16x16xf16, 1>)
                outs(%gate_buf : memref<16x16xf16, 1>)
  linalg.matmul ins(%x, %w_up : memref<16x16xf16, 1>, memref<16x16xf16, 1>)
                outs(%up_buf : memref<16x16xf16, 1>)
  // 3. SiLU(gate) * up
  npu.vec_silu %gate_buf : memref<16x16xf16, 1>
  npu.vec_mul %gate_buf, %up_buf : memref<16x16xf16, 1>, memref<16x16xf16, 1>
  // 4. down_proj + residual add
  linalg.matmul ins(%gate_buf, %w_down : memref<16x16xf16, 1>, memref<16x16xf16, 1>)
                outs(%out : memref<16x16xf16, 1>)
  npu.vec_add %out, %x : memref<16x16xf16, 1>, memref<16x16xf16, 1>
  return
}
