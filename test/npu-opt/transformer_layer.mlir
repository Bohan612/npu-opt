// RUN: npu-opt --npu-pipeline-attention --npu-pipeline-mlp --npu-assign-events="num-events=8" %s | FileCheck %s --check-prefix=PIPE
// RUN: npu-opt --npu-pipeline-attention --npu-pipeline-mlp --npu-assign-events="num-events=8" --convert-npu-to-llvm %s | FileCheck %s --check-prefix=LLVM

// PIPE-LABEL: func.func @transformer_layer_tile
// PIPE:       npu.vec_rmsnorm
// PIPE:       linalg.matmul
// PIPE:       npu.vec_softmax
// PIPE:       linalg.matmul
// PIPE:       npu.vec_add
// PIPE:       npu.vec_rmsnorm
// PIPE:       %[[N:.*]] = npu.event_signal <event_id = {{[0-9]+}}>
// PIPE:       npu.event_wait %[[N]] <event_id = {{[0-9]+}}>
// PIPE:       linalg.matmul
// PIPE:       %[[G:.*]] = npu.event_signal <event_id = {{[0-9]+}}>
// PIPE:       linalg.matmul
// PIPE:       %[[U:.*]] = npu.event_signal <event_id = {{[0-9]+}}>
// PIPE:       npu.event_wait %[[G]] <event_id = {{[0-9]+}}>
// PIPE:       npu.vec_silu
// PIPE:       npu.event_wait %[[U]] <event_id = {{[0-9]+}}>
// PIPE:       npu.vec_mul
// PIPE:       %[[M:.*]] = npu.event_signal <event_id = {{[0-9]+}}>
// PIPE:       npu.event_wait %[[M]] <event_id = {{[0-9]+}}>
// PIPE:       linalg.matmul
// PIPE:       %[[D:.*]] = npu.event_signal <event_id = {{[0-9]+}}>
// PIPE:       npu.event_wait %[[D]] <event_id = {{[0-9]+}}>
// PIPE:       npu.vec_add

// LLVM-LABEL: func.func @transformer_layer_tile
// LLVM:       llvm.call @npu_vec_rmsnorm_c_harness
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @npu_vec_softmax_c_harness
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @npu_vec_add_c_harness
// LLVM:       llvm.call @npu_vec_rmsnorm_c_harness
// LLVM:       llvm.call @hw_event_signal
// LLVM:       llvm.call @hw_event_wait
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @hw_event_signal
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @hw_event_signal
// LLVM:       llvm.call @hw_event_wait
// LLVM:       llvm.call @npu_vec_silu_c_harness
// LLVM:       llvm.call @hw_event_wait
// LLVM:       llvm.call @npu_vec_mul_c_harness
// LLVM:       llvm.call @hw_event_signal
// LLVM:       llvm.call @hw_event_wait
// LLVM:       llvm.call @npu_cube_mma_c_harness
// LLVM:       llvm.call @hw_event_signal
// LLVM:       llvm.call @hw_event_wait
// LLVM:       llvm.call @npu_vec_add_c_harness

func.func @transformer_layer_tile(
    %x: memref<16x16xf16, 1>,
    %gamma_attn: memref<16xf16, 1>,
    %k_t: memref<16x16xf16, 1>,
    %v: memref<16x16xf16, 1>,
    %scores: memref<16x16xf16, 1>,
    %attn_out: memref<16x16xf16, 1>,
    %gamma_mlp: memref<16xf16, 1>,
    %w_gate: memref<16x16xf16, 1>,
    %w_up: memref<16x16xf16, 1>,
    %w_down: memref<16x16xf16, 1>,
    %gate_buf: memref<16x16xf16, 1>,
    %up_buf: memref<16x16xf16, 1>,
    %mlp_out: memref<16x16xf16, 1>) {

  npu.vec_rmsnorm %x, %gamma_attn, 16, 9.99999974E-6 : memref<16x16xf16, 1>, memref<16xf16, 1>
  linalg.matmul ins(%x, %k_t : memref<16x16xf16, 1>, memref<16x16xf16, 1>) outs(%scores : memref<16x16xf16, 1>)
  npu.vec_softmax %scores, 16 : memref<16x16xf16, 1>
  linalg.matmul ins(%scores, %v : memref<16x16xf16, 1>, memref<16x16xf16, 1>) outs(%attn_out : memref<16x16xf16, 1>)
  npu.vec_add %attn_out, %x : memref<16x16xf16, 1>, memref<16x16xf16, 1>

  npu.vec_rmsnorm %attn_out, %gamma_mlp, 16, 9.99999974E-6 : memref<16x16xf16, 1>, memref<16xf16, 1>
  linalg.matmul ins(%attn_out, %w_gate : memref<16x16xf16, 1>, memref<16x16xf16, 1>) outs(%gate_buf : memref<16x16xf16, 1>)
  linalg.matmul ins(%attn_out, %w_up : memref<16x16xf16, 1>, memref<16x16xf16, 1>) outs(%up_buf : memref<16x16xf16, 1>)
  npu.vec_silu %gate_buf : memref<16x16xf16, 1>
  npu.vec_mul %gate_buf, %up_buf : memref<16x16xf16, 1>, memref<16x16xf16, 1>
  linalg.matmul ins(%gate_buf, %w_down : memref<16x16xf16, 1>, memref<16x16xf16, 1>) outs(%mlp_out : memref<16x16xf16, 1>)
  npu.vec_add %mlp_out, %attn_out : memref<16x16xf16, 1>, memref<16x16xf16, 1>

  return
}
