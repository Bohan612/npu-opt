// RUN: npu-opt --npu-pipeline-attention --npu-assign-events="num-events=8" %s | FileCheck %s --check-prefix=IR
// RUN: npu-opt --npu-pipeline-attention --npu-assign-events="num-events=8" --convert-npu-to-llvm %s | FileCheck %s --check-prefix=LLVM

func.func @flash_attn_decode(%q_sram: memref<16x16xf16, 1>,
                             %k_sram: memref<16x16xf16, 1>,
                             %qk_sram: memref<16x16xf16, 1>,
                             %v_sram: memref<16x16xf16, 1>,
                             %out_sram: memref<16x16xf16, 1>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index

  scf.for %t = %c0 to %c4 step %c1 {
    linalg.matmul ins(%q_sram, %k_sram : memref<16x16xf16, 1>, memref<16x16xf16, 1>)
                  outs(%qk_sram : memref<16x16xf16, 1>)
    npu.vec_softmax %qk_sram, 16 : memref<16x16xf16, 1>
    linalg.matmul ins(%qk_sram, %v_sram : memref<16x16xf16, 1>, memref<16x16xf16, 1>)
                  outs(%out_sram : memref<16x16xf16, 1>)
  }
  return
}

// IR-LABEL: func.func @flash_attn_decode
// IR: %[[BANK1:.*]] = memref.alloc() : memref<16x16xf16, 1>
// IR: linalg.matmul ins(%arg0, %arg1
// IR: %[[QK0:.*]] = npu.event_signal <event_id = 0> : !npu.token
// IR: npu.event_wait %[[QK0]] <event_id = 0> : !npu.token
// IR: npu.vec_softmax %arg2, 16
// IR: %[[SM0:.*]] = npu.event_signal <event_id = 1> : !npu.token
// IR: scf.for {{.*}} iter_args(%[[TOK:.*]] = %[[SM0]], %[[CUR:.*]] = %[[BANK1]], %[[PREV:.*]] = %arg2)
// IR:   linalg.matmul ins(%arg0, %arg1{{.*}}outs(%[[CUR]]
// IR:   npu.event_signal <event_id = 2>
// IR:   npu.event_wait {{.*}} <event_id = 2>
// IR:   npu.vec_softmax %[[CUR]], 16
// IR:   %[[SMN:.*]] = npu.event_signal <event_id = 3>
// IR:   npu.event_wait %[[TOK]]
// IR:   linalg.matmul ins(%[[PREV]], %arg3
// IR:   scf.yield %[[SMN]], %[[PREV]], %[[CUR]]
// IR: } {npu.pipelined}
// IR: npu.event_wait
// IR: linalg.matmul

// LLVM-LABEL: func.func @flash_attn_decode
// LLVM-NOT: !npu.token
// LLVM: llvm.call @malloc
// LLVM: llvm.call @npu_cube_mma_c_harness
// LLVM: llvm.call @hw_event_signal
// LLVM: llvm.call @hw_event_wait
// LLVM: llvm.call @npu_vec_softmax_c_harness
// LLVM: scf.for {{.*}} iter_args({{.*}}) -> (i64,
// LLVM: llvm.call @hw_event_wait
// LLVM: llvm.call @npu_cube_mma_c_harness
