// RUN: npu-opt %s --npu-compile-pipeline | FileCheck %s

// CHECK-DAG: llvm.func @npu_dma_load_2d(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
// CHECK-DAG: llvm.func @npu_dma_wait(i64)
// CHECK-DAG: llvm.func @npu_cube_mma(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
// CHECK-DAG: llvm.func @npu_dma_store_2d(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64

// CHECK-LABEL: llvm.func @conv_graph
// CHECK-NOT:     linalg.matmul
// CHECK-NOT:     npu.dma_load
// CHECK:         llvm.call @npu_dma_load_2d
// CHECK:         llvm.call @npu_dma_load_2d
// CHECK:         llvm.call @npu_dma_load_2d
// CHECK:         llvm.call @npu_dma_wait
// CHECK:         llvm.call @npu_dma_wait
// CHECK:         llvm.call @npu_dma_load_2d
// CHECK:         llvm.call @npu_dma_load_2d
// CHECK:         llvm.call @npu_cube_mma
// CHECK:         llvm.call @npu_dma_wait
// CHECK:         llvm.call @npu_dma_wait
// CHECK:         llvm.call @npu_cube_mma
// CHECK:         llvm.call @npu_dma_wait
// CHECK:         llvm.call @npu_dma_store_2d
// CHECK:         llvm.call @npu_dma_wait
// CHECK:         llvm.return

#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d1)>
module {
  memref.global "private" constant @__onnx_const_W : memref<36x8xf32> = dense<5.000000e-02>
  memref.global "private" constant @__onnx_const_B : memref<8xf32> = dense<0.00999999977>
  func.func @conv_graph(%arg0: memref<1x4x8x8xf32>, %arg1: memref<1x8x6x6xf32>) {
    %0 = memref.get_global @__onnx_const_B : memref<8xf32>
    %1 = memref.get_global @__onnx_const_W : memref<36x8xf32>
    %alloc = memref.alloc() : memref<16x36xf32>
    %alloc_0 = memref.alloc() : memref<16x8xf32>
    %alloc_1 = memref.alloc() : memref<1x8x6x6xf32>
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %c36 = arith.constant 36 : index
    %cst = arith.constant 0.000000e+00 : f32
    scf.for %arg2 = %c0 to %c36 step %c16 {
      linalg.fill ins(%cst : f32) outs(%alloc : memref<16x36xf32>)
      %c0_2 = arith.constant 0 : index
      %c1 = arith.constant 1 : index
      %c16_3 = arith.constant 16 : index
      %c36_4 = arith.constant 36 : index
      %c6 = arith.constant 6 : index
      %c6_5 = arith.constant 6 : index
      %c4 = arith.constant 4 : index
      %c3 = arith.constant 3 : index
      %c3_6 = arith.constant 3 : index
      %c8 = arith.constant 8 : index
      %c8_7 = arith.constant 8 : index
      %c1_8 = arith.constant 1 : index
      %c1_9 = arith.constant 1 : index
      %c1_10 = arith.constant 1 : index
      %c1_11 = arith.constant 1 : index
      %c0_12 = arith.constant 0 : index
      %c0_13 = arith.constant 0 : index
      %cst_14 = arith.constant 0.000000e+00 : f32
      scf.for %arg3 = %c0_2 to %c16_3 step %c1 {
        %2 = arith.addi %arg2, %arg3 : index
        %3 = arith.cmpi slt, %2, %c36_4 : index
        %4 = arith.remsi %2, %c6_5 : index
        %5 = arith.divsi %2, %c6_5 : index
        %6 = arith.remsi %5, %c6 : index
        %7 = arith.divsi %5, %c6 : index
        %8 = arith.muli %6, %c1_8 : index
        %9 = arith.subi %8, %c0_12 : index
        %10 = arith.muli %4, %c1_9 : index
        %11 = arith.subi %10, %c0_13 : index
        scf.for %arg4 = %c0_2 to %c4 step %c1 {
          scf.for %arg5 = %c0_2 to %c3 step %c1 {
            %12 = arith.muli %arg5, %c1_10 : index
            %13 = arith.addi %9, %12 : index
            %14 = arith.cmpi slt, %13, %c8 : index
            %15 = arith.cmpi sge, %13, %c0_2 : index
            %16 = arith.andi %15, %14 : i1
            %17 = arith.select %16, %13, %c0_2 : index
            scf.for %arg6 = %c0_2 to %c3_6 step %c1 {
              %18 = arith.muli %arg6, %c1_11 : index
              %19 = arith.addi %11, %18 : index
              %20 = arith.cmpi slt, %19, %c8_7 : index
              %21 = arith.cmpi sge, %19, %c0_2 : index
              %22 = arith.andi %21, %20 : i1
              %23 = arith.select %22, %19, %c0_2 : index
              %24 = arith.andi %16, %22 : i1
              %25 = arith.andi %3, %24 : i1
              %26 = memref.load %arg0[%7, %arg4, %17, %23] : memref<1x4x8x8xf32>
              %27 = arith.select %25, %26, %cst_14 : f32
              %28 = arith.muli %arg4, %c3 : index
              %29 = arith.addi %28, %arg5 : index
              %30 = arith.muli %29, %c3_6 : index
              %31 = arith.addi %30, %arg6 : index
              memref.store %27, %alloc[%arg3, %31] : memref<16x36xf32>
            }
          }
        }
      }
      linalg.fill ins(%cst : f32) outs(%alloc_0 : memref<16x8xf32>)
      linalg.matmul ins(%alloc, %1 : memref<16x36xf32>, memref<36x8xf32>) outs(%alloc_0 : memref<16x8xf32>)
      linalg.generic {indexing_maps = [#map, #map1, #map], iterator_types = ["parallel", "parallel"]} ins(%alloc_0, %0 : memref<16x8xf32>, memref<8xf32>) outs(%alloc_0 : memref<16x8xf32>) {
      ^bb0(%in: f32, %in_22: f32, %out: f32):
        %2 = arith.addf %in, %in_22 : f32
        linalg.yield %2 : f32
      }
      %c0_15 = arith.constant 0 : index
      %c1_16 = arith.constant 1 : index
      %c16_17 = arith.constant 16 : index
      %c36_18 = arith.constant 36 : index
      %c8_19 = arith.constant 8 : index
      %c6_20 = arith.constant 6 : index
      %c6_21 = arith.constant 6 : index
      scf.for %arg3 = %c0_15 to %c16_17 step %c1_16 {
        %2 = arith.addi %arg2, %arg3 : index
        %3 = arith.cmpi slt, %2, %c36_18 : index
        scf.if %3 {
          %4 = arith.remsi %2, %c6_21 : index
          %5 = arith.divsi %2, %c6_21 : index
          %6 = arith.remsi %5, %c6_20 : index
          %7 = arith.divsi %5, %c6_20 : index
          scf.for %arg4 = %c0_15 to %c8_19 step %c1_16 {
            %8 = memref.load %alloc_0[%arg3, %arg4] : memref<16x8xf32>
            memref.store %8, %alloc_1[%7, %arg4, %6, %4] : memref<1x8x6x6xf32>
          }
        }
      }
    }
    memref.dealloc %alloc_0 : memref<16x8xf32>
    memref.dealloc %alloc : memref<16x36xf32>
    linalg.copy ins(%alloc_1 : memref<1x8x6x6xf32>) outs(%arg1 : memref<1x8x6x6xf32>)
    return
  }
}
