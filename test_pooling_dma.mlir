func.func @test_pooling(%input: memref<1x16x16x64xf16>, %window: memref<2x2xf16>, %init: memref<1x8x8x64xf16>) {
  linalg.pooling_nhwc_max {
    dilations = dense<[1, 1]> : tensor<2xi64>,
    strides = dense<[2, 2]> : tensor<2xi64>
  } ins(%input, %window : memref<1x16x16x64xf16>, memref<2x2xf16>) outs(%init : memref<1x8x8x64xf16>)
  return
}
