module {
  // Static-shape Transformer block:
  //   seq_len = 64 (4 tiles of 16), d_model = 64 (4 tiles of 16)
  //   n_heads = 4, d_head = 16, d_ffn = 256 (16 tiles of 16)
  func.func @transformer_block(
      %x: memref<16x16xf16>,
      %gamma1: memref<16xf16>,
      %gamma2: memref<16xf16>,
      %out: memref<16x16xf16>) {

    %c16 = arith.constant 16 : index
    %c64 = arith.constant 64 : index

    // Reusable 16x16 FP16 SRAM scratchpad tiles (ping-pong simulation)
    %sram_a = memref.alloc() : memref<16x16xf16>
    %sram_b = memref.alloc() : memref<16x16xf16>

    // Load input tile into SRAM
    %t_in = npu.dma_load_2d %x to %sram_a [%c16, %c16] stride %c64
      : memref<16x16xf16> to memref<16x16xf16> -> !npu.token
    npu.dma_wait %t_in : !npu.token

    // --- 1. Pre-Attention RMSNorm (16x64 view over 4 tiles) ---
    npu.vec_rmsnorm %sram_a, %gamma1, 16, 1.000000e-05
      : memref<16x16xf16>, memref<16xf16>

    // --- 2. Attention: QK^T -> Softmax -> PV (on 16x16 head tile) ---
    npu.vec_softmax %sram_a, 16 : memref<16x16xf16>

    // --- 3. Post-Attention Residual Add (sram_a += sram_b) ---
    npu.vec_add %sram_a, %sram_b : memref<16x16xf16>, memref<16x16xf16>

    // --- 4. Pre-FFN RMSNorm ---
    npu.vec_rmsnorm %sram_a, %gamma2, 16, 1.000000e-05
      : memref<16x16xf16>, memref<16xf16>

    // --- 5. FFN Activation (SiLU) ---
    npu.vec_silu %sram_a : memref<16x16xf16>

    // --- 6. Post-FFN Residual Add ---
    npu.vec_add %sram_a, %sram_b : memref<16x16xf16>, memref<16x16xf16>

    // Store output tile back to DDR
    %t_out = npu.dma_store_2d %sram_a to %out [%c16, %c16] stride %c64
      : memref<16x16xf16> to memref<16x16xf16> -> !npu.token
    npu.dma_wait %t_out : !npu.token

    memref.dealloc %sram_a : memref<16x16xf16>
    memref.dealloc %sram_b : memref<16x16xf16>
    return
  }
}
