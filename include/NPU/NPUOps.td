#ifndef NPU_OPS_TD
#define NPU_OPS_TD

include "NPU/NPUDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class NPU_Op<string mnemonic, list<Trait> traits = []>
    : Op<NPU_Dialect, mnemonic, traits>;

def NPU_DMALoadOp : NPU_Op<"dma_load"> {
  let summary = "Asynchronously transfer a tile from DDR (space 0) to SRAM (space 1)";
  let arguments = (ins AnyMemRef:$src, AnyMemRef:$dst);
  let results = (outs NPU_TokenType:$token);
  let assemblyFormat = "$src `to` $dst attr-dict `:` type($src) `to` type($dst) `->` type($token)";
}

def NPU_DMALoad2DOp : NPU_Op<"dma_load_2d"> {
  let summary = "Asynchronously transfer a 2D strided tile from DRAM to SRAM";
  let arguments = (ins
    AnyMemRef:$src,
    AnyMemRef:$dst,
    Index:$rows,
    Index:$cols,
    Index:$stride
  );
  let results = (outs NPU_TokenType:$token);
  let assemblyFormat = "$src `to` $dst `[` $rows `,` $cols `]` `stride` $stride attr-dict `:` type($src) `to` type($dst) `->` type($token)";
}

def NPU_DMAStore2DOp : NPU_Op<"dma_store_2d"> {
  let summary = "Asynchronously transfer a 2D strided tile from SRAM to DRAM";
  let arguments = (ins
    AnyMemRef:$src,
    AnyMemRef:$dst,
    Index:$rows,
    Index:$cols,
    Index:$stride
  );
  let results = (outs NPU_TokenType:$token);
  let assemblyFormat = "$src `to` $dst `[` $rows `,` $cols `]` `stride` $stride attr-dict `:` type($src) `to` type($dst) `->` type($token)";
}

def NPU_DMAWaitOp : NPU_Op<"dma_wait"> {
  let summary = "Block compute pipeline until async DMA token completes";
  let arguments = (ins NPU_TokenType:$token);
  let assemblyFormat = "$token attr-dict `:` type($token)";
}

def NPU_MMAOp : NPU_Op<"mma", [Pure, AllTypesMatch<["acc", "res"]>]> {
  let summary = "16x16x16 systolic Cube matrix-multiply-accumulate";
  let arguments = (ins
    VectorOfAnyRankOf<[F16]>:$lhs,
    VectorOfAnyRankOf<[F16]>:$rhs,
    VectorOfAnyRankOf<[F16]>:$acc
  );
  let results = (outs VectorOfAnyRankOf<[F16]>:$res);
  let assemblyFormat = "$lhs `,` $rhs `,` $acc attr-dict `:` type($lhs) `,` type($rhs) `->` type($res)";
}

def NPU_VecAddOp : NPU_Op<"vec_add", []> {
  let summary = "NPU 16x16 vector-bias addition";
  let description = [{
    Executes a 16x16 vector addition in the NPU's Vector ALU.
    Adds a 1x16 bias tile to a 16x16 matrix tile currently in SRAM.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "the 16x16 SRAM matrix tile (in/out)", [MemWrite]>:$matrix_tile,
    Arg<AnyMemRef, "the 1x16 SRAM bias tile", [MemRead]>:$bias_tile
  );
  let assemblyFormat = "$matrix_tile `,` $bias_tile attr-dict `:` type($matrix_tile) `,` type($bias_tile)";
}

def NPU_VecReluOp : NPU_Op<"vec_relu", []> {
  let summary = "NPU 16x16 vector ReLU activation";
  let description = [{
    Applies an elementwise ReLU activation (max(x, 0)) in-place on a 16x16
    matrix tile in SRAM after bias addition.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "the 16x16 SRAM matrix tile (in/out)", [MemRead, MemWrite]>:$matrix_tile
  );
  let assemblyFormat = "$matrix_tile attr-dict `:` type($matrix_tile)";
}

def NPU_VecMulOp : NPU_Op<"vec_mul", []> {
  let summary = "NPU 16x16 elementwise vector multiplication (SwiGLU gate)";
  let description = [{
    Executes an elementwise in-place multiplication (dst *= gate) on two 16x16
    FP16 matrix tiles in SRAM.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "the 16x16 SRAM dst/up tile (in/out)", [MemRead, MemWrite]>:$dst_tile,
    Arg<AnyMemRef, "the 16x16 SRAM gate tile", [MemRead]>:$gate_tile
  );
  let assemblyFormat = "$dst_tile `,` $gate_tile attr-dict `:` type($dst_tile) `,` type($gate_tile)";
}

def NPU_VecSiluOp : NPU_Op<"vec_silu", []> {
  let summary = "NPU 16x16 vector SiLU activation";
  let description = [{
    Applies an elementwise SiLU activation (x * sigmoid(x)) in-place on a 16x16
    matrix tile in SRAM.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "the 16x16 SRAM matrix tile (in/out)", [MemRead, MemWrite]>:$matrix_tile
  );
  let assemblyFormat = "$matrix_tile attr-dict `:` type($matrix_tile)";
}

def NPU_VecSoftmaxOp : NPU_Op<"vec_softmax", []> {
  let summary = "NPU row-wise vector Softmax";
  let description = [{
    Applies row-wise softmax (max-subtract, exp, sum, normalize) in-place on a
    2D matrix tile in SRAM.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "the SRAM matrix tile (in/out)", [MemRead, MemWrite]>:$matrix_tile,
    I64Attr:$cols
  );
  let assemblyFormat = "$matrix_tile `,` $cols attr-dict `:` type($matrix_tile)";
}

def NPU_VecRMSNormOp : NPU_Op<"vec_rmsnorm", []> {
  let summary = "NPU row-wise vector RMSNorm";
  let description = [{
    Applies row-wise RMSNorm (x / sqrt(mean(x^2) + eps) * gamma) in-place on a
    2D matrix tile in SRAM using a 1D gamma scale vector in SRAM.
  }];
  let arguments = (ins
    Arg<AnyMemRef, "the SRAM matrix tile (in/out)", [MemRead, MemWrite]>:$matrix_tile,
    Arg<AnyMemRef, "the 1D SRAM gamma scale vector", [MemRead]>:$gamma,
    I64Attr:$cols,
    F32Attr:$eps
  );
  let assemblyFormat = "$matrix_tile `,` $gamma `,` $cols `,` $eps attr-dict `:` type($matrix_tile) `,` type($gamma)";
}

// Initialize a vector in SRAM to zero
// --- VPU Operations ---
def NPU_VpuZeroOp : NPU_Op<"vpu_zero"> {
  let summary = "Zero out a 1D vector in the VPU accumulator/SRAM.";
  let arguments = (ins AnyMemRef:$dst, I64Attr:$vl);
  let assemblyFormat = "$dst `,` $vl attr-dict `:` type($dst)";
}

def NPU_VpuMacOp : NPU_Op<"vpu_mac"> {
  let summary = "Vector multiply-accumulate for depthwise convolution.";
  let arguments = (ins AnyMemRef:$dst_acc, AnyMemRef:$lhs, AnyMemRef:$rhs, I64Attr:$vl);
  let assemblyFormat = "$dst_acc `,` $lhs `,` $rhs `,` $vl attr-dict `:` type($dst_acc) `,` type($lhs) `,` type($rhs)";
}

def NPU_VpuMaxOp : NPU_Op<"vpu_max"> {
  let summary = "Vector max reduction / pooling operation for VPU.";
  let arguments = (ins AnyMemRef:$dst_acc, AnyMemRef:$src, I64Attr:$vl);
  let assemblyFormat = "$dst_acc `,` $src `,` $vl attr-dict `:` type($dst_acc) `,` type($src)";
}

#endif // NPU_OPS_TD

def NPU_EventSignalOp : NPU_Op<"event_signal", []> {
  let summary = "Signal an asynchronous hardware event flag / semaphore";
  let description = [{
    Records completion of a producer engine stage (DMA, Cube MMA, or Vector ALU)
    by returning an asynchronous `!npu.token`. An optional `event_id` attribute
    is assigned later by the `--npu-assign-events` pass for target hardware.
  }];
  let arguments = (ins OptionalAttr<I64Attr>:$event_id);
  let results = (outs NPU_TokenType:$token);
  let assemblyFormat = "prop-dict attr-dict `:` type($token)";
}

def NPU_EventWaitOp : NPU_Op<"event_wait", []> {
  let summary = "Wait on an asynchronous hardware event flag / semaphore";
  let description = [{
    Blocks the issuing engine queue until the producer associated with `$token`
    signals completion. Generalizes `npu.dma_wait` across DMA, Cube, and Vector.
  }];
  let arguments = (ins
    NPU_TokenType:$token,
    OptionalAttr<I64Attr>:$event_id
  );
  let assemblyFormat = "$token prop-dict attr-dict `:` type($token)";
}
