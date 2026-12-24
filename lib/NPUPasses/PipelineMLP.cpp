#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

/// Matches a single-block SwiGLU MLP sequence and overlaps vec_silu(gate_buf)
/// on the Vector engine with up_proj on the Cube engine:
///
///   Before:
///     [vec_rmsnorm(x, gamma)]
///     gate_proj(x, w_gate -> gate_buf)
///     up_proj(x, w_up -> up_buf)
///     vec_silu(gate_buf)
///     vec_mul(gate_buf, up_buf)
///     down_proj(gate_buf, w_down -> out)
///     [vec_add(out, x)]
///
///   After:
///     [vec_rmsnorm(x, gamma)]
///     [%t_norm = npu.event_signal]
///     [npu.event_wait %t_norm]
///     gate_proj(x, w_gate -> gate_buf)
///     %t_gate = npu.event_signal
///     up_proj(x, w_up -> up_buf)
///     %t_up = npu.event_signal
///     npu.event_wait %t_gate
///     vec_silu(gate_buf)          // overlaps with up_proj on async HW
///     npu.event_wait %t_up
///     vec_mul(gate_buf, up_buf)
///     %t_mul = npu.event_signal
///     npu.event_wait %t_mul
///     down_proj(gate_buf, w_down -> out)
///     [%t_down = npu.event_signal]
///     [npu.event_wait %t_down]
///     [vec_add(out, x)]
struct PipelineMLPPass
    : public PassWrapper<PipelineMLPPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PipelineMLPPass)

  StringRef getArgument() const final { return "npu-pipeline-mlp"; }
  StringRef getDescription() const final {
    return "Pipeline SwiGLU MLP blocks by inserting event_signal/wait to "
           "overlap vec_silu(gate_buf) with up_proj";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    MLIRContext *ctx = &getContext();
    OpBuilder builder(ctx);
    Type tokenType = npu::TokenType::get(ctx);

    func.walk([&](Block *block) {
      // Collect candidate matches first to avoid mutating while iterating.
      SmallVector<std::tuple<linalg::MatmulOp, linalg::MatmulOp, npu::VecSiluOp,
                             npu::VecMulOp, linalg::MatmulOp>>
          matches;

      for (Operation &op : *block) {
        auto gateOp = dyn_cast<linalg::MatmulOp>(&op);
        if (!gateOp)
          continue;

        // Expected local order: gate -> up -> silu -> mul -> down.
        Operation *next1 = gateOp->getNextNode();
        auto upOp = dyn_cast_or_null<linalg::MatmulOp>(next1);
        if (!upOp)
          continue;

        Operation *next2 = upOp->getNextNode();
        auto siluOp = dyn_cast_or_null<npu::VecSiluOp>(next2);
        if (!siluOp)
          continue;

        Operation *next3 = siluOp->getNextNode();
        auto mulOp = dyn_cast_or_null<npu::VecMulOp>(next3);
        if (!mulOp)
          continue;

        Operation *next4 = mulOp->getNextNode();
        auto downOp = dyn_cast_or_null<linalg::MatmulOp>(next4);
        if (!downOp)
          continue;

        // Verify buffer dependencies:
        //  - silu operates on gate_buf
        //  - up_proj writes to a disjoint buffer up_buf
        //  - mul combines (gate_buf, up_buf)
        Value gateBuf = gateOp.getDpsInitOperand(0)->get();
        Value upBuf = upOp.getDpsInitOperand(0)->get();
        if (gateBuf == upBuf)
          continue;

        if (siluOp->getOperand(0) != gateBuf)
          continue;
        if (mulOp->getOperand(0) != gateBuf || mulOp->getOperand(1) != upBuf)
          continue;

        matches.emplace_back(gateOp, upOp, siluOp, mulOp, downOp);
      }

      for (auto &[gateOp, upOp, siluOp, mulOp, downOp] : matches) {
        Location loc = gateOp.getLoc();

        // 0. If preceded by vec_rmsnorm, signal Vector->Cube before gate_proj.
        if (auto normOp =
                dyn_cast_or_null<npu::VecRMSNormOp>(gateOp->getPrevNode())) {
          builder.setInsertionPointAfter(normOp);
          Value tNorm = npu::EventSignalOp::create(
              builder, loc, tokenType, IntegerAttr{});
          builder.setInsertionPoint(gateOp);
          npu::EventWaitOp::create(builder, loc, tNorm, IntegerAttr{});
        }

        // 1. Signal after gate_proj completes on Cube.
        builder.setInsertionPointAfter(gateOp);
        Value tGate = npu::EventSignalOp::create(
            builder, loc, tokenType, IntegerAttr{});

        // 2. Signal after up_proj completes on Cube.
        builder.setInsertionPointAfter(upOp);
        Value tUp = npu::EventSignalOp::create(
            builder, loc, tokenType, IntegerAttr{});

        // 3. Move wait(tGate) + vec_silu right after up_proj's signal
        //    (so Vector runs silu while Cube works on up_proj),
        //    then wait(tUp) before vec_mul.
        builder.setInsertionPoint(mulOp);
        npu::EventWaitOp::create(builder, loc, tGate, IntegerAttr{});
        siluOp->moveBefore(mulOp);
        npu::EventWaitOp::create(builder, loc, tUp, IntegerAttr{});

        // 4. Signal after vec_mul completes on Vector before down_proj on Cube.
        builder.setInsertionPointAfter(mulOp);
        Value tMul = npu::EventSignalOp::create(
            builder, loc, tokenType, IntegerAttr{});
        builder.setInsertionPoint(downOp);
        npu::EventWaitOp::create(builder, loc, tMul, IntegerAttr{});

        // 5. If followed by vec_add, signal Cube->Vector after down_proj.
        if (auto addOp =
                dyn_cast_or_null<npu::VecAddOp>(downOp->getNextNode())) {
          builder.setInsertionPointAfter(downOp);
          Value tDown = npu::EventSignalOp::create(
              builder, loc, tokenType, IntegerAttr{});
          builder.setInsertionPoint(addOp);
          npu::EventWaitOp::create(builder, loc, tDown, IntegerAttr{});
        }
      }
    });
  }
};

} // namespace

namespace mlir::npu {
std::unique_ptr<Pass> createPipelineMLPPass() {
  return std::make_unique<PipelineMLPPass>();
}
void registerPipelineMLPPass() {
  PassRegistration<PipelineMLPPass>();
}
} // namespace mlir::npu
