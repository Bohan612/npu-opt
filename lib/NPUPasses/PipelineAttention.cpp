#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

/// Matches the canonical 3-stage attention tile loop:
///   scf.for %t = %lb to %ub step %c1 {
///     ... QK^T(t) ...      (stage 0: Cube)
///     npu.vec_softmax ...  (stage 1: Vector)
///     ... PV(t) ...        (stage 2: Cube)
///   }
struct AttentionLoopPattern {
  scf::ForOp loop;
  npu::VecSoftmaxOp softmaxOp;
  SmallVector<Operation *> qkOps;
  SmallVector<Operation *> pvOps;
};

static bool matchAttentionLoop(scf::ForOp forOp, AttentionLoopPattern &pat) {
  // Only pipeline simple unit-step loops without existing iter_args.
  if (forOp.getNumRegionIterArgs() != 0)
    return false;
  auto stepCst = forOp.getStep().getDefiningOp<arith::ConstantIndexOp>();
  if (!stepCst || stepCst.value() != 1)
    return false;

  // Skip already-pipelined loops.
  if (forOp->hasAttr("npu.pipelined"))
    return false;

  Block *body = forOp.getBody();
  npu::VecSoftmaxOp foundSoftmax;
  for (Operation &op : *body) {
    if (isa<npu::VecSoftmaxOp>(&op)) {
      if (foundSoftmax)
        return false; // Expect exactly one softmax per tile body.
      foundSoftmax = cast<npu::VecSoftmaxOp>(&op);
    }
  }
  if (!foundSoftmax)
    return false;

  pat.loop = forOp;
  pat.softmaxOp = foundSoftmax;
  bool seenSoftmax = false;
  for (Operation &op : body->without_terminator()) {
    if (&op == foundSoftmax.getOperation()) {
      seenSoftmax = true;
      continue;
    }
    if (!seenSoftmax)
      pat.qkOps.push_back(&op);
    else
      pat.pvOps.push_back(&op);
  }

  return !pat.qkOps.empty() && !pat.pvOps.empty();
}

static void cloneOpsForIter(OpBuilder &builder, Location loc,
                            ArrayRef<Operation *> ops, Value oldIV,
                            Value newIV, IRMapping &mapping) {
  mapping.map(oldIV, newIV);
  for (Operation *op : ops)
    builder.clone(*op, mapping);
}

struct PipelineAttentionPass
    : public PassWrapper<PipelineAttentionPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PipelineAttentionPass)

  StringRef getArgument() const final { return "npu-pipeline-attention"; }
  StringRef getDescription() const final {
    return "Software-pipeline tiled attention scf.for loops (1-tile lookahead) "
           "using npu.event_signal and npu.event_wait";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<npu::NPUDialect, scf::SCFDialect, arith::ArithDialect>();
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    SmallVector<AttentionLoopPattern> matches;

    func.walk([&](scf::ForOp forOp) {
      AttentionLoopPattern pat;
      if (matchAttentionLoop(forOp, pat))
        matches.push_back(std::move(pat));
    });

    for (auto &pat : matches) {
      scf::ForOp origLoop = pat.loop;
      Location loc = origLoop.getLoc();
      OpBuilder builder(origLoop);

      Value lb = origLoop.getLowerBound();
      Value ub = origLoop.getUpperBound();
      Value step = origLoop.getStep();
      Value origIV = origLoop.getInductionVar();
      auto tokenTy = npu::TokenType::get(builder.getContext());

      // Guard: if ub <= lb, do nothing.
      Value hasIters =
          arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt, lb, ub);
      auto ifOp = scf::IfOp::create(builder, loc, hasIters, /*withElse=*/false);
      builder.setInsertionPointToStart(&ifOp.getThenRegion().front());

      // === PROLOGUE: Prime iteration t = lb ===
      IRMapping proMap;
      cloneOpsForIter(builder, loc, pat.qkOps, origIV, lb, proMap);
      Value tQk0 = npu::EventSignalOp::create(builder, loc, tokenTy,
                                              /*event_id=*/IntegerAttr{})
                       .getToken();
      npu::EventWaitOp::create(builder, loc, tQk0,
                               /*event_id=*/IntegerAttr{});
      builder.clone(*pat.softmaxOp.getOperation(), proMap);
      Value tSm0 = npu::EventSignalOp::create(builder, loc, tokenTy,
                                              /*event_id=*/IntegerAttr{})
                       .getToken();

      // === STEADY STATE: t = lb + 1 .. ub ===
      // Issue QK^T(t) -> Softmax(t) FIRST, then wait on %sm_prev and run PV(t-1).
      Value lbPlus1 = arith::AddIOp::create(builder, loc, lb, step);
      auto newLoop = scf::ForOp::create(
          builder, loc, lbPlus1, ub, step, ValueRange{tSm0},
          [&](OpBuilder &b, Location l, Value iv, ValueRange iterArgs) {
            Value smPrevTok = iterArgs[0];

            // 1. QK^T(t) on Cube (independent of Softmax(t-1)!)
            IRMapping curMap;
            cloneOpsForIter(b, l, pat.qkOps, origIV, iv, curMap);
            Value tQk = npu::EventSignalOp::create(b, l, tokenTy,
                                                   /*event_id=*/IntegerAttr{})
                            .getToken();

            // 2. Softmax(t) on Vector
            npu::EventWaitOp::create(b, l, tQk, /*event_id=*/IntegerAttr{});
            b.clone(*pat.softmaxOp.getOperation(), curMap);
            Value tSm = npu::EventSignalOp::create(b, l, tokenTy,
                                                   /*event_id=*/IntegerAttr{})
                            .getToken();

            // 3. PV(t - 1) on Cube, waiting on the already-running Softmax(t-1)
            Value prevIV = arith::SubIOp::create(b, l, iv, step);
            npu::EventWaitOp::create(b, l, smPrevTok,
                                     /*event_id=*/IntegerAttr{});
            IRMapping prevMap;
            cloneOpsForIter(b, l, pat.pvOps, origIV, prevIV, prevMap);

            scf::YieldOp::create(b, l, ValueRange{tSm});
          });
      newLoop->setAttr("npu.pipelined", builder.getUnitAttr());

      // === EPILOGUE: Drain PV(ub - 1) ===
      Value smLastTok = newLoop.getResult(0);
      Value lastIV = arith::SubIOp::create(builder, loc, ub, step);
      npu::EventWaitOp::create(builder, loc, smLastTok,
                               /*event_id=*/IntegerAttr{});
      IRMapping epiMap;
      cloneOpsForIter(builder, loc, pat.pvOps, origIV, lastIV, epiMap);

      origLoop.erase();
    }
  }
};

} // namespace

namespace mlir::npu {
std::unique_ptr<Pass> createPipelineAttentionPass() {
  return std::make_unique<PipelineAttentionPass>();
}
void registerPipelineAttentionPass() {
  PassRegistration<PipelineAttentionPass>();
}
} // namespace mlir::npu
