#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

using namespace mlir;

namespace {

struct FillOpToLoopPattern : public OpRewritePattern<linalg::FillOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::FillOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value fillVal = op.getInputs()[0];
    Value outMemref = op.getOutputs()[0];
    auto outTy = dyn_cast<MemRefType>(outMemref.getType());
    if (!outTy || !outTy.hasStaticShape())
      return failure();

    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);

    SmallVector<Value> ivs;
    for (int64_t dim : outTy.getShape()) {
      Value ub = arith::ConstantIndexOp::create(rewriter, loc, dim);
      auto loop = scf::ForOp::create(rewriter, loc, c0, ub, c1);
      ivs.push_back(loop.getInductionVar());
      rewriter.setInsertionPointToStart(loop.getBody());
    }

    memref::StoreOp::create(rewriter, loc, fillVal, outMemref, ivs);
    rewriter.eraseOp(op);
    return success();
  }
};

struct TransposeOpToLoopPattern : public OpRewritePattern<linalg::TransposeOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::TransposeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value inMemref = op.getInput();
    Value outMemref = op.getInit();
    auto inTy = dyn_cast<MemRefType>(inMemref.getType());
    auto outTy = dyn_cast<MemRefType>(outMemref.getType());
    if (!inTy || !outTy || !inTy.hasStaticShape() || !outTy.hasStaticShape())
      return failure();

    ArrayRef<int64_t> perm = op.getPermutation();
    Value c0 = arith::ConstantIndexOp::create(rewriter, loc, 0);
    Value c1 = arith::ConstantIndexOp::create(rewriter, loc, 1);

    SmallVector<Value> outIvs;
    for (int64_t dim : outTy.getShape()) {
      Value ub = arith::ConstantIndexOp::create(rewriter, loc, dim);
      auto loop = scf::ForOp::create(rewriter, loc, c0, ub, c1);
      outIvs.push_back(loop.getInductionVar());
      rewriter.setInsertionPointToStart(loop.getBody());
    }

    SmallVector<Value> inIvs(inTy.getRank());
    for (size_t outDim = 0; outDim < perm.size(); ++outDim) {
      inIvs[perm[outDim]] = outIvs[outDim];
    }

    Value loaded = memref::LoadOp::create(rewriter, loc, inMemref, inIvs);
    memref::StoreOp::create(rewriter, loc, loaded, outMemref, outIvs);
    rewriter.eraseOp(op);
    return success();
  }
};

struct LowerLinalgFillTransposePass
    : public PassWrapper<LowerLinalgFillTransposePass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerLinalgFillTransposePass)

  StringRef getArgument() const final {
    return "npu-lower-linalg-fill-transpose";
  }
  StringRef getDescription() const final {
    return "Lower remaining linalg.fill and linalg.transpose ops into scf.for loops.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<scf::SCFDialect, memref::MemRefDialect, arith::ArithDialect,
                    linalg::LinalgDialect>();
  }

  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    MLIRContext *ctx = &getContext();

    RewritePatternSet patterns(ctx);
    patterns.add<FillOpToLoopPattern, TransposeOpToLoopPattern>(ctx);

    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

namespace mlir::npu {
std::unique_ptr<mlir::Pass> createLowerLinalgFillTransposePass() {
  return std::make_unique<LowerLinalgFillTransposePass>();
}

void registerLowerLinalgFillTransposePass() {
  PassRegistration<LowerLinalgFillTransposePass>();
}
} // namespace mlir::npu
