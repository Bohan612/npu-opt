#include "mlir/Pass/Pass.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "NPU/NPUOps.h"

using namespace mlir;

namespace {
struct LowerTiledDepthwiseToVPUPattern : public OpRewritePattern<linalg::DepthwiseConv2DNhwcHwcOp> {
  using OpRewritePattern<linalg::DepthwiseConv2DNhwcHwcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::DepthwiseConv2DNhwcHwcOp op, PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics()) return failure();

    auto inputType = cast<MemRefType>(op.getDpsInputOperand(0)->get().getType());
    auto filterType = cast<MemRefType>(op.getDpsInputOperand(1)->get().getType());
    
    if (inputType.getShape().drop_back() != ArrayRef<int64_t>{1, 1, 1} ||
        filterType.getShape().drop_back() != ArrayRef<int64_t>{1, 1} ||
        inputType.getShape().back() != 16) {
      return failure(); 
    }

    Location loc = op.getLoc();
    auto collapseTo1D = [&](Value val, ArrayRef<int64_t> currentShape) -> Value {
      SmallVector<ReassociationIndices> reassociation(1);
      for (size_t i = 0; i < currentShape.size(); ++i) reassociation[0].push_back(i);
      
      auto elementType = cast<MemRefType>(val.getType()).getElementType();
      // Define a layout with stride 1 and a dynamic offset (?)
      auto layout = StridedLayoutAttr::get(rewriter.getContext(), ShapedType::kDynamic, {1});
      auto flatType = MemRefType::get({16}, elementType, layout);
      
      return rewriter.create<memref::CollapseShapeOp>(loc, flatType, val, reassociation);
    };

    Value flatInput = collapseTo1D(op.getDpsInputOperand(0)->get(), inputType.getShape());
    Value flatFilter = collapseTo1D(op.getDpsInputOperand(1)->get(), filterType.getShape());
    Value flatOutput = collapseTo1D(op.getDpsInitOperand(0)->get(), cast<MemRefType>(op.getDpsInitOperand(0)->get().getType()).getShape());

    rewriter.create<npu::VpuMacOp>(loc, flatOutput, flatInput, flatFilter, rewriter.getI64IntegerAttr(16));
    rewriter.eraseOp(op);
    return success();
  }
};

struct TileDepthwisePattern : public OpRewritePattern<linalg::DepthwiseConv2DNhwcHwcOp> {
  using OpRewritePattern<linalg::DepthwiseConv2DNhwcHwcOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::DepthwiseConv2DNhwcHwcOp op, PatternRewriter &rewriter) const override {
    if (op->hasAttr("tiled")) return failure();
    scf::SCFTilingOptions options;
    
    SmallVector<OpFoldResult> tileSizes = {
        rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
        rewriter.getIndexAttr(1), rewriter.getIndexAttr(16),
        rewriter.getIndexAttr(1), rewriter.getIndexAttr(1)
    };
    options.setTileSizes(tileSizes);
    
    FailureOr<scf::SCFTilingResult> result = scf::tileUsingSCF(rewriter, cast<TilingInterface>(op.getOperation()), options);
    if (failed(result)) return failure();
    
    rewriter.replaceOp(op, result->replacements);
    for (Operation *tiledOp : result->tiledOps)
      tiledOp->setAttr("tiled", rewriter.getUnitAttr());
    return success();
  }
};

struct LowerDepthwiseToVPUPass : public PassWrapper<LowerDepthwiseToVPUPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerDepthwiseToVPUPass)
  
  StringRef getArgument() const final { return "npu-lower-depthwise-vpu"; }
  StringRef getDescription() const final { return "Lower Depthwise Conv2D to VPU MAC"; }

  void runOnOperation() override {
    auto funcOp = getOperation();
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<TileDepthwisePattern>(context);
    patterns.add<LowerTiledDepthwiseToVPUPattern>(context);
    
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }
};
} // end anonymous namespace

namespace mlir {
namespace npu {
std::unique_ptr<OperationPass<func::FuncOp>> createLowerDepthwiseToVPUPass() {
  return std::make_unique<LowerDepthwiseToVPUPass>();
}
} // namespace npu
} // namespace mlir
