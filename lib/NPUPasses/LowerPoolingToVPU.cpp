#include "mlir/Pass/Pass.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "NPU/NPUOps.h"
#include "NPU/NPUDialect.h"

using namespace mlir;

namespace {
struct LowerTiledPoolingToVPUPattern : public OpRewritePattern<linalg::PoolingNhwcMaxOp> {
  using OpRewritePattern<linalg::PoolingNhwcMaxOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(linalg::PoolingNhwcMaxOp op, PatternRewriter &rewriter) const override {
    if (!op.hasPureBufferSemantics()) return failure();

    auto inputType = cast<MemRefType>(op.getDpsInputOperand(0)->get().getType());
    
    if (inputType.getShape().back() != 16) {
      return failure(); 
    }

    Location loc = op.getLoc();
    
    auto copyToSRAM = [&](Value ddrVal, MemRefType ddrType) -> Value {
      auto sramType = MemRefType::get(ddrType.getShape(), ddrType.getElementType(), 
                                      MemRefLayoutAttrInterface{}, rewriter.getI32IntegerAttr(1));
      Value sramAlloc = memref::AllocOp::create(rewriter, loc, sramType);
      memref::CopyOp::create(rewriter, loc, ddrVal, sramAlloc);
      return sramAlloc;
    };

    Value sramInput = copyToSRAM(op.getDpsInputOperand(0)->get(), inputType);
    
    auto outputType = cast<MemRefType>(op.getDpsInitOperand(0)->get().getType());
    auto sramOutputType = MemRefType::get(outputType.getShape(), outputType.getElementType(), 
                                          MemRefLayoutAttrInterface{}, rewriter.getI32IntegerAttr(1));
    Value sramOutputAlloc = memref::AllocOp::create(rewriter, loc, sramOutputType);
    memref::CopyOp::create(rewriter, loc, op.getDpsInitOperand(0)->get(), sramOutputAlloc);

    auto collapseTo1D = [&](Value val, ArrayRef<int64_t> currentShape) -> Value {
      SmallVector<ReassociationIndices> reassociation(1);
      for (size_t i = 0; i < currentShape.size(); ++i) reassociation[0].push_back(i);
      
      // Calculate total volume dynamically instead of hardcoding 16
      int64_t totalElements = cast<MemRefType>(val.getType()).getNumElements();
      
      // Clean, contiguous 1D SRAM type; no dynamic offset needed.
      auto flatType = MemRefType::get({totalElements}, cast<MemRefType>(val.getType()).getElementType(), MemRefLayoutAttrInterface{}, rewriter.getI32IntegerAttr(1));
      return memref::CollapseShapeOp::create(rewriter, loc, flatType, val, reassociation);
    };

    Value flatInput = collapseTo1D(sramInput, inputType.getShape());
    Value flatOutput = collapseTo1D(sramOutputAlloc, outputType.getShape());

    npu::VpuMaxOp::create(rewriter, loc, flatOutput, flatInput, rewriter.getI64IntegerAttr(16));
    
    memref::CopyOp::create(rewriter, loc, sramOutputAlloc, op.getDpsInitOperand(0)->get());
    rewriter.eraseOp(op);
    return success();
  }
};

struct TilePoolingPattern : public OpRewritePattern<linalg::PoolingNhwcMaxOp> {
  using OpRewritePattern<linalg::PoolingNhwcMaxOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(linalg::PoolingNhwcMaxOp op, PatternRewriter &rewriter) const override {
    if (op->hasAttr("tiled")) return failure();
    scf::SCFTilingOptions options;
    SmallVector<OpFoldResult> tileSizes = {
        rewriter.getIndexAttr(1), rewriter.getIndexAttr(1),
        rewriter.getIndexAttr(1), rewriter.getIndexAttr(16)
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

struct LowerPoolingToVPUPass : public PassWrapper<LowerPoolingToVPUPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerPoolingToVPUPass)
 
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::npu::NPUDialect>();
  }

  StringRef getArgument() const final { return "npu-lower-pooling-vpu"; }
  StringRef getDescription() const final { return "Lower Pooling NHWC Max to VPU MAX"; }

  void runOnOperation() override {
    auto funcOp = getOperation();
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<TilePoolingPattern>(context);
    patterns.add<LowerTiledPoolingToVPUPattern>(context);
    (void)applyPatternsGreedily(funcOp, std::move(patterns));
  }
};
} // end anonymous namespace

namespace mlir {
namespace npu {
std::unique_ptr<OperationPass<func::FuncOp>> createLowerPoolingToVPUPass() {
  return std::make_unique<LowerPoolingToVPUPass>();
}
void registerLowerPoolingToVPUPass() {
  PassRegistration<LowerPoolingToVPUPass>();
}
} // namespace npu
} // namespace mlir
