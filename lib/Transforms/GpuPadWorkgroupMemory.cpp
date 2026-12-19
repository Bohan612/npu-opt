#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include <algorithm>
#include <numeric>

using namespace mlir;

namespace {

/// Pads 2D static workgroup (shared-memory) allocations whose row stride shares
/// a factor > 4 bytes with 128B (32 banks x 4B) to eliminate multi-way bank
/// conflicts during column-wise reads or matrix transposes.
template <typename AllocLikeOp>
struct PadWorkgroupAllocPattern : public OpRewritePattern<AllocLikeOp> {
  using OpRewritePattern<AllocLikeOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(AllocLikeOp allocOp,
                                PatternRewriter &rewriter) const override {
    auto memRefType = allocOp.getType();

    // 1. Target only 2D statically shaped buffers with default identity layout.
    if (!memRefType.hasStaticShape() || memRefType.getRank() != 2 ||
        !memRefType.getLayout().isIdentity()) {
      return failure();
    }

    // 2. Verify memory space is GPU workgroup (Shared Memory).
    auto gpuAddrSpace =
        dyn_cast_or_null<gpu::AddressSpaceAttr>(memRefType.getMemorySpace());
    if (!gpuAddrSpace ||
        gpuAddrSpace.getValue() != gpu::AddressSpace::Workgroup) {
      return failure();
    }

    // 3. Check if inner dimension causes multi-way conflicts across 32 banks
    //    (e.g., 16B, 32B, 64B, or 128B row strides).
    Type elemType = memRefType.getElementType();
    if (!elemType.isIntOrFloat())
      return failure();

    int64_t elemBytes =
        std::max<int64_t>(1, elemType.getIntOrFloatBitWidth() / 8);
    int64_t rows = memRefType.getShape()[0];
    int64_t cols = memRefType.getShape()[1];
    int64_t rowBytes = cols * elemBytes;

    if (std::gcd<int64_t>(rowBytes, 128) <= 4)
      return failure();

    // Shift each row by 1 bank (4 bytes): +1 element for f32/i32, +2 for f16/bf16.
    int64_t padElems = std::max<int64_t>(1, 4 / elemBytes);
    int64_t paddedCols = cols + padElems;

    Location loc = allocOp.getLoc();
    auto paddedAllocType = MemRefType::get(
        {rows, paddedCols}, elemType, MemRefLayoutAttrInterface{}, gpuAddrSpace);
    auto newAlloc = rewriter.create<AllocLikeOp>(loc, paddedAllocType);

    // 4. Expose the original logical [rows, cols] shape with strided<[paddedCols, 1]>.
    auto stridedLayout = StridedLayoutAttr::get(
        rewriter.getContext(), /*offset=*/0, /*strides=*/{paddedCols, 1});
    auto subviewType =
        MemRefType::get({rows, cols}, elemType, stridedLayout, gpuAddrSpace);

    SmallVector<OpFoldResult> offsets = {rewriter.getIndexAttr(0),
                                         rewriter.getIndexAttr(0)};
    SmallVector<OpFoldResult> sizes = {rewriter.getIndexAttr(rows),
                                       rewriter.getIndexAttr(cols)};
    SmallVector<OpFoldResult> strides = {rewriter.getIndexAttr(1),
                                         rewriter.getIndexAttr(1)};

    auto subview = rewriter.create<memref::SubViewOp>(
        loc, subviewType, newAlloc, offsets, sizes, strides);

    // 5. Redirect uses: dealloc takes the base allocation; all memory accesses
    //    take the strided subview.
    for (OpOperand &use : llvm::make_early_inc_range(allocOp->getUses())) {
      if (auto deallocOp = dyn_cast<memref::DeallocOp>(use.getOwner())) {
        rewriter.modifyOpInPlace(deallocOp,
                                 [&]() { deallocOp.setOperand(newAlloc); });
      } else {
        rewriter.modifyOpInPlace(
            use.getOwner(), [&]() { use.set(subview.getResult()); });
      }
    }

    rewriter.eraseOp(allocOp);
    return success();
  }
};

struct GpuPadWorkgroupMemoryPass
    : public PassWrapper<GpuPadWorkgroupMemoryPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GpuPadWorkgroupMemoryPass)

  StringRef getArgument() const final { return "npu-gpu-pad-workgroup-mem"; }
  StringRef getDescription() const final {
    return "Pad 2D GPU workgroup memrefs to eliminate 32-way bank conflicts";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<gpu::GPUDialect, memref::MemRefDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<PadWorkgroupAllocPattern<memref::AllocOp>,
                 PadWorkgroupAllocPattern<memref::AllocaOp>>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

} // namespace

namespace mlir::npu {
std::unique_ptr<Pass> createGpuPadWorkgroupMemoryPass() {
  return std::make_unique<GpuPadWorkgroupMemoryPass>();
}

void registerGpuPadWorkgroupMemoryPass() {
  PassRegistration<GpuPadWorkgroupMemoryPass>();
}
} // namespace mlir::npu
