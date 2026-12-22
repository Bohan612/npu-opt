#include "NPU/NPUDialect.h"
#include "NPU/NPUOps.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/MemRefBuilder.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;

namespace {

static LLVM::LLVMFuncOp getOrInsertRuntimeFn(ModuleOp module,
                                             OpBuilder &builder,
                                             StringRef name,
                                             Type resultType,
                                             ArrayRef<Type> argTypes) {
  if (auto fn = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return fn;
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto fnType = LLVM::LLVMFunctionType::get(resultType, argTypes);
  return LLVM::LLVMFuncOp::create(builder, module.getLoc(), name, fnType);
}

static Value toDefaultAddrSpacePtr(ConversionPatternRewriter &rewriter,
                                   Location loc, Value ptr) {
  auto ptrTy = dyn_cast<LLVM::LLVMPointerType>(ptr.getType());
  if (!ptrTy || ptrTy.getAddressSpace() == 0)
    return ptr;
  auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);
  return LLVM::AddrSpaceCastOp::create(rewriter, loc, flatPtrTy, ptr);
}

struct DMALoadToLLVMPattern : public ConvertOpToLLVMPattern<npu::DMALoadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::DMALoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto i64Type = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    MemRefDescriptor srcDesc(adaptor.getSrc());
    MemRefDescriptor dstDesc(adaptor.getDst());
    auto memrefType = cast<MemRefType>(op.getSrc().getType());
    auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
    Type srcElemTy = typeConverter->convertType(memrefType.getElementType());
    Type dstElemTy = typeConverter->convertType(dstMemRefType.getElementType());

    Value srcPtr = toDefaultAddrSpacePtr(
        rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, srcDesc.alignedPtr(rewriter, loc).getType(),
                            srcElemTy, srcDesc.alignedPtr(rewriter, loc),
                            ValueRange{srcDesc.offset(rewriter, loc)}));
    Value dstPtr = toDefaultAddrSpacePtr(
        rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, dstDesc.alignedPtr(rewriter, loc).getType(),
                            dstElemTy, dstDesc.alignedPtr(rewriter, loc),
                            ValueRange{dstDesc.offset(rewriter, loc)}));

    int64_t numBytes = memrefType.getNumElements() *
                       (memrefType.getElementTypeBitWidth() / 8);
    Value bytesVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(numBytes));

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_dma_push", i64Type,
                                   {flatPtrTy, flatPtrTy, i64Type});
    auto call = LLVM::CallOp::create(
        rewriter, loc, fn, ValueRange{srcPtr, dstPtr, bytesVal});

    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct DMALoad2DToLLVMPattern
    : public ConvertOpToLLVMPattern<npu::DMALoad2DOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::DMALoad2DOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto i64Type = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    MemRefDescriptor srcDesc(adaptor.getSrc());
    MemRefDescriptor dstDesc(adaptor.getDst());
    auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
    auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
    Type srcElemTy = typeConverter->convertType(srcMemRefType.getElementType());
    Type dstElemTy = typeConverter->convertType(dstMemRefType.getElementType());

    Value srcPtr = toDefaultAddrSpacePtr(
        rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, srcDesc.alignedPtr(rewriter, loc).getType(),
                            srcElemTy, srcDesc.alignedPtr(rewriter, loc),
                            ValueRange{srcDesc.offset(rewriter, loc)}));
    Value dstPtr = toDefaultAddrSpacePtr(
        rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, dstDesc.alignedPtr(rewriter, loc).getType(),
                            dstElemTy, dstDesc.alignedPtr(rewriter, loc),
                            ValueRange{dstDesc.offset(rewriter, loc)}));

    auto fn = getOrInsertRuntimeFn(
        module, rewriter, "npu_dma_load_2d", i64Type,
        {flatPtrTy, flatPtrTy, i64Type, i64Type, i64Type});
    auto call = LLVM::CallOp::create(
        rewriter, loc, fn,
        ValueRange{srcPtr, dstPtr, adaptor.getRows(), adaptor.getCols(),
                   adaptor.getStride()});

    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct DMAStore2DToLLVMPattern
    : public ConvertOpToLLVMPattern<npu::DMAStore2DOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::DMAStore2DOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto i64Type = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    MemRefDescriptor srcDesc(adaptor.getSrc());
    MemRefDescriptor dstDesc(adaptor.getDst());
    auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
    auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
    Type srcElemTy = typeConverter->convertType(srcMemRefType.getElementType());
    Type dstElemTy = typeConverter->convertType(dstMemRefType.getElementType());

    Value srcPtr = toDefaultAddrSpacePtr(
        rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, srcDesc.alignedPtr(rewriter, loc).getType(),
                            srcElemTy, srcDesc.alignedPtr(rewriter, loc),
                            ValueRange{srcDesc.offset(rewriter, loc)}));
    Value dstPtr = toDefaultAddrSpacePtr(
        rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, dstDesc.alignedPtr(rewriter, loc).getType(),
                            dstElemTy, dstDesc.alignedPtr(rewriter, loc),
                            ValueRange{dstDesc.offset(rewriter, loc)}));

    auto fn = getOrInsertRuntimeFn(
        module, rewriter, "npu_dma_store_2d", i64Type,
        {flatPtrTy, flatPtrTy, i64Type, i64Type, i64Type});
    auto call = LLVM::CallOp::create(
        rewriter, loc, fn,
        ValueRange{srcPtr, dstPtr, adaptor.getRows(), adaptor.getCols(),
                   adaptor.getStride()});

    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

struct DMAWaitToLLVMPattern : public ConvertOpToLLVMPattern<npu::DMAWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::DMAWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_dma_wait", voidType,
                                   {i64Type});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{adaptor.getToken()});
    rewriter.eraseOp(op);
    return success();
  }
};

struct EventSignalToLLVMPattern
    : public ConvertOpToLLVMPattern<npu::EventSignalOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::EventSignalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();

    int64_t eventId = op.getEventId().value_or(0);
    Value eventIdVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(eventId));

    auto fn = getOrInsertRuntimeFn(module, rewriter, "hw_event_signal",
                                   voidType, {i64Type});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{eventIdVal});

    // Replace the !npu.token SSA result with the lowered i64 event_id.
    rewriter.replaceOp(op, eventIdVal);
    return success();
  }
};

struct EventWaitToLLVMPattern
    : public ConvertOpToLLVMPattern<npu::EventWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::EventWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();

    Value eventIdVal;
    if (auto id = op.getEventId()) {
      eventIdVal = LLVM::ConstantOp::create(rewriter, loc, i64Type,
                                            rewriter.getI64IntegerAttr(*id));
    } else {
      eventIdVal = adaptor.getToken();
    }

    auto fn = getOrInsertRuntimeFn(module, rewriter, "hw_event_wait", voidType,
                                   {i64Type});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{eventIdVal});

    rewriter.eraseOp(op);
    return success();
  }
};

struct MMAToLLVMPattern : public ConvertOpToLLVMPattern<npu::MMAOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(npu::MMAOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto vecType = typeConverter->convertType(op.getResult().getType());
    auto voidTy = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto ptrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    auto getGlobal = [&](StringRef name) {
      if (auto g = module.lookupSymbol<LLVM::GlobalOp>(name)) return g;
      OpBuilder::InsertionGuard g(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      return LLVM::GlobalOp::create(rewriter, loc, vecType, false, LLVM::Linkage::Internal, name, Attribute{}, 32);
    };
    auto gA = getGlobal("__mma_A");
    auto gB = getGlobal("__mma_B");
    auto gC = getGlobal("__mma_C");
    auto gOut = getGlobal("__mma_Out");

    auto getPtr = [&](LLVM::GlobalOp g) {
      return toDefaultAddrSpacePtr(rewriter, loc, LLVM::AddressOfOp::create(rewriter, loc, g));
    };
    Value pA = getPtr(gA), pB = getPtr(gB), pC = getPtr(gC), pOut = getPtr(gOut);

    LLVM::StoreOp::create(rewriter, loc, adaptor.getOperands()[0], pA);
    LLVM::StoreOp::create(rewriter, loc, adaptor.getOperands()[1], pB);
    LLVM::StoreOp::create(rewriter, loc, adaptor.getAcc(), pC);

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_cube_mma", voidTy, {ptrTy, ptrTy, ptrTy, ptrTy});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{pA, pB, pC, pOut});

    rewriter.replaceOp(op, LLVM::LoadOp::create(rewriter, loc, vecType, pOut));
    return success();
  }
};
struct NPUVecAddToLLVMPattern : public ConvertOpToLLVMPattern<npu::VecAddOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::VecAddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());

    MemRefDescriptor lhsDesc(adaptor.getOperands()[0]);
    MemRefDescriptor rhsDesc(adaptor.getOperands()[1]);

    auto lhsMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    auto rhsMemRefType = cast<MemRefType>(op->getOperand(1).getType());

    Type lhsElemTy = typeConverter->convertType(lhsMemRefType.getElementType());
    Type rhsElemTy = typeConverter->convertType(rhsMemRefType.getElementType());

    Value lhsPtr = LLVM::GEPOp::create(
        rewriter, loc, lhsDesc.alignedPtr(rewriter, loc).getType(), lhsElemTy,
        lhsDesc.alignedPtr(rewriter, loc), ValueRange{lhsDesc.offset(rewriter, loc)});
    Value rhsPtr = LLVM::GEPOp::create(
        rewriter, loc, rhsDesc.alignedPtr(rewriter, loc).getType(), rhsElemTy,
        rhsDesc.alignedPtr(rewriter, loc), ValueRange{rhsDesc.offset(rewriter, loc)});

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vec_add_c_harness", voidType,
                                   {lhsPtr.getType(), rhsPtr.getType()});

    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{lhsPtr, rhsPtr});

    rewriter.eraseOp(op);
    return success();
  }
};

struct NPUVecReluToLLVMPattern : public ConvertOpToLLVMPattern<npu::VecReluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::VecReluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());

    MemRefDescriptor tileDesc(adaptor.getOperands()[0]);
    auto tileMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    Type tileElemTy = typeConverter->convertType(tileMemRefType.getElementType());

    Value tilePtr = LLVM::GEPOp::create(
        rewriter, loc, tileDesc.alignedPtr(rewriter, loc).getType(), tileElemTy,
        tileDesc.alignedPtr(rewriter, loc),
        ValueRange{tileDesc.offset(rewriter, loc)});

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vec_relu_c_harness",
                                   voidType, {tilePtr.getType()});

    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{tilePtr});

    rewriter.eraseOp(op);
    return success();
  }
};

struct NPUVecMulToLLVMPattern : public ConvertOpToLLVMPattern<npu::VecMulOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::VecMulOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());

    MemRefDescriptor dstDesc(adaptor.getOperands()[0]);
    auto dstMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    Type dstElemTy = typeConverter->convertType(dstMemRefType.getElementType());
    Value dstPtr = LLVM::GEPOp::create(
        rewriter, loc, dstDesc.alignedPtr(rewriter, loc).getType(), dstElemTy,
        dstDesc.alignedPtr(rewriter, loc),
        ValueRange{dstDesc.offset(rewriter, loc)});

    MemRefDescriptor gateDesc(adaptor.getOperands()[1]);
    auto gateMemRefType = cast<MemRefType>(op->getOperand(1).getType());
    Type gateElemTy = typeConverter->convertType(gateMemRefType.getElementType());
    Value gatePtr = LLVM::GEPOp::create(
        rewriter, loc, gateDesc.alignedPtr(rewriter, loc).getType(), gateElemTy,
        gateDesc.alignedPtr(rewriter, loc),
        ValueRange{gateDesc.offset(rewriter, loc)});

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vec_mul_c_harness",
                                   voidType, {dstPtr.getType(), gatePtr.getType()});

    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{dstPtr, gatePtr});

    rewriter.eraseOp(op);
    return success();
  }
};

struct NPUVecSiluToLLVMPattern : public ConvertOpToLLVMPattern<npu::VecSiluOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::VecSiluOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());

    MemRefDescriptor tileDesc(adaptor.getOperands()[0]);
    auto tileMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    Type tileElemTy = typeConverter->convertType(tileMemRefType.getElementType());

    Value tilePtr = LLVM::GEPOp::create(
        rewriter, loc, tileDesc.alignedPtr(rewriter, loc).getType(), tileElemTy,
        tileDesc.alignedPtr(rewriter, loc),
        ValueRange{tileDesc.offset(rewriter, loc)});

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vec_silu_c_harness",
                                   voidType, {tilePtr.getType()});

    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{tilePtr});

    rewriter.eraseOp(op);
    return success();
  }
};

struct NPUVecSoftmaxToLLVMPattern : public ConvertOpToLLVMPattern<npu::VecSoftmaxOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::VecSoftmaxOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();

    MemRefDescriptor tileDesc(adaptor.getOperands()[0]);
    auto tileMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    Type tileElemTy = typeConverter->convertType(tileMemRefType.getElementType());

    Value tilePtr = LLVM::GEPOp::create(
        rewriter, loc, tileDesc.alignedPtr(rewriter, loc).getType(), tileElemTy,
        tileDesc.alignedPtr(rewriter, loc),
        ValueRange{tileDesc.offset(rewriter, loc)});

    Value colsVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getCols()));

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vec_softmax_c_harness",
                                   voidType, {tilePtr.getType(), i64Type});

    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{tilePtr, colsVal});

    rewriter.eraseOp(op);
    return success();
  }
};

struct NPUVecRMSNormToLLVMPattern : public ConvertOpToLLVMPattern<npu::VecRMSNormOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(npu::VecRMSNormOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();
    auto f32Type = rewriter.getF32Type();

    MemRefDescriptor tileDesc(adaptor.getOperands()[0]);
    auto tileMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    Type tileElemTy = typeConverter->convertType(tileMemRefType.getElementType());
    Value tilePtr = LLVM::GEPOp::create(
        rewriter, loc, tileDesc.alignedPtr(rewriter, loc).getType(), tileElemTy,
        tileDesc.alignedPtr(rewriter, loc),
        ValueRange{tileDesc.offset(rewriter, loc)});

    MemRefDescriptor gammaDesc(adaptor.getOperands()[1]);
    auto gammaMemRefType = cast<MemRefType>(op->getOperand(1).getType());
    Type gammaElemTy = typeConverter->convertType(gammaMemRefType.getElementType());
    Value gammaPtr = LLVM::GEPOp::create(
        rewriter, loc, gammaDesc.alignedPtr(rewriter, loc).getType(), gammaElemTy,
        gammaDesc.alignedPtr(rewriter, loc),
        ValueRange{gammaDesc.offset(rewriter, loc)});

    Value colsVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getCols()));
    Value epsVal = LLVM::ConstantOp::create(
        rewriter, loc, f32Type, op.getEpsAttr());

    auto fn = getOrInsertRuntimeFn(
        module, rewriter, "npu_vec_rmsnorm_c_harness", voidType,
        {tilePtr.getType(), gammaPtr.getType(), i64Type, f32Type});

    LLVM::CallOp::create(rewriter, loc, fn,
                         ValueRange{tilePtr, gammaPtr, colsVal, epsVal});

    rewriter.eraseOp(op);
    return success();
  }
};

struct LinalgMatmulToLLVMPattern : public ConvertOpToLLVMPattern<linalg::MatmulOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(linalg::MatmulOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());

    MemRefDescriptor aDesc(adaptor.getOperands()[0]);
    MemRefDescriptor bDesc(adaptor.getOperands()[1]);
    MemRefDescriptor cDesc(adaptor.getOperands()[2]);

    auto aMemRefType = cast<MemRefType>(op->getOperand(0).getType());
    auto bMemRefType = cast<MemRefType>(op->getOperand(1).getType());
    auto cMemRefType = cast<MemRefType>(op->getOperand(2).getType());

    Type aElemTy = typeConverter->convertType(aMemRefType.getElementType());
    Type bElemTy = typeConverter->convertType(bMemRefType.getElementType());
    Type cElemTy = typeConverter->convertType(cMemRefType.getElementType());

    Value aPtr = LLVM::GEPOp::create(
        rewriter, loc, aDesc.alignedPtr(rewriter, loc).getType(), aElemTy,
        aDesc.alignedPtr(rewriter, loc), ValueRange{aDesc.offset(rewriter, loc)});
    Value bPtr = LLVM::GEPOp::create(
        rewriter, loc, bDesc.alignedPtr(rewriter, loc).getType(), bElemTy,
        bDesc.alignedPtr(rewriter, loc), ValueRange{bDesc.offset(rewriter, loc)});
    Value cPtr = LLVM::GEPOp::create(
        rewriter, loc, cDesc.alignedPtr(rewriter, loc).getType(), cElemTy,
        cDesc.alignedPtr(rewriter, loc), ValueRange{cDesc.offset(rewriter, loc)});

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_cube_mma_c_harness", voidType,
                                   {aPtr.getType(), bPtr.getType(), cPtr.getType()});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{aPtr, bPtr, cPtr});

    rewriter.eraseOp(op);
    return success();
  }
};

struct SRAMAllocToMallocPattern : public ConvertOpToLLVMPattern<memref::AllocOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(memref::AllocOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    MemRefType memrefTy = op.getType();
    if (!memrefTy.hasStaticShape())
      return failure();

    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto i64Ty = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    unsigned memSpace = 0;
    if (auto intAttr = dyn_cast_or_null<IntegerAttr>(memrefTy.getMemorySpace()))
      memSpace = static_cast<unsigned>(intAttr.getInt());
    auto targetPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), memSpace);

    int64_t numElems = memrefTy.getNumElements();
    int64_t elemBytes = std::max<int64_t>(1, static_cast<int64_t>(mlir::DataLayout::closest(op).getTypeSizeInBits(memrefTy.getElementType())) / 8);
    int64_t totalBytes = numElems * elemBytes;

    Value bytesVal = LLVM::ConstantOp::create(
        rewriter, loc, i64Ty, rewriter.getI64IntegerAttr(totalBytes));
    auto mallocFn = getOrInsertRuntimeFn(module, rewriter, "malloc", flatPtrTy, {i64Ty});
    Value rawFlatPtr = LLVM::CallOp::create(rewriter, loc, mallocFn, ValueRange{bytesVal})
                           .getResult();
    Value typedPtr = (memSpace == 0)
                         ? rawFlatPtr
                         : LLVM::AddrSpaceCastOp::create(rewriter, loc, targetPtrTy, rawFlatPtr);

    auto structTy = typeConverter->convertType(memrefTy);
    if (!structTy)
      return failure();

    SmallVector<int64_t> strides(memrefTy.getRank(), 1);
    for (int i = static_cast<int>(memrefTy.getRank()) - 2; i >= 0; --i)
      strides[i] = strides[i + 1] * memrefTy.getDimSize(i + 1);

    Value undefStruct = LLVM::UndefOp::create(rewriter, loc, structTy);
    MemRefDescriptor desc(undefStruct);
    desc.setAllocatedPtr(rewriter, loc, typedPtr);
    desc.setAlignedPtr(rewriter, loc, typedPtr);
    desc.setConstantOffset(rewriter, loc, 0);

    for (unsigned dim = 0; dim < memrefTy.getRank(); ++dim) {
      desc.setConstantSize(rewriter, loc, dim, memrefTy.getDimSize(dim));
      desc.setConstantStride(rewriter, loc, dim, strides[dim]);
    }

    rewriter.replaceOp(op, Value(desc));
    return success();
  }
};














struct VpuZeroToLLVMPattern : public ConvertOpToLLVMPattern<npu::VpuZeroOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(npu::VpuZeroOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    MemRefDescriptor desc(adaptor.getDst());
    Type elemTy = typeConverter->convertType(cast<MemRefType>(op.getDst().getType()).getElementType());
    Value dstPtr = toDefaultAddrSpacePtr(rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, desc.alignedPtr(rewriter, loc).getType(),
                            elemTy, desc.alignedPtr(rewriter, loc),
                            ValueRange{desc.offset(rewriter, loc)}));
    Value vlVal = LLVM::ConstantOp::create(rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getVl()));

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vpu_zero_f16", voidType, {flatPtrTy, i64Type});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{dstPtr, vlVal});
    rewriter.eraseOp(op);
    return success();
  }
};

struct VpuMacToLLVMPattern : public ConvertOpToLLVMPattern<npu::VpuMacOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(npu::VpuMacOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    auto getPtr = [&](Value origVal, Value adaptVal) {
      MemRefDescriptor desc(adaptVal);
      Type elemTy = typeConverter->convertType(cast<MemRefType>(origVal.getType()).getElementType());
      return toDefaultAddrSpacePtr(rewriter, loc,
          LLVM::GEPOp::create(rewriter, loc, desc.alignedPtr(rewriter, loc).getType(),
                              elemTy, desc.alignedPtr(rewriter, loc),
                              ValueRange{desc.offset(rewriter, loc)}));
    };

    Value accPtr = getPtr(op.getDstAcc(), adaptor.getDstAcc());
    Value lhsPtr = getPtr(op.getLhs(), adaptor.getLhs());
    Value rhsPtr = getPtr(op.getRhs(), adaptor.getRhs());
    Value vlVal = LLVM::ConstantOp::create(rewriter, loc, i64Type, rewriter.getI64IntegerAttr(op.getVl()));

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_vpu_mac_f16", voidType, {flatPtrTy, flatPtrTy, flatPtrTy, i64Type});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{accPtr, lhsPtr, rhsPtr, vlVal});
    rewriter.eraseOp(op);
    return success();
  }
};

struct MemRefDMAStartToLLVMPattern : public ConvertOpToLLVMPattern<memref::DmaStartOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(memref::DmaStartOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto i64Type = rewriter.getI64Type();
    auto flatPtrTy = LLVM::LLVMPointerType::get(rewriter.getContext(), 0);

    Value convSrc = rewriter.getRemappedValue(op.getSrc());
    Value convDst = rewriter.getRemappedValue(op.getDst());
    Value convNum = rewriter.getRemappedValue(op.getNumElements());

    MemRefDescriptor srcDesc(convSrc);
    MemRefDescriptor dstDesc(convDst);
    auto srcMemRefType = cast<MemRefType>(op.getSrc().getType());
    auto dstMemRefType = cast<MemRefType>(op.getDst().getType());
    Type srcElemTy = typeConverter->convertType(srcMemRefType.getElementType());
    Type dstElemTy = typeConverter->convertType(dstMemRefType.getElementType());

    Value srcPtr = toDefaultAddrSpacePtr(rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, srcDesc.alignedPtr(rewriter, loc).getType(),
                            srcElemTy, srcDesc.alignedPtr(rewriter, loc), ValueRange{srcDesc.offset(rewriter, loc)}));
    Value dstPtr = toDefaultAddrSpacePtr(rewriter, loc,
        LLVM::GEPOp::create(rewriter, loc, dstDesc.alignedPtr(rewriter, loc).getType(),
                            dstElemTy, dstDesc.alignedPtr(rewriter, loc), ValueRange{dstDesc.offset(rewriter, loc)}));

    int64_t numBytes = srcMemRefType.getElementTypeBitWidth() / 8;
    Value bytesVal = LLVM::ConstantOp::create(rewriter, loc, i64Type, rewriter.getI64IntegerAttr(numBytes));
    Value totalBytes = rewriter.create<LLVM::MulOp>(loc, convNum, bytesVal);

    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_dma_push", i64Type, {flatPtrTy, flatPtrTy, i64Type});
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{srcPtr, dstPtr, totalBytes});
    rewriter.eraseOp(op);
    return success();
  }
};

struct MemRefDMAWaitToLLVMPattern : public ConvertOpToLLVMPattern<memref::DmaWaitOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(memref::DmaWaitOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto module = op->getParentOfType<ModuleOp>();
    auto voidType = LLVM::LLVMVoidType::get(rewriter.getContext());
    auto i64Type = rewriter.getI64Type();
    auto fn = getOrInsertRuntimeFn(module, rewriter, "npu_dma_wait", voidType, {i64Type});
    
    Value tagVal = LLVM::ConstantOp::create(rewriter, loc, i64Type, rewriter.getI64IntegerAttr(0));
    LLVM::CallOp::create(rewriter, loc, fn, ValueRange{tagVal});
    rewriter.eraseOp(op);
    return success();
  }
};
static bool hasNPUTokenType(TypeRange types) {
  return llvm::any_of(types, [](Type t) { return isa<npu::TokenType>(t); });
}

struct SCFForTokenToI64Pattern : public ConvertOpToLLVMPattern<scf::ForOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hasNPUTokenType(op.getResultTypes()) &&
        !hasNPUTokenType(op.getInitArgs().getTypes()))
      return failure();

    Location loc = op.getLoc();
    SmallVector<Value> newInitArgs;
    for (auto [origInit, convInit] :
         llvm::zip(op.getInitArgs(), adaptor.getInitArgs())) {
      if (isa<npu::TokenType>(origInit.getType()))
        newInitArgs.push_back(convInit);
      else
        newInitArgs.push_back(origInit);
    }

    auto newFor = scf::ForOp::create(
        rewriter, loc, op.getLowerBound(), op.getUpperBound(), op.getStep(),
        newInitArgs);
    newFor->setAttrs(op->getAttrs());

    Block *oldBody = op.getBody();
    Block *newBody = newFor.getBody();
    rewriter.inlineBlockBefore(oldBody, newBody, newBody->begin(),
                               newBody->getArguments());
    if (newBody->getOperations().size() > 1 &&
        isa<scf::YieldOp>(newBody->back()) &&
        newBody->back().getNumOperands() == 0) {
      rewriter.eraseOp(&newBody->back());
    }

    TypeConverter::SignatureConversion sigConv(oldBody->getNumArguments());
    for (auto [idx, arg] : llvm::enumerate(newBody->getArguments())) {
      if (isa<npu::TokenType>(arg.getType()))
        sigConv.addInputs(idx, rewriter.getI64Type());
      else
        sigConv.addInputs(idx, arg.getType());
    }
    rewriter.applySignatureConversion(newBody, sigConv);

    rewriter.replaceOp(op, newFor.getResults());
    return success();
  }
};

struct SCFYieldTokenToI64Pattern : public ConvertOpToLLVMPattern<scf::YieldOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(scf::YieldOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!hasNPUTokenType(op.getOperandTypes()))
      return failure();

    SmallVector<Value> newOperands;
    for (auto [origVal, convVal] :
         llvm::zip(op.getOperands(), adaptor.getOperands())) {
      if (isa<npu::TokenType>(origVal.getType()))
        newOperands.push_back(convVal);
      else
        newOperands.push_back(origVal);
    }

    rewriter.replaceOpWithNewOp<scf::YieldOp>(op, newOperands);
    return success();
  }
};

struct ConvertNPUToLLVMPass
    : public PassWrapper<ConvertNPUToLLVMPass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertNPUToLLVMPass);

  StringRef getArgument() const final { return "convert-npu-to-llvm"; }
  StringRef getDescription() const final {
    return "Lower npu dialect ops and !npu.token to LLVM dialect runtime calls";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, npu::NPUDialect, scf::SCFDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = &getContext();

    LLVMTypeConverter typeConverter(ctx);
    typeConverter.addConversion([ctx](npu::TokenType) -> Type {
      return IntegerType::get(ctx, 64);
    });

    LLVMConversionTarget target(*ctx);
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<npu::NPUDialect>();
    target.addDynamicallyLegalOp<scf::ForOp>([](scf::ForOp op) {
      return !hasNPUTokenType(op.getResultTypes()) &&
             !hasNPUTokenType(op.getInitArgs().getTypes());
    });
    target.addDynamicallyLegalOp<scf::YieldOp>([](scf::YieldOp op) {
      return !hasNPUTokenType(op.getOperandTypes());
    });

    RewritePatternSet patterns(ctx);
    patterns.add<SCFForTokenToI64Pattern, SCFYieldTokenToI64Pattern, MemRefDMAStartToLLVMPattern, MemRefDMAWaitToLLVMPattern, VpuZeroToLLVMPattern, VpuMacToLLVMPattern, DMALoadToLLVMPattern, DMALoad2DToLLVMPattern, DMAStore2DToLLVMPattern, DMAWaitToLLVMPattern, EventSignalToLLVMPattern, EventWaitToLLVMPattern, MMAToLLVMPattern, NPUVecAddToLLVMPattern, NPUVecReluToLLVMPattern, NPUVecMulToLLVMPattern, NPUVecSiluToLLVMPattern, NPUVecSoftmaxToLLVMPattern, NPUVecRMSNormToLLVMPattern, LinalgMatmulToLLVMPattern, SRAMAllocToMallocPattern>(typeConverter);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace

namespace mlir::npu {
std::unique_ptr<Pass> createConvertNPUToLLVMPass() {
  return std::make_unique<ConvertNPUToLLVMPass>();
}
} // namespace mlir::npu

namespace mlir {
namespace npu {
void registerConvertNPUToLLVMPass() { PassRegistration<ConvertNPUToLLVMPass>(); }
} // namespace npu
} // namespace mlir
