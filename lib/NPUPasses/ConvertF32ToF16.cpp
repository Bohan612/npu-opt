#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include <cstring>

using namespace mlir;

namespace {

static Type convertScalarOrMemRefToF16(Type ty, OpBuilder &builder) {
  auto f16Ty = builder.getF16Type();
  if (ty.isF32())
    return f16Ty;

  if (auto memrefTy = dyn_cast<MemRefType>(ty)) {
    if (!memrefTy.getElementType().isF32())
      return memrefTy;
    return MemRefType::get(memrefTy.getShape(), f16Ty, memrefTy.getLayout(),
                           memrefTy.getMemorySpace());
  }

  return ty;
}

static Attribute convertAttrF32ToF16(Attribute attr, OpBuilder &builder) {
  if (auto floatAttr = dyn_cast<FloatAttr>(attr)) {
    if (floatAttr.getType().isF32()) {
      APFloat val = floatAttr.getValue();
      bool losesInfo = false;
      val.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &losesInfo);
      return builder.getF16FloatAttr(val.convertToFloat());
    }
  }

  if (auto denseAttr = dyn_cast<DenseFPElementsAttr>(attr)) {
    auto elemTy = denseAttr.getElementType();
    if (!elemTy.isF32())
      return attr;

    auto shape = denseAttr.getType().getShape();
    auto rankedTy = RankedTensorType::get(shape, builder.getF16Type());

    SmallVector<APFloat> f16Vals;
    f16Vals.reserve(denseAttr.getNumElements());
    for (APFloat v : denseAttr.getValues<APFloat>()) {
      bool losesInfo = false;
      v.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &losesInfo);
      f16Vals.push_back(v);
    }
    return DenseFPElementsAttr::get(rankedTy, f16Vals);
  }

  if (auto resAttr = dyn_cast<DenseResourceElementsAttr>(attr)) {
    auto shapedTy = dyn_cast<ShapedType>(resAttr.getType());
    if (!shapedTy || !shapedTy.getElementType().isF32())
      return attr;

    AsmResourceBlob *blob = resAttr.getRawHandle().getBlob();
    if (!blob)
      return attr;

    ArrayRef<char> rawBytes = blob->getData();
    size_t numElems = rawBytes.size() / sizeof(float);
    auto rankedTy = RankedTensorType::get(shapedTy.getShape(), builder.getF16Type());

    SmallVector<APFloat> f16Vals;
    f16Vals.reserve(numElems);
    for (size_t i = 0; i < numElems; ++i) {
      float fval = 0.0f;
      std::memcpy(&fval, rawBytes.data() + i * sizeof(float), sizeof(float));
      APFloat apf(fval);
      bool losesInfo = false;
      apf.convert(APFloat::IEEEhalf(), APFloat::rmNearestTiesToEven, &losesInfo);
      f16Vals.push_back(apf);
    }
    return DenseFPElementsAttr::get(rankedTy, f16Vals);
  }

  return attr;
}

static Value ensureF16(OpBuilder &b, Location loc, Value val) {
  Type ty = val.getType();
  if (ty.isF16())
    return val;
  if (ty.isF32())
    return arith::TruncFOp::create(b, loc, b.getF16Type(), val);
  return val;
}

struct ConvertF32ToF16Pass
    : public PassWrapper<ConvertF32ToF16Pass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertF32ToF16Pass)

  StringRef getArgument() const final { return "npu-convert-f32-to-f16"; }
  StringRef getDescription() const final {
    return "Convert f32 memrefs, globals, linalg ops, and arith float ops to f16.";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<func::FuncDialect, memref::MemRefDialect,
                    linalg::LinalgDialect, arith::ArithDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    OpBuilder builder(&getContext());

    SmallVector<memref::GlobalOp> globals;
    for (auto g : module.getOps<memref::GlobalOp>())
      globals.push_back(g);

    for (auto globalOp : globals) {
      auto memrefTy = dyn_cast<MemRefType>(globalOp.getType());
      if (!memrefTy || !memrefTy.getElementType().isF32())
        continue;

      builder.setInsertionPoint(globalOp);
      auto newTy =
          cast<MemRefType>(convertScalarOrMemRefToF16(memrefTy, builder));
      globalOp.setType(newTy);

      if (auto initAttr = globalOp.getInitialValueAttr()) {
        Attribute convertedInit = convertAttrF32ToF16(initAttr, builder);
        if (convertedInit != initAttr)
          globalOp.setInitialValueAttr(convertedInit);
      }
    }

    SmallVector<func::FuncOp> funcs;
    for (auto f : module.getOps<func::FuncOp>())
      funcs.push_back(f);

    for (auto funcOp : funcs) {
      FunctionType fnTy = funcOp.getFunctionType();
      SmallVector<Type> newInputs, newResults;
      bool sigChanged = false;

      for (Type t : fnTy.getInputs()) {
        Type nt = convertScalarOrMemRefToF16(t, builder);
        newInputs.push_back(nt);
        sigChanged |= (nt != t);
      }
      for (Type t : fnTy.getResults()) {
        Type nt = convertScalarOrMemRefToF16(t, builder);
        newResults.push_back(nt);
        sigChanged |= (nt != t);
      }

      if (sigChanged) {
        funcOp.setType(FunctionType::get(&getContext(), newInputs, newResults));
        Block &entry = funcOp.getBody().front();
        for (unsigned i = 0; i < newInputs.size(); ++i) {
          if (entry.getArgument(i).getType() != newInputs[i])
            entry.getArgument(i).setType(newInputs[i]);
        }
      }

      SmallVector<Operation *> ops;
      funcOp.walk([&](Operation *op) {
        if (!isa<arith::TruncFOp>(op))
          ops.push_back(op);
      });

      for (Operation *op : ops) {
        if (!op->getBlock())
          continue;
        OpBuilder b(op);

        if (auto cstOp = dyn_cast<arith::ConstantOp>(op)) {
          if (auto floatAttr = dyn_cast<FloatAttr>(cstOp.getValue())) {
            if (floatAttr.getType().isF32()) {
              Attribute newAttr = convertAttrF32ToF16(floatAttr, b);
              cstOp.setValueAttr(cast<TypedAttr>(newAttr));
              cstOp.getResult().setType(b.getF16Type());
            }
          }
          continue;
        }

        if (auto cmpOp = dyn_cast<arith::CmpFOp>(op)) {
          Value lhs = ensureF16(b, cmpOp.getLoc(), cmpOp.getLhs());
          Value rhs = ensureF16(b, cmpOp.getLoc(), cmpOp.getRhs());
          cmpOp.getLhsMutable().set(lhs);
          cmpOp.getRhsMutable().set(rhs);
          continue;
        }

        if (auto selOp = dyn_cast<arith::SelectOp>(op)) {
          if (selOp.getType().isF32()) {
            Value tVal = ensureF16(b, selOp.getLoc(), selOp.getTrueValue());
            Value fVal = ensureF16(b, selOp.getLoc(), selOp.getFalseValue());
            selOp.getTrueValueMutable().set(tVal);
            selOp.getFalseValueMutable().set(fVal);
            selOp.getResult().setType(b.getF16Type());
          }
          continue;
        }

        for (OpOperand &operand : op->getOpOperands()) {
          Type oldTy = operand.get().getType();
          Type newTy = convertScalarOrMemRefToF16(oldTy, b);
          if (newTy != oldTy && isa<MemRefType>(oldTy)) {
            if (auto allocOp = operand.get().getDefiningOp<memref::AllocOp>()) {
              allocOp.getResult().setType(cast<MemRefType>(newTy));
            } else if (auto getGlobalOp =
                           operand.get().getDefiningOp<memref::GetGlobalOp>()) {
              getGlobalOp.getResult().setType(cast<MemRefType>(newTy));
            } else if (auto subViewOp =
                           operand.get().getDefiningOp<memref::SubViewOp>()) {
              subViewOp.getResult().setType(cast<MemRefType>(newTy));
            }
          }
        }

        for (OpResult res : op->getResults()) {
          Type newTy = convertScalarOrMemRefToF16(res.getType(), b);
          if (newTy != res.getType())
            res.setType(newTy);
        }
      }

      SmallVector<linalg::LinalgOp> linalgOps;
      funcOp.walk([&](linalg::LinalgOp lOp) { linalgOps.push_back(lOp); });

      for (linalg::LinalgOp linalgOp : linalgOps) {
        for (Region &reg : linalgOp->getRegions()) {
          for (Block &blk : reg.getBlocks()) {
            for (BlockArgument arg : blk.getArguments()) {
              if (arg.getType().isF32())
                arg.setType(builder.getF16Type());
            }
            SmallVector<linalg::YieldOp> yields;
            blk.walk([&](linalg::YieldOp yOp) { yields.push_back(yOp); });
            for (linalg::YieldOp yieldOp : yields) {
              for (OpOperand &operand : yieldOp->getOpOperands()) {
                if (operand.get().getType().isF32()) {
                  OpBuilder yb(yieldOp);
                  Value truncVal =
                      ensureF16(yb, yieldOp.getLoc(), operand.get());
                  operand.set(truncVal);
                }
              }
            }
          }
        }
      }

      // Fold/erase any arith.truncf whose input and result types now match.
      SmallVector<arith::TruncFOp> redundantTruncs;
      funcOp.walk([&](arith::TruncFOp tOp) {
        if (tOp.getType() == tOp.getOperand().getType())
          redundantTruncs.push_back(tOp);
      });
      for (arith::TruncFOp tOp : redundantTruncs) {
        tOp.getResult().replaceAllUsesWith(tOp.getOperand());
        tOp.erase();
      }
    }
  }
};

} // namespace

namespace mlir {
namespace npu {
std::unique_ptr<Pass> createConvertF32ToF16Pass() {
  return std::make_unique<ConvertF32ToF16Pass>();
}

void registerConvertF32ToF16Pass() {
  PassRegistration<ConvertF32ToF16Pass>();
}
} // namespace npu
} // namespace mlir
