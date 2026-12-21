#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "onnx.pb.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace mlir;

static Type mapOnnxType(Builder &builder, int32_t elemType) {
  switch (elemType) {
  case onnx::TensorProto_DataType_FLOAT:
    return builder.getF32Type();
  case onnx::TensorProto_DataType_FLOAT16:
    return builder.getF16Type();
  case onnx::TensorProto_DataType_INT64:
    return builder.getI64Type();
  case onnx::TensorProto_DataType_INT32:
    return builder.getI32Type();
  default:
    return nullptr;
  }
}

static MemRefType parseValueInfoMemRef(Builder &builder,
                                       const onnx::ValueInfoProto &info) {
  const auto &tensorTy = info.type().tensor_type();
  Type elemTy = mapOnnxType(builder, tensorTy.elem_type());
  if (!elemTy)
    return nullptr;

  SmallVector<int64_t> shape;
  for (const auto &dim : tensorTy.shape().dim()) {
    if (dim.has_dim_value())
      shape.push_back(dim.dim_value());
    else
      shape.push_back(ShapedType::kDynamic);
  }
  return MemRefType::get(shape, elemTy);
}

static uint16_t floatToFp16Bits(float val) {
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t frac = bits & 0x007fffffu;

  if (exp <= 0) {
    if (exp < -10)
      return static_cast<uint16_t>(sign);
    frac = (frac | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((frac + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7c00u | (frac ? 0x0200u : 0u));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) |
                                ((frac + 0x00001000u) >> 13));
}

static DenseElementsAttr buildTensorAttr(const onnx::TensorProto &t,
                                         RankedTensorType tensorTy) {
  int32_t dtype = t.data_type();
  if (!t.raw_data().empty()) {
    return DenseElementsAttr::getFromRawBuffer(
        tensorTy,
        llvm::ArrayRef<char>(t.raw_data().data(), t.raw_data().size()));
  }
  if (dtype == onnx::TensorProto_DataType_FLOAT && !t.float_data().empty()) {
    return DenseElementsAttr::get(
        tensorTy,
        llvm::ArrayRef<float>(t.float_data().data(), t.float_data().size()));
  }
  if (dtype == onnx::TensorProto_DataType_INT32 && !t.int32_data().empty()) {
    return DenseElementsAttr::get(
        tensorTy,
        llvm::ArrayRef<int32_t>(t.int32_data().data(), t.int32_data().size()));
  }
  if (dtype == onnx::TensorProto_DataType_FLOAT16 && !t.int32_data().empty()) {
    std::vector<uint16_t> fp16Words;
    fp16Words.reserve(t.int32_data_size());
    for (int32_t v : t.int32_data())
      fp16Words.push_back(static_cast<uint16_t>(v & 0xffffu));
    return DenseElementsAttr::getFromRawBuffer(
        tensorTy,
        llvm::ArrayRef<char>(reinterpret_cast<const char *>(fp16Words.data()),
                             fp16Words.size() * sizeof(uint16_t)));
  }
  if (dtype == onnx::TensorProto_DataType_FLOAT16 && !t.float_data().empty()) {
    std::vector<uint16_t> fp16Words;
    fp16Words.reserve(t.float_data_size());
    for (float f : t.float_data())
      fp16Words.push_back(floatToFp16Bits(f));
    return DenseElementsAttr::getFromRawBuffer(
        tensorTy,
        llvm::ArrayRef<char>(reinterpret_cast<const char *>(fp16Words.data()),
                             fp16Words.size() * sizeof(uint16_t)));
  }
  return nullptr;
}

static bool extractInt64Initializer(const onnx::TensorProto &t,
                                    std::vector<int64_t> &out) {
  out.clear();
  if (t.data_type() == onnx::TensorProto_DataType_INT64) {
    if (!t.raw_data().empty()) {
      size_t count = t.raw_data().size() / sizeof(int64_t);
      out.resize(count);
      std::memcpy(out.data(), t.raw_data().data(), count * sizeof(int64_t));
      return true;
    }
  } else if (t.data_type() == onnx::TensorProto_DataType_INT32) {
    if (!t.raw_data().empty()) {
      size_t count = t.raw_data().size() / sizeof(int32_t);
      std::vector<int32_t> tmp(count);
      std::memcpy(tmp.data(), t.raw_data().data(), count * sizeof(int32_t));
      for (int32_t v : tmp)
        out.push_back(static_cast<int64_t>(v));
      return true;
    }
    if (!t.int32_data().empty()) {
      for (int32_t v : t.int32_data())
        out.push_back(static_cast<int64_t>(v));
      return true;
    }
  }
  return false;
}

static std::string sanitizeSymbolName(const std::string &name) {
  std::string out = "__onnx_const_";
  for (unsigned char c : name) {
    if (std::isalnum(c) || c == '_')
      out.push_back(static_cast<char>(c));
    else
      out.push_back('_');
  }
  return out;
}

static int64_t getIntAttr(const onnx::NodeProto &node, const std::string &name,
                          int64_t defaultVal) {
  for (const auto &attr : node.attribute()) {
    if (attr.name() == name && attr.has_i())
      return attr.i();
  }
  return defaultVal;
}

static float getFloatAttr(const onnx::NodeProto &node, const std::string &name,
                          float defaultVal) {
  for (const auto &attr : node.attribute()) {
    if (attr.name() == name && attr.has_f())
      return attr.f();
  }
  return defaultVal;
}

// Emits a 2D transpose into a newly allocated [cols, rows] buffer.
static Value emitTranspose2D(OpBuilder &builder, Location loc, Value src) {
  auto srcTy = cast<MemRefType>(src.getType());
  auto dstTy = MemRefType::get({srcTy.getDimSize(1), srcTy.getDimSize(0)},
                               srcTy.getElementType());
  Value dst = memref::AllocOp::create(builder, loc, dstTy);

  MLIRContext *ctx = builder.getContext();
  AffineMap srcMap = AffineMap::get(
      2, 0, {builder.getAffineDimExpr(1), builder.getAffineDimExpr(0)}, ctx);
  AffineMap dstMap = builder.getMultiDimIdentityMap(2);
  SmallVector<AffineMap> maps = {srcMap, dstMap};
  SmallVector<utils::IteratorType> iterTypes = {
      utils::IteratorType::parallel, utils::IteratorType::parallel};

  linalg::GenericOp::create(
      builder, loc, TypeRange{}, ValueRange{src}, ValueRange{dst}, maps,
      iterTypes, [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
        linalg::YieldOp::create(b, bodyLoc, args[0]);
      });
  return dst;
}

static void emitScale2D(OpBuilder &builder, Location loc, Value buf,
                        float scale) {
  if (scale == 1.0f)
    return;
  auto bufTy = cast<MemRefType>(buf.getType());
  Type elemTy = bufTy.getElementType();
  AffineMap m2d = builder.getMultiDimIdentityMap(2);
  SmallVector<AffineMap> maps = {m2d};
  SmallVector<utils::IteratorType> iterTypes = {
      utils::IteratorType::parallel, utils::IteratorType::parallel};

  linalg::GenericOp::create(
      builder, loc, TypeRange{}, ValueRange{}, ValueRange{buf}, maps,
      iterTypes, [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
        Value c = arith::ConstantOp::create(
            b, bodyLoc, elemTy, b.getFloatAttr(elemTy, scale));
        Value scaled = arith::MulFOp::create(b, bodyLoc, args[0], c);
        linalg::YieldOp::create(b, bodyLoc, scaled);
      });
}

// Emits a 2D linalg.generic for elementwise add with optional beta scaling on
// rhs (supports [M, N], [1, N], [M, 1], or [N] broadcast).
static void emitAdd2D(OpBuilder &builder, Location loc, Value lhs, Value rhs,
                      Value dst, float beta = 1.0f) {
  auto dstTy = cast<MemRefType>(dst.getType());
  auto rhsTy = cast<MemRefType>(rhs.getType());
  Type elemTy = dstTy.getElementType();
  MLIRContext *ctx = builder.getContext();

  AffineMap m2d = builder.getMultiDimIdentityMap(2);
  AffineMap rhsMap = m2d;
  if (rhsTy.getRank() == 1) {
    rhsMap = AffineMap::get(2, 0, {builder.getAffineDimExpr(1)}, ctx);
  } else if (rhsTy.getRank() == 2) {
    AffineExpr d0 = (rhsTy.getDimSize(0) == 1) ? builder.getAffineConstantExpr(0)
                                               : builder.getAffineDimExpr(0);
    AffineExpr d1 = (rhsTy.getDimSize(1) == 1) ? builder.getAffineConstantExpr(0)
                                               : builder.getAffineDimExpr(1);
    rhsMap = AffineMap::get(2, 0, {d0, d1}, ctx);
  }

  SmallVector<AffineMap> maps = {m2d, rhsMap, m2d};
  SmallVector<utils::IteratorType> iterTypes = {
      utils::IteratorType::parallel, utils::IteratorType::parallel};

  linalg::GenericOp::create(
      builder, loc, TypeRange{}, ValueRange{lhs, rhs}, ValueRange{dst}, maps,
      iterTypes, [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
        Value rhsVal = args[1];
        if (beta != 1.0f) {
          Value betaConst = arith::ConstantOp::create(
              b, bodyLoc, elemTy, b.getFloatAttr(elemTy, beta));
          rhsVal = arith::MulFOp::create(b, bodyLoc, rhsVal, betaConst);
        }
        Value sum = arith::AddFOp::create(b, bodyLoc, args[0], rhsVal);
        linalg::YieldOp::create(b, bodyLoc, sum);
      });
}

static std::vector<float> packConvWeightsOIHWToKC(const float *data,
                                                  int64_t cOut, int64_t cIn,
                                                  int64_t kh, int64_t kw) {
  const int64_t kCols = cIn * kh * kw;
  std::vector<float> packed(static_cast<size_t>(kCols * cOut), 0.0f);
  for (int64_t oc = 0; oc < cOut; ++oc) {
    for (int64_t ic = 0; ic < cIn; ++ic) {
      for (int64_t r = 0; r < kh; ++r) {
        for (int64_t c = 0; c < kw; ++c) {
          int64_t kIdx = (ic * kh + r) * kw + c;
          packed[static_cast<size_t>(kIdx * cOut + oc)] =
              data[((oc * cIn + ic) * kh + r) * kw + c];
        }
      }
    }
  }
  return packed;
}

static void emitImplicitIm2ColTile(
    OpBuilder &b, Location loc, Value inp, Value colTile, Value m0,
    int64_t tileM, int64_t mRows, int64_t n, int64_t cIn, int64_t hIn,
    int64_t wIn, int64_t hOut, int64_t wOut, int64_t kh, int64_t kw,
    ArrayRef<int64_t> strides, ArrayRef<int64_t> dilations,
    ArrayRef<int64_t> pads, Type elemTy) {
  Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(b, loc, 1);
  Value cTileM = arith::ConstantIndexOp::create(b, loc, tileM);
  Value cM = arith::ConstantIndexOp::create(b, loc, mRows);
  Value cHOut = arith::ConstantIndexOp::create(b, loc, hOut);
  Value cWOut = arith::ConstantIndexOp::create(b, loc, wOut);
  Value cCIn = arith::ConstantIndexOp::create(b, loc, cIn);
  Value cKH = arith::ConstantIndexOp::create(b, loc, kh);
  Value cKW = arith::ConstantIndexOp::create(b, loc, kw);
  Value cHIn = arith::ConstantIndexOp::create(b, loc, hIn);
  Value cWIn = arith::ConstantIndexOp::create(b, loc, wIn);
  Value cSH = arith::ConstantIndexOp::create(b, loc, strides[0]);
  Value cSW = arith::ConstantIndexOp::create(b, loc, strides[1]);
  Value cDH = arith::ConstantIndexOp::create(b, loc, dilations[0]);
  Value cDW = arith::ConstantIndexOp::create(b, loc, dilations[1]);
  Value cPH = arith::ConstantIndexOp::create(b, loc, pads[0]);
  Value cPW = arith::ConstantIndexOp::create(b, loc, pads[1]);
  Value zeroF = arith::ConstantOp::create(b, loc, elemTy,
                                          b.getFloatAttr(elemTy, 0.0));

  scf::ForOp::create(
      b, loc, c0, cTileM, c1, ValueRange{},
      [&](OpBuilder &b1, Location l1, Value tm, ValueRange) {
        Value m = arith::AddIOp::create(b1, l1, m0, tm);
        Value mValid =
            arith::CmpIOp::create(b1, l1, arith::CmpIPredicate::slt, m, cM);
        Value rem0 = arith::RemSIOp::create(b1, l1, m, cWOut);
        Value tmp0 = arith::DivSIOp::create(b1, l1, m, cWOut);
        Value wo = rem0;
        Value ho = arith::RemSIOp::create(b1, l1, tmp0, cHOut);
        Value ni = arith::DivSIOp::create(b1, l1, tmp0, cHOut);
        Value ihBase = arith::SubIOp::create(
            b1, l1, arith::MulIOp::create(b1, l1, ho, cSH), cPH);
        Value iwBase = arith::SubIOp::create(
            b1, l1, arith::MulIOp::create(b1, l1, wo, cSW), cPW);

        scf::ForOp::create(
            b1, l1, c0, cCIn, c1, ValueRange{},
            [&](OpBuilder &b2, Location l2, Value ci, ValueRange) {
              scf::ForOp::create(
                  b2, l2, c0, cKH, c1, ValueRange{},
                  [&](OpBuilder &b3, Location l3, Value kr, ValueRange) {
                    Value ih = arith::AddIOp::create(
                        b3, l3, ihBase,
                        arith::MulIOp::create(b3, l3, kr, cDH));
                    Value hOk = arith::AndIOp::create(
                        b3, l3,
                        arith::CmpIOp::create(b3, l3, arith::CmpIPredicate::sge,
                                              ih, c0),
                        arith::CmpIOp::create(b3, l3, arith::CmpIPredicate::slt,
                                              ih, cHIn));
                    Value ihSafe =
                        arith::SelectOp::create(b3, l3, hOk, ih, c0);

                    scf::ForOp::create(
                        b3, l3, c0, cKW, c1, ValueRange{},
                        [&](OpBuilder &b4, Location l4, Value kc, ValueRange) {
                          Value iw = arith::AddIOp::create(
                              b4, l4, iwBase,
                              arith::MulIOp::create(b4, l4, kc, cDW));
                          Value wOk = arith::AndIOp::create(
                              b4, l4,
                              arith::CmpIOp::create(b4, l4,
                                                    arith::CmpIPredicate::sge,
                                                    iw, c0),
                              arith::CmpIOp::create(b4, l4,
                                                    arith::CmpIPredicate::slt,
                                                    iw, cWIn));
                          Value iwSafe =
                              arith::SelectOp::create(b4, l4, wOk, iw, c0);
                          Value valid = arith::AndIOp::create(
                              b4, l4, mValid,
                              arith::AndIOp::create(b4, l4, hOk, wOk));
                          Value loaded = memref::LoadOp::create(
                              b4, l4, inp,
                              ValueRange{ni, ci, ihSafe, iwSafe});
                          Value val = arith::SelectOp::create(b4, l4, valid,
                                                              loaded, zeroF);
                          Value kIdx = arith::AddIOp::create(
                              b4, l4,
                              arith::MulIOp::create(
                                  b4, l4,
                                  arith::AddIOp::create(
                                      b4, l4,
                                      arith::MulIOp::create(b4, l4, ci, cKH),
                                      kr),
                                  cKW),
                              kc);
                          memref::StoreOp::create(b4, l4, val, colTile,
                                                ValueRange{tm, kIdx});
                          scf::YieldOp::create(b4, l4);
                        });
                    scf::YieldOp::create(b3, l3);
                  });
              scf::YieldOp::create(b2, l2);
            });
        scf::YieldOp::create(b1, l1);
      });
}

static void emitStoreTileToNCHW(OpBuilder &b, Location loc, Value mmTile,
                                Value out, Value m0, int64_t tileM,
                                int64_t mRows, int64_t cOut, int64_t hOut,
                                int64_t wOut) {
  Value c0 = arith::ConstantIndexOp::create(b, loc, 0);
  Value c1 = arith::ConstantIndexOp::create(b, loc, 1);
  Value cTileM = arith::ConstantIndexOp::create(b, loc, tileM);
  Value cM = arith::ConstantIndexOp::create(b, loc, mRows);
  Value cCOut = arith::ConstantIndexOp::create(b, loc, cOut);
  Value cHOut = arith::ConstantIndexOp::create(b, loc, hOut);
  Value cWOut = arith::ConstantIndexOp::create(b, loc, wOut);

  scf::ForOp::create(
      b, loc, c0, cTileM, c1, ValueRange{},
      [&](OpBuilder &b1, Location l1, Value tm, ValueRange) {
        Value m = arith::AddIOp::create(b1, l1, m0, tm);
        Value mValid =
            arith::CmpIOp::create(b1, l1, arith::CmpIPredicate::slt, m, cM);
        scf::IfOp::create(
            b1, l1, mValid,
            [&](OpBuilder &tb, Location tloc) {
              Value rem0 = arith::RemSIOp::create(tb, tloc, m, cWOut);
              Value tmp0 = arith::DivSIOp::create(tb, tloc, m, cWOut);
              Value wo = rem0;
              Value ho = arith::RemSIOp::create(tb, tloc, tmp0, cHOut);
              Value ni = arith::DivSIOp::create(tb, tloc, tmp0, cHOut);
              scf::ForOp::create(
                  tb, tloc, c0, cCOut, c1, ValueRange{},
                  [&](OpBuilder &b2, Location l2, Value oc, ValueRange) {
                    Value v = memref::LoadOp::create(b2, l2, mmTile,
                                                     ValueRange{tm, oc});
                    memref::StoreOp::create(b2, l2, v, out,
                                          ValueRange{ni, oc, ho, wo});
                    scf::YieldOp::create(b2, l2);
                  });
              scf::YieldOp::create(tb, tloc);
            },
            nullptr);
        scf::YieldOp::create(b1, l1);
      });
}

static void emitRelu2D(OpBuilder &builder, Location loc, Value inp,
                       Value dst) {
  auto dstTy = cast<MemRefType>(dst.getType());
  Type elemTy = dstTy.getElementType();

  int64_t rank = dstTy.getRank();
  AffineMap idMap = builder.getMultiDimIdentityMap(rank);
  SmallVector<AffineMap> maps = {idMap, idMap};
  SmallVector<utils::IteratorType> iterTypes(rank,
                                             utils::IteratorType::parallel);

  linalg::GenericOp::create(
      builder, loc, TypeRange{}, ValueRange{inp}, ValueRange{dst}, maps,
      iterTypes, [&](OpBuilder &b, Location bodyLoc, ValueRange args) {
        Value zero = arith::ConstantOp::create(b, bodyLoc, elemTy,
                                               b.getFloatAttr(elemTy, 0.0));
        Value reluVal = arith::MaximumFOp::create(b, bodyLoc, args[0], zero);
        linalg::YieldOp::create(b, bodyLoc, reluVal);
      });
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "Usage: onnx-to-linalg <model.onnx>\n";
    return 1;
  }

  GOOGLE_PROTOBUF_VERIFY_VERSION;
  onnx::ModelProto model;
  {
    std::ifstream in(argv[1], std::ios::binary);
    if (!in || !model.ParseFromIstream(&in)) {
      std::cerr << "Failed to parse ONNX file: " << argv[1] << "\n";
      return 1;
    }
  }

  MLIRContext ctx;
  ctx.getOrLoadDialect<func::FuncDialect>();
  ctx.getOrLoadDialect<linalg::LinalgDialect>();
  ctx.getOrLoadDialect<arith::ArithDialect>();
  ctx.getOrLoadDialect<memref::MemRefDialect>();
  ctx.getOrLoadDialect<scf::SCFDialect>();

  OpBuilder builder(&ctx);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  const auto &graph = model.graph();
  std::unordered_set<std::string> initNames;
  std::unordered_map<std::string, memref::GlobalOp> globalMap;
  std::unordered_map<std::string, std::vector<int64_t>> shapeConstants;
  std::unordered_set<std::string> convWeightNames;
  for (const auto &node : graph.node()) {
    if (node.op_type() == "Conv" && node.input_size() >= 2 &&
        getIntAttr(node, "group", 1) == 1) {
      convWeightNames.insert(node.input(1));
    }
  }

  OpBuilder modBuilder(&ctx);
  modBuilder.setInsertionPointToEnd(module->getBody());

  for (const auto &init : graph.initializer()) {
    initNames.insert(init.name());

    // Capture integer shape tensors (used by Reshape) directly on host.
    std::vector<int64_t> intVals;
    if (extractInt64Initializer(init, intVals)) {
      shapeConstants[init.name()] = std::move(intVals);
      continue;
    }

    Type elemTy = mapOnnxType(modBuilder, init.data_type());
    if (!elemTy || init.name().empty()) {
      std::cerr << "Unsupported or unnamed initializer: " << init.name() << "\n";
      return 1;
    }
    SmallVector<int64_t> shape(init.dims().begin(), init.dims().end());
    auto memTy = MemRefType::get(shape, elemTy);
    auto tensorTy = RankedTensorType::get(shape, elemTy);
    DenseElementsAttr attr = buildTensorAttr(init, tensorTy);
    if (!attr) {
      std::cerr << "Missing tensor payload for initializer: " << init.name()
                << "\n";
      return 1;
    }

    std::string symName = sanitizeSymbolName(init.name());
    MemRefType globMemTy = memTy;
    DenseElementsAttr globAttr = attr;
    if (convWeightNames.count(init.name()) && shape.size() == 4 &&
        elemTy.isF32()) {
      int64_t cOut = shape[0], cIn = shape[1], kh = shape[2], kw = shape[3];
      int64_t kCols = cIn * kh * kw;
      std::vector<float> rawFloats;
      if (init.data_type() == onnx::TensorProto_DataType_FLOAT &&
          !init.raw_data().empty()) {
        rawFloats.resize(init.raw_data().size() / sizeof(float));
        std::memcpy(rawFloats.data(), init.raw_data().data(),
                     init.raw_data().size());
      } else if (init.data_type() == onnx::TensorProto_DataType_FLOAT &&
                 !init.float_data().empty()) {
        rawFloats.assign(init.float_data().begin(), init.float_data().end());
      }
      if (static_cast<int64_t>(rawFloats.size()) == cOut * kCols) {
        auto packed =
            packConvWeightsOIHWToKC(rawFloats.data(), cOut, cIn, kh, kw);
        globMemTy = MemRefType::get({kCols, cOut}, elemTy);
        globAttr = DenseElementsAttr::get(
            RankedTensorType::get({kCols, cOut}, elemTy),
            llvm::ArrayRef<float>(packed));
      }
    }
    auto glob = memref::GlobalOp::create(
        modBuilder, loc, symName, modBuilder.getStringAttr("private"),
        globMemTy, globAttr, /*constant=*/true, /*alignment=*/IntegerAttr{});
    globalMap[init.name()] = glob;
  }

  SmallVector<Type> argTypes;
  SmallVector<std::string> runtimeInputNames;

  for (const auto &input : graph.input()) {
    if (initNames.count(input.name()))
      continue;
    MemRefType memTy = parseValueInfoMemRef(builder, input);
    if (!memTy) {
      std::cerr << "Unsupported input type on " << input.name() << "\n";
      return 1;
    }
    argTypes.push_back(memTy);
    runtimeInputNames.push_back(input.name());
  }

  SmallVector<MemRefType> outTypes;
  for (const auto &output : graph.output()) {
    MemRefType memTy = parseValueInfoMemRef(builder, output);
    if (!memTy) {
      std::cerr << "Unsupported output type on " << output.name() << "\n";
      return 1;
    }
    argTypes.push_back(memTy);
    outTypes.push_back(memTy);
  }

  builder.setInsertionPointToEnd(module->getBody());
  auto fnType = builder.getFunctionType(argTypes, {});
  std::string fnName = graph.name().empty() ? "onnx_main" : graph.name();
  auto funcOp = func::FuncOp::create(builder, loc, fnName, fnType);
  Block *entryBlock = funcOp.addEntryBlock();
  builder.setInsertionPointToStart(entryBlock);

  std::unordered_map<std::string, Value> valueMap;
  size_t argIdx = 0;
  for (const auto &inName : runtimeInputNames)
    valueMap[inName] = entryBlock->getArgument(argIdx++);

  SmallVector<Value> outBufs;
  for (const auto &output : graph.output()) {
    Value outVal = entryBlock->getArgument(argIdx++);
    valueMap[output.name()] = outVal;
    outBufs.push_back(outVal);
  }

  for (auto &[name, glob] : globalMap) {
    valueMap[name] = memref::GetGlobalOp::create(
        builder, loc, cast<MemRefType>(glob.getType()), glob.getSymName());
  }

  for (const auto &node : graph.node()) {
    const std::string &op = node.op_type();
    if (op == "MatMul") {
      Value lhs = valueMap.at(node.input(0));
      Value rhs = valueMap.at(node.input(1));
      auto lhsTy = cast<MemRefType>(lhs.getType());
      auto rhsTy = cast<MemRefType>(rhs.getType());
      auto accTy = MemRefType::get({lhsTy.getDimSize(0), rhsTy.getDimSize(1)},
                                   lhsTy.getElementType());

      Value acc = memref::AllocOp::create(builder, loc, accTy);
      Value zero = arith::ConstantOp::create(
          builder, loc, accTy.getElementType(),
          builder.getFloatAttr(accTy.getElementType(), 0.0));
      linalg::FillOp::create(builder, loc, ValueRange{zero}, ValueRange{acc});
      linalg::MatmulOp::create(builder, loc, ValueRange{lhs, rhs},
                               ValueRange{acc});
      valueMap[node.output(0)] = acc;
    } else if (op == "Gemm") {
      Value lhs = valueMap.at(node.input(0));
      Value rhs = valueMap.at(node.input(1));
      int64_t transA = getIntAttr(node, "transA", 0);
      int64_t transB = getIntAttr(node, "transB", 0);
      float alpha = getFloatAttr(node, "alpha", 1.0f);
      float beta = getFloatAttr(node, "beta", 1.0f);

      if (transA != 0)
        lhs = emitTranspose2D(builder, loc, lhs);
      if (transB != 0)
        rhs = emitTranspose2D(builder, loc, rhs);

      auto lhsTy = cast<MemRefType>(lhs.getType());
      auto rhsTy = cast<MemRefType>(rhs.getType());
      auto accTy = MemRefType::get({lhsTy.getDimSize(0), rhsTy.getDimSize(1)},
                                   lhsTy.getElementType());

      Value acc = memref::AllocOp::create(builder, loc, accTy);
      Value zero = arith::ConstantOp::create(
          builder, loc, accTy.getElementType(),
          builder.getFloatAttr(accTy.getElementType(), 0.0));
      linalg::FillOp::create(builder, loc, ValueRange{zero}, ValueRange{acc});
      linalg::MatmulOp::create(builder, loc, ValueRange{lhs, rhs},
                               ValueRange{acc});
      emitScale2D(builder, loc, acc, alpha);

      Value out = acc;
      if (node.input_size() >= 3 && !node.input(2).empty()) {
        Value bias = valueMap.at(node.input(2));
        out = memref::AllocOp::create(builder, loc, accTy);
        emitAdd2D(builder, loc, acc, bias, out, beta);
      }
      valueMap[node.output(0)] = out;
    } else if (op == "Reshape") {
      Value data = valueMap.at(node.input(0));
      const std::string &shapeName = node.input(1);
      auto it = shapeConstants.find(shapeName);
      if (it == shapeConstants.end()) {
        std::cerr << "Reshape requires constant shape initializer: "
                  << shapeName << "\n";
        return 1;
      }

      auto srcTy = cast<MemRefType>(data.getType());
      int64_t allowZero = getIntAttr(node, "allowzero", 0);
      int64_t totalElems = 1;
      for (int64_t d : srcTy.getShape()) {
        if (d < 0) {
          std::cerr << "Reshape with dynamic input dimensions not supported\n";
          return 1;
        }
        totalElems *= d;
      }

      SmallVector<int64_t> outShape;
      int64_t knownProduct = 1;
      int inferIdx = -1;
      const auto &spec = it->second;
      for (size_t i = 0; i < spec.size(); ++i) {
        int64_t dim = spec[i];
        if (dim == 0 && allowZero == 0) {
          if (i >= static_cast<size_t>(srcTy.getRank())) {
            std::cerr << "Reshape 0-dim index out of range\n";
            return 1;
          }
          dim = srcTy.getDimSize(i);
        }
        if (dim == -1) {
          if (inferIdx != -1) {
            std::cerr << "Reshape has multiple -1 dimensions\n";
            return 1;
          }
          inferIdx = static_cast<int>(i);
          outShape.push_back(-1);
        } else {
          outShape.push_back(dim);
          knownProduct *= dim;
        }
      }
      if (inferIdx != -1) {
        outShape[inferIdx] = totalElems / knownProduct;
      }

      auto dstTy = MemRefType::get(outShape, srcTy.getElementType());
      SmallVector<ReassociationIndices> reassoc;
      size_t srcCursor = 0;
      bool canCollapse = true;
      for (int64_t targetDim : outShape) {
        ReassociationIndices group;
        int64_t prod = 1;
        while (srcCursor < static_cast<size_t>(srcTy.getRank())) {
          int64_t sDim = srcTy.getDimSize(srcCursor);
          if (sDim < 0) {
            canCollapse = false;
            break;
          }
          group.push_back(srcCursor);
          prod *= sDim;
          ++srcCursor;
          if (prod == targetDim)
            break;
          if (prod > targetDim) {
            canCollapse = false;
            break;
          }
        }
        if (!canCollapse || prod != targetDim || group.empty()) {
          canCollapse = false;
          break;
        }
        reassoc.push_back(std::move(group));
      }
      if (canCollapse && srcCursor == static_cast<size_t>(srcTy.getRank()) &&
          reassoc.size() == outShape.size()) {
        Value collapsed = memref::CollapseShapeOp::create(builder, loc, dstTy,
                                                          data, reassoc);
        valueMap[node.output(0)] = collapsed;
      } else {
        Value shapeMemref = memref::AllocOp::create(
            builder, loc,
            MemRefType::get({static_cast<int64_t>(outShape.size())},
                            builder.getIndexType()));
        for (size_t i = 0; i < outShape.size(); ++i) {
          Value idx = arith::ConstantIndexOp::create(builder, loc, i);
          Value val = arith::ConstantIndexOp::create(builder, loc, outShape[i]);
          memref::StoreOp::create(builder, loc, val, shapeMemref, ValueRange{idx});
        }
        Value reshaped =
            memref::ReshapeOp::create(builder, loc, dstTy, data, shapeMemref);
        valueMap[node.output(0)] = reshaped;
      }
    } else if (op == "Add") {
      Value lhs = valueMap.at(node.input(0));
      Value rhs = valueMap.at(node.input(1));
      auto lhsTy = cast<MemRefType>(lhs.getType());
      Value dst = memref::AllocOp::create(builder, loc, lhsTy);
      emitAdd2D(builder, loc, lhs, rhs, dst);
      valueMap[node.output(0)] = dst;
    } else if (op == "Relu") {
      Value inp = valueMap.at(node.input(0));
      auto inpTy = cast<MemRefType>(inp.getType());
      Value out = memref::AllocOp::create(builder, loc, inpTy);
      emitRelu2D(builder, loc, inp, out);
      valueMap[node.output(0)] = out;
    } else if (op == "Conv") {
      Value inp = valueMap.at(node.input(0));
      Value wt = valueMap.at(node.input(1));
      auto inpTy = cast<MemRefType>(inp.getType());
      auto wtTy = cast<MemRefType>(wt.getType());
      Type elemTy = inpTy.getElementType();
      if (inpTy.getRank() != 4 || !elemTy.isF32()) {
        std::cerr << "Conv currently expects 4D f32 NCHW input\n";
        return 1;
      }
      std::vector<int64_t> pads(4, 0), strides(2, 1), dilations(2, 1);
      for (const auto &attr : node.attribute()) {
        if (attr.name() == "pads" && attr.ints_size() >= 4)
          pads.assign(attr.ints().begin(), attr.ints().begin() + 4);
        else if (attr.name() == "strides" && attr.ints_size() >= 2)
          strides.assign(attr.ints().begin(), attr.ints().begin() + 2);
        else if (attr.name() == "dilations" && attr.ints_size() >= 2)
          dilations.assign(attr.ints().begin(), attr.ints().begin() + 2);
      }
      if (getIntAttr(node, "group", 1) != 1) {
        std::cerr << "Conv group != 1 not supported in this step\n";
        return 1;
      }
      int64_t n = inpTy.getDimSize(0), cIn = inpTy.getDimSize(1);
      int64_t hIn = inpTy.getDimSize(2), wIn = inpTy.getDimSize(3);
      int64_t kh = getIntAttr(node, "kernel_shape_h", 0);
      int64_t kw = getIntAttr(node, "kernel_shape_w", 0);
      for (const auto &attr : node.attribute()) {
        if (attr.name() == "kernel_shape" && attr.ints_size() >= 2) {
          kh = attr.ints(0);
          kw = attr.ints(1);
        }
      }
      int64_t kCols = cIn * kh * kw;
      int64_t cOut = 0;
      Value wtMat = wt;
      if (wtTy.getRank() == 2 && wtTy.getDimSize(0) == kCols) {
        cOut = wtTy.getDimSize(1);
      } else if (wtTy.getRank() == 4) {
        cOut = wtTy.getDimSize(0);
        if (kh == 0) kh = wtTy.getDimSize(2);
        if (kw == 0) kw = wtTy.getDimSize(3);
        kCols = cIn * kh * kw;
        auto wtPermTy = MemRefType::get({cIn, kh, kw, cOut}, elemTy);
        Value wtPerm = memref::AllocOp::create(builder, loc, wtPermTy);
        MLIRContext *mctx = builder.getContext();
        AffineMap permMap = AffineMap::get(
            4, 0,
            {builder.getAffineDimExpr(3), builder.getAffineDimExpr(0),
             builder.getAffineDimExpr(1), builder.getAffineDimExpr(2)},
            mctx);
        AffineMap id4Map = builder.getMultiDimIdentityMap(4);
        linalg::GenericOp::create(
            builder, loc, TypeRange{}, ValueRange{wt}, ValueRange{wtPerm},
            SmallVector<AffineMap>{permMap, id4Map},
            SmallVector<utils::IteratorType>{
                utils::IteratorType::parallel, utils::IteratorType::parallel,
                utils::IteratorType::parallel, utils::IteratorType::parallel},
            [&](OpBuilder &b, Location l, ValueRange args) {
              linalg::YieldOp::create(b, l, args[0]);
            });
        auto wtMatTy = MemRefType::get({kCols, cOut}, elemTy);
        wtMat = memref::CollapseShapeOp::create(
            builder, loc, wtMatTy, wtPerm,
            SmallVector<ReassociationIndices>{{0, 1, 2}, {3}});
      } else {
        std::cerr << "Conv unexpected weight memref shape\n";
        return 1;
      }

      int64_t hOut =
          (hIn + pads[0] + pads[2] - dilations[0] * (kh - 1) - 1) / strides[0] + 1;
      int64_t wOut =
          (wIn + pads[1] + pads[3] - dilations[1] * (kw - 1) - 1) / strides[1] + 1;
      if (hOut <= 0 || wOut <= 0) {
        std::cerr << "Conv produced non-positive output spatial dims\n";
        return 1;
      }
      int64_t mRows = n * hOut * wOut;
      const int64_t tileM = std::min<int64_t>(mRows, 16);

      auto colTileTy = MemRefType::get({tileM, kCols}, elemTy);
      Value colTile = memref::AllocOp::create(builder, loc, colTileTy);
      auto mmTileTy = MemRefType::get({tileM, cOut}, elemTy);
      Value mmTile = memref::AllocOp::create(builder, loc, mmTileTy);
      auto outTy = MemRefType::get({n, cOut, hOut, wOut}, elemTy);
      Value out = memref::AllocOp::create(builder, loc, outTy);

      Value c0 = arith::ConstantIndexOp::create(builder, loc, 0);
      Value cTileM = arith::ConstantIndexOp::create(builder, loc, tileM);
      Value cM = arith::ConstantIndexOp::create(builder, loc, mRows);
      Value zeroF = arith::ConstantOp::create(builder, loc, elemTy,
                                              builder.getFloatAttr(elemTy, 0.0));

      scf::ForOp::create(
          builder, loc, c0, cM, cTileM, ValueRange{},
          [&](OpBuilder &b, Location l, Value m0, ValueRange) {
            linalg::FillOp::create(b, l, ValueRange{zeroF}, ValueRange{colTile});
            emitImplicitIm2ColTile(b, l, inp, colTile, m0, tileM, mRows, n, cIn,
                                   hIn, wIn, hOut, wOut, kh, kw, strides,
                                   dilations, pads, elemTy);
            linalg::FillOp::create(b, l, ValueRange{zeroF}, ValueRange{mmTile});
            linalg::MatmulOp::create(b, l, ValueRange{colTile, wtMat},
                                     ValueRange{mmTile});
            if (node.input_size() >= 3 && !node.input(2).empty()) {
              Value bias = valueMap.at(node.input(2));
              emitAdd2D(b, l, mmTile, bias, mmTile, 1.0f);
            }
            emitStoreTileToNCHW(b, l, mmTile, out, m0, tileM, mRows, cOut, hOut,
                                hOut ? wOut : 0);
            scf::YieldOp::create(b, l);
          });

      memref::DeallocOp::create(builder, loc, mmTile);
      memref::DeallocOp::create(builder, loc, colTile);
      valueMap[node.output(0)] = out;
    } else {
      std::cerr << "Unsupported ONNX op: " << op << "\n";
      return 1;
    }
  }

  if (!graph.output().empty()) {
    Value finalVal = valueMap.at(graph.output(0).name());
    Value finalOut = outBufs[0];
    if (finalVal != finalOut)
      linalg::CopyOp::create(builder, loc, ValueRange{finalVal},
                             ValueRange{finalOut});
  }

  func::ReturnOp::create(builder, loc);
  module->print(llvm::outs());
  return 0;
}
