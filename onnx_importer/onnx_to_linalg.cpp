#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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

static void emitRelu2D(OpBuilder &builder, Location loc, Value inp,
                       Value dst) {
  auto dstTy = cast<MemRefType>(dst.getType());
  Type elemTy = dstTy.getElementType();

  AffineMap m2d = builder.getMultiDimIdentityMap(2);
  SmallVector<AffineMap> maps = {m2d, m2d};
  SmallVector<utils::IteratorType> iterTypes = {
      utils::IteratorType::parallel, utils::IteratorType::parallel};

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

  OpBuilder builder(&ctx);
  Location loc = builder.getUnknownLoc();
  OwningOpRef<ModuleOp> module = ModuleOp::create(loc);

  const auto &graph = model.graph();
  std::unordered_set<std::string> initNames;
  std::unordered_map<std::string, memref::GlobalOp> globalMap;
  std::unordered_map<std::string, std::vector<int64_t>> shapeConstants;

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
    auto glob = memref::GlobalOp::create(
        modBuilder, loc, symName, modBuilder.getStringAttr("private"), memTy,
        attr, /*constant=*/true, /*alignment=*/IntegerAttr{});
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
