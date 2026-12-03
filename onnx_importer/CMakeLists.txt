cmake_minimum_required(VERSION 3.20)
project(onnx_to_linalg LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(MLIR REQUIRED CONFIG)
find_package(Protobuf REQUIRED)

list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}" "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddMLIR)

add_executable(onnx-to-linalg
  onnx_to_linalg.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/onnx.pb.cc
)

target_include_directories(onnx-to-linalg PRIVATE
  ${CMAKE_CURRENT_BINARY_DIR}
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
  ${Protobuf_INCLUDE_DIRS}
)

target_link_libraries(onnx-to-linalg PRIVATE
  MLIRArithDialect
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRMemRefDialect
  MLIRSupport
  ${Protobuf_LIBRARIES}
)
