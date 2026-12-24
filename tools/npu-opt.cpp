#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVMPass.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVMPass.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/IR/ValueBoundsOpInterfaceImpl.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Conversion/XeVMToLLVM/XeVMToLLVM.h"
#include "mlir/Conversion/VectorToLLVM/ConvertVectorToLLVM.h"
#include "mlir/Conversion/PtrToLLVM/PtrToLLVM.h"
#include "mlir/Conversion/OpenMPToLLVM/ConvertOpenMPToLLVM.h"
#include "mlir/Conversion/NVVMToLLVM/NVVMToLLVM.h"
#include "mlir/Conversion/MPIToLLVM/MPIToLLVM.h"
#include "mlir/Conversion/IndexToLLVM/IndexToLLVM.h"
#include "mlir/Conversion/GPUCommon/GPUToLLVM.h"
#include "mlir/Conversion/FuncToLLVM/ConvertFuncToLLVM.h"
#include "mlir/Conversion/ComplexToLLVM/ComplexToLLVM.h"
#include "mlir/Conversion/MathToLLVM/MathToLLVM.h"
#include "mlir/Conversion/UBToLLVM/UBToLLVM.h"
#include "Transforms/Passes.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/ControlFlowToLLVM/ControlFlowToLLVM.h"
#include "mlir/Conversion/GPUToROCDL/GPUToROCDLPass.h"
#include "mlir/Conversion/MemRefToLLVM/MemRefToLLVM.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/TilingInterfaceImpl.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "NPU/NPUDialect.h"

// NPU Pass Declarations
namespace mlir::npu {
  void registerFuseEpiloguePass();
  void registerConvertF32ToF16Pass();
  std::unique_ptr<mlir::Pass> createFuseEpiloguePass();
  std::unique_ptr<mlir::Pass> createConvertF32ToF16Pass();
  std::unique_ptr<mlir::Pass> createTileMatmulPass();
  std::unique_ptr<mlir::Pass> createPingPongDMAPipeliningPass();
  std::unique_ptr<mlir::Pass> createVectorizeMatmulPass(bool);
  std::unique_ptr<mlir::Pass> createLowerLinalgFillTransposePass();
  std::unique_ptr<mlir::Pass> createConvertToNPUDialectPass();
  std::unique_ptr<mlir::Pass> createConvertNPUToLLVMPass();
  void registerTileMatmulPass();
  void registerVectorizeMatmulPass();
  void registerPingPongDMAPipeliningPass();
  void registerLowerDMAToLLVMPass();
  void registerLowerLinalgFillTransposePass();
  void registerConvertToNPUDialectPass();
  void registerConvertNPUToLLVMPass();
  void registerLowerDepthwiseToVPUPass();
  void registerLowerPoolingToVPUPass();
  void registerAssignEventsPass();
  void registerPipelineAttentionPass();
  void registerPipelineMLPPass();

// Add these two lines:
  std::unique_ptr<mlir::Pass> createGpuPadWorkgroupMemoryPass();
  void registerGpuPadWorkgroupMemoryPass();
}

namespace mlir { namespace npu {
  std::unique_ptr<OperationPass<func::FuncOp>> createLowerDepthwiseToVPUPass();
  std::unique_ptr<OperationPass<func::FuncOp>> createLowerPoolingToVPUPass();
} }
static void registerNPUMatmulPipeline() {
  static mlir::PassPipelineRegistration<> reg(
      "npu-compile-pipeline",
      "End-to-end NPU compilation pipeline (Linalg -> SRAM Ping-Pong DMA -> NPU Dialect -> LLVM)",
      [](mlir::OpPassManager &pm) {
        pm.addPass(mlir::npu::createConvertF32ToF16Pass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createFuseEpiloguePass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createLowerDepthwiseToVPUPass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createLowerPoolingToVPUPass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createPingPongDMAPipeliningPass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createVectorizeMatmulPass(false));
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createCSEPass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createLowerLinalgFillTransposePass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
        pm.addNestedPass<mlir::func::FuncOp>(mlir::npu::createConvertToNPUDialectPass());
        pm.addPass(mlir::memref::createExpandStridedMetadataPass());
        pm.addPass(mlir::createLowerAffinePass());
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createConvertVectorToSCFPass());
        pm.addPass(mlir::createSCFToControlFlowPass());
        pm.addPass(mlir::createConvertVectorToLLVMPass());
        pm.addPass(mlir::npu::createConvertNPUToLLVMPass());
        pm.addPass(mlir::createArithToLLVMConversionPass());
        pm.addPass(mlir::createConvertFuncToLLVMPass());
        pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
        pm.addPass(mlir::createConvertControlFlowToLLVMPass());
        pm.addPass(mlir::createCanonicalizerPass());
        pm.addPass(mlir::createReconcileUnrealizedCastsPass());
      });
}

static void registerGPUMatmulPipeline() {
  static mlir::PassPipelineRegistration<> reg(
      "gpu-matmul-pipeline",
      "Lower tiled matmul to GPU dialect (workgroup shared memory + barriers) and ROCDL/LLVM",
      [](mlir::OpPassManager &pm) {
        pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertMatmulToGPUPass());
        pm.addPass(mlir::createGpuKernelOutliningPass());

        auto &gpuPm = pm.nest<mlir::gpu::GPUModuleOp>();
	// 1. Pad 2D workgroup shared-memory allocations (+1/+2 cols) to avoid bank conflicts
        gpuPm.addNestedPass<mlir::gpu::GPUFuncOp>(
            mlir::npu::createGpuPadWorkgroupMemoryPass());
        // 2. Lower the padded memref.subview stride metadata before ROCDL/LLVM conversion
        gpuPm.addPass(mlir::memref::createExpandStridedMetadataPass());

        gpuPm.addNestedPass<mlir::gpu::GPUFuncOp>(mlir::createSCFToControlFlowPass());
        gpuPm.addPass(mlir::createConvertGpuOpsToROCDLOps(mlir::ConvertGpuOpsToROCDLOpsOptions{.arch = "gfx90a"}));
        gpuPm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
        gpuPm.addPass(mlir::createArithToLLVMConversionPass());
        gpuPm.addPass(mlir::createConvertControlFlowToLLVMPass());
        pm.addPass(mlir::createReconcileUnrealizedCastsPass());
      });
}

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  mlir::arith::registerConvertArithToLLVMInterface(registry);
  mlir::registerConvertComplexToLLVMInterface(registry);
  mlir::cf::registerConvertControlFlowToLLVMInterface(registry);
  mlir::registerConvertFuncToLLVMInterface(registry);
  mlir::gpu::registerConvertGpuToLLVMInterface(registry);
  mlir::index::registerConvertIndexToLLVMInterface(registry);
  mlir::mpi::registerConvertMPIToLLVMInterface(registry);
  mlir::registerConvertMathToLLVMInterface(registry);
  mlir::registerConvertMemRefToLLVMInterface(registry);
  mlir::registerConvertNVVMToLLVMInterface(registry);
  mlir::registerConvertOpenMPToLLVMInterface(registry);
  mlir::ptr::registerConvertPtrToLLVMInterface(registry);
  mlir::ub::registerConvertUBToLLVMInterface(registry);
  mlir::vector::registerConvertVectorToLLVMInterface(registry);
  registry.insert<mlir::arith::ArithDialect,
                  mlir::cf::ControlFlowDialect,
                  mlir::func::FuncDialect,
                  mlir::gpu::GPUDialect,
                  mlir::LLVM::LLVMDialect,
                  mlir::ROCDL::ROCDLDialect,
                  mlir::linalg::LinalgDialect,
                  mlir::memref::MemRefDialect,
                  mlir::scf::SCFDialect,
                  mlir::affine::AffineDialect,
                  mlir::vector::VectorDialect,
                  mlir::npu::NPUDialect>();

  mlir::linalg::registerTilingInterfaceExternalModels(registry);
  mlir::affine::registerValueBoundsOpInterfaceExternalModels(registry);
  static mlir::PassPipelineRegistration<> regArithToLLVM(
      "convert-arith-to-llvm", "Convert Arith dialect to LLVM dialect",
      [](mlir::OpPassManager &pm) { pm.addPass(mlir::createArithToLLVMConversionPass()); });
  static mlir::PassPipelineRegistration<> regFuncToLLVM(
      "convert-func-to-llvm", "Convert Func dialect to LLVM dialect",
      [](mlir::OpPassManager &pm) { pm.addPass(mlir::createConvertFuncToLLVMPass()); });
  static mlir::PassPipelineRegistration<> regFinalizeMemRefToLLVM(
      "finalize-memref-to-llvm", "Finalize MemRef to LLVM conversion",
      [](mlir::OpPassManager &pm) { pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass()); });
  static mlir::PassPipelineRegistration<> regSCFToCF(
      "convert-scf-to-cf", "Convert SCF dialect to ControlFlow dialect",
      [](mlir::OpPassManager &pm) { pm.addPass(mlir::createSCFToControlFlowPass()); });
  static mlir::PassPipelineRegistration<> regReconcileCasts(
      "reconcile-unrealized-casts", "Reconcile unrealized conversion casts",
      [](mlir::OpPassManager &pm) { pm.addPass(mlir::createReconcileUnrealizedCastsPass()); });
  static mlir::PassPipelineRegistration<> regLinalgToLoops(
      "convert-linalg-to-loops", "Lower Linalg ops to SCF loops",
      [](mlir::OpPassManager &pm) { pm.addPass(mlir::createConvertLinalgToLoopsPass()); });
  mlir::npu::registerFuseEpiloguePass();
  mlir::npu::registerConvertF32ToF16Pass();
  mlir::npu::registerTileMatmulPass();
  mlir::npu::registerVectorizeMatmulPass();
  mlir::npu::registerPingPongDMAPipeliningPass();
  mlir::npu::registerLowerDMAToLLVMPass();
  mlir::npu::registerConvertToNPUDialectPass();
  mlir::npu::registerConvertNPUToLLVMPass();
  mlir::npu::registerLowerDepthwiseToVPUPass();
  mlir::npu::registerLowerPoolingToVPUPass();
  mlir::npu::registerGpuPadWorkgroupMemoryPass(); // <-- Add here
  mlir::npu::registerAssignEventsPass();
  mlir::npu::registerPipelineAttentionPass();
  mlir::npu::registerPipelineMLPPass();
  
  registerGPUMatmulPipeline();
  registerNPUMatmulPipeline();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "NPU & GPU Optimizer Driver\n", registry));
}
