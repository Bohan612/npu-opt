# `npu-opt` — Dual-Architecture MLIR Compiler for GPGPU & Custom NPU

![npu-opt castle and dragon banner](assets/castle-dragon-banner.png)

`npu-opt` is an out-of-tree MLIR compiler driver that lowers high-level `linalg` / `memref` matrix multiplication workloads—including PyTorch/Torch-MLIR models and fused epilogue operations such as bias addition and ReLU—into two parallel hardware execution models: a standard SIMT GPGPU backend and a custom spatial NPU backend.

Maintaining these pipelines side-by-side allows the GPGPU pipeline to serve as an executable golden reference for numerical correctness and structural verification, while the NPU pipeline maps the exact same frontend math to custom silicon memory hierarchies, fused epilogues, and systolic / vector execution units.

## Dual-Architecture Pipelines

1. **GPGPU Pipeline (`--gpu-matmul-pipeline`)**: Lowers `linalg.matmul` to `gpu.launch`, maps matrix tiles to AMDGPU workgroup shared memory (`addrspace(3)`), and translates through the ROCDL dialect directly into optimized AMDGPU LLVM IR.
2. **NPU Pipeline (`--npu-compile-pipeline`)**: Lowers `f32`/`f16` `linalg` workloads (including `linalg.matmul`, `linalg.transpose`, `linalg.fill`, and fused `linalg.generic` bias/ReLU epilogues) through F32-to-F16 precision conversion, 16x16x16 SRAM tiling and epilogue fusion, double-buffered ping-pong DMA scheduling, loop lowering for residual `linalg` ops, custom `npu` dialect lowering (`npu.vec_add`, `npu.vec_relu`, `npu.mma`, DMA ops), and LLVM IR intrinsics (`@npu_dma_load_2d`, `@npu_dma_wait`, `@npu_cube_mma`, `@npu_vec_add_c_harness`, `@npu_vec_relu_c_harness`, `@npu_dma_store_2d`).

## Step-by-Step Guide to Develop This Compiler

### 1. Define the Custom `npu` Dialect (`include/NPU/`, `lib/NPU/`)
* Define custom types (such as `!npu.token`) and operations (such as `npu.mma`, `npu.vec_add`, `npu.vec_relu`, and 2D DMA load/store/wait ops).
* Register the dialect and verify round-trip parsing and printing (`mlir-opt` parse -> print).

### 2. Convert Precision & Fuse Epilogues (`ConvertF32ToF16.cpp`, `FuseEpilogue.cpp`, `TileMatmul.cpp`, `ConvertMatmulToGPU.cpp`)
* **Precision Conversion (`ConvertF32ToF16Pass`)**: Converts `f32` `memref` allocations, globals, function signatures, and `linalg` compute ops to `f16` (`arith.truncf` / `arith.extf` cleanup) so Torch-MLIR and `f32` frontend graphs target native `f16` NPU hardware units.
* **GPU**: Map loops to grid/block coordinates and lower allocations to `memref.alloca` in `#gpu.address_space<workgroup>`.
* **NPU**: Explicitly partition `M`, `N`, and `K` loops into 16x16x16 SRAM tiles (with clamped boundary tiles via `affine.min` / `arith.minsi` for non-multiple shapes such as `250x250`) using `scf.for` and `memref.subview` over `memref` buffers, fusing bias addition and ReLU epilogues (`linalg.generic`) immediately after the `K` reduction loop before writing back.

### 3. Schedule Double-Buffered Ping-Pong DMA (`PingPongDMAPipelining.cpp`)
* Allocate double-buffered (`[2 x ...]`) SRAM buffers (`addrspace(1)`) for ping (`0`) and pong (`1`) slices.
* Issue asynchronous 2D DMA loads (`npu_dma_load_2d`) ahead of compute, overlapping next-tile DMA transfers with current-tile `npu_cube_mma` execution and synchronizing with `npu_dma_wait`.

### 4. Vectorize & Lower Residual Linalg / Compute Tiles (`VectorizeMatmul.cpp`, `LowerLinalgFillTranspose.cpp`, `ConvertToNPUDialect.cpp`)
* **Residual Linalg Lowering (`LowerLinalgFillTransposePass`)**: Lowers standalone `linalg.fill` and `linalg.transpose` operations (such as Torch-MLIR weight transposes and output zero-initializations) into explicit `scf.for` + `memref.load`/`memref.store` loops prior to dialect conversion so no unlowered `linalg` ops or `builtin.unrealized_conversion_cast` descriptors survive into LLVM IR.
* Lower `linalg.generic` bias additions (`arith.addf` over 2 DPS inputs) and ReLU activations directly into `npu.vec_add` and `npu.vec_relu` on tiled `memref` subviews.
* Vectorize eligible compute tile loops into `16x16` vector operations (`vector.transfer_read`, `vector.contract` / `vector.reduction`, and `vector.transfer_write`), keeping `vector.contract` intact when `lowerContract = false` or lowering outer products when `lowerContract = true`.
* Convert async DMA starts/waits and `vector.contract` ops into `npu` dialect ops with `!npu.token` synchronization.

### 5. Lower to Standard & Custom LLVM IR (`ConvertNPUToLLVM.cpp`, `LowerDMAToLLVM.cpp`, `tools/npu-opt.cpp`)
* **GPU Pipeline**: Outlines GPU kernels, maps `gpu` ops to `rocdl`, and translates to standard LLVM IR.
* **NPU Pipeline**: Expand strided subviews (`ExpandStridedMetadata`), lower affine expressions (`LowerAffine`), convert 2D vector transfers via SCF (`ConvertVectorToSCF`), lower SCF/Vector/Arith/Func/CF to LLVM, and lower `npu` ops to external LLVM calls (`@npu_dma_load_2d`, `@npu_dma_wait`, `@npu_cube_mma`, `@npu_vec_add_c_harness`, `@npu_vec_relu_c_harness`, `@npu_dma_store_2d`) using `16 x vector<16xf16>` tile buffers (`@__mma_A`, `@__mma_B`, `@__mma_C`, `@__mma_Out`).
* Run `ReconcileUnrealizedCastsPass` at the end of the pipeline so zero `builtin.unrealized_conversion_cast` ops remain.

### 6. Build, Simulate, and Verify with `FileCheck` (`test/npu-opt/`)
* Configure and build out-of-tree against LLVM/MLIR using CMake and Ninja.
* Translate lowered LLVM-dialect MLIR via `mlir-translate --mlir-to-llvmir` and `llc -O3 -filetype=obj` into a `.o` object file, then link against a C simulator harness (`main.c`) implementing the NPU DMA, Cube MMA, and Vector runtime hooks.
* Run `ninja check-npu-opt` (`llvm-lit` + `FileCheck`) to verify dialect round-trips, individual passes (`--npu-lower-linalg-fill-transpose`, `--convert-to-npu`, etc.), and end-to-end pipelines on both aligned (`128x128`) and unaligned (`250x250`) workloads.

## Build, Simulate & Run Tests

~~~bash
mkdir -p build && cd build
cmake -G Ninja .. \
  -DMLIR_DIR=/path/to/llvm-project/build/lib/cmake/mlir \
  -DLLVM_DIR=/path/to/llvm-project/build/lib/cmake/llvm
ninja
ninja check-npu-opt

# Run the GPGPU Reference Pipeline
./tools/npu-opt ../test/npu-opt/matmul_128_gpu.mlir --gpu-matmul-pipeline

# Run the Custom NPU Pipeline (Torch-MLIR / F32->F16 + Fused Bias/ReLU + Ping-Pong DMA)
./tools/npu-opt --npu-compile-pipeline /tmp/torch_memref.mlir > compiled.mlir
/path/to/llvm-project/build/bin/mlir-translate --mlir-to-llvmir compiled.mlir > compiled.ll
/path/to/llvm-project/build/bin/llc -O3 -filetype=obj compiled.ll -o matmul_npu.o

# Link with your C-simulator harness and execute
gcc main.c matmul_npu.o -o npu_simulator
./npu_simulator
~~~

## Conv2D (`conv_graph`) Simulated NPU Roofline

End-to-end lowering of `conv_only.mlir` (`im2col` + `linalg.matmul` -> ping-pong DMA + Cube MMA) benchmarked against `npu_baremetal_harness.c` via `bench_conv_mfu.c`:

| DMA Bandwidth (`B/cycle`) | `total_cycles` | `dma_wait_stalls` | Cube Active (`cycles`) | Simulated MFU |
| :--- | :---: | :---: | :---: | :---: |
| **64** (baseline) | 96 | 87 (90.6%) | 9 | **9.37%** |
| **256** (4x) | 30 | 21 (70.0%) | 9 | **30.00%** |
| **512** (8x) | 24 | 15 (62.5%) | 9 | **37.50%** |

Reproduce:
```bash
./build/tools/npu-opt /tmp/conv_only.mlir --npu-compile-pipeline \
  | mlir-translate --mlir-to-llvmir \
  | llc -filetype=obj -O2 -relocation-model=pic -o conv_kernel.o
gcc -O2 -DNPU_PEAK_DMA_BYTES_PER_CYC=64 bench_conv_mfu.c npu_baremetal_harness.c conv_kernel.o kernel.o -o npu_conv_bench && ./npu_conv_bench
```
