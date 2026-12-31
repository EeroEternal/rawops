# Ascend 910C (`Ascend910_9392`) Pure C++ BF16 GEMM Benchmark

Zero-PyTorch / Zero-`torch_npu` / Zero-Python benchmark on **Huawei Ascend 910C (24 AIC + 48 AIV cores/die)** comparing:
1. **XEngine current 910C BF16 GEMM** ([src/baseline_cube_gemm.cpp](src/baseline_cube_gemm.cpp), verbatim `dsv41_cube_bf16_gemm`: `128×128×64`, row-major grid)
2. **Huawei CANN 9.3.0 official `aclnnMm`** (`libopapi.so`)
3. **Our NEW Ascend C operators** ([src/new_cube_gemm.cpp](src/new_cube_gemm.cpp)):
   - `NEW Cube 64x96x128 (22/24)`: wave-matched `TN=96` (`ceil(2048/96) = 22` tiles in 1 wave → 22/24 AICs active vs 16/24 in baseline) + `baseK=128` + `enableSetBias=false`
   - `NEW Cube 128x128x128 Swz`: `baseK=128` + L2 Swizzle + hoisted `SetOrgShape`
   - `NEW Cube 128x256 L0C Swz`: full 128 KB L0C (`baseM=128, baseN=256, baseK=64`) + L2 Swizzle + `enableSetBias=false`

## Measured Results on Ascend 910C Die 0 (`Ascend910_9392`)

Shape: `C[M, 2048] = A[M, 5120] @ B[2048, 5120]^T` (BF16 in/out, FP32 acc, 128 MiB L2 flush before every timed run, median over 15–30 iterations). All Cube kernels match `cos_sim = 1.000000, max_abs = 0.0000` (bit-exact vs baseline!).

| `M` | XEngine 910C (`128×128×64`) | CANN `aclnnMm` (Official) | **NEW Best Op (Ours)** | Speedup vs XEngine | vs `aclnnMm` |
| ---: | ---: | ---: | :--- | ---: | ---: |
| **1** | `27.38 µs` (`767 GB/s`) | `17.28 µs` (`1215 GB/s`) | **`16.26 µs` (`1291 GB/s`)** (`64×96×128`) | **`1.68×`** | **`1.06×` (faster!)** |
| **6** | `27.44 µs` (`767 GB/s`) | `17.16 µs` (`1227 GB/s`) | **`16.30 µs` (`1292 GB/s`)** (`64×96×128`) | **`1.68×`** | **`1.05×` (faster!)** |
| **16** | `28.22 µs` (`751 GB/s`) | `12.38 µs` (`1713 GB/s`) | **`16.40 µs` (`1293 GB/s`)** (`64×96×128`) | **`1.72×`** | `0.75×` |
| **48** | `30.28 µs` (`33.2 TF`) | `14.16 µs` (`71.1 TF`) | **`18.36 µs` (`54.8 TF`)** (`64×96×128`) | **`1.65×`** | `0.77×` |
| **192** | `62.90 µs` (`64.0 TF`) | `28.14 µs` (`143.1 TF`) | **`40.32 µs` (`99.9 TF`)** (`128×256 L0C`) | **`1.56×`** | `0.70×` |
| **1024** | `174.72 µs` (`122.9 TF`) | `76.16 µs` (`282.0 TF`) | **`111.28 µs` (`193.0 TF`)** (`128×256 L0C`) | **`1.57×`** | `0.68×` |
| **4096** | `596.14 µs` (`144.1 TF`) | `255.00 µs` (`336.9 TF`) | **`394.96 µs` (`217.5 TF`)** (`128×256 L0C`) | **`1.51×`** | `0.65×` |

*(We also tested a 48-AIV pure Vector GEMV kernel at `M=1`: `33.18 µs`, slower than Cube `16.26 µs` because 910C AIC Cube's MTE2→L1 DMA path achieves much higher sustained HBM bandwidth than AIV Vector Cast+ReduceSum.)*

## Key Engineering Findings

1. **Immediate `1.51×–1.72×` win over XEngine's existing 910C BF16 GEMM**:
   - At `M=1..48`, XEngine's fixed `TN=128` produces only 16 tiles at `N=2048` (leaving 8 of 24 AICores idle). Switching to wave-matched **`TN=96, baseK=128`** lights up 22/24 AICs in 1 wave → **`1.65×–1.72×` faster**, even beating `aclnnMm` at `M=1, 6`!
   - At `M=192..4096`, switching to **`128×256` full 128 KB L0C + L2 Swizzle + `enableSetBias=false` + hoisted `SetOrgShape`** jumps throughput from `144.1 TFLOPS` → **`217.5 TFLOPS` (`1.51×–1.57×`)**.
2. **Why `aclnnMm` still reaches `336.9 TFLOPS` at `M=4096` (and how to close the last 1.55×)**:
   - High-level `AscendC::Matmul` (`CONFIG_MDL` + `IterateAll` + `mm.End()`) drains the Cube pipeline between every tile and does not keep asynchronous L1/L0 ping-pong across tiles.
   - To match/exceed `336.9 TFLOPS` (and `12.38 µs` at `M=16`), the next step is **low-level Ascend C (`DataCopyPad` GM→L1 + `LoadData` L1→L0A/L0B + `Mmad` + `Fixpipe` with explicit `MTE2`/`MTE1`/`M`/`FIX` ping-pong flags, or Catlass)** + Split-K for `M=16..48`.
