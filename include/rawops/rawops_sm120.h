// Public C-ABI header for rawops (NVIDIA Blackwell SM120 / sm_120a backend).
// Zero PyTorch, zero Python, zero Triton, zero CUTLASS, zero CUDA headers required by callers.
// All pointers (a, b, c, ws, a_sf, b_sf) are CUDA device pointers; `stream` is a CUstream (or NULL for default).

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_SM120_ABI_VERSION 1

// Flags for rawops_sm120_*_ex and rawops_sm120_*_workspace_bytes:
//   STRICT_WS   : if explicit ws != NULL has ws_bytes < needed, return -2 instead of
//                 falling back to a zero-workspace non-SplitK kernel where available.
//   DISABLE_TMA : disable TMA (cp.async.bulk.tensor) prefill kernels and use cp.async MMA fallback.
// Unknown flag bits are rejected (workspace query returns 0, _ex returns -1).
#define RAWOPS_SM120_FLAG_NONE        0u
#define RAWOPS_SM120_FLAG_STRICT_WS   (1u << 0)
#define RAWOPS_SM120_FLAG_DISABLE_TMA (1u << 1)
#define RAWOPS_SM120_FLAG_VALID_MASK  (RAWOPS_SM120_FLAG_STRICT_WS | RAWOPS_SM120_FLAG_DISABLE_TMA)

int32_t rawops_sm120_abi_version(void);

// Optional override to load kernels from an explicit .cubin path instead of the embedded sm_120a image
// (or RAWOPS_SM120_CUBIN_PATH environment variable). Returns 0 on success, -1 on error.
int32_t rawops_sm120_load_cubin(const char* cubin_path);

// Query recommended 512B-aligned Split-K workspace bytes for BF16 GEMM (0 when no workspace is needed
// or when (M, N, K, flags) is invalid/unsupported).
size_t rawops_sm120_bf16_gemm_workspace_bytes(
    int32_t M,
    int32_t N,
    int32_t K,
    uint32_t flags);

// Row-major BF16 GEMM: C[M, N] = A[M, K] @ B[N, K]^T (FP32 accumulation, BF16 output).
// Requires: M > 0, N > 0, K > 0, (N % 2) == 0, (K % 8) == 0, A & B 16B-aligned, C 4B-aligned.
// Uses thread-safe per-(device, context, stream) internal scratchpad when Split-K is selected.
// Returns 0 on success, -1 on invalid args / CUDA launch failure.
int32_t rawops_sm120_bf16_gemm(
    const void* a,
    const void* b,
    void* c,
    int32_t M,
    int32_t N,
    int32_t K,
    void* stream);

// Extended BF16 GEMM with explicit caller workspace and flags.
//   - ws == NULL : uses thread-safe per-(device, context, stream) scratch lease.
//   - ws != NULL : caller owns exclusive stream/thread lifetime; must be 8B-aligned.
// Returns 0 on success, -1 on invalid args / unknown flags / CUDA error, -2 on insufficient ws_bytes.
int32_t rawops_sm120_bf16_gemm_ex(
    const void* a,
    const void* b,
    void* c,
    void* ws,
    size_t ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    uint32_t flags,
    void* stream);

// OCP MXFP8 (E4M3FN + block-32 UE8M0) row-wise quantization from BF16.
// Quantizes src_bf16[rows, K] into dst_e4m3[rows, K] (uint8_t) and dst_sf_ue8m0[rows, K/32] (uint8_t).
// Requires: rows > 0, K > 0, (K % 32) == 0.
int32_t rawops_sm120_mxfp8_quantize_bf16(
    const void* src_bf16,
    void* dst_e4m3,
    void* dst_sf_ue8m0,
    int32_t rows,
    int32_t K,
    void* stream);

// Query recommended 512B-aligned Split-K workspace bytes for MXFP8 GEMM.
size_t rawops_sm120_mxfp8_gemm_workspace_bytes(
    int32_t M,
    int32_t N,
    int32_t K,
    uint32_t flags);

// Row-major OCP MXFP8 GEMM: C[M, N] (BF16) = dequant(A, SFA) @ dequant(B, SFB)^T (FP32 acc).
//   a_e4m3     : [M, K] uint8_t (16B-aligned)
//   a_sf_ue8m0 : [M, K/32] uint8_t (4B-aligned)
//   b_e4m3     : [N, K] uint8_t (16B-aligned)
//   b_sf_ue8m0 : [N, K/32] uint8_t (4B-aligned)
//   c_bf16     : [M, N] bfloat16 (4B-aligned)
// Requires: M > 0, N > 0, K > 0, (N % 16) == 0, (K % 128) == 0.
int32_t rawops_sm120_mxfp8_gemm(
    const void* a_e4m3,
    const void* a_sf_ue8m0,
    const void* b_e4m3,
    const void* b_sf_ue8m0,
    void* c_bf16,
    int32_t M,
    int32_t N,
    int32_t K,
    void* stream);

int32_t rawops_sm120_mxfp8_gemm_ex(
    const void* a_e4m3,
    const void* a_sf_ue8m0,
    const void* b_e4m3,
    const void* b_sf_ue8m0,
    void* c_bf16,
    void* ws,
    size_t ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    uint32_t flags,
    void* stream);

// Synchronize stream and release cached internal scratchpad for a stream (or all streams on the
// current device/context) before destroying streams or resetting CUDA contexts.
int32_t rawops_sm120_release_stream_scratch(void* stream);
int32_t rawops_sm120_release_device_scratch(void);

#ifdef __cplusplus
}
#endif
