// Public C-ABI header for rawops (Huawei Ascend 910C backend)
// Zero PyTorch, zero torch_npu, zero aclnn, zero C++ STL ABI coupling.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_910C_ABI_VERSION 4

// Flags for rawops_910c_hc_down_act_bf16_ex and rawops_910c_hc_down_act_workspace_bytes:
//   B_NT          : b_nz is FRACTAL_NZ trans_b=0 [N/16, K/16, 16, 16] (contiguous K-bursts)
//   DYNAMIC_SPLIT : opt-in dynamic Split-K > 2 for N >= 256 to saturate AIC cores (e.g.
//                   N=256 -> BN=32xsplit=3, N=288 -> BN=48xsplit=4); N < 256 stays at split=2
//                   because smaller N is launch-shadowed on 910C. Note: FP32 K-accumulation
//                   order differs from split=2; omit this flag for strict split=2 bit-exact parity.
//   STRICT_WS     : if explicit ws != nullptr has ws_bytes < needed, return -2 instead of
//                   falling back to split=2.
// Unknown flag bits are rejected (workspace query returns 0, _ex returns -1).
#define RAWOPS_910C_HC_DOWN_FLAG_NONE          0u
#define RAWOPS_910C_HC_DOWN_FLAG_B_NT          (1u << 0)
#define RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT (1u << 1)
#define RAWOPS_910C_HC_DOWN_FLAG_STRICT_WS     (1u << 2)
#define RAWOPS_910C_HC_DOWN_FLAG_VALID_MASK    (RAWOPS_910C_HC_DOWN_FLAG_B_NT | RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT | RAWOPS_910C_HC_DOWN_FLAG_STRICT_WS)

int32_t rawops_910c_abi_version(void);

// Auto-dispatched RAW 4-stage ping-pong BF16 GEMM on Ascend 910C (Ascend910_9392).
// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T (trans_b!=0) or A[M, K] @ B[K, N] (trans_b==0).
// Weight B is in standard row-major ND format.
int32_t rawops_910c_bf16_gemm(
    const void* a,
    const void* b,
    void* c,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t out_f32,
    int32_t max_aic,
    void* stream);

// Extended version with b_is_nz flag:
//   b_is_nz == 0: B is standard ND format
//   b_is_nz != 0: B is Ascend FRACTAL_NZ (format=29) -> direct GM NZ -> L1 NZ DataCopy (zero ND2NZ!)
int32_t rawops_910c_bf16_gemm_ex(
    const void* a,
    const void* b,
    void* c,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t b_is_nz,
    int32_t out_f32,
    int32_t max_aic,
    void* stream);

// ABI v3 (preserved): Fused 2-way Split-K FRACTAL_NZ (trans_b=1) BF16 GEMM + HC Down Activation
//   low_out [M, hc_low] = bf16(silu(0.25 * bf16(A @ B^T)[:, :hc_low]))
//   inj_out [M, 4]      = bf16(2.0 * sigmoid(0.25 * bf16(A @ B^T)[:, hc_low:hc_low+4])) (optional)
// Requires: 1 <= M <= 48, N <= 384, (N & 31) == 0, (K & 31) == 0, K >= 64, (hc_low & 15) == 0.
// Optional scratch `ws` (>= 2 * M * N * 4 bytes, must be exclusive per concurrent stream);
// if nullptr, uses thread-safe per-(device, context, stream) scratchpad cache.
int32_t rawops_910c_hc_down_act_bf16(
    const void* a,
    const void* b_nz_t,
    void* low_out,
    void* inj_out,
    void* ws,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t hc_low,
    int32_t max_aic,
    void* stream);

// ABI v4: Query recommended workspace bytes (512B-aligned) for rawops_910c_hc_down_act_bf16_ex.
// Note: rawops_910c_hc_down_act_bf16_ex accepts any explicit ws_bytes >= raw n_splits*M*N*4
// (for ABI v3 compatibility); allocating the returned 512B-aligned recommendation is preferred.
// Returns 0 if (M, N, K, max_aic, flags) is invalid/unsupported (including unknown flag bits).
size_t rawops_910c_hc_down_act_workspace_bytes(
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t max_aic,
    uint32_t flags);

// ABI v4: Extended HC Down Activation with explicit ws_bytes validation, trans_b=0 NZ support,
// and opt-in dynamic Split-K (RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT).
//   - If ws != nullptr: caller owns exclusive stream/thread lifetime (must externally synchronize
//     concurrent launches sharing `ws`). If ws_bytes < raw needed (n_splits*M*N*4), falls back
//     to split=2 when ws_bytes >= 2*M*N*4 and STRICT_WS is unset, otherwise returns -2.
//   - If ws == nullptr: uses thread-safe per-(device, context, stream) internal scratch cache with
//     a per-entry submission lease spanning scratch lookup/growth through both Cube and AIV launches
//     (serializing same-stream host callers and release_*_scratch calls without blocking other streams).
// Returns 0 on success, -1 on invalid args/unknown flags/launch or ACL failure, -2 on insufficient explicit ws_bytes.
int32_t rawops_910c_hc_down_act_bf16_ex(
    const void* a,
    const void* b_nz,
    void* low_out,
    void* inj_out,
    void* ws,
    size_t ws_bytes,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t hc_low,
    int32_t max_aic,
    uint32_t flags,
    void* stream);

// ABI v4: Wait for any in-flight internal-scratch submission on the stream, synchronize the stream,
// and release cached internal scratchpad for a stream (or all streams on the current device/context)
// before destroying streams or resetting ACL contexts. If synchronization or free fails, the entry
// is retained intact so callers may retry, and -1 is returned.
int32_t rawops_910c_release_stream_scratch(void* stream);
int32_t rawops_910c_release_device_scratch(void);

#ifdef __cplusplus
}
#endif
