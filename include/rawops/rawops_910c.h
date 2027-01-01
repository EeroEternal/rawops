// Public C-ABI header for rawops (Huawei Ascend 910C backend)
// Zero PyTorch, zero torch_npu, zero aclnn, zero C++ STL ABI coupling.

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_910C_ABI_VERSION 4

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

// ABI v3: Fused 2-way Split-K FRACTAL_NZ (trans_b=1) BF16 GEMM + HyperConnection Down Activation
//   low_out [M, hc_low] = bf16(silu(0.25 * bf16(A @ B^T)[:, :hc_low]))
//   inj_out [M, 4]      = bf16(2.0 * sigmoid(0.25 * bf16(A @ B^T)[:, hc_low:hc_low+4])) (optional)
// Requires: 1 <= M <= 48, N <= 384, (N & 31) == 0, (K & 31) == 0, K >= 64, (hc_low & 15) == 0.
// Optional scratch `ws` (>= 2 * M * N * 4 bytes); if nullptr, uses lazy per-device 2 MiB scratchpad.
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

// ABI v4: Zero-SyncAll pure separate AIV_ONLY + AIC_ONLY W8A8 MoE engine on Ascend 910C.
// Eliminates all 10-11 cross-core SyncAll barriers and MIX scheduling tax.
// Directly consumes pack_cube_w8a8_nz weights (w13_nz, w2_nz) and writes local BF16 out [T, H]
// including optional fused (+ shared_partial * shared_gate).
// Supported decode/verify regime:
//   1 <= T <= 128, 1 <= top_k <= 16, 1 <= E_loc <= 128,
//   H % 256 == 0 (H <= 4096), I % 128 == 0, (2*I) % 256 == 0, I <= 1024, max_slots >= 256.
int32_t rawops_910c_moe_w8a8(
    const void* x,
    const void* topk_ids,
    const void* topk_w,
    const void* shared_partial,
    const void* shared_gate,
    const void* w13_nz,
    const void* w13_sc,
    const void* w2_nz,
    const void* w2_sc,
    void* num_act,
    void* slot_eid,
    void* slot_cnt,
    void* slot_xsc,
    void* tok_map,
    void* a13_zz,
    void* c13_i32,
    void* a2_zz,
    void* a2_sc,
    void* c2_i32,
    void* out,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t has_shared,
    int32_t max_aic,
    void* stream);

#ifdef __cplusplus
}
#endif
