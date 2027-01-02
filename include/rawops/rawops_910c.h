// Public C-ABI header for rawops (Huawei Ascend 910C backend)
// Zero PyTorch, zero torch_npu, zero aclnn, zero C++ STL ABI coupling.

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_910C_ABI_VERSION 5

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

// ABI v5: Zero-SyncAll pure separate AIV_ONLY + AIC_ONLY W8A8 MoE engine on Ascend 910C.
// Eliminates all 10-11 cross-core SyncAll barriers and MIX scheduling tax.
// Directly consumes pack_cube_w8a8_nz weights (w13_nz, w2_nz) and writes local BF16 out [T, H]
// including optional fused (+ shared_partial * shared_gate).
// Scratch requirements (both decode and prefill paths):
//   num_act [8] int32, slot_eid [2 * max_slots] int32, slot_cnt [max_slots] int32,
//   slot_xsc [max_slots * 16] f32, tok_map [T, 16] int32, max_slots >= 256, (max_slots & 7) == 0.
// Supported decode/verify regime (fast path, untouched):
//   1 <= T <= 128, 1 <= top_k <= 16, T * top_k <= 1024, 1 <= E_loc <= 128,
//   H % 256 == 0 (H <= 4096), I % 128 == 0, (2*I) % 256 == 0, I <= 1024.
// Supported large-T prefill regime (when RAWOPS_CAP_MOE_W8A8_PREFILL is reported, T > 128 or T * top_k > 1024):
//   1 <= T <= 2048, 256 <= max_slots <= 2048,
//   max_slots >= min(T * top_k, E_loc + (T * top_k - 1) / 16).
//   max_aic >= 0 (0 defaults to target build's AIC core count, values above it are clamped;
//   query rawops_get_info().aic_cores, e.g. 24 on 910C / 20 on 910B3/B4); Stage 1 AIV capacity
//   (decode path) requires (2 * cap * 8) >= min(256, min(T * top_k, E_loc + (T * top_k - 1) / 16)).
//   When has_shared != 0, both shared_partial and shared_gate must be non-null.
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

// ABI v5: Zero-SyncAll pure separate AIV_ONLY + AIC_ONLY W4A8 bit-split Cube MoE engine
// on Ascend 910C & 910B4. Packs 8 tokens per 16-row INT4 Cube slot (rows 0..7=hi_s4, 8..15=lo_s4).
// Supports both scale_planes=1 (online symmetric W4A8, qmax=119, shift=0) and scale_planes=2
// (ModelSlim W4A8 with scale_bias=8*scale*sum(W), qmax=127, shift=8), optional clamped SwiGLU
// (swiglu_limit > 0), and optional fused shared expert (has_shared != 0).
// Constraints:
//   1 <= T <= 128, 1 <= top_k <= 16, 1 <= E_loc <= 128,
//   H % 256 == 0 (H <= 5120), I % 256 == 0 (I <= 2560), scale_planes in {1, 2},
//   256 <= max_slots <= 1024, (max_slots & 7) == 0,
//   max_slots >= min(T * top_k, E_loc + (T * top_k - 1) / 8),
//   max_aic >= 0 (0 defaults to target build AIC count, clamped to it).
int32_t rawops_910c_moe_w4a8(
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
    int32_t scale_planes,
    int32_t has_shared,
    float swiglu_limit,
    int32_t max_aic,
    void* stream);

// Standalone Cube-accelerated MIX_AIC_1_2 Qwen4 kernels (GDN prefill, QSA Block-4 Indexer
// scoring, QSA Paged GQA & Sparse Attention) exported via rawops_910c_q4_cube_static
// (ABI v5 extension) for zero-conflict embedding into external runtimes.
//
// Common caller contract:
//   - ws must be 64-byte aligned device memory.
//   - effective_cap = (max_aic > 0 && max_aic <= build_aic) ? max_aic : build_aic
//     (where build_aic is 24 on 910C and 20 on 910B3/B4; max_aic == 0 uses build_aic).
//     Safe workspace upper bound across all 3 ops is effective_cap * 384 KiB
//     (9 MiB on 910C, 7.5 MiB on 910B4).
//   - Returns 0 on success, -1 on invalid arguments or launch error, -2 if ws_bytes is
//     smaller than grid * per_aic_ws (384 KiB GDN / 128 KiB Indexer / 192 KiB QSA).
//
// 1) GDN chunkwise WY prefill:
//   - Updates FP32 ssm_states in-place and writes BF16 y_raw [num_rows, n_v, 128].
//   - Caller runs its own gated RMSNorm epilogue on y_raw -> out_bf16.
int32_t rawops_910c_gdn_prefill_cube(
    const void* qkv_conv,
    const void* qkvzba,
    void* ssm_states,
    const void* a_log,
    const void* dt_bias,
    void* y_raw,
    const void* qsl_i32,
    const void* req_slots_i32,
    const void* positions_i32,
    void* ws,
    uint64_t ws_bytes,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    int32_t max_aic,
    void* stream);

// 2) QSA Block-4 sparse indexer scoring:
//   - Writes FP32 scores_f32 [num_rows, max_blks] (masked blocks = -1e30f).
//   - Does NOT perform top-k selection; caller runs its own top-k kernel on scores_f32.
int32_t rawops_910c_qsa_idx_score_cube(
    const void* idx_q,
    const void* idx_k_comp,
    const void* block_table_i32,
    const void* positions_i32,
    const void* tok_to_seq_i32,
    void* scores_f32,
    void* ws,
    uint64_t ws_bytes,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_blks,
    int32_t group_q,
    int32_t max_aic,
    void* stream);

// 3) QSA Paged GQA & Block-4 Sparse Attention (head_dim = 256):
//   - num_splits == 1: writes final gated BF16 out_bf16 [num_rows, Hq, 256] directly
//     (part_o_f32/part_m_f32/part_l_f32 may be NULL).
//   - num_splits > 1: writes split partials only:
//       part_o_f32 [num_rows, num_splits, Hq, 256],
//       part_m_f32 [num_rows, num_splits, Hq],
//       part_l_f32 [num_rows, num_splits, Hq];
//     caller must invoke its own split-K reduce + sigmoid gate epilogue -> out_bf16.
int32_t rawops_910c_qsa_paged_gqa_cube(
    const void* q,
    const void* gate,
    const void* k_cache,
    const void* v_cache,
    const void* block_table_i32,
    const void* positions_i32,
    const void* tok_to_seq_i32,
    const void* sparse_blks_i32,
    void* part_o_f32,
    void* part_m_f32,
    void* part_l_f32,
    void* out_bf16,
    void* ws,
    uint64_t ws_bytes,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t num_splits,
    int32_t group_q,
    float sm_scale,
    int32_t max_aic,
    void* stream);
#ifdef __cplusplus
}
#endif
