// Lightweight standalone C-ABI wrapper for rawops Cube-accelerated MIX_AIC_1_2 Qwen4 kernels
// (raw_cube_gdn.cpp, raw_cube_idx.cpp, raw_cube_qsa.cpp).
//
// Designed for embedding into external C++ runtimes (such as libxengine_ascend_ops.so)
// with ZERO symbol overlap against XEngine's own AIV epilogue/reduce/topk kernels.

#include "rawops/rawops_910c.h"
#include "acl/acl.h"

#include <climits>
#include <cstdint>

#include "aclrtlaunch_raw_910c_mix_gdn_prefill.h"
#include "aclrtlaunch_raw_910c_mix_qsa_idx_score.h"
#include "aclrtlaunch_raw_910c_mix_qsa_paged_gqa.h"

namespace {

#ifndef RAWOPS_BUILD_AIC_CORES
#define RAWOPS_BUILD_AIC_CORES 24
#endif

constexpr int32_t kQ4CubeDefaultAic = RAWOPS_BUILD_AIC_CORES;

inline void* q4c_mut(const void* p) { return const_cast<void*>(p); }

}  // namespace

extern "C" {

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
    void* stream)
{
    if (num_seqs < 0 || num_seqs > (INT32_MAX - 16)) return -1;
    if (n_k <= 0 || n_v <= 0 || n_v > 32 || n_k > n_v || (n_v % n_k) != 0) return -1;
    if (conv_dim < (2 * n_k + n_v) * 128 || conv_dim > 1048576 || (conv_dim & 15) != 0) return -1;
    if (proj_dim < conv_dim + n_v * 128 + 2 * n_v || proj_dim > (INT32_MAX / 2) || (proj_dim & 15) != 0) return -1;
    if (max_aic < 0) return -1;
    if (num_seqs == 0) return 0;
    if (!qkv_conv || !qkvzba || !ssm_states || !a_log || !dt_bias ||
        !y_raw || !qsl_i32 || !req_slots_i32 || !positions_i32 || !ws) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(ws) & 63u) != 0u) return -1;

    const int64_t total_tasks = static_cast<int64_t>(num_seqs) * static_cast<int64_t>(n_v);
    if (total_tasks > INT32_MAX) return -1;
    const int32_t cap = (max_aic > 0 && max_aic <= kQ4CubeDefaultAic) ? max_aic : kQ4CubeDefaultAic;
    const uint32_t grid = static_cast<uint32_t>(total_tasks < cap ? total_tasks : cap);
    const uint64_t needed_ws = static_cast<uint64_t>(grid) * 384ull * 1024ull;
    if (ws_bytes < needed_ws) return -2;

    aclError err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_mix_gdn_prefill)(
        grid, reinterpret_cast<aclrtStream>(stream),
        q4c_mut(qkv_conv), q4c_mut(qkvzba), ssm_states,
        q4c_mut(a_log), q4c_mut(dt_bias), y_raw,
        q4c_mut(qsl_i32), q4c_mut(req_slots_i32), q4c_mut(positions_i32), ws,
        num_seqs, n_k, n_v, conv_dim, proj_dim));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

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
    void* stream)
{
    if (num_rows < 0 || num_rows > (INT32_MAX - 48)) return -1;
    if (max_pages <= 0 || max_pages > (INT32_MAX / 4)) return -1;
    if (max_blks <= 0 || max_blks > (INT32_MAX - 511)) return -1;
    if (max_aic < 0) return -1;
    if (num_rows == 0) return 0;
    if (!idx_q || !idx_k_comp || !block_table_i32 || !positions_i32 ||
        !tok_to_seq_i32 || !scores_f32 || !ws) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(ws) & 63u) != 0u) return -1;

    const int32_t q_group = (group_q != 0) ? 16 : 1;
    const int64_t n_chunks = (static_cast<int64_t>(num_rows) + q_group - 1) / q_group;
    const int32_t n_tiles = (max_blks + 127) / 128;
    const int32_t cap = (max_aic > 0 && max_aic <= kQ4CubeDefaultAic) ? max_aic : kQ4CubeDefaultAic;
    int32_t tile_splits = 1;
    if (n_chunks < cap) {
        tile_splits = static_cast<int32_t>((cap + n_chunks - 1) / n_chunks);
    } else if (n_chunks < 2 * cap && n_tiles >= 2) {
        tile_splits = 2;
    }
    if (tile_splits > n_tiles) tile_splits = n_tiles;
    if (tile_splits < 1) tile_splits = 1;

    const int64_t total_tasks = n_chunks * static_cast<int64_t>(tile_splits);
    if (total_tasks > INT32_MAX) return -1;
    const uint32_t grid = static_cast<uint32_t>(total_tasks < cap ? total_tasks : cap);
    const uint64_t needed_ws = static_cast<uint64_t>(grid) * 128ull * 1024ull;
    if (ws_bytes < needed_ws) return -2;

    aclError err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_mix_qsa_idx_score)(
        grid, reinterpret_cast<aclrtStream>(stream),
        q4c_mut(idx_q), q4c_mut(idx_k_comp), q4c_mut(block_table_i32),
        q4c_mut(positions_i32), q4c_mut(tok_to_seq_i32), scores_f32, ws,
        num_rows, max_pages, max_blks, q_group, tile_splits));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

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
    void* stream)
{
    if (num_rows < 0 || num_rows > (INT32_MAX - 16) || Hq <= 0 || Hq > 16) return -1;
    if (max_pages <= 0 || max_pages > (INT32_MAX / 16)) return -1;
    if (num_splits <= 0 || num_splits > 64) return -1;
    if (max_aic < 0) return -1;
    if (max_sparse_blks < 0 || max_sparse_blks > (INT32_MAX - 128) ||
        (max_sparse_blks > 0 && !sparse_blks_i32)) {
        return -1;
    }
    if (num_rows == 0) return 0;
    if (!q || !k_cache || !v_cache || !block_table_i32 || !positions_i32 || !tok_to_seq_i32 || !ws) {
        return -1;
    }
    if (num_splits == 1 && (!gate || !out_bf16)) return -1;
    if (num_splits > 1 && (!part_o_f32 || !part_m_f32 || !part_l_f32)) return -1;
    if ((reinterpret_cast<uintptr_t>(ws) & 63u) != 0u) return -1;

    const bool is_sparse = (sparse_blks_i32 != nullptr && max_sparse_blks > 0);
    const bool use_gq = (group_q != 0) && !is_sparse && num_splits == 1 && Hq <= 8;
    const int32_t q_group = use_gq ? (16 / Hq) : 1;
    const int64_t n_chunks = (static_cast<int64_t>(num_rows) + q_group - 1) / q_group;
    const int64_t total_tasks = n_chunks * static_cast<int64_t>(num_splits);
    if (total_tasks > INT32_MAX) return -1;
    const int32_t cap = (max_aic > 0 && max_aic <= kQ4CubeDefaultAic) ? max_aic : kQ4CubeDefaultAic;
    const uint32_t grid = static_cast<uint32_t>(total_tasks < cap ? total_tasks : cap);
    const uint64_t needed_ws = static_cast<uint64_t>(grid) * 192ull * 1024ull;
    if (ws_bytes < needed_ws) return -2;

    aclError err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_mix_qsa_paged_gqa)(
        grid, reinterpret_cast<aclrtStream>(stream),
        q4c_mut(q), q4c_mut(gate), q4c_mut(k_cache), q4c_mut(v_cache),
        q4c_mut(block_table_i32), q4c_mut(positions_i32), q4c_mut(tok_to_seq_i32),
        q4c_mut(sparse_blks_i32),
        part_o_f32, part_m_f32, part_l_f32, out_bf16, ws,
        num_rows, Hq, max_pages, max_sparse_blks, num_splits, q_group, sm_scale));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

}  // extern "C"
