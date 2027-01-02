// Pure C-ABI v6 dispatcher for Native Zero-PyTorch Qwen3.8-Flash-Next on Ascend 910C.
// Wraps qwen4_ascend_kernels.cpp + raw_910c_qwen4_util.cpp + raw_910c_p2p.cpp.

#include "rawops/rawops_qwen4.h"
#include "acl/acl.h"
#include <climits>
#include <cstddef>

#include "aclrtlaunch_raw_910c_q4_bf16_nd_to_nz.h"
#include "aclrtlaunch_raw_910c_q4_quant_pack_w8a8_nz.h"
#include "aclrtlaunch_raw_910c_q4_pack_i8_nz.h"
#include "aclrtlaunch_raw_910c_q4_embed_hc_expand.h"
#include "aclrtlaunch_raw_910c_q4_gather_rows_bf16.h"
#include "aclrtlaunch_raw_910c_q4_gather_rows_i32.h"
#include "aclrtlaunch_raw_910c_q4_extract_top1_i32_i64.h"
#include "aclrtlaunch_raw_910c_q4_device_tokens.h"
#include "aclrtlaunch_raw_910c_q4_p2p_ar_reduce_bf16.h"
#include "aclrtlaunch_raw_910c_q4_bf16_top2_pack.h"
#include "aclrtlaunch_raw_910c_q4_tp_top2_reduce.h"
#include "aclrtlaunch_raw_910c_q4_gdn_recurrence_splitv.h"
#include "aclrtlaunch_raw_910c_q4_topk512_i32.h"
#include "aclrtlaunch_raw_910c_q4_local_sample_topk128.h"
#include "aclrtlaunch_raw_910c_q4_p2p_gather_sample_pack.h"
#include "aclrtlaunch_raw_910c_q4_gdn_decode_fused.h"
#include "aclrtlaunch_raw_910c_q4_qsa_prologue_decode_fused.h"
#include "aclrtlaunch_raw_910c_p2p_ar_push_sync.h"

#include "aclrtlaunch_qwen4_grouped_gemma_rmsnorm.h"
#include "aclrtlaunch_qwen4_grouped_gemma_rmsnorm_prefill.h"
#include "aclrtlaunch_qwen4_ungrouped_gemma_rmsnorm.h"
#include "aclrtlaunch_qwen4_hc_down_act.h"
#include "aclrtlaunch_qwen4_hc_down_act_prefill.h"
#include "aclrtlaunch_qwen4_hc_up_mix_mean.h"
#include "aclrtlaunch_qwen4_hc_up_mix_mean_prefill.h"
#include "aclrtlaunch_qwen4_hc_combine_and_rmsnorm.h"
#include "aclrtlaunch_qwen4_hc_combine_and_rmsnorm_prefill.h"
#include "aclrtlaunch_qwen4_ple_hist_advance.h"
#include "aclrtlaunch_qwen4_ple_hist_advance_prefill_fwd.h"
#include "aclrtlaunch_qwen4_ple_hist_advance_prefill_state.h"
#include "aclrtlaunch_qwen4_ple_ngram_gather.h"
#include "aclrtlaunch_qwen4_ple_signed_sqrt_gate_norm.h"
#include "aclrtlaunch_qwen4_ple_dilated_conv1d_add.h"
#include "aclrtlaunch_qwen4_ple_dilated_conv1d_add_prefill_fwd.h"
#include "aclrtlaunch_qwen4_ple_dilated_conv1d_add_prefill_state.h"
#include "aclrtlaunch_qwen4_gdn_conv1d.h"
#include "aclrtlaunch_qwen4_gdn_conv1d_prefill_fwd.h"
#include "aclrtlaunch_qwen4_gdn_conv1d_prefill_state.h"
#include "aclrtlaunch_qwen4_gdn_delta_recurrence_gated_norm.h"
#include "aclrtlaunch_qwen4_gdn_rmsnorm_gated.h"
#include "aclrtlaunch_qwen4_qsa_qkv_norm_rope_scatter.h"
#include "aclrtlaunch_qwen4_qsa_qkv_norm_rope_scatter_prefill.h"
#include "aclrtlaunch_qwen4_qsa_idx_k_compress.h"
#include "aclrtlaunch_qwen4_qsa_idx_k_compress_prefill_fwd.h"
#include "aclrtlaunch_qwen4_qsa_idx_k_compress_prefill_tail.h"
#include "aclrtlaunch_qwen4_qsa_idx_score.h"
#include "aclrtlaunch_qwen4_qsa_paged_gqa_fwd.h"
#include "aclrtlaunch_qwen4_qsa_paged_gqa_splitk.h"
#include "aclrtlaunch_qwen4_qsa_paged_gqa_splitk_reduce.h"
#include "aclrtlaunch_raw_910c_mix_qsa_paged_gqa.h"
#include "aclrtlaunch_raw_910c_mix_qsa_idx_score.h"
#include "aclrtlaunch_raw_910c_mix_gdn_prefill.h"
#include "aclrtlaunch_qwen4_router_softmax_topk8_shared.h"
#include "aclrtlaunch_qwen4_router_softmax_topk8_shared_prefill.h"
#include "aclrtlaunch_qwen4_batch_rollback_states.h"
#include "aclrtlaunch_qwen4_mtp_fuse_streams.h"
#include "aclrtlaunch_qwen4_mtp_idx_k_tail_copy.h"
#include "aclrtlaunch_qwen4_stage_verify_rollback_mtp.h"

namespace {

#ifndef RAWOPS_BUILD_AIC_CORES
#define RAWOPS_BUILD_AIC_CORES 24
#endif
#ifndef RAWOPS_BUILD_AIV_CORES
#define RAWOPS_BUILD_AIV_CORES 48
#endif
constexpr int32_t kQ4DefaultAic = RAWOPS_BUILD_AIC_CORES;
constexpr int32_t kQ4DefaultAiv = RAWOPS_BUILD_AIV_CORES;

#define RAWOPS_Q4_CHECK_LAUNCH(...)                                       \
    do {                                                                  \
        if (static_cast<aclError>(__VA_ARGS__) != ACL_SUCCESS) return -1; \
    } while (0)

inline uint32_t q4_clamp_aiv(int64_t tasks, int32_t max_aiv) {
    int32_t cap = (max_aiv > 0) ? max_aiv : kQ4DefaultAiv;
    if (tasks <= 0) return 1u;
    return static_cast<uint32_t>(tasks < cap ? tasks : cap);
}

inline void* mut(const void* p) { return const_cast<void*>(p); }

}  // namespace

extern "C" {

uint64_t rawops_q4_capabilities(void) {
    return RAWOPS_Q4_CAP_GDN_APC_SAVE;
}

int32_t rawops_q4_bf16_nd_to_nz(const rawops_q4_nd_to_nz_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->src_bf16 || !d->dst_nz) return -1;
    if (d->N <= 0 || d->K <= 0 || (d->N & 15) != 0 || (d->K & 15) != 0) return -1;
    int64_t k_tiles = ((d->K >> 4) + 15) / 16;
    uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->N >> 4) * k_tiles, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_bf16_nd_to_nz)(
        bd, reinterpret_cast<aclrtStream>(stream),
        mut(d->src_bf16), d->dst_nz, d->N, d->K, d->transpose_to_kn));
    return 0;
}

int32_t rawops_q4_quant_pack_w8a8_nz(const rawops_q4_quant_pack_w8a8_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if ((d->flags & ~RAWOPS_Q4_PACK_PREQUANT_I8) != 0u) return -1;
    const bool prequant = (d->flags & RAWOPS_Q4_PACK_PREQUANT_I8) != 0u;
    if (!d->src_bf16 || !d->dst_nz_i8 || (!prequant && !d->dst_sc_f32)) return -1;
    if (d->E <= 0 || d->N <= 0 || d->K <= 0 || d->K > 4096 || (d->N & 255) != 0 || (d->K & 127) != 0) return -1;
    if (d->max_aiv < 0) return -1;
    const int64_t total_tasks = static_cast<int64_t>(d->E) * static_cast<int64_t>(d->N >> 4);
    if (total_tasks <= 0 || total_tasks > static_cast<int64_t>(INT32_MAX - 64)) return -1;
    uint32_t bd = q4_clamp_aiv(total_tasks, d->max_aiv);
    if (prequant) {
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_pack_i8_nz)(
            bd, reinterpret_cast<aclrtStream>(stream),
            mut(d->src_bf16), d->dst_nz_i8, d->E, d->N, d->K));
    } else {
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_quant_pack_w8a8_nz)(
            bd, reinterpret_cast<aclrtStream>(stream),
            mut(d->src_bf16), d->dst_nz_i8, d->dst_sc_f32, d->E, d->N, d->K));
    }
    return 0;
}

int32_t rawops_q4_embed_hc_expand(const rawops_q4_embed_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->tokens_i64 || !d->embed_w || !d->hyper_out) return -1;
    if (d->T <= 0 || d->H <= 0) return -1;
    uint32_t bd = q4_clamp_aiv(d->T, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_embed_hc_expand)(
        bd, reinterpret_cast<aclrtStream>(stream),
        mut(d->tokens_i64), mut(d->embed_w), d->hyper_out, d->T, d->H, d->vocab_size));
    return 0;
}

int32_t rawops_q4_gather_rows_bf16(const rawops_q4_gather_rows_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_out < 0 || d->num_out > (INT32_MAX - 48) || d->D <= 0 || d->D > 14336 || d->max_aiv < 0) return -1;
    if (d->num_out == 0) return 0;
    if (!d->src_bf16 || !d->indices_i64 || !d->dst_bf16) return -1;
    uint32_t bd = q4_clamp_aiv(d->num_out, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_gather_rows_bf16)(
        bd, reinterpret_cast<aclrtStream>(stream),
        mut(d->src_bf16), mut(d->indices_i64), d->dst_bf16, d->num_out, d->D));
    return 0;
}

int32_t rawops_q4_gather_rows_i32(const rawops_q4_gather_rows_i32_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_out < 0 || d->num_out > 4096) return -1;
    if (d->num_out == 0) return 0;
    if (!d->src_i32 || !d->indices_i64 || !d->dst_i32) return -1;
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_gather_rows_i32)(
        1u, reinterpret_cast<aclrtStream>(stream),
        mut(d->src_i32), mut(d->indices_i64), d->dst_i32, d->num_out));
    return 0;
}

int32_t rawops_q4_extract_top1_i32_i64(const rawops_q4_extract_top1_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_seqs < 0 || d->num_seqs > 1024) return -1;
    if (d->num_seqs == 0) return 0;
    if (!d->top2_i32 || (!d->dst_i32 && !d->dst_i64)) return -1;
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_extract_top1_i32_i64)(
        1u, reinterpret_cast<aclrtStream>(stream),
        mut(d->top2_i32), d->dst_i32, d->dst_i64, d->num_seqs));
    return 0;
}

int32_t rawops_q4_device_tokens(const rawops_q4_dev_tok_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->slot_last_tok_i64 || !d->req_slots_i32) return -1;
    if (d->num_seqs <= 0) return 0;
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_device_tokens)(
        1u, reinterpret_cast<aclrtStream>(stream),
        d->slot_last_tok_i64, mut(d->req_slots_i32), d->tokens_i64, mut(d->out_tokens_i32),
        d->num_seqs, d->bucket, d->mode));
    return 0;
}

int32_t rawops_q4_grouped_rmsnorm(const rawops_q4_grouped_rmsnorm_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->x || !d->w || !d->out) return -1;
    if (d->num_rows <= 0 || d->H <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * 4, d->max_aiv);
    if (d->num_rows >= 64 && d->H <= 2560 && (d->H & 15) == 0) {
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_grouped_gemma_rmsnorm_prefill)(
            bd, st, mut(d->x), mut(d->w), d->out, d->num_rows, d->H, d->eps));
    } else {
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_grouped_gemma_rmsnorm)(
            bd, st, mut(d->x), mut(d->w), d->out, d->num_rows, d->H, d->eps));
    }
    return 0;
}

int32_t rawops_q4_ungrouped_rmsnorm(const rawops_q4_ungrouped_rmsnorm_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_rows < 0 || d->num_rows > (INT32_MAX - 48) || d->D < 64 || d->D > 10240 ||
        (d->D & 63) != 0 || d->max_aiv < 0) return -1;
    if (d->num_rows == 0) return 0;
    if (!d->x || !d->w || !d->out) return -1;
    uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ungrouped_gemma_rmsnorm)(
        bd, reinterpret_cast<aclrtStream>(stream),
        mut(d->x), mut(d->w), d->out, d->num_rows, d->D, d->eps));
    return 0;
}

int32_t rawops_q4_hc_down_act_vec(const rawops_q4_hc_down_vec_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->down_inj || !d->low_out) return -1;
    if (d->num_rows <= 0 || d->hc_low <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    if (d->num_rows >= 32 && d->hc_low <= 320 && (d->hc_low & 15) == 0 && d->stride >= d->hc_low) {
        uint32_t bd = q4_clamp_aiv((d->num_rows + 7) / 8, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_hc_down_act_prefill)(
            bd, st, mut(d->down_inj), d->low_out, d->inj_out, d->num_rows, d->stride, d->hc_low));
    } else {
        uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_hc_down_act)(
            bd, st, mut(d->down_inj), d->low_out, d->inj_out, d->num_rows, d->stride, d->hc_low));
    }
    return 0;
}

int32_t rawops_q4_hc_up_mix_mean(const rawops_q4_hc_up_mix_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->up || !d->h_norm || !d->mixed_out) return -1;
    if (d->num_rows <= 0 || d->H <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    if (d->num_rows >= 16 && d->H <= 2560 && (d->H & 31) == 0) {
        uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * 2, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_hc_up_mix_mean_prefill)(
            bd, st, mut(d->up), mut(d->h_norm), d->mixed_out, d->num_rows, d->H));
    } else {
        uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * (d->H / 256), d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_hc_up_mix_mean)(
            bd, st, mut(d->up), mut(d->h_norm), d->mixed_out, d->num_rows, d->H));
    }
    return 0;
}

int32_t rawops_q4_hc_combine_rmsnorm(const rawops_q4_hc_combine_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || !d->hyper || !d->sub_out || !d->inj) return -1;
    if (d->num_rows <= 0 || d->H <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    if (d->num_rows >= 24 && d->H <= 2560 && (d->H & 63) == 0) {
        uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_hc_combine_and_rmsnorm_prefill)(
            bd, st, d->hyper, mut(d->sub_out), mut(d->inj), mut(d->next_w), d->next_h_norm,
            d->num_rows, d->H, d->eps));
    } else {
        uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * 4, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_hc_combine_and_rmsnorm)(
            bd, st, d->hyper, mut(d->sub_out), mut(d->inj), mut(d->next_w), d->next_h_norm,
            d->num_rows, d->H, d->eps));
    }
    return 0;
}

int32_t rawops_q4_p2p_ar_bf16(const rawops_q4_p2p_ar_bf16_desc_t* d, void* stream) {
    constexpr int64_t kP2pDataSlotBytes = 8LL * 1024 * 1024;
    if (!d || d->struct_size < sizeof(*d) || !d->local_in || !d->out_bf16) return -1;
    if (d->T <= 0 || d->H <= 0) return 0;
    if (d->world_size <= 0 || d->world_size > 16 || d->rank < 0 || d->rank >= d->world_size) return -1;
    if (d->H > 4096 || (d->H & 15) != 0) return -1;
    int64_t num_elems = static_cast<int64_t>(d->T) * static_cast<int64_t>(d->H);
    if (d->world_size > 1) {
        if (!d->peer_ptrs || !d->epoch_buf) return -1;
        if (static_cast<int64_t>(d->world_size) * num_elems * 2LL > kP2pDataSlotBytes) return -1;
    }
    auto st = reinterpret_cast<aclrtStream>(stream);
    aclError err = ACL_SUCCESS;
    if (d->world_size > 1) {
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_push_sync)(
            static_cast<uint32_t>(d->world_size), st,
            mut(d->local_in), mut(d->peer_ptrs), d->epoch_buf,
            d->T, d->H, d->rank, d->world_size));
        if (err != ACL_SUCCESS) return -1;
    }
    uint32_t bd = q4_clamp_aiv(d->T, d->max_aiv);
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_q4_p2p_ar_reduce_bf16)(
        bd, st, mut(d->local_in), mut(d->peer_ptrs), d->epoch_buf, d->out_bf16,
        d->T, d->H, d->rank, d->world_size));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

int32_t rawops_q4_ple_ngram_lookup(const rawops_q4_ple_ngram_desc_t* d, void* stream) {
    if (!d || d->struct_size < offsetof(rawops_q4_ple_ngram_desc_t, save_tok_hist_i64)) return -1;
    const bool req_save = (d->flags & RAWOPS_Q4_SAVE_STATES) != 0u;
    void* save_hist = nullptr;
    if (req_save) {
        if (d->struct_size < sizeof(*d) || !d->save_tok_hist_i64) return -1;
        save_hist = d->save_tok_hist_i64;
    }
    if (d->num_seqs <= 0 || d->num_rows <= 0 || d->H <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    uint32_t bd_tiles = q4_clamp_aiv((d->num_rows + 31) / 32, d->max_aiv);
    uint32_t bd_seqs  = q4_clamp_aiv(d->num_seqs, d->max_aiv);
    uint32_t bd_rows  = q4_clamp_aiv(d->num_rows, d->max_aiv);
    if (!req_save && !d->is_decode && d->num_rows >= 32 && d->num_seqs <= 512) {
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_hist_advance_prefill_fwd)(
            bd_tiles, st, mut(d->tokens_i64), mut(d->positions_i32), mut(d->qsl_i32),
            mut(d->req_slots_i32), d->tok_hist_i64, d->tok_triples_i64,
            d->num_seqs, d->num_rows, d->eos_id));
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_hist_advance_prefill_state)(
            bd_seqs, st, mut(d->tokens_i64), mut(d->positions_i32), mut(d->qsl_i32),
            mut(d->req_slots_i32), d->tok_hist_i64, d->num_seqs, d->eos_id));
    } else {
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_hist_advance)(
            bd_seqs, st, mut(d->tokens_i64), mut(d->positions_i32), mut(d->qsl_i32),
            mut(d->req_slots_i32), d->tok_hist_i64, save_hist, d->tok_triples_i64,
            d->num_seqs, d->eos_id, d->is_decode, req_save ? 1 : 0));
    }
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_ngram_gather)(
        bd_rows, st, d->tok_triples_i64, mut(d->layer_mult_i64), mut(d->vocab_sizes_i64),
        mut(d->offsets_i64), mut(d->ngram_shard_bf16), d->out_emb_bf16,
        d->num_rows, d->row_start, d->row_end, d->H));
    return 0;
}

int32_t rawops_q4_ple_gate_norm(const rawops_q4_ple_gate_norm_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (d->num_rows <= 0 || d->H <= 0) return 0;
    int64_t total_tasks = (d->num_rows >= 32 && d->H <= 2048)
        ? static_cast<int64_t>(d->num_rows)
        : (static_cast<int64_t>(d->num_rows) * 4);
    uint32_t bd = q4_clamp_aiv(total_tasks, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_signed_sqrt_gate_norm)(
        bd, reinterpret_cast<aclrtStream>(stream),
        mut(d->key_raw), mut(d->val_raw), mut(d->hyper),
        mut(d->norm_key_w), mut(d->norm_query_w), mut(d->norm_conv_w),
        d->gv_out, d->gvn_out, d->num_rows, d->H, d->eps));
    return 0;
}

int32_t rawops_q4_ple_dilated_conv1d_add(const rawops_q4_ple_conv_desc_t* d, void* stream) {
    if (!d || d->struct_size < offsetof(rawops_q4_ple_conv_desc_t, save_conv_state)) return -1;
    const bool req_save = (d->flags & RAWOPS_Q4_SAVE_STATES) != 0u;
    void* save_conv = nullptr;
    if (req_save) {
        if (d->struct_size < sizeof(*d) || !d->save_conv_state) return -1;
        save_conv = d->save_conv_state;
    }
    if (d->num_seqs <= 0 || d->hc_hidden <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    int64_t n_chunks = d->hc_hidden / 1024;
    if (!req_save && !d->is_decode && d->num_rows >= 16) {
        uint32_t bd_tiles = q4_clamp_aiv(static_cast<int64_t>((d->num_rows + 3) / 4) * n_chunks, d->max_aiv);
        uint32_t bd_state = q4_clamp_aiv(static_cast<int64_t>(d->num_seqs) * n_chunks, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_dilated_conv1d_add_prefill_fwd)(
            bd_tiles, st, mut(d->gv), mut(d->gvn), mut(d->conv_w), d->conv_state, d->hyper,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            d->num_seqs, d->num_rows, d->hc_hidden));
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_dilated_conv1d_add_prefill_state)(
            bd_state, st, mut(d->gvn), d->conv_state,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            d->num_seqs, d->hc_hidden));
    } else {
        uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_seqs) * n_chunks, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_ple_dilated_conv1d_add)(
            bd, st, mut(d->gv), mut(d->gvn), mut(d->conv_w), d->conv_state, save_conv, d->hyper,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            d->num_seqs, d->hc_hidden, d->is_decode, req_save ? 1 : 0));
    }
    return 0;
}

int32_t rawops_q4_gdn_conv1d(const rawops_q4_gdn_conv_desc_t* d, void* stream) {
    if (!d || d->struct_size < offsetof(rawops_q4_gdn_conv_desc_t, save_conv_states)) return -1;
    if ((d->flags & ~(RAWOPS_Q4_GDN_RING4 | RAWOPS_Q4_SAVE_STATES | RAWOPS_Q4_GDN_APC_SAVE)) != 0u) return -1;
    const bool req_save = (d->flags & RAWOPS_Q4_SAVE_STATES) != 0u;
    const bool req_apc  = (d->flags & RAWOPS_Q4_GDN_APC_SAVE) != 0u;
    void* save_conv = nullptr;
    void* apc_conv = nullptr;
    const void* apc_src = nullptr;
    const void* apc_dst = nullptr;
    int32_t num_apc = 0;
    if (req_save) {
        if (d->struct_size < offsetof(rawops_q4_gdn_conv_desc_t, apc_conv_states) || !d->save_conv_states) return -1;
        save_conv = d->save_conv_states;
    }
    if (req_apc) {
        if (req_save || d->is_decode || d->struct_size < sizeof(*d)) return -1;
        if (d->num_apc_ckpts < 0 || d->num_apc_ckpts > 1024) return -1;
        if (d->num_apc_ckpts > 0) {
            if (!d->apc_conv_states || !d->apc_src_rows_i32 || !d->apc_dst_ids_i32) return -1;
            if (d->num_rows < 16 || d->num_seqs <= 0 || d->num_seqs > 512) return -1;
            apc_conv = d->apc_conv_states;
            apc_src  = d->apc_src_rows_i32;
            apc_dst  = d->apc_dst_ids_i32;
            num_apc  = d->num_apc_ckpts;
        }
    }
    if (d->num_seqs < 0 || d->num_rows < 0 || d->conv_dim < 0 || d->proj_dim < 0 || d->max_aiv < 0) return -1;
    if (d->num_seqs == 0 || d->conv_dim == 0) {
        return (num_apc > 0) ? -1 : 0;
    }
    if (!d->qkvzba || !d->conv_w || !d->conv_states || !d->out_bf16 ||
        !d->qsl_i32 || !d->req_slots_i32 || !d->positions_i32) {
        return -1;
    }
    if (d->conv_dim > 1048576 || d->proj_dim < d->conv_dim || d->proj_dim > (INT32_MAX / 2)) return -1;

    auto st = reinterpret_cast<aclrtStream>(stream);
    int32_t ring4 = (d->flags & RAWOPS_Q4_GDN_RING4) ? 1 : 0;
    // Prefill tiled fwd kernel uses UB buffers sized for MAX_SEQS = 512; sequences > 512
    // safely fall back to qwen4_gdn_conv1d when APC save is not requested (APC save > 512 is rejected above).
    if (!req_save && !d->is_decode && d->num_rows >= 16 && d->num_seqs <= 512) {
        int32_t chunk = ((d->conv_dim % 1280) == 0)
            ? 1280
            : (((d->conv_dim % 640) == 0) ? 640 : (((d->conv_dim % 512) == 0) ? 512 : 256));
        if ((d->conv_dim % chunk) != 0) return -1;
        if (d->num_rows > (INT32_MAX - 7)) return -1;
        const int32_t n_chunks = d->conv_dim / chunk;
        const int64_t n_t_tiles = (static_cast<int64_t>(d->num_rows) + 7) / 8;
        const int64_t fwd_tasks = n_t_tiles * static_cast<int64_t>(n_chunks);
        const int64_t state_tasks =
            (static_cast<int64_t>(d->num_seqs) + static_cast<int64_t>(num_apc)) * static_cast<int64_t>(n_chunks);
        if (fwd_tasks > static_cast<int64_t>(INT32_MAX - 48)) return -1;
        if (state_tasks > static_cast<int64_t>(INT32_MAX - 48)) return -1;
        uint32_t bd_tiles = q4_clamp_aiv(fwd_tasks, d->max_aiv);
        uint32_t bd_state = q4_clamp_aiv(state_tasks, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d_prefill_fwd)(
            bd_tiles, st, mut(d->qkvzba), mut(d->conv_w), d->conv_states, d->out_bf16,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            d->num_seqs, d->num_rows, d->conv_dim, d->proj_dim, ring4));
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d_prefill_state)(
            bd_state, st, mut(d->qkvzba), d->conv_states,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            apc_conv, mut(apc_src), mut(apc_dst), d->num_seqs, num_apc, d->conv_dim, d->proj_dim, ring4));
    } else {
        if ((d->conv_dim % 256) != 0) return -1;
        const int32_t n_chunks = d->conv_dim / 256;
        const int64_t tasks = static_cast<int64_t>(d->num_seqs) * static_cast<int64_t>(n_chunks);
        if (tasks > static_cast<int64_t>(INT32_MAX - 48)) return -1;
        uint32_t bd = q4_clamp_aiv(tasks, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d)(
            bd, st, mut(d->qkvzba), mut(d->conv_w), d->conv_states, save_conv, d->out_bf16,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            d->num_seqs, d->conv_dim, d->proj_dim, d->is_decode, req_save ? 1 : 0, ring4));
    }
    return 0;
}

int32_t rawops_q4_gdn_decode_fused(const rawops_q4_gdn_decode_fused_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (!d->qkvzba || !d->conv_w || !d->conv_states || !d->ssm_states ||
        !d->a_log || !d->dt_bias || !d->norm_w || !d->out_bf16 ||
        !d->req_slots_i32 || !d->positions_i32) return -1;
    if (d->num_seqs <= 0 || d->n_k <= 0 || d->n_v <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_seqs) * d->n_v, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_gdn_decode_fused)(
        bd, st,
        mut(d->qkvzba), mut(d->conv_w), d->conv_states, d->ssm_states,
        mut(d->a_log), mut(d->dt_bias), mut(d->norm_w), d->out_bf16,
        mut(d->req_slots_i32), mut(d->positions_i32),
        d->num_seqs, d->n_k, d->n_v, d->conv_dim, d->proj_dim,
        d->eps, d->gate_is_sigmoid));
    return 0;
}

int32_t rawops_q4_gdn_recurrence(const rawops_q4_gdn_rec_desc_t* d, void* stream) {
    if (!d || d->struct_size < offsetof(rawops_q4_gdn_rec_desc_t, save_ssm_states)) return -1;
    const bool req_save = (d->flags & RAWOPS_Q4_SAVE_STATES) != 0u;
    void* save_ssm = nullptr;
    void* save_deltas = nullptr;
    if (req_save) {
        if (d->struct_size < sizeof(*d) || !d->save_ssm_states) return -1;
        save_ssm = d->save_ssm_states;
        save_deltas = d->save_ssm_deltas;
    }
    if (d->num_seqs <= 0 || d->n_v <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    int32_t vs = d->v_splits;
    if (!req_save && (vs == 2 || vs == 4 || vs == 8) && d->y_raw != nullptr && d->num_rows > 0) {
        uint32_t bd_rec = q4_clamp_aiv(static_cast<int64_t>(d->num_seqs) * d->n_v * vs, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_gdn_recurrence_splitv)(
            bd_rec, st,
            mut(d->qkv_conv), mut(d->qkvzba), d->ssm_states,
            mut(d->a_log), mut(d->dt_bias), d->y_raw,
            mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
            d->num_seqs, d->n_k, d->n_v, d->conv_dim, d->proj_dim,
            d->is_decode, vs));
        uint32_t bd_norm = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * d->n_v, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_gdn_rmsnorm_gated)(
            bd_norm, st,
            d->y_raw, mut(d->qkvzba), mut(d->norm_w), d->out_bf16,
            d->num_rows, d->n_v, d->conv_dim, d->proj_dim,
            d->eps, d->gate_is_sigmoid));
        return 0;
    }
    uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_seqs) * d->n_v, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_gated_norm)(
        bd, st,
        mut(d->qkv_conv), mut(d->qkvzba), d->ssm_states, save_ssm, save_deltas,
        mut(d->a_log), mut(d->dt_bias), mut(d->norm_w), d->out_bf16,
        mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32),
        d->num_seqs, d->n_k, d->n_v, d->conv_dim, d->proj_dim,
        d->eps, d->gate_is_sigmoid, d->is_decode, req_save ? 1 : 0));
    return 0;
}

int32_t rawops_q4_gdn_prefill_cube(const rawops_q4_gdn_prefill_cube_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (d->flags != 0u) return -1;
    if (d->num_seqs < 0 || d->num_seqs > (INT32_MAX - 16)) return -1;
    if (d->num_rows < 0 || d->num_rows > (INT32_MAX - 48)) return -1;
    if (d->n_k <= 0 || d->n_v <= 0 || d->n_v > 32 || d->n_k > d->n_v || (d->n_v % d->n_k) != 0) return -1;
    if (d->conv_dim < (2 * d->n_k + d->n_v) * 128 || d->conv_dim > 1048576 || (d->conv_dim & 15) != 0) return -1;
    if (d->proj_dim < d->conv_dim + d->n_v * 128 + 2 * d->n_v || d->proj_dim > (INT32_MAX / 2) ||
        (d->proj_dim & 15) != 0) return -1;
    if (d->max_aic < 0 || d->max_aiv < 0) return -1;
    if (static_cast<int64_t>(d->num_rows) * static_cast<int64_t>(d->n_v) > static_cast<int64_t>(INT32_MAX - 48)) {
        return -1;
    }
    if (d->num_seqs == 0 || d->num_rows == 0) return 0;
    if (!d->qkv_conv || !d->qkvzba || !d->ssm_states || !d->a_log || !d->dt_bias ||
        !d->norm_w || !d->y_raw || !d->out_bf16 || !d->qsl_i32 || !d->req_slots_i32 ||
        !d->positions_i32 || !d->ws) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(d->ws) & 63u) != 0u) return -1;

    const int64_t total_tasks = static_cast<int64_t>(d->num_seqs) * static_cast<int64_t>(d->n_v);
    if (total_tasks > INT32_MAX) return -1;
    const int32_t cap = (d->max_aic > 0 && d->max_aic <= kQ4DefaultAic) ? d->max_aic : kQ4DefaultAic;
    const uint32_t grid = static_cast<uint32_t>(total_tasks < cap ? total_tasks : cap);
    const uint64_t needed_ws = static_cast<uint64_t>(grid) * 384ull * 1024ull;
    if (d->ws_bytes < needed_ws) return -2;

    auto st = reinterpret_cast<aclrtStream>(stream);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_mix_gdn_prefill)(
        grid, st,
        mut(d->qkv_conv), mut(d->qkvzba), d->ssm_states,
        mut(d->a_log), mut(d->dt_bias), d->y_raw,
        mut(d->qsl_i32), mut(d->req_slots_i32), mut(d->positions_i32), d->ws,
        d->num_seqs, d->n_k, d->n_v, d->conv_dim, d->proj_dim));
    uint32_t bd_norm = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * d->n_v, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_gdn_rmsnorm_gated)(
        bd_norm, st,
        d->y_raw, mut(d->qkvzba), mut(d->norm_w), d->out_bf16,
        d->num_rows, d->n_v, d->conv_dim, d->proj_dim,
        d->eps, d->gate_is_sigmoid));
    return 0;
}

int32_t rawops_q4_qsa_prologue(const rawops_q4_qsa_prologue_desc_t* d, void* stream) {
    if (!d || d->struct_size < offsetof(rawops_q4_qsa_prologue_desc_t, save_idx_k_tails)) return -1;
    const bool req_save = (d->flags & RAWOPS_Q4_SAVE_STATES) != 0u;
    void* save_tails = nullptr;
    if (req_save) {
        if (d->struct_size < sizeof(*d) || !d->save_idx_k_tails) return -1;
        save_tails = d->save_idx_k_tails;
    }
    if (d->num_rows <= 0 || d->num_seqs <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    if (!req_save && d->is_decode && d->num_rows == d->num_seqs &&
        d->n_q >= 1 && d->n_q <= 4 && d->n_kv >= 1 && d->n_kv <= 2 &&
        d->qkv_idx_dim > 0 && d->qkv_idx_dim <= 3072 && (d->qkv_idx_dim & 15) == 0) {
        uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_qsa_prologue_decode_fused)(
            bd, st,
            mut(d->qkv_idx), mut(d->q_norm_w), mut(d->k_norm_w),
            mut(d->idx_q_norm_w), mut(d->idx_k_norm_w),
            mut(d->cos_sin_f32), mut(d->positions_i32), mut(d->slot_mapping_i64),
            mut(d->req_slots_i32),
            d->q_out, d->gate_out, d->idx_q_out, d->k_cache, d->v_cache,
            d->idx_k_tails, d->idx_k_comp_cache,
            d->num_rows, d->n_q, d->n_kv, d->kv_head_stride, d->qkv_idx_dim, d->eps));
        return 0;
    }
    int32_t idx_k_col_off = d->n_q * 512 + d->n_kv * 512 + 512;
    bool use_qsa_pf = (!d->is_decode && d->num_rows >= 64 && d->n_q >= 1 && d->n_q <= 4 &&
                       d->n_kv >= 1 && d->n_kv <= 2 &&
                       d->qkv_idx_dim > 0 && d->qkv_idx_dim <= 3072 && (d->qkv_idx_dim % 16) == 0);
    if (use_qsa_pf) {
        uint32_t bd = q4_clamp_aiv((d->num_rows + 3) / 4, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_qkv_norm_rope_scatter_prefill)(
            bd, st, mut(d->qkv_idx), mut(d->q_norm_w), mut(d->k_norm_w), mut(d->idx_q_norm_w),
            mut(d->cos_sin_f32), mut(d->positions_i32), mut(d->slot_mapping_i64),
            d->q_out, d->gate_out, d->idx_q_out, d->k_cache, d->v_cache,
            d->num_rows, d->n_q, d->n_kv, d->kv_head_stride, d->qkv_idx_dim, d->eps));
    } else {
        uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_qkv_norm_rope_scatter)(
            bd, st, mut(d->qkv_idx), mut(d->q_norm_w), mut(d->k_norm_w), mut(d->idx_q_norm_w),
            mut(d->cos_sin_f32), mut(d->positions_i32), mut(d->slot_mapping_i64),
            d->q_out, d->gate_out, d->idx_q_out, d->k_cache, d->v_cache,
            d->num_rows, d->n_q, d->n_kv, d->kv_head_stride, d->qkv_idx_dim, d->eps));
    }
    if (!req_save && !d->is_decode && d->num_rows >= 32 && d->num_seqs <= 512) {
        uint32_t bd_tiles = q4_clamp_aiv((d->num_rows + 15) / 16, d->max_aiv);
        uint32_t bd_seqs  = q4_clamp_aiv(d->num_seqs, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_k_compress_prefill_fwd)(
            bd_tiles, st, mut(d->qkv_idx), mut(d->idx_k_norm_w), mut(d->cos_sin_f32),
            mut(d->positions_i32), mut(d->slot_mapping_i64), mut(d->qsl_i32), mut(d->req_slots_i32),
            d->idx_k_tails, d->idx_k_comp_cache,
            d->num_seqs, d->num_rows, d->qkv_idx_dim, idx_k_col_off, d->eps));
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_k_compress_prefill_tail)(
            bd_seqs, st, mut(d->qkv_idx), mut(d->positions_i32), mut(d->slot_mapping_i64),
            mut(d->qsl_i32), mut(d->req_slots_i32), d->idx_k_tails,
            d->num_seqs, d->qkv_idx_dim, idx_k_col_off));
    } else {
        uint32_t bd_seqs = q4_clamp_aiv(d->num_seqs, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_k_compress)(
            bd_seqs, st, mut(d->qkv_idx), mut(d->idx_k_norm_w), mut(d->cos_sin_f32),
            mut(d->positions_i32), mut(d->slot_mapping_i64), mut(d->qsl_i32), mut(d->req_slots_i32),
            d->idx_k_tails, save_tails, d->idx_k_comp_cache,
            d->num_seqs, d->qkv_idx_dim, idx_k_col_off, d->eps, d->is_decode, req_save ? 1 : 0));
    }
    return 0;
}

int32_t rawops_q4_qsa_paged_gqa(const rawops_q4_qsa_gqa_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (d->num_rows <= 0 || d->Hq <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    if (d->num_splits > 1 && d->part_o_f32 && d->part_m_f32 && d->part_l_f32) {
        uint32_t bd_sk  = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * d->num_splits, d->max_aiv);
        uint32_t bd_red = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * d->Hq, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_splitk)(
            bd_sk, st,
            mut(d->q), mut(d->k_cache), mut(d->v_cache), mut(d->block_table_i32),
            mut(d->positions_i32), mut(d->tok_to_seq_i32), mut(d->sparse_blks_i32),
            d->part_o_f32, d->part_m_f32, d->part_l_f32,
            d->num_rows, d->Hq, d->max_pages, d->max_sparse_blks, d->num_splits, d->sm_scale));
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_splitk_reduce)(
            bd_red, st, d->part_o_f32, d->part_m_f32, d->part_l_f32,
            mut(d->gate), d->out_bf16, d->num_rows, d->Hq, d->num_splits));
    } else {
        uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_fwd)(
            bd, st, mut(d->q), mut(d->gate), mut(d->k_cache), mut(d->v_cache),
            mut(d->block_table_i32), mut(d->positions_i32), mut(d->tok_to_seq_i32),
            mut(d->sparse_blks_i32), d->out_bf16,
            d->num_rows, d->Hq, d->max_pages, d->max_sparse_blks, d->sm_scale));
    }
    return 0;
}

int32_t rawops_q4_qsa_paged_gqa_cube(const rawops_q4_qsa_gqa_cube_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if ((d->flags & ~RAWOPS_Q4_QSA_CUBE_GROUP_Q) != 0u) return -1;
    if (d->num_rows < 0 || d->num_rows > (INT32_MAX - 16) || d->Hq <= 0 || d->Hq > 16) return -1;
    if (d->max_pages <= 0 || d->max_pages > (INT32_MAX / 16)) return -1;
    if (d->num_splits <= 0 || d->num_splits > 64) return -1;
    if (d->max_aic < 0 || d->max_aiv < 0) return -1;
    if (d->max_sparse_blks < 0 || d->max_sparse_blks > (INT32_MAX - 128) ||
        (d->max_sparse_blks > 0 && !d->sparse_blks_i32)) {
        return -1;
    }
    if (d->num_splits > 1 &&
        static_cast<int64_t>(d->num_rows) * static_cast<int64_t>(d->Hq) > static_cast<int64_t>(INT32_MAX - 48)) {
        return -1;
    }
    if (d->num_rows == 0) return 0;
    if (!d->q || !d->gate || !d->k_cache || !d->v_cache || !d->block_table_i32 ||
        !d->positions_i32 || !d->tok_to_seq_i32 || !d->out_bf16 || !d->ws) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(d->ws) & 63u) != 0u) return -1;
    if (d->num_splits > 1 && (!d->part_o_f32 || !d->part_m_f32 || !d->part_l_f32)) return -1;

    const bool is_sparse = (d->sparse_blks_i32 != nullptr && d->max_sparse_blks > 0);
    const bool group_q =
        ((d->flags & RAWOPS_Q4_QSA_CUBE_GROUP_Q) != 0u) && !is_sparse && d->num_splits == 1 && d->Hq <= 8;
    const int32_t q_group = group_q ? (16 / d->Hq) : 1;
    const int64_t n_chunks = (static_cast<int64_t>(d->num_rows) + q_group - 1) / q_group;
    const int64_t total_tasks = n_chunks * static_cast<int64_t>(d->num_splits);
    if (total_tasks > INT32_MAX) return -1;
    const int32_t cap = (d->max_aic > 0 && d->max_aic <= kQ4DefaultAic) ? d->max_aic : kQ4DefaultAic;
    const uint32_t grid = static_cast<uint32_t>(total_tasks < cap ? total_tasks : cap);
    const uint64_t needed_ws = static_cast<uint64_t>(grid) * 192ull * 1024ull;
    if (d->ws_bytes < needed_ws) return -2;

    auto st = reinterpret_cast<aclrtStream>(stream);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_mix_qsa_paged_gqa)(
        grid, st,
        mut(d->q), mut(d->gate), mut(d->k_cache), mut(d->v_cache),
        mut(d->block_table_i32), mut(d->positions_i32), mut(d->tok_to_seq_i32),
        mut(d->sparse_blks_i32),
        d->part_o_f32, d->part_m_f32, d->part_l_f32, d->out_bf16, d->ws,
        d->num_rows, d->Hq, d->max_pages, d->max_sparse_blks, d->num_splits, q_group, d->sm_scale));
    if (d->num_splits > 1) {
        uint32_t bd_red = q4_clamp_aiv(
            static_cast<int64_t>(d->num_rows) * static_cast<int64_t>(d->Hq), d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_splitk_reduce)(
            bd_red, st, d->part_o_f32, d->part_m_f32, d->part_l_f32,
            mut(d->gate), d->out_bf16, d->num_rows, d->Hq, d->num_splits));
    }
    return 0;
}

int32_t rawops_q4_router_topk_shared(const rawops_q4_router_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (d->num_rows <= 0) return 0;
    auto st = reinterpret_cast<aclrtStream>(stream);
    if (((d->num_experts == 256 && d->num_rows >= 64) ||
         (d->num_experts == 512 && d->num_rows >= 64)) &&
        d->top_k > 0 && d->top_k <= 16 && d->sh_inter > 0 && d->sh_inter <= 640 &&
        d->row_stride >= d->num_experts + 1 + 2 * d->sh_inter && d->row_stride <= 1024) {
        uint32_t bd = q4_clamp_aiv((d->num_rows + 1) / 2, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_router_softmax_topk8_shared_prefill)(
            bd, st, mut(d->router_shared), d->topk_w_f32, d->topk_ids_i32,
            d->shared_gate_f32, d->shared_act_bf16,
            d->num_rows, d->num_experts, d->top_k, d->sh_inter, d->row_stride));
    } else {
        uint32_t bd = q4_clamp_aiv(d->num_rows, d->max_aiv);
        RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_router_softmax_topk8_shared)(
            bd, st, mut(d->router_shared), d->topk_w_f32, d->topk_ids_i32,
            d->shared_gate_f32, d->shared_act_bf16,
            d->num_rows, d->num_experts, d->top_k, d->sh_inter, d->row_stride));
    }
    return 0;
}

int32_t rawops_q4_tp_top2_argmax(const rawops_q4_tp_top2_desc_t* d, void* stream) {
    constexpr int64_t kP2pDataSlotBytes = 8LL * 1024 * 1024;
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (!d->local_logits_bf16 || !d->local_pack_buf || !d->out_tokens_i32 || !d->out_logprobs_u32) return -1;
    if (d->T <= 0 || d->vocab_per_rank < 16) return -1;
    if (d->world_size <= 0 || d->world_size > 16 || d->rank < 0 || d->rank >= d->world_size) return -1;
    if (d->world_size > 1) {
        if (!d->peer_ptrs || !d->epoch_buf) return -1;
        if (static_cast<int64_t>(d->world_size) * static_cast<int64_t>(d->T) * 16LL * 2LL > kP2pDataSlotBytes) {
            return -1;
        }
    }
    auto st = reinterpret_cast<aclrtStream>(stream);
    uint32_t bd = q4_clamp_aiv(d->T, d->max_aiv);
    aclError err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_q4_bf16_top2_pack)(
        bd, st, mut(d->local_logits_bf16), d->local_pack_buf,
        d->T, d->vocab_per_rank, d->rank * d->vocab_per_rank));
    if (err != ACL_SUCCESS) return -1;
    if (d->world_size > 1) {
        // Each row is 8 int32 = 32 bytes = 16 BF16 elements (matches raw_910c_p2p_ar_push_sync H=16)
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_push_sync)(
            static_cast<uint32_t>(d->world_size), st,
            d->local_pack_buf, mut(d->peer_ptrs), d->epoch_buf,
            d->T, 16, d->rank, d->world_size));
        if (err != ACL_SUCCESS) return -1;
    }
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_q4_tp_top2_reduce)(
        bd, st, d->local_pack_buf, mut(d->peer_ptrs), d->epoch_buf,
        d->out_tokens_i32, d->out_logprobs_u32,
        d->T, d->rank, d->world_size));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

int32_t rawops_q4_qsa_sparse_idx(const rawops_q4_qsa_sparse_idx_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (!d->idx_q || !d->idx_k_comp || !d->block_table_i32 || !d->positions_i32 ||
        !d->tok_to_seq_i32 || !d->scores_f32 || !d->sparse_blks_i32) return -1;
    if (d->num_rows <= 0 || d->max_blks <= 0 || d->topk_blks <= 0 || d->topk_blks > 512) return -1;
    auto st = reinterpret_cast<aclrtStream>(stream);
    int64_t n_tiles = (d->max_blks + 63) / 64;
    uint32_t bd_sc = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * n_tiles, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_score)(
        bd_sc, st,
        mut(d->idx_q), mut(d->idx_k_comp), mut(d->block_table_i32),
        mut(d->positions_i32), mut(d->tok_to_seq_i32), nullptr,
        d->scores_f32, d->num_rows, d->max_pages, d->max_blks, 0));
    uint32_t bd_tk = q4_clamp_aiv(d->num_rows, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_topk512_i32)(
        bd_tk, st, d->scores_f32, d->sparse_blks_i32, d->num_rows, d->max_blks, d->topk_blks));
    return 0;
}

int32_t rawops_q4_qsa_sparse_idx_cube(const rawops_q4_qsa_sparse_idx_cube_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if ((d->flags & ~RAWOPS_Q4_IDX_CUBE_GROUP_Q) != 0u) return -1;
    if (d->num_rows < 0 || d->num_rows > (INT32_MAX - 48)) return -1;
    if (d->max_pages <= 0 || d->max_pages > (INT32_MAX / 4)) return -1;
    if (d->max_blks <= 0 || d->max_blks > (INT32_MAX - 511)) return -1;
    if (d->topk_blks <= 0 || d->topk_blks > 512 || d->topk_blks > d->max_blks) return -1;
    if (d->max_aic < 0 || d->max_aiv < 0) return -1;
    if (d->num_rows == 0) return 0;
    if (!d->idx_q || !d->idx_k_comp || !d->block_table_i32 || !d->positions_i32 ||
        !d->tok_to_seq_i32 || !d->scores_f32 || !d->sparse_blks_i32 || !d->ws) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(d->ws) & 63u) != 0u) return -1;

    const int32_t q_group = ((d->flags & RAWOPS_Q4_IDX_CUBE_GROUP_Q) != 0u) ? 16 : 1;
    const int64_t n_chunks = (static_cast<int64_t>(d->num_rows) + q_group - 1) / q_group;
    const int32_t n_tiles = (d->max_blks + 127) / 128;
    const int32_t cap = (d->max_aic > 0 && d->max_aic <= kQ4DefaultAic) ? d->max_aic : kQ4DefaultAic;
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
    if (d->ws_bytes < needed_ws) return -2;

    auto st = reinterpret_cast<aclrtStream>(stream);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_mix_qsa_idx_score)(
        grid, st,
        mut(d->idx_q), mut(d->idx_k_comp), mut(d->block_table_i32),
        mut(d->positions_i32), mut(d->tok_to_seq_i32), d->scores_f32, d->ws,
        d->num_rows, d->max_pages, d->max_blks, q_group, tile_splits));
    uint32_t bd_tk = q4_clamp_aiv(d->num_rows, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_q4_topk512_i32)(
        bd_tk, st, d->scores_f32, d->sparse_blks_i32, d->num_rows, d->max_blks, d->topk_blks));
    return 0;
}

int32_t rawops_q4_tp_sample_prep(const rawops_q4_tp_sample_prep_desc_t* d, void* stream) {
    constexpr int64_t kP2pDataSlotBytes = 8LL * 1024 * 1024;
    if (!d || d->struct_size < sizeof(*d)) return -1;
    if (!d->local_logits_bf16 || !d->temps_f32 || !d->local_pack_buf || !d->gathered_out_buf) return -1;
    if (d->T <= 0 || d->vocab_per_rank < 16) return -1;
    if (d->world_size <= 0 || d->world_size > 16 || d->rank < 0 || d->rank >= d->world_size) return -1;
    if (d->world_size > 1) {
        if (!d->peer_ptrs || !d->epoch_buf) return -1;
        if (static_cast<int64_t>(d->world_size) * static_cast<int64_t>(d->T) *
                static_cast<int64_t>(RAWOPS_Q4_SAMPLE_PACK_WORDS) * 4LL > kP2pDataSlotBytes) {
            return -1;
        }
    }
    auto st = reinterpret_cast<aclrtStream>(stream);
    uint32_t bd_loc = q4_clamp_aiv(d->T, d->max_aiv);
    aclError err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_q4_local_sample_topk128)(
        bd_loc, st,
        mut(d->local_logits_bf16), mut(d->temps_f32),
        mut(d->pen_cols_i32), mut(d->pen_vals_f32), mut(d->pen_cnt_i32),
        mut(d->mask_flags_u8), mut(d->mask_bits_u32),
        d->local_pack_buf,
        d->T, d->vocab_per_rank, d->rank * d->vocab_per_rank,
        d->max_pen, d->mask_stride_words, static_cast<int32_t>(d->flags)));
    if (err != ACL_SUCCESS) return -1;
    if (d->world_size > 1) {
        // RAWOPS_Q4_SAMPLE_PACK_WORDS = 264 int32 = 1056 bytes = 528 BF16 elements
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_push_sync)(
            static_cast<uint32_t>(d->world_size), st,
            d->local_pack_buf, mut(d->peer_ptrs), d->epoch_buf,
            d->T, RAWOPS_Q4_SAMPLE_PACK_WORDS * 2, d->rank, d->world_size));
        if (err != ACL_SUCCESS) return -1;
    }
    uint32_t bd_g = q4_clamp_aiv(static_cast<int64_t>(d->T) * d->world_size, d->max_aiv);
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_q4_p2p_gather_sample_pack)(
        bd_g, st,
        d->local_pack_buf, mut(d->peer_ptrs), d->epoch_buf, d->gathered_out_buf,
        d->T, RAWOPS_Q4_SAMPLE_PACK_WORDS, d->rank, d->world_size));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

int32_t rawops_q4_mtp_fuse_streams(const rawops_q4_mtp_fuse_streams_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_rows < 0 || d->num_rows > (INT32_MAX - 48) / 4 ||
        d->H <= 0 || d->H > 4096 || (d->H & 15) != 0 || d->max_aiv < 0) return -1;
    if (d->num_rows == 0) return 0;
    if (!d->fc_emb || !d->fc_hid || !d->out) return -1;
    uint32_t bd = q4_clamp_aiv(static_cast<int64_t>(d->num_rows) * 4, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_mtp_fuse_streams)(
        bd, reinterpret_cast<aclrtStream>(stream),
        mut(d->fc_emb), mut(d->fc_hid), d->out, d->num_rows, d->H));
    return 0;
}

int32_t rawops_q4_mtp_idx_k_tail_copy(const rawops_q4_mtp_idx_k_tail_copy_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_seqs < 0 || d->num_seqs > (INT32_MAX - 48) ||
        (d->restore_mode != 0 && d->restore_mode != 1) || d->max_aiv < 0) return -1;
    if (d->num_seqs == 0) return 0;
    if (!d->tails_bf16 || !d->saved_bf16 || !d->req_slots_i32) return -1;
    uint32_t bd = q4_clamp_aiv(d->num_seqs, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_mtp_idx_k_tail_copy)(
        bd, reinterpret_cast<aclrtStream>(stream),
        d->tails_bf16, d->saved_bf16, mut(d->req_slots_i32), d->num_seqs, d->restore_mode));
    return 0;
}

int32_t rawops_q4_batch_rollback_states(const rawops_q4_batch_rollback_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (d->num_rb < 0 || d->num_rb > (INT32_MAX - 48) ||
        d->n_gdn_layers < 0 || d->n_gdn_layers > 1024 ||
        d->n_qsa_layers < 0 || d->n_qsa_layers > 1024 ||
        d->max_aiv < 0) return -1;
    if (d->max_slots_state <= 0 || d->max_slots_save <= 0 || d->max_slots_save_ssm <= 0) return -1;
    if (d->n_v <= 0 || d->n_v > 64 ||
        d->conv_dim <= 0 || d->conv_dim > 1048576 || (d->conv_dim & 15) != 0 ||
        d->hc_hidden <= 0 || d->hc_hidden > 1048576 || (d->hc_hidden & 15) != 0) return -1;
    const int64_t gdn_ssm_tasks = d->save_ssm_deltas
        ? (static_cast<int64_t>(d->num_rb) * static_cast<int64_t>(d->n_gdn_layers) * static_cast<int64_t>(d->n_v))
        : 0;
    const int64_t gdn_conv_tasks = static_cast<int64_t>(d->num_rb) * static_cast<int64_t>(d->n_gdn_layers);
    const int64_t total_tasks = gdn_ssm_tasks + gdn_conv_tasks + static_cast<int64_t>(d->num_rb);
    if (total_tasks > static_cast<int64_t>(INT32_MAX - 48)) return -1;
    if (d->num_rb == 0) return 0;
    if (!d->ssm_states || !d->save_ssm_states || !d->conv_states || !d->save_conv_states ||
        !d->idx_k_tails || !d->save_idx_k_tails || !d->ple_conv_state || !d->save_ple_conv ||
        !d->ple_tok_hist || !d->save_ple_hist || !d->dst_slots_i32 || !d->src_slots_i32) {
        return -1;
    }
    uint32_t bd = q4_clamp_aiv(total_tasks, d->max_aiv);
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_batch_rollback_states)(
        bd, reinterpret_cast<aclrtStream>(stream),
        d->ssm_states, mut(d->save_ssm_states), mut(d->save_ssm_deltas),
        d->conv_states, mut(d->save_conv_states),
        d->idx_k_tails, mut(d->save_idx_k_tails),
        d->ple_conv_state, mut(d->save_ple_conv),
        d->ple_tok_hist, mut(d->save_ple_hist),
        mut(d->dst_slots_i32), mut(d->src_slots_i32),
        d->num_rb, d->n_gdn_layers, d->n_qsa_layers,
        d->max_slots_state, d->max_slots_save, d->max_slots_save_ssm,
        d->n_v, d->conv_dim, d->hc_hidden));
    return 0;
}

int32_t rawops_q4_stage_verify_rollback_mtp(const rawops_q4_stage_verify_mtp_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(*d) || d->flags != 0u) return -1;
    if (!d->out_tokens_i32 || !d->token_ids_i64 || !d->positions_i32 || !d->req_slots_i32 ||
        !d->qsl_i32 || !d->runner_bt_i32 || !d->rb_dst_i32 || !d->rb_src_i32 ||
        !d->mtp_tokens_i64 || !d->mtp_positions_i32 || !d->mtp_req_slots_i32 ||
        !d->mtp_slot_mapping_i64 || !d->mtp_row_seq_ids_i32 || !d->mtp_accept_src_rows_i64 ||
        !d->mtp_qsl_i32 || !d->mtp_bt_i32 || !d->mtp_batch_last_rows_i64 ||
        !d->mtp_tail_req_slots_i32 || !d->mtp_tail_positions_i32 || !d->mtp_tail_slot_mapping_i64) {
        return -1;
    }
    if (d->num_seqs <= 0 || d->mtp_bucket < d->num_seqs || d->mtp_bucket > 128) return -1;
    if (d->k_draft <= 0 || d->k_draft > 3) return -1;
    const int64_t mtp_max_rows = static_cast<int64_t>(d->mtp_bucket) * static_cast<int64_t>(d->k_draft + 1);
    if (mtp_max_rows <= 0 || mtp_max_rows > 1024) return -1;
    if (d->total_verify_rows <= 0 || d->total_verify_rows > mtp_max_rows) return -1;
    if (d->active_pages <= 0 || d->active_pages > 2048 || d->bt_stride < d->active_pages) return -1;
    if (d->page_block_tokens <= 0 || d->dummy_slot < 0 || d->dummy_kv_page < 0 ||
        d->tail_stride < d->mtp_bucket) return -1;
    RAWOPS_Q4_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(qwen4_stage_verify_rollback_mtp)(
        1u, reinterpret_cast<aclrtStream>(stream),
        mut(d->out_tokens_i32), mut(d->token_ids_i64), mut(d->positions_i32),
        mut(d->req_slots_i32), mut(d->qsl_i32), mut(d->runner_bt_i32),
        d->rb_dst_i32, d->rb_src_i32,
        d->mtp_tokens_i64, d->mtp_positions_i32, d->mtp_req_slots_i32,
        d->mtp_slot_mapping_i64, d->mtp_row_seq_ids_i32, d->mtp_accept_src_rows_i64,
        d->mtp_qsl_i32, d->mtp_bt_i32, d->mtp_batch_last_rows_i64,
        d->mtp_tail_req_slots_i32, d->mtp_tail_positions_i32, d->mtp_tail_slot_mapping_i64,
        d->num_seqs, d->mtp_bucket, d->total_verify_rows, d->k_draft,
        d->bt_stride, d->active_pages, d->page_block_tokens,
        d->dummy_slot, d->dummy_kv_page, d->tail_stride));
    return 0;
}

}  // extern "C"
