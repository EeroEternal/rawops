// Descriptor C-ABI v6 for Native Zero-PyTorch Qwen3.8-Flash-Next (`qwen4_moe`) on Ascend 910C.
// Every entry point takes <= 2 pointer arguments (ftlc -fdlopen compatible, pure C POD structs).

#pragma once

#include "rawops/rawops_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_Q4_ABI_VERSION 1u

// 1. Weight prep: [N, K] BF16 ND -> FRACTAL_NZ
//    transpose_to_kn == 0 : [K/16, N/16, 16(n0), 16(k0)]  (for RAWOPS_GEMM_TRANS_B | RAWOPS_GEMM_B_IS_NZ)
//    transpose_to_kn == 1 : [N/16, K/16, 16(k0), 16(n0)]  (for RAWOPS_GEMM_B_IS_NZ, trans_b=0)
typedef struct rawops_q4_nd_to_nz_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* src_bf16;
    void*       dst_nz;
    int32_t     N;
    int32_t     K;
    int32_t     transpose_to_kn;
    int32_t     max_aiv;
} rawops_q4_nd_to_nz_desc_t;

// Flag for rawops_q4_quant_pack_w8a8_desc_t: src_bf16 holds pre-quantized [E, N, K] INT8
// weights (e.g. ModelSlim W8A8_DYNAMIC) to pack directly into zZ fractal without re-quantizing
// (dst_sc_f32 is ignored and may be NULL).
#define RAWOPS_Q4_PACK_PREQUANT_I8 (1u << 0)

// 2. Weight prep: [E, N, K] BF16 -> per-row symmetric INT8 zZ fractal [E, N/256, K/KT, 4, 4, KT/32, 16, 32] + [E, N] FP32 scale
typedef struct rawops_q4_quant_pack_w8a8_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* src_bf16;
    void*       dst_nz_i8;
    void*       dst_sc_f32;
    int32_t     E;
    int32_t     N;
    int32_t     K;
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_quant_pack_w8a8_desc_t;

// 3. Token Embedding lookup + 4-stream HC broadcast: tokens_i64[T] -> hyper[T, 4*H] BF16
typedef struct rawops_q4_embed_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* tokens_i64;
    const void* embed_w;
    void*       hyper_out;
    int32_t     T;
    int32_t     H;
    int32_t     vocab_size;
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_embed_desc_t;

// 4. Gather rows: dst[i, :] = src[indices_i64[i], :]
typedef struct rawops_q4_gather_rows_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* src_bf16;
    const void* indices_i64;
    void*       dst_bf16;
    int32_t     num_out;
    int32_t     D;
    int32_t     max_aiv;
} rawops_q4_gather_rows_desc_t;

// 5. Device token self-bootstrap (STEP_FLAG_DEVICE_TOKENS):
//    mode == 0: gather tokens_i64[i] = (i < num_seqs) ? slot_last_tok[req_slots[i]] : 0 (for i in [0, bucket))
//    mode == 1: scatter slot_last_tok[req_slots[i]] = out_tokens_i32[i * 2] (for i in [0, num_seqs))
typedef struct rawops_q4_dev_tok_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    void*       slot_last_tok_i64;
    const void* req_slots_i32;
    void*       tokens_i64;
    const void* out_tokens_i32;
    int32_t     num_seqs;
    int32_t     bucket;
    int32_t     mode;
    int32_t     reserved;
} rawops_q4_dev_tok_desc_t;

// 6. GroupedGemmaRMSNorm: x[T, 4, H], w[4*H] -> out[T, 4, H]
typedef struct rawops_q4_grouped_rmsnorm_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* x;
    const void* w;
    void*       out;
    int32_t     num_rows;
    int32_t     H;
    float       eps;
    int32_t     max_aiv;
} rawops_q4_grouped_rmsnorm_desc_t;

// 7. HC Down Activation (fallback for M > 48 or standalone)
typedef struct rawops_q4_hc_down_vec_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* down_inj;
    void*       low_out;
    void*       inj_out;   // optional (NULL if has_inject == 0)
    int32_t     num_rows;
    int32_t     stride;
    int32_t     hc_low;
    int32_t     max_aiv;
} rawops_q4_hc_down_vec_desc_t;

// 8. HC Up Mix Mean: up[T, 4, H], h_norm[T, 4, H] -> mixed[T, H]
typedef struct rawops_q4_hc_up_mix_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* up;
    const void* h_norm;
    void*       mixed_out;
    int32_t     num_rows;
    int32_t     H;
    int32_t     max_aiv;
} rawops_q4_hc_up_mix_desc_t;

// 9. Standalone HC Combine + optional GroupedGemmaRMSNorm (world_size == 1 or post-AR)
typedef struct rawops_q4_hc_combine_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    void*       hyper;
    const void* sub_out;
    const void* inj;
    const void* next_w;      // optional
    void*       next_h_norm; // optional
    int32_t     num_rows;
    int32_t     H;
    float       eps;
    int32_t     max_aiv;
} rawops_q4_hc_combine_desc_t;

// 10. Standalone P2P AllReduce BF16 (for PLE ple_emb)
typedef struct rawops_q4_p2p_ar_bf16_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* local_in;
    const void* peer_ptrs;
    void*       epoch_buf;
    void*       out_bf16;
    int32_t     T;
    int32_t     H;
    int32_t     rank;
    int32_t     world_size;
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_p2p_ar_bf16_desc_t;

// Optional speculative verify intermediate state-save flag for recurrent ops
// (PLE hist, PLE conv, GDN conv, GDN recurrence, QSA prologue).
#define RAWOPS_Q4_SAVE_STATES (1u << 1)

// 11. PLE N-gram lookup
typedef struct rawops_q4_ple_ngram_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* tokens_i64;
    const void* positions_i32;
    const void* qsl_i32;
    const void* req_slots_i32;
    void*       tok_hist_i64;
    void*       tok_triples_i64;
    const void* layer_mult_i64;
    const void* vocab_sizes_i64;
    const void* offsets_i64;
    const void* ngram_shard_bf16;
    void*       out_emb_bf16;
    int32_t     num_seqs;
    int32_t     num_rows;
    int64_t     row_start;
    int64_t     row_end;
    int64_t     eos_id;
    int32_t     is_decode;
    int32_t     H;
    int32_t     max_aiv;
    int32_t     reserved;
    void*       save_tok_hist_i64; // optional [save_slots, 2] I64 when flags & RAWOPS_Q4_SAVE_STATES
} rawops_q4_ple_ngram_desc_t;

// 12. PLE signed-sqrt gate + norm
typedef struct rawops_q4_ple_gate_norm_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* key_raw;
    const void* val_raw;
    const void* hyper;
    const void* norm_key_w;
    const void* norm_query_w;
    const void* norm_conv_w;
    void*       gv_out;
    void*       gvn_out;
    int32_t     num_rows;
    int32_t     H;
    float       eps;
    int32_t     max_aiv;
} rawops_q4_ple_gate_norm_desc_t;

// 13. PLE dilated conv1d + add to hyper
typedef struct rawops_q4_ple_conv_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* gv;
    const void* gvn;
    const void* conv_w;
    void*       conv_state;
    void*       hyper;
    const void* qsl_i32;
    const void* req_slots_i32;
    const void* positions_i32;
    int32_t     num_seqs;
    int32_t     num_rows;
    int32_t     hc_hidden;
    int32_t     is_decode;
    int32_t     max_aiv;
    int32_t     reserved;
    void*       save_conv_state; // optional [save_slots, 9, hc_hidden] BF16 when flags & RAWOPS_Q4_SAVE_STATES
} rawops_q4_ple_conv_desc_t;

// 14. GDN causal conv1d
//     RAWOPS_Q4_GDN_APC_SAVE contract (when num_apc_ckpts > 0):
//       - Requires !is_decode, !(flags & RAWOPS_Q4_SAVE_STATES), num_rows >= 16,
//         1 <= num_seqs <= 512, 0 <= num_apc_ckpts <= 1024, conv_dim divisible by
//         prefill chunk (1280/640/512/256), conv_dim <= proj_dim <= INT32_MAX / 2,
//         and non-NULL apc_conv_states / apc_src_rows_i32 / apc_dst_ids_i32.
//       - Preconditions: every apc_src_rows_i32[i] must lie in [seq_beg + 2, seq_end - 1]
//         (3rd row through last row of its owning sequence) so [abs_row - 2 .. abs_row]
//         stays within that sequence; every apc_dst_ids_i32[i] must be a valid,
//         pairwise-distinct checkpoint pool index in [0, n_ckpt).
#define RAWOPS_Q4_GDN_RING4    (1u << 0)
#define RAWOPS_Q4_GDN_APC_SAVE (1u << 2)

typedef struct rawops_q4_gdn_conv_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* qkvzba;
    const void* conv_w;
    void*       conv_states;
    void*       out_bf16;
    const void* qsl_i32;
    const void* req_slots_i32;
    const void* positions_i32;
    int32_t     num_seqs;
    int32_t     num_rows;
    int32_t     conv_dim;
    int32_t     proj_dim;
    int32_t     is_decode;
    int32_t     max_aiv;
    int32_t     reserved;
    void*       save_conv_states; // optional [save_slots, 3, conv_dim] BF16 when flags & RAWOPS_Q4_SAVE_STATES
    void*       apc_conv_states;  // optional [n_ckpt, 3, conv_dim] BF16 when flags & RAWOPS_Q4_GDN_APC_SAVE
    const void* apc_src_rows_i32; // optional [num_apc_ckpts] I32 in [seq_beg + 2, seq_end - 1]
    const void* apc_dst_ids_i32;  // optional [num_apc_ckpts] I32 pairwise-distinct checkpoint pool IDs
    int32_t     num_apc_ckpts;    // 0..1024 when flags & RAWOPS_Q4_GDN_APC_SAVE
    int32_t     reserved2;
} rawops_q4_gdn_conv_desc_t;

// 15. GDN delta recurrence + gated RMSNorm (supports zero-SyncAll Dv-split when v_splits in {2,4,8} and y_raw != NULL)
typedef struct rawops_q4_gdn_rec_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* qkv_conv;
    const void* qkvzba;
    void*       ssm_states;
    const void* a_log;
    const void* dt_bias;
    const void* norm_w;
    void*       out_bf16;
    const void* qsl_i32;
    const void* req_slots_i32;
    const void* positions_i32;
    void*       y_raw;         // optional [num_rows, n_v * 128] BF16 scratch for v_splits > 1
    int32_t     num_seqs;
    int32_t     num_rows;
    int32_t     n_k;
    int32_t     n_v;
    int32_t     conv_dim;
    int32_t     proj_dim;
    float       eps;
    int32_t     gate_is_sigmoid;
    int32_t     is_decode;
    int32_t     v_splits;      // 1 = fused single-kernel, 2/4/8 = 48-core pure AIV_ONLY Dv-split
    int32_t     max_aiv;
    void*       save_ssm_states; // optional [save_ssm_slots, n_v, 128, 128] FP32 when flags & RAWOPS_Q4_SAVE_STATES
    void*       save_ssm_deltas; // optional [save_ssm_slots, n_v, 3, 264] FP32 compact delta rollback
} rawops_q4_gdn_rec_desc_t;

// 15b. Fused GDN Decode (pure AIV_ONLY, Ring4 conv_states):
//      causal conv1d + SiLU + Q/K L2 norm + decay/beta + 128x128 delta recurrence + gated RMSNorm
//      in ONE single AIV kernel (zero conv_out HBM round-trip, overlapped S load/store).
typedef struct rawops_q4_gdn_decode_fused_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* qkvzba;
    const void* conv_w;
    void*       conv_states;   // [state_slots, 4, conv_dim] BF16 (Ring4 indexed by pos & 3)
    void*       ssm_states;    // [state_slots, n_v, 128, 128] FP32
    const void* a_log;
    const void* dt_bias;
    const void* norm_w;
    void*       out_bf16;
    const void* req_slots_i32;
    const void* positions_i32;
    int32_t     num_seqs;
    int32_t     n_k;
    int32_t     n_v;
    int32_t     conv_dim;
    int32_t     proj_dim;
    float       eps;
    int32_t     gate_is_sigmoid;
    int32_t     max_aiv;
} rawops_q4_gdn_decode_fused_desc_t;

// 15c. Cube-Accelerated MIX_AIC_1_2 Chunkwise WY GDN Prefill (BT=64, DK=128, DV=128) + Gated RMSNorm
//      Contract:
//        - 0 <= num_seqs <= INT32_MAX - 16, 0 <= num_rows <= INT32_MAX - 48 (0 is a validated no-op),
//          1 <= n_k <= n_v <= 32, (n_v % n_k) == 0,
//          conv_dim >= (2 * n_k + n_v) * 128, conv_dim <= 1048576, (conv_dim & 15) == 0,
//          proj_dim >= conv_dim + n_v * 128 + 2 * n_v, proj_dim <= INT32_MAX / 2, (proj_dim & 15) == 0,
//          max_aic >= 0 (0 defaults to target build's AIC count; > target AIC clamps to it,
//          query rawops_get_info().aic_cores), max_aiv >= 0, flags == 0.
//        - ws must be 64-byte aligned with ws_bytes >= grid * 384 KiB (returns -2 if too small).
//        - Preconditions: qsl_i32[0..num_seqs] is monotonically non-decreasing with qsl_i32[0] == 0
//          and qsl_i32[num_seqs] == num_rows; all non-empty sequences (qsl_i32[s+1] > qsl_i32[s])
//          must have valid, mutually distinct req_slots_i32[s] (no two sequences sharing a state slot).
typedef struct rawops_q4_gdn_prefill_cube_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* qkv_conv;      // [num_rows, conv_dim] BF16
    const void* qkvzba;        // [num_rows, proj_dim] BF16
    void*       ssm_states;    // [state_slots, n_v, 128, 128] FP32
    const void* a_log;         // [n_v] FP32
    const void* dt_bias;       // [n_v] FP32
    const void* norm_w;        // [128] FP32
    void*       y_raw;         // [num_rows, n_v * 128] BF16 scratch
    void*       out_bf16;      // [num_rows, n_v * 128] BF16 output
    const void* qsl_i32;       // [num_seqs + 1] I32
    const void* req_slots_i32; // [num_seqs] I32
    const void* positions_i32; // [num_rows] I32
    void*       ws;            // L2-resident scratch (64B aligned, >= grid * 384 KiB)
    uint64_t    ws_bytes;
    int32_t     num_seqs;
    int32_t     num_rows;
    int32_t     n_k;
    int32_t     n_v;
    int32_t     conv_dim;
    int32_t     proj_dim;
    float       eps;
    int32_t     gate_is_sigmoid;
    int32_t     max_aic;
    int32_t     max_aiv;
} rawops_q4_gdn_prefill_cube_desc_t;

// 16. QSA prologue: Q/K/idx_q norm + partial NeoX RoPE(64) + KV scatter + Block-4 idx_k compress
typedef struct rawops_q4_qsa_prologue_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* qkv_idx;
    const void* q_norm_w;
    const void* k_norm_w;
    const void* idx_q_norm_w;
    const void* idx_k_norm_w;
    const void* cos_sin_f32;
    const void* positions_i32;
    const void* slot_mapping_i64;
    const void* qsl_i32;
    const void* req_slots_i32;
    void*       q_out;
    void*       gate_out;
    void*       idx_q_out;
    void*       k_cache;
    void*       v_cache;
    void*       idx_k_tails;
    void*       idx_k_comp_cache;
    int32_t     num_rows;
    int32_t     num_seqs;
    int32_t     n_q;
    int32_t     n_kv;
    int64_t     kv_head_stride;
    int32_t     qkv_idx_dim;
    float       eps;
    int32_t     is_decode;
    int32_t     max_aiv;
    void*       save_idx_k_tails; // optional [save_slots, 3, 128] BF16 when flags & RAWOPS_Q4_SAVE_STATES
} rawops_q4_qsa_prologue_desc_t;

// 17. QSA Paged GQA (dense or sparse, optional Split-K)
typedef struct rawops_q4_qsa_gqa_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* q;
    const void* gate;
    const void* k_cache;
    const void* v_cache;
    const void* block_table_i32;
    const void* positions_i32;
    const void* tok_to_seq_i32;
    const void* sparse_blks_i32; // optional (NULL = dense)
    void*       part_o_f32;      // optional (required if num_splits > 1)
    void*       part_m_f32;
    void*       part_l_f32;
    void*       out_bf16;
    int32_t     num_rows;
    int32_t     Hq;
    int32_t     max_pages;
    int32_t     max_sparse_blks;
    int32_t     num_splits;
    float       sm_scale;
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_qsa_gqa_desc_t;

// 17b. Cube-Accelerated MIX_AIC_1_2 QSA Paged GQA (dense with Q-row grouping + Block-4 sparse + Split-K)
//      Contract:
//        - 0 <= num_rows <= INT32_MAX - 16 (0 is a no-op after descriptor validation),
//          1 <= Hq <= 16, 1 <= max_pages <= INT32_MAX / 16, 1 <= num_splits <= 64,
//          0 <= max_sparse_blks <= INT32_MAX - 128,
//          max_aic >= 0 (0 defaults to target build's AIC count; > target AIC clamps to it,
//          query rawops_get_info().aic_cores), max_aiv >= 0.
//        - When num_splits > 1, num_rows * Hq <= INT32_MAX - 48 and
//          ceil(num_rows / q_group) * num_splits <= INT32_MAX.
//        - flags in {0, RAWOPS_Q4_QSA_CUBE_GROUP_Q}. RAWOPS_Q4_QSA_CUBE_GROUP_Q packs
//          q_group = 16 / Hq consecutive same-sequence rows per Cube tile ONLY when dense
//          (sparse_blks_i32 == NULL || max_sparse_blks == 0), num_splits == 1, and Hq <= 8;
//          otherwise q_group = 1.
//        - ws must be 64-byte aligned with ws_bytes >= grid * 192 KiB
//          (grid = min(eff_max_aic, ceil(num_rows / q_group) * num_splits); returns -2 if too small).
//        - Dense paged loads read full 16-token physical pages, so unused trailing slots of an
//          allocated partial last page in k_cache/v_cache must hold finite BF16 values (no NaN/Inf).
//        - Visible KV length (positions_i32[r] + 1) is safely clamped to [0, max_pages * 16].
#define RAWOPS_Q4_QSA_CUBE_GROUP_Q  (1u << 0)

typedef struct rawops_q4_qsa_gqa_cube_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* q;
    const void* gate;
    const void* k_cache;
    const void* v_cache;
    const void* block_table_i32;
    const void* positions_i32;
    const void* tok_to_seq_i32;
    const void* sparse_blks_i32; // optional (NULL = dense)
    void*       part_o_f32;      // optional (required if num_splits > 1)
    void*       part_m_f32;
    void*       part_l_f32;
    void*       out_bf16;
    void*       ws;              // L2-resident scratch (>= grid * 192 KiB)
    uint64_t    ws_bytes;
    int32_t     num_rows;
    int32_t     Hq;
    int32_t     max_pages;
    int32_t     max_sparse_blks;
    int32_t     num_splits;
    float       sm_scale;
    int32_t     max_aic;
    int32_t     max_aiv;
} rawops_q4_qsa_gqa_cube_desc_t;

// 18. MoE Router FP32 softmax + Top-K renorm + Shared Expert Gate/SwiGLU
typedef struct rawops_q4_router_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* router_shared;
    void*       topk_w_f32;
    void*       topk_ids_i32;
    void*       shared_gate_f32;
    void*       shared_act_bf16;
    int32_t     num_rows;
    int32_t     num_experts;
    int32_t     top_k;
    int32_t     sh_inter;
    int32_t     row_stride;
    int32_t     max_aiv;
} rawops_q4_router_desc_t;

// 19. TP Greedy Top-2 Argmax across world_size ranks via P2P staging buffer
typedef struct rawops_q4_tp_top2_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* local_logits_bf16; // [T, vocab_per_rank] BF16
    const void* peer_ptrs;         // [world_size] uint64_t P2P staging pointers
    void*       epoch_buf;         // [RAWOPS_P2P_EPOCH_BYTES]
    void*       local_pack_buf;    // [T * 8] int32_t (32B aligned per row)
    void*       out_tokens_i32;    // [T, 2] int32_t
    void*       out_logprobs_u32;  // [T, 2] uint32_t (IEEE-754 float bits of top-2 logits)
    int32_t     T;
    int32_t     vocab_per_rank;
    int32_t     rank;
    int32_t     world_size;
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_tp_top2_desc_t;

// 20. QSA Long-Context Block-4 Sparse Indexer: idx_q + idx_k_comp -> scores_f32 -> topk sparse_blks_i32
typedef struct rawops_q4_qsa_sparse_idx_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* idx_q;           // [num_rows, 4, 128] BF16
    const void* idx_k_comp;      // [num_pages, 4, 128] BF16
    const void* block_table_i32; // [num_seqs, max_pages] I32
    const void* positions_i32;   // [num_rows] I32
    const void* tok_to_seq_i32;  // [num_rows] I32
    void*       scores_f32;      // [num_rows, max_blks] FP32 scratch
    void*       sparse_blks_i32; // [num_rows, topk_blks] I32 output
    int32_t     num_rows;
    int32_t     max_pages;
    int32_t     max_blks;        // >= topk_blks (e.g. 1024..8192)
    int32_t     topk_blks;       // <= 512 (512 for 2048 budget / 4)
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_qsa_sparse_idx_desc_t;

// 20b. Cube-Accelerated MIX_AIC_1_2 QSA Long-Context Block-4 Sparse Indexer
//      Contract:
//        - 0 <= num_rows <= INT32_MAX - 48 (0 is a no-op after validation),
//          1 <= max_pages <= INT32_MAX / 4, 1 <= max_blks <= INT32_MAX - 511,
//          1 <= topk_blks <= 512, topk_blks <= max_blks,
//          max_aic >= 0 (0 defaults to target build's AIC count; > target AIC clamps to it,
//          query rawops_get_info().aic_cores), max_aiv >= 0.
//        - flags in {0, RAWOPS_Q4_IDX_CUBE_GROUP_Q}. RAWOPS_Q4_IDX_CUBE_GROUP_Q packs up to 16
//          consecutive same-sequence rows per Mmad(64, 128, 128) tile (ideal for prefill).
//        - ws must be 64-byte aligned with ws_bytes >= grid * 128 KiB (returns -2 if too small).
//        - Visible blocks ((positions_i32[r] + 1) >> 2) are safely clamped to [0, min(max_pages * 4, max_blks)].
#define RAWOPS_Q4_IDX_CUBE_GROUP_Q  (1u << 0)

typedef struct rawops_q4_qsa_sparse_idx_cube_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* idx_q;           // [num_rows, 4, 128] BF16
    const void* idx_k_comp;      // [num_pages, 4, 128] BF16
    const void* block_table_i32; // [num_seqs, max_pages] I32
    const void* positions_i32;   // [num_rows] I32
    const void* tok_to_seq_i32;  // [num_rows] I32
    void*       scores_f32;      // [num_rows, max_blks] FP32 scratch
    void*       sparse_blks_i32; // [num_rows, topk_blks] I32 output
    void*       ws;              // L2-resident scratch (64B aligned, >= grid * 128 KiB)
    uint64_t    ws_bytes;
    int32_t     num_rows;
    int32_t     max_pages;
    int32_t     max_blks;        // >= topk_blks (e.g. 1024..8192)
    int32_t     topk_blks;       // 1..512
    int32_t     max_aic;
    int32_t     max_aiv;
} rawops_q4_qsa_sparse_idx_cube_desc_t;

// 21. Distributed TP Top-128 Candidate + Full-Vocab Partition Prep (for exact stochastic/penalty/mask sampling)
//     Each row packs 264 int32s (1056 bytes, 32B aligned = 528 BF16 elems for P2P push):
//       [0..127] = top-128 logits (f32 bits), [128..255] = global token IDs,
//       [256] = local_max (f32 bits), [257] = local_sum_exp (f32 bits), [258..263] = 0
#define RAWOPS_Q4_SAMPLE_TOPK       128
#define RAWOPS_Q4_SAMPLE_PACK_WORDS 264

typedef struct rawops_q4_tp_sample_prep_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;             // bit0=has_penalty, bit1=has_logit_mask
    const void* local_logits_bf16; // [T, vocab_per_rank] BF16
    const void* temps_f32;         // [T] FP32 (<=0 means greedy, skips sum_exp pass)
    const void* pen_cols_i32;      // optional [T, max_pen] local col indices in [0, vocab_per_rank)
    const void* pen_vals_f32;      // optional [T, max_pen] precomputed (freq*cnt + pres) penalties
    const void* pen_cnt_i32;       // optional [T] number of local penalty entries per row
    const void* mask_flags_u8;     // optional [T] uint8 (non-zero activates logit mask for row)
    const void* mask_bits_u32;     // optional [T, mask_stride_words] uint32 bitmask
    const void* peer_ptrs;         // [world_size] uint64_t P2P staging pointers
    void*       epoch_buf;         // [RAWOPS_P2P_EPOCH_BYTES]
    void*       local_pack_buf;    // [T, RAWOPS_Q4_SAMPLE_PACK_WORDS] int32_t
    void*       gathered_out_buf;  // [T, world_size, RAWOPS_Q4_SAMPLE_PACK_WORDS] int32_t
    int32_t     T;
    int32_t     vocab_per_rank;
    int32_t     max_pen;
    int32_t     mask_stride_words;
    int32_t     rank;
    int32_t     world_size;
    int32_t     max_aiv;
    int32_t     reserved;
} rawops_q4_tp_sample_prep_desc_t;

// 22. Ungrouped Gemma RMSNorm (for MTP pre_fc_norm_embedding [H] & pre_fc_norm_hidden [4*H])
//     Contract: flags == 0, 0 <= num_rows <= INT32_MAX - 48, 64 <= D <= 10240, (D & 63) == 0, max_aiv >= 0.
typedef struct rawops_q4_ungrouped_rmsnorm_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* x;               // [num_rows, D] BF16
    const void* w;               // [D] BF16
    void*       out;             // [num_rows, D] BF16
    int32_t     num_rows;
    int32_t     D;
    float       eps;
    int32_t     max_aiv;
} rawops_q4_ungrouped_rmsnorm_desc_t;

// 23. MTP 4-stream residual fusion: out[r, b, d] = bf16(fc_emb[r, d] + fc_hid[r, b, d])
//     Contract: flags == 0, 0 <= num_rows <= (INT32_MAX - 48) / 4, 1 <= H <= 4096, (H & 15) == 0, max_aiv >= 0.
typedef struct rawops_q4_mtp_fuse_streams_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* fc_emb;          // [num_rows, H] BF16
    const void* fc_hid;          // [num_rows, 4, H] BF16
    void*       out;             // [num_rows, 4, H] BF16
    int32_t     num_rows;
    int32_t     H;
    int32_t     max_aiv;
} rawops_q4_mtp_fuse_streams_desc_t;

// 24. MTP QSA idx_k_tails save (restore_mode=0) / restore (restore_mode=1) for ACLGraph tail steps
//     Contract: flags == 0, 0 <= num_seqs <= INT32_MAX - 48, restore_mode in {0, 1}, max_aiv >= 0.
typedef struct rawops_q4_mtp_idx_k_tail_copy_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    void*       tails_bf16;      // [state_slots, 3, 128] BF16
    void*       saved_bf16;      // [num_seqs, 3, 128] BF16
    const void* req_slots_i32;   // [num_seqs] I32
    int32_t     num_seqs;
    int32_t     restore_mode;    // 0 = save tails[slot] -> saved[s], 1 = restore saved[s] -> tails[slot]
    int32_t     max_aiv;
} rawops_q4_mtp_idx_k_tail_copy_desc_t;

// 25. Single-launch Fused Batch State Rollback (and Hybrid APC full-state copy when save_ssm_deltas == NULL)
//     Contract: flags == 0, 0 <= num_rb <= INT32_MAX - 48, 0 <= n_gdn_layers <= 1024,
//               0 <= n_qsa_layers <= 1024, 1 <= n_v <= 64, max_slots_* > 0,
//               1 <= conv_dim, hc_hidden <= 1048576 (16-aligned), max_aiv >= 0,
//               total_tasks = (save_ssm_deltas ? num_rb*n_gdn_layers*n_v : 0) + num_rb*n_gdn_layers + num_rb <= INT32_MAX - 48.
typedef struct rawops_q4_batch_rollback_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    void*       ssm_states;       // [n_gdn_layers, max_slots_state, n_v, 128, 128] FP32
    const void* save_ssm_states;  // [n_gdn_layers, max_slots_save_ssm, n_v, 128, 128] FP32
    const void* save_ssm_deltas;  // optional [n_gdn_layers, max_slots_save_ssm, n_v, 3, 264] FP32 (NULL = direct copy)
    void*       conv_states;      // [n_gdn_layers, max_slots_state, 3, conv_dim] BF16
    const void* save_conv_states; // [n_gdn_layers, max_slots_save, 3, conv_dim] BF16
    void*       idx_k_tails;      // [n_qsa_layers, max_slots_state, 3, 128] BF16
    const void* save_idx_k_tails; // [n_qsa_layers, max_slots_save, 3, 128] BF16
    void*       ple_conv_state;   // [max_slots_state, 9, hc_hidden] BF16
    const void* save_ple_conv;    // [max_slots_save, 9, hc_hidden] BF16
    void*       ple_tok_hist;     // [max_slots_state, 2] I64
    const void* save_ple_hist;    // [max_slots_save, 2] I64
    const void* dst_slots_i32;    // [num_rb] I32 (<0 skips entry)
    const void* src_slots_i32;    // [num_rb] I32 (<0 skips entry; encoded s*4+(n_acc-1) when save_ssm_deltas != NULL)
    int32_t     num_rb;
    int32_t     n_gdn_layers;
    int32_t     n_qsa_layers;
    int32_t     max_slots_state;
    int32_t     max_slots_save;
    int32_t     max_slots_save_ssm;
    int32_t     n_v;
    int32_t     conv_dim;
    int32_t     hc_hidden;
    int32_t     max_aiv;
} rawops_q4_batch_rollback_desc_t;

// 26. Device-side Zero-CPU-Sync Greedy Verify + Rollback + MTP-K Full-Graph Staging
//     Contract: flags == 0, 1 <= num_seqs <= mtp_bucket <= 128, 1 <= k_draft <= 3 (matches s*4 & 3-delta rollback),
//               1 <= total_verify_rows <= mtp_bucket * (k_draft + 1) <= 1024,
//               1 <= active_pages <= 2048, bt_stride >= active_pages, page_block_tokens > 0,
//               dummy_slot >= 0, dummy_kv_page >= 0, tail_stride >= mtp_bucket.
//     Preconditions: qsl_i32[0] == 0, monotonically non-decreasing with qsl_i32[num_seqs] == total_verify_rows,
//               and 0 <= qsl_i32[s+1] - qsl_i32[s] <= 4 for each s in [0, num_seqs).
typedef struct rawops_q4_stage_verify_mtp_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* out_tokens_i32;        // [total_verify_rows, 2] I32
    const void* token_ids_i64;         // [total_verify_rows] I64
    const void* positions_i32;         // [total_verify_rows] I32
    const void* req_slots_i32;         // [num_seqs] I32
    const void* qsl_i32;               // [num_seqs + 1] I32
    const void* runner_bt_i32;         // [num_seqs, bt_stride] I32
    void*       rb_dst_i32;            // [num_seqs] I32
    void*       rb_src_i32;            // [num_seqs] I32
    void*       mtp_tokens_i64;        // [mtp_bucket * (k_draft + 1)] I64
    void*       mtp_positions_i32;     // [mtp_bucket * (k_draft + 1)] I32
    void*       mtp_req_slots_i32;     // [mtp_bucket] I32
    void*       mtp_slot_mapping_i64;  // [mtp_bucket * (k_draft + 1)] I64
    void*       mtp_row_seq_ids_i32;   // [mtp_bucket * (k_draft + 1)] I32
    void*       mtp_accept_src_rows_i64; // [mtp_bucket * (k_draft + 1)] I64
    void*       mtp_qsl_i32;           // [mtp_bucket + 1] I32
    void*       mtp_bt_i32;            // [mtp_bucket, bt_stride] I32
    void*       mtp_batch_last_rows_i64; // [mtp_bucket] I64
    void*       mtp_tail_req_slots_i32;  // [mtp_bucket] I32
    void*       mtp_tail_positions_i32;  // [max(1, k_draft - 1), tail_stride] I32
    void*       mtp_tail_slot_mapping_i64; // [max(1, k_draft - 1), tail_stride] I64
    int32_t     num_seqs;
    int32_t     mtp_bucket;
    int32_t     total_verify_rows;
    int32_t     k_draft;
    int32_t     bt_stride;
    int32_t     active_pages;
    int32_t     page_block_tokens;
    int32_t     dummy_slot;
    int32_t     dummy_kv_page;
    int32_t     tail_stride;
} rawops_q4_stage_verify_mtp_desc_t;

// 27. Gather 1D I32 array by I64 row indices (for MTP Step-0 pruning inside ACLGraph)
typedef struct rawops_q4_gather_rows_i32_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* src_i32;
    const void* indices_i64;
    void*       dst_i32;
    int32_t     num_out;
    int32_t     reserved;
} rawops_q4_gather_rows_i32_desc_t;

// 28. Extract Top-1 Token IDs from Top-2 [num_seqs, 2] I32 -> dst_i32 & optional dst_i64
typedef struct rawops_q4_extract_top1_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* top2_i32;
    void*       dst_i32;         // optional [num_seqs] I32
    void*       dst_i64;         // optional [num_seqs] I64
    int32_t     num_seqs;
    int32_t     reserved;
} rawops_q4_extract_top1_desc_t;

// Optional Qwen4 feature capability bitmask (queried via optional dlsym "rawops_q4_capabilities";
// absent in older .so -> treat as 0 and fall back to host/D2D paths).
#define RAWOPS_Q4_CAP_GDN_APC_SAVE (1ull << 0)

// C-ABI v6 entry points (all <= 2 pointer args)
uint64_t rawops_q4_capabilities(void);
int32_t rawops_q4_bf16_nd_to_nz(const rawops_q4_nd_to_nz_desc_t* desc, void* stream);
int32_t rawops_q4_quant_pack_w8a8_nz(const rawops_q4_quant_pack_w8a8_desc_t* desc, void* stream);
int32_t rawops_q4_embed_hc_expand(const rawops_q4_embed_desc_t* desc, void* stream);
int32_t rawops_q4_gather_rows_bf16(const rawops_q4_gather_rows_desc_t* desc, void* stream);
int32_t rawops_q4_gather_rows_i32(const rawops_q4_gather_rows_i32_desc_t* desc, void* stream);
int32_t rawops_q4_extract_top1_i32_i64(const rawops_q4_extract_top1_desc_t* desc, void* stream);
int32_t rawops_q4_device_tokens(const rawops_q4_dev_tok_desc_t* desc, void* stream);
int32_t rawops_q4_grouped_rmsnorm(const rawops_q4_grouped_rmsnorm_desc_t* desc, void* stream);
int32_t rawops_q4_ungrouped_rmsnorm(const rawops_q4_ungrouped_rmsnorm_desc_t* desc, void* stream);
int32_t rawops_q4_hc_down_act_vec(const rawops_q4_hc_down_vec_desc_t* desc, void* stream);
int32_t rawops_q4_hc_up_mix_mean(const rawops_q4_hc_up_mix_desc_t* desc, void* stream);
int32_t rawops_q4_hc_combine_rmsnorm(const rawops_q4_hc_combine_desc_t* desc, void* stream);
int32_t rawops_q4_p2p_ar_bf16(const rawops_q4_p2p_ar_bf16_desc_t* desc, void* stream);
int32_t rawops_q4_ple_ngram_lookup(const rawops_q4_ple_ngram_desc_t* desc, void* stream);
int32_t rawops_q4_ple_gate_norm(const rawops_q4_ple_gate_norm_desc_t* desc, void* stream);
int32_t rawops_q4_ple_dilated_conv1d_add(const rawops_q4_ple_conv_desc_t* desc, void* stream);
int32_t rawops_q4_gdn_conv1d(const rawops_q4_gdn_conv_desc_t* desc, void* stream);
int32_t rawops_q4_gdn_recurrence(const rawops_q4_gdn_rec_desc_t* desc, void* stream);
int32_t rawops_q4_gdn_prefill_cube(const rawops_q4_gdn_prefill_cube_desc_t* desc, void* stream);
int32_t rawops_q4_gdn_decode_fused(const rawops_q4_gdn_decode_fused_desc_t* desc, void* stream);
int32_t rawops_q4_qsa_prologue(const rawops_q4_qsa_prologue_desc_t* desc, void* stream);
int32_t rawops_q4_qsa_paged_gqa(const rawops_q4_qsa_gqa_desc_t* desc, void* stream);
int32_t rawops_q4_qsa_paged_gqa_cube(const rawops_q4_qsa_gqa_cube_desc_t* desc, void* stream);
int32_t rawops_q4_router_topk_shared(const rawops_q4_router_desc_t* desc, void* stream);
int32_t rawops_q4_tp_top2_argmax(const rawops_q4_tp_top2_desc_t* desc, void* stream);
int32_t rawops_q4_qsa_sparse_idx(const rawops_q4_qsa_sparse_idx_desc_t* desc, void* stream);
int32_t rawops_q4_qsa_sparse_idx_cube(const rawops_q4_qsa_sparse_idx_cube_desc_t* desc, void* stream);
int32_t rawops_q4_tp_sample_prep(const rawops_q4_tp_sample_prep_desc_t* desc, void* stream);
int32_t rawops_q4_mtp_fuse_streams(const rawops_q4_mtp_fuse_streams_desc_t* desc, void* stream);
int32_t rawops_q4_mtp_idx_k_tail_copy(const rawops_q4_mtp_idx_k_tail_copy_desc_t* desc, void* stream);
int32_t rawops_q4_batch_rollback_states(const rawops_q4_batch_rollback_desc_t* desc, void* stream);
int32_t rawops_q4_stage_verify_rollback_mtp(const rawops_q4_stage_verify_mtp_desc_t* desc, void* stream);

#ifdef __cplusplus
}
#endif
