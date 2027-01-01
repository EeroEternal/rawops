// Native Zero-PyTorch, Zero-Python, Zero-HCCL Qwen3.8-Flash-Next (`qwen4_moe`) Engine
// for Huawei Ascend 910C (`Ascend910_9392`), compiled by `ftlc 0.5.10 -std=c++23 -O3 -fdlopen`.
//
// Features:
// - Direct mmap safetensors -> NPU H2D weight loading (low host RSS across 8 parallel ranks)
// - On-NPU BF16 -> FRACTAL_NZ weight conversion & per-row symmetric INT8 W8A8 zZ MoE packing
// - Exact 48-layer Qwen3.8-Flash-Next forward:
//     Embed -> 4-stream HC -> Layer-1 PLE (16-head n-gram + signed-sqrt gate + dilated conv1d)
//     -> 36x GatedDeltaNet + 12x Qwen Sparse Attention (GemmaRMSNorm + partial NeoX RoPE64 +
//        Paged GQA Split-K) -> 512-expert Top-10 W8A8 MoE + Sigmoid Shared Expert
//     -> 96x zero-SyncAll HCCS P2P AllReduce+HC+RMSNorm -> Final HC collapse -> TP LM-Head
//     -> TP Top-2 Argmax via P2P
// - Per-bucket ACLGraph capture/replay for decode (no host graph-task patching needed!)

#pragma once

#include "ascend_dl.hpp"
#include "safetensors.hpp"
#include "xe_wire.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace qwen4_native {

using namespace rawops_host;
using namespace st_loader;
using namespace xe_wire;

constexpr uint64_t Q4_IPC_EXPORT_DISABLE_PID = 1ull;
constexpr uint64_t Q4_IPC_IMPORT_ENABLE_PEER = 1ull;

inline void q4_acl_check(aclError rc, const char* what, int rank) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL %s failed aclError=%d\n",
                     rank, what, rc);
        std::exit(2);
    }
}

inline int32_t q4_align(int32_t v, int32_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline void* q4_byte_off(void* p, size_t off) {
    return static_cast<uint8_t*>(p) + off;
}
inline const void* q4_cbyte_off(const void* p, size_t off) {
    return static_cast<const uint8_t*>(p) + off;
}

// ============================================================================
// Model Config parsed from <model_dir>/config.json
// ============================================================================
struct Qwen4Config {
    int32_t hidden_size = 2560;
    int32_t hc_count = 4;
    int32_t hc_lowrank = 320;
    int32_t num_hidden_layers = 48;
    int32_t vocab_size = 248320;
    float   rms_norm_eps = 1e-6f;
    int64_t eos_token_id = 248044;
    int32_t max_position_embeddings = 262144;
    std::vector<bool> is_qsa_layer;  // true = full_attention, false = linear_attention

    int32_t ple_layer_idx = 1;       // ple_layer_ids[0] - 1
    int32_t ple_embed_dim = 2560;
    int32_t split_ngram_parts = 128;

    int32_t linear_num_key_heads = 16;
    int32_t linear_key_head_dim = 128;
    int32_t linear_num_value_heads = 48;
    int32_t linear_value_head_dim = 128;
    bool    gate_is_sigmoid = true;

    int32_t num_attention_heads = 24;
    int32_t num_key_value_heads = 2;
    int32_t head_dim = 256;
    double  rope_theta = 10000000.0;
    double  partial_rotary_factor = 0.25;
    int32_t indexer_n_heads = 4;
    int32_t indexer_kv_heads = 1;
    int32_t indexer_head_dim = 128;
    int32_t indexer_budget = 2048;
    int32_t indexer_compress_ratio = 4;

    int32_t num_experts = 512;
    int32_t num_experts_per_tok = 10;
    int32_t moe_intermediate_size = 640;
    int32_t shared_expert_intermediate_size = 640;

    int32_t hc_hidden() const { return hc_count * hidden_size; }
    int32_t rotary_dim() const { return static_cast<int32_t>(std::llround(head_dim * partial_rotary_factor)); }

    bool load_from_dir(const std::string& dir) {
        JsonVal root;
        if (!parse_json_file(dir + "/config.json", root)) {
            std::fprintf(stderr, "[qwen4_engine] failed to parse %s/config.json\n", dir.c_str());
            return false;
        }
        const JsonVal* tc = root.get("text_config");
        if (!tc || tc->type != JsonVal::J_OBJ) tc = &root;

        auto gi = [&](const char* k, int32_t def) -> int32_t {
            const JsonVal* v = tc->get(k);
            return (v && v->type == JsonVal::J_NUM) ? static_cast<int32_t>(v->as_i64(def)) : def;
        };
        auto gf = [&](const char* k, double def) -> double {
            const JsonVal* v = tc->get(k);
            return (v && v->type == JsonVal::J_NUM) ? v->as_f64(def) : def;
        };

        hidden_size = gi("hidden_size", 2560);
        hc_count = gi("hc_count", 4);
        hc_lowrank = gi("hc_lowrank", 320);
        num_hidden_layers = gi("num_hidden_layers", 48);
        vocab_size = gi("vocab_size", 248320);
        rms_norm_eps = static_cast<float>(gf("rms_norm_eps", 1e-6));
        max_position_embeddings = gi("max_position_embeddings", 262144);

        if (const JsonVal* ev = tc->get("eos_token_id")) {
            if (ev->type == JsonVal::J_ARR && !ev->arr.empty()) eos_token_id = ev->arr[0].as_i64(248044);
            else if (ev->type == JsonVal::J_NUM) eos_token_id = ev->as_i64(248044);
        } else if (const JsonVal* ev2 = root.get("eos_token_id")) {
            if (ev2->type == JsonVal::J_ARR && !ev2->arr.empty()) eos_token_id = ev2->arr[0].as_i64(248044);
            else if (ev2->type == JsonVal::J_NUM) eos_token_id = ev2->as_i64(248044);
        }

        if (const JsonVal* pl = tc->get("ple_layer_ids"); pl && pl->type == JsonVal::J_ARR && !pl->arr.empty()) {
            ple_layer_idx = static_cast<int32_t>(pl->arr[0].as_i64(2)) - 1;
        }
        ple_embed_dim = gi("ple_embed_dim", hidden_size);
        split_ngram_parts = gi("split_ngram_parts", 128);

        linear_num_key_heads = gi("linear_num_key_heads", 16);
        linear_key_head_dim = gi("linear_key_head_dim", 128);
        linear_num_value_heads = gi("linear_num_value_heads", 48);
        linear_value_head_dim = gi("linear_value_head_dim", 128);
        if (const JsonVal* og = tc->get("output_gate_type"); og && og->type == JsonVal::J_STR) {
            gate_is_sigmoid = (og->str != "silu");
        }

        num_attention_heads = gi("num_attention_heads", 24);
        num_key_value_heads = gi("num_key_value_heads", 2);
        head_dim = gi("head_dim", 256);
        indexer_n_heads = gi("indexer_n_heads", 4);
        indexer_kv_heads = gi("indexer_kv_heads", 1);
        indexer_head_dim = gi("indexer_head_dim", 128);
        indexer_budget = gi("indexer_budget", 2048);
        indexer_compress_ratio = gi("indexer_compress_ratio", 4);

        rope_theta = gf("rope_theta", 10000000.0);
        partial_rotary_factor = gf("partial_rotary_factor", 0.25);
        const JsonVal* rp = tc->get("rope_parameters");
        if (!rp || rp->type != JsonVal::J_OBJ) rp = tc->get("rope_scaling");
        if (rp && rp->type == JsonVal::J_OBJ) {
            if (const JsonVal* rt = rp->get("rope_theta")) rope_theta = rt->as_f64(rope_theta);
            if (const JsonVal* pf = rp->get("partial_rotary_factor")) partial_rotary_factor = pf->as_f64(partial_rotary_factor);
        }

        num_experts = gi("num_experts", 512);
        num_experts_per_tok = gi("num_experts_per_tok", 10);
        moe_intermediate_size = gi("moe_intermediate_size", 640);
        shared_expert_intermediate_size = gi("shared_expert_intermediate_size", 640);

        is_qsa_layer.assign(static_cast<size_t>(num_hidden_layers), false);
        if (const JsonVal* lt = tc->get("layer_types"); lt && lt->type == JsonVal::J_ARR &&
            static_cast<int32_t>(lt->arr.size()) == num_hidden_layers) {
            for (int32_t i = 0; i < num_hidden_layers; ++i) {
                is_qsa_layer[i] = (lt->arr[i].str == "full_attention");
            }
        } else {
            int32_t fai = gi("full_attention_interval", 4);
            for (int32_t i = 0; i < num_hidden_layers; ++i) {
                is_qsa_layer[i] = ((i + 1) % fai == 0);
            }
        }
        return true;
    }
};

// ============================================================================
// Device Weight Structures
// ============================================================================
struct HcWeights {
    void*   norm_w = nullptr;     // [hc_hidden] BF16
    void*   w_down_nz = nullptr;  // FRACTAL_NZ (transpose_to_kn=0, trans_b=1): [N_down_pad, hc_hidden]
    void*   w_up_nz = nullptr;    // FRACTAL_NZ (transpose_to_kn=1, trans_b=0): [hc_hidden, hc_lowrank]
    int32_t down_n = 0;           // 352 (with inject) or 320 (final_hc)
    bool    has_inject = false;
};

struct PleWeights {
    bool    present = false;
    void*   ngram_shard = nullptr;  // [local_rows, H/16] BF16
    int64_t row_start = 0;
    int64_t row_end = 0;
    void*   layer_mult = nullptr;   // [3] I64
    void*   vocab_sizes = nullptr;  // [16] I64
    void*   offsets = nullptr;      // [16] I64
    void*   w_key_nz = nullptr;     // FRACTAL_NZ (trans_b=0): [hc_hidden, H]
    void*   w_val_nz = nullptr;     // FRACTAL_NZ (trans_b=0): [H, H]
    void*   norm_key_w = nullptr;   // [hc_hidden] BF16
    void*   norm_query_w = nullptr; // [hc_hidden] BF16
    void*   norm_conv_w = nullptr;  // [hc_hidden] BF16
    void*   conv_w = nullptr;       // [4, hc_hidden] BF16 (transposed from [hc_hidden, 1, 4])
};

struct GdnWeights {
    int32_t gdn_idx = -1;
    void*   w_qkvzba_nz = nullptr;  // FRACTAL_NZ (trans_b=0): [gdn_proj_dim_pad, H]
    void*   conv_w = nullptr;       // [4, conv_dim] BF16
    void*   a_log = nullptr;        // [n_v_local] FP32
    void*   dt_bias = nullptr;      // [n_v_local] FP32
    void*   norm_w = nullptr;       // [128] FP32
    void*   w_out_nz = nullptr;     // FRACTAL_NZ (trans_b=0): [H, n_v_local*128]
};

struct QsaWeights {
    int32_t qsa_idx = -1;
    void*   w_qkv_idx_nz = nullptr; // FRACTAL_NZ (trans_b=0): [qkv_idx_dim_pad, H]
    void*   q_norm_w = nullptr;     // [256] BF16
    void*   k_norm_w = nullptr;     // [256] BF16
    void*   idx_q_norm_w = nullptr; // [128] BF16
    void*   idx_k_norm_w = nullptr; // [128] BF16
    void*   w_o_nz = nullptr;       // FRACTAL_NZ (trans_b=0): [H, q_out_local_dim]
};

struct MoeWeights {
    void*   w_router_shared_nz = nullptr; // FRACTAL_NZ (trans_b=0): [moe_rs_dim_pad, H]
    void*   w_shared_down_nz = nullptr;   // FRACTAL_NZ (trans_b=0): [H, sh_inter_local]
    void*   w13_nz = nullptr;             // [E_loc, 2*I, H] INT8 zZ fractal
    void*   w13_sc = nullptr;             // [E_loc, 2*I] FP32
    void*   w2_nz = nullptr;              // [E_loc, H, I] INT8 zZ fractal
    void*   w2_sc = nullptr;              // [E_loc, H] FP32
};

struct LayerWeights {
    int32_t    layer_idx = 0;
    bool       is_qsa = false;
    HcWeights  attn_hc;
    HcWeights  mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    MoeWeights moe;
};

// ============================================================================
// Native Qwen3.8-Flash-Next Engine
// ============================================================================
class Qwen4NativeEngine {
public:
    AscendRT      rt;
    RawOpsLib     ops;
    rawops_info_t info{};
    aclrtStream   stream = nullptr;
    Qwen4Config   cfg;

    int32_t rank = 0;
    int32_t world_size = 1;
    int32_t max_seqs = 128;
    int32_t max_step_tokens = 4096;
    int32_t max_pages_per_seq = 256;
    int32_t page_block_tokens = 16;
    int32_t num_kv_pages = 4096;
    int32_t dummy_kv_page = 4096;
    int32_t dummy_slot = 128;
    bool    use_graph = true;

    // TP / EP derived geometry
    int32_t n_q_local = 0;
    int32_t q_out_local_dim = 0;
    int32_t n_kv_local = 0;
    int32_t kv_group = 1;
    int32_t kv_head_idx = 0;
    int32_t n_k_local = 0;
    int32_t n_v_local = 0;
    int32_t gdn_conv_dim = 0;
    int32_t gdn_proj_dim = 0;
    int32_t gdn_proj_dim_pad = 0;
    int32_t qkv_idx_dim = 0;
    int32_t qkv_idx_dim_pad = 0;
    int32_t sh_inter_local = 0;
    int32_t moe_rs_dim_pad = 0;
    int32_t e_per_rank = 0;
    int32_t e_lo = 0;
    int32_t vocab_per_rank = 0;
    int32_t num_gdn_layers = 0;
    int32_t num_qsa_layers = 0;
    int32_t max_model_len = 4096;
    int32_t topk_blocks = 512;
    int32_t max_idx_blocks = 512;
    float   sm_scale = 0.0625f;
    bool    disable_sparse_indexer = false;
    bool    enable_gdn_fused = true;

    uint32_t free_vram_mb = 28000;
    uint32_t total_vram_mb = 65536;

    // Track all device & pinned host allocations for clean shutdown
    std::vector<void*> owned_dev_ptrs;
    std::vector<void*> owned_host_ptrs;
    std::vector<std::string> imported_keys;

    // P2P IPC state
    void* p2p_buf = nullptr;
    void* epoch_buf = nullptr;
    void* peer_ptrs_dev = nullptr;

    // Model weights
    void*       embed_w = nullptr;       // [vocab_size, H] BF16
    void*       lm_head_nz = nullptr;    // FRACTAL_NZ (trans_b=0): [vocab_per_rank, H]
    HcWeights   final_hc;
    PleWeights  ple;
    std::vector<LayerWeights> layers;

    // Precomputed RoPE table [max_model_len + 64, 64] FP32
    void* cos_sin_table = nullptr;

    // Recurrent & KV caches
    std::vector<void*> k_caches;           // [num_qsa_layers] each [num_pages, 16, 256] BF16
    std::vector<void*> v_caches;           // [num_qsa_layers] each [num_pages, 16, 256] BF16
    std::vector<void*> idx_k_comp_caches;  // [num_qsa_layers] each [num_pages, 4, 128] BF16
    std::vector<void*> idx_k_tails;        // [num_qsa_layers] each [state_slots, 3, 128] BF16
    std::vector<void*> gdn_conv_states;    // [num_gdn_layers] each [state_slots, 3, gdn_conv_dim] BF16
    std::vector<void*> gdn_ssm_states;     // [num_gdn_layers] each [state_slots, n_v_local, 128, 128] FP32
    void* ple_conv_state = nullptr;        // [state_slots, 9, hc_hidden] BF16
    void* ple_tok_hist = nullptr;          // [state_slots, 2] I64
    void* slot_last_tok_npu = nullptr;     // [state_slots] I64

    // Step metadata device buffers
    void* token_ids_npu = nullptr;         // [max_step_tokens] I64
    void* positions_npu = nullptr;         // [max_step_tokens] I32
    void* req_slots_npu = nullptr;         // [max_seqs] I32
    void* sample_req_slots_npu = nullptr;  // [max_seqs] I32
    void* slot_mapping_npu = nullptr;      // [max_step_tokens] I64
    void* qsl_npu = nullptr;               // [max_seqs + 1] I32
    void* tok_to_seq_npu = nullptr;        // [max_step_tokens] I32
    void* decode_qsl_npu = nullptr;        // [max_seqs + 1] I32 (immutable 0..max_seqs)
    void* decode_tok_to_seq_npu = nullptr; // [max_seqs] I32 (immutable 0..max_seqs-1)
    void* sample_rows_npu = nullptr;       // [max_seqs] I64
    void* block_table_npu = nullptr;       // [max_seqs, max_pages_per_seq] I32

    // Reusable pinned host staging buffers (true async H2D/D2H DMA, zero bounce copy!)
    int64_t*  h_tokens = nullptr;
    int32_t*  h_positions = nullptr;
    int32_t*  h_req_slots = nullptr;
    int32_t*  h_sample_req_slots = nullptr;
    int64_t*  h_slot_mapping = nullptr;
    int32_t*  h_qsl = nullptr;
    int32_t*  h_tok_to_seq = nullptr;
    int64_t*  h_sample_rows = nullptr;
    int32_t*  h_block_table = nullptr;
    int32_t*  h_out_tokens = nullptr;
    uint32_t* h_out_logprobs = nullptr;

    // Forward activation workspaces
    static constexpr int32_t P2P_CHUNK = 192;
    static constexpr int32_t MOE_CHUNK = 64;
    static constexpr int32_t MOE_MAX_SLOTS = 256;
    static constexpr int32_t LC_SCORE_CHUNK = 64;
    static constexpr int32_t MAX_PEN_PER_ROW = 2048;

    void* hyper_buf = nullptr;         // [max_step_tokens, hc_hidden] BF16
    void* hc_norm_buf = nullptr;       // [max_step_tokens, hc_hidden] BF16
    void* hc_down_buf = nullptr;       // [max_step_tokens, 384] BF16
    void* hc_low_buf = nullptr;        // [max_step_tokens, hc_lowrank] BF16
    void* hc_inj_buf = nullptr;        // [max_step_tokens, 4] BF16
    void* hc_up_buf = nullptr;         // [max_step_tokens, hc_hidden] BF16
    void* hc_mixed_buf = nullptr;      // [max_step_tokens, H] BF16
    void* hc_ws = nullptr;             // [2 MiB] Split-K2 scratch

    void* ple_triples_buf = nullptr;   // [max_step_tokens, 3] I64
    void* ple_emb_buf = nullptr;       // [max_step_tokens, H] BF16
    void* ple_ar_buf = nullptr;        // [max_step_tokens, H] BF16
    void* ple_key_buf = nullptr;       // [max_step_tokens, hc_hidden] BF16
    void* ple_val_buf = nullptr;       // [max_step_tokens, H] BF16
    void* ple_gv_buf = nullptr;        // [max_step_tokens, hc_hidden] BF16
    void* ple_gvn_buf = nullptr;       // [max_step_tokens, hc_hidden] BF16

    void* qkv_proj_buf = nullptr;      // [max_step_tokens, max(gdn_proj_dim_pad, qkv_idx_dim_pad)] BF16
    void* gdn_conv_out_buf = nullptr;  // [max_step_tokens, gdn_conv_dim] BF16
    void* gdn_y_raw_buf = nullptr;     // [max_step_tokens, n_v_local * 128] BF16 (for Dv-split GDN)
    void* gdn_out_buf = nullptr;       // [max_step_tokens, n_v_local * 128] BF16

    void* q_buf = nullptr;             // [max_step_tokens, n_q_local, 256] BF16
    void* gate_buf = nullptr;          // [max_step_tokens, n_q_local, 256] BF16
    void* idx_q_buf = nullptr;         // [max_step_tokens, 4, 128] BF16
    void* attn_out_buf = nullptr;      // [max_step_tokens, n_q_local, 256] BF16
    void* gqa_part_o = nullptr;        // [16, 16, n_q_local, 256] FP32
    void* gqa_part_m = nullptr;        // [16, 16, n_q_local] FP32
    void* gqa_part_l = nullptr;        // [16, 16, n_q_local] FP32
    void* qsa_cube_ws = nullptr;       // [24 * 384 KiB] L2-resident Cube QSA / Indexer / GDN scratch
    uint64_t qsa_cube_ws_bytes = 0;
    bool enable_qsa_cube = true;
    bool enable_idx_cube = true;
    bool enable_gdn_cube = true;
    int32_t qsa_cube_min_batch = 16;   // Dense decode uses Cube for B >= min_batch; prefill & sparse always use Cube
    int32_t gdn_cube_min_rows = 64;    // Prefill uses Cube Chunkwise WY when total rows >= gdn_cube_min_rows
    void* idx_scores_buf = nullptr;    // [LC_SCORE_CHUNK, max_idx_blocks] FP32
    void* sparse_blks_buf = nullptr;   // [max_step_tokens, topk_blocks] I32
    void* attn_partial_buf = nullptr;  // [max_step_tokens, H] BF16

    void* moe_rs_buf = nullptr;        // [max_step_tokens, moe_rs_dim_pad] BF16
    void* moe_topk_w = nullptr;        // [max_step_tokens, top_k] FP32
    void* moe_topk_ids = nullptr;      // [max_step_tokens, top_k] I32
    void* moe_shared_gate = nullptr;   // [max_step_tokens] BF16
    void* moe_shared_act = nullptr;    // [max_step_tokens, sh_inter_local] BF16
    void* moe_partial_buf = nullptr;   // [max_step_tokens, H] BF16

    // rawops_moe_w8a8 workspace (sized for MOE_CHUNK <= 64, MOE_MAX_SLOTS = 256)
    void* moe_num_act = nullptr;
    void* moe_slot_eid = nullptr;
    void* moe_slot_cnt = nullptr;
    void* moe_slot_xsc = nullptr;
    void* moe_tok_map = nullptr;
    void* moe_a13_zz = nullptr;
    void* moe_c13_i32 = nullptr;
    void* moe_a2_zz = nullptr;
    void* moe_a2_sc = nullptr;
    void* moe_c2_i32 = nullptr;

    // Sample & LM-Head & Top-2 output workspaces
    void* sample_h_buf = nullptr;          // [max_seqs, H] BF16
    void* local_logits_buf = nullptr;      // [max_seqs, vocab_per_rank] BF16
    void* top2_pack_buf = nullptr;         // [max_seqs, 8] I32
    void* out_tokens_npu = nullptr;        // [max_seqs, 2] I32
    void* out_logprobs_npu = nullptr;      // [max_seqs, 2] U32

    // Stochastic sampler / penalty / logit-mask staging buffers
    void*     sample_pack_local_npu = nullptr;    // [max_seqs, 264] I32
    void*     sample_pack_gathered_npu = nullptr; // [max_seqs, world_size, 264] I32
    void*     samp_temps_npu = nullptr;           // [max_seqs] FP32
    void*     samp_pen_cols_npu = nullptr;        // [max_seqs, MAX_PEN_PER_ROW] I32 (lazy)
    void*     samp_pen_vals_npu = nullptr;        // [max_seqs, MAX_PEN_PER_ROW] FP32 (lazy)
    void*     samp_pen_cnt_npu = nullptr;         // [max_seqs] I32 (lazy)
    void*     samp_mask_flags_npu = nullptr;      // [max_seqs] U8 (lazy)
    void*     samp_mask_bits_npu = nullptr;       // [max_seqs, mask_words] U32 (lazy)
    int32_t   mask_words = 0;
    float*    h_samp_temps = nullptr;
    int32_t*  h_samp_gathered = nullptr;
    int32_t*  h_pen_cols = nullptr;
    float*    h_pen_vals = nullptr;
    int32_t*  h_pen_cnt = nullptr;
    uint8_t*  h_mask_flags = nullptr;
    uint32_t* h_mask_bits = nullptr;
    std::vector<std::unordered_map<int32_t, int32_t>> slot_pen_hist;

    // Captured decode ACLGraphs keyed by bucket size b in {1, 2, 4, 8, 16, 32}
    std::unordered_map<int32_t, aclmdlRI> decode_graphs;
    // Captured long-context sparse decode ACLGraphs keyed by (tier << 16 | b)
    std::vector<int32_t> longctx_tiers;
    std::unordered_map<uint64_t, aclmdlRI> longctx_decode_graphs;

    // Reusable temp staging buffer during weight load (freed after load)
    void*  d_stage = nullptr;
    size_t d_stage_bytes = 0;

    void* dalloc(size_t bytes, bool zero = true) {
        if (bytes == 0) bytes = 64;
        void* p = nullptr;
        q4_acl_check(rt.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc", rank);
        if (zero) {
            q4_acl_check(rt.aclrtMemset(p, bytes, 0, bytes), "aclrtMemset", rank);
        }
        owned_dev_ptrs.push_back(p);
        return p;
    }

    template <typename T>
    T* halloc_pinned(size_t count) {
        size_t bytes = std::max<size_t>(64, count * sizeof(T));
        void* p = nullptr;
        if (rt.aclrtMallocHost && rt.aclrtMallocHost(&p, bytes) == ACL_SUCCESS && p != nullptr) {
            std::memset(p, 0, bytes);
            owned_host_ptrs.push_back(p);
            return reinterpret_cast<T*>(p);
        }
        p = std::calloc(1, bytes);
        if (!p) std::exit(2);
        owned_host_ptrs.push_back(p);
        return reinterpret_cast<T*>(p);
    }

    void ensure_stage(size_t bytes) {
        if (bytes <= d_stage_bytes && d_stage != nullptr) return;
        if (d_stage != nullptr) {
            rt.aclrtFree(d_stage);
            d_stage = nullptr;
            d_stage_bytes = 0;
        }
        q4_acl_check(rt.aclrtMalloc(&d_stage, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc stage", rank);
        d_stage_bytes = bytes;
    }

    void free_stage() {
        if (d_stage != nullptr) {
            rt.aclrtFree(d_stage);
            d_stage = nullptr;
            d_stage_bytes = 0;
        }
    }

    // Upload host BF16 [N, K] to device and convert to FRACTAL_NZ on NPU
    void* upload_bf16_as_nz(const uint16_t* host_bf16, int32_t N, int32_t K, int32_t transpose_to_kn) {
        size_t bytes = static_cast<size_t>(N) * K * 2;
        ensure_stage(bytes);
        q4_acl_check(rt.aclrtMemcpy(d_stage, bytes, host_bf16, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                     "H2D bf16 stage", rank);
        void* dst = dalloc(bytes, false);
        rawops_q4_nd_to_nz_desc_t d{};
        d.struct_size = sizeof(d);
        d.src_bf16 = d_stage;
        d.dst_nz = dst;
        d.N = N;
        d.K = K;
        d.transpose_to_kn = transpose_to_kn;
        d.max_aiv = static_cast<int32_t>(info.aiv_cores);
        if (ops.q4_bf16_nd_to_nz(&d, stream) != 0) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL nd_to_nz(%d,%d,%d) failed\n",
                         rank, N, K, transpose_to_kn);
            std::exit(2);
        }
        q4_acl_check(rt.aclrtSynchronizeStream(stream), "nd_to_nz sync", rank);
        return dst;
    }

    void* upload_raw(const void* host_ptr, size_t bytes) {
        void* dst = dalloc(bytes, false);
        q4_acl_check(rt.aclrtMemcpy(dst, bytes, host_ptr, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                     "H2D raw", rank);
        return dst;
    }

    // Pad 2D BF16 [N, K] rows to align_to (zero-padded)
    static void pad_rows_bf16(std::vector<uint16_t>& buf, int32_t N, int32_t K, int32_t align_to) {
        int32_t N_pad = q4_align(N, align_to);
        if (N_pad > N) {
            buf.resize(static_cast<size_t>(N_pad) * K, 0u);
        }
    }

    // Transpose [R, C] -> [C, R] BF16 on host
    static std::vector<uint16_t> transpose_bf16(const std::vector<uint16_t>& src, int32_t R, int32_t C) {
        std::vector<uint16_t> out(static_cast<size_t>(R) * C);
        for (int32_t r = 0; r < R; ++r) {
            for (int32_t c = 0; c < C; ++c) {
                out[static_cast<size_t>(c) * R + r] = src[static_cast<size_t>(r) * C + c];
            }
        }
        return out;
    }

    // Load HC weights (attn_hc, mlp_hc, or final_hc)
    HcWeights load_hc(SafetensorsRepo& repo, const std::string& prefix, bool has_inject) {
        HcWeights hc{};
        hc.has_inject = has_inject;
        int32_t hc_h = cfg.hc_hidden();
        int32_t hc_l = cfg.hc_lowrank;

        std::vector<uint16_t> norm_h;
        if (!repo.read_bf16_slice0(prefix + "hc_norm.weight", 0, -1, norm_h)) std::exit(2);
        hc.norm_w = upload_raw(norm_h.data(), norm_h.size() * 2);

        std::vector<uint16_t> w_down;
        if (!repo.read_bf16_slice0(prefix + "input_mix_weight_down.weight", 0, -1, w_down)) std::exit(2);
        int32_t down_rows = hc_l;
        if (has_inject) {
            std::vector<uint16_t> w_inj;
            if (!repo.read_bf16_slice0(prefix + "block_inject_weight.weight", 0, -1, w_inj)) std::exit(2);
            w_down.insert(w_down.end(), w_inj.begin(), w_inj.end());
            down_rows = hc_l + cfg.hc_count;
            pad_rows_bf16(w_down, down_rows, hc_h, 32);
            down_rows = q4_align(down_rows, 32);
        }
        hc.down_n = down_rows;
        // w_down uses transpose_to_kn=1 (physical [N/16, K/16, 16, 16], trans_b=0) so Split-K2
        // issues 2x 40KB contiguous HBM bursts instead of 80x 1KB strided fragments!
        hc.w_down_nz = upload_bf16_as_nz(w_down.data(), down_rows, hc_h, 1);

        std::vector<uint16_t> w_up;
        if (!repo.read_bf16_slice0(prefix + "input_mix_weight_up.weight", 0, -1, w_up)) std::exit(2);
        // w_up is [hc_hidden, hc_lowrank] -> transpose_to_kn=1 (trans_b=0, b_is_nz=1)
        hc.w_up_nz = upload_bf16_as_nz(w_up.data(), hc_h, hc_l, 1);
        return hc;
    }

    // Load Layer-1 PLE weights (direct mmap -> H2D for 12.8 GB sharded n-gram table!)
    PleWeights load_ple(SafetensorsRepo& repo, const std::string& prefix) {
        PleWeights p{};
        p.present = true;
        int32_t parts = cfg.split_ngram_parts;
        int32_t per_rank = parts / world_size;
        int32_t s_beg = rank * per_rank;
        int32_t s_end = (rank == world_size - 1) ? parts : (s_beg + per_rank);

        int64_t row_cursor = 0;
        int64_t local_rows = 0;
        int32_t shard_cols = cfg.hidden_size / 16;
        for (int32_t s_idx = 0; s_idx < parts; ++s_idx) {
            std::string key = prefix + "ple_embedding.ngram_embedding.shard_" + std::to_string(s_idx) + ".weight";
            int64_t nr = repo.dim0(key);
            if (nr <= 0) {
                std::fprintf(stderr, "[qwen4_engine][rank=%d] missing PLE shard %s\n", rank, key.c_str());
                std::exit(2);
            }
            if (s_idx == s_beg) p.row_start = row_cursor;
            if (s_idx >= s_beg && s_idx < s_end) local_rows += nr;
            row_cursor += nr;
        }
        p.row_end = p.row_start + local_rows;

        size_t total_ngram_bytes = static_cast<size_t>(local_rows) * shard_cols * 2;
        p.ngram_shard = dalloc(total_ngram_bytes, false);
        size_t byte_cursor = 0;
        for (int32_t s_idx = s_beg; s_idx < s_end; ++s_idx) {
            std::string key = prefix + "ple_embedding.ngram_embedding.shard_" + std::to_string(s_idx) + ".weight";
            const uint8_t* ptr = nullptr;
            TensorMeta tm;
            if (!repo.lookup(key, ptr, tm)) std::exit(2);
            size_t b = static_cast<size_t>(tm.numel()) * 2;
            if (tm.dtype == "BF16") {
                q4_acl_check(rt.aclrtMemcpy(q4_byte_off(p.ngram_shard, byte_cursor), b,
                                            ptr, b, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ple shard", rank);
            } else {
                std::vector<uint16_t> tmp;
                if (!repo.read_bf16_slice0(key, 0, -1, tmp)) std::exit(2);
                q4_acl_check(rt.aclrtMemcpy(q4_byte_off(p.ngram_shard, byte_cursor), b,
                                            tmp.data(), b, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ple shard conv", rank);
            }
            byte_cursor += b;
        }

        std::vector<int64_t> lm, vs, offs;
        if (!repo.read_i64(prefix + "ple_embedding.layer_multipliers", lm)) std::exit(2);
        if (!repo.read_i64(prefix + "ple_embedding.ngram_heads_vocab_sizes", vs)) std::exit(2);
        if (!repo.read_i64(prefix + "ple_embedding.ngram_heads_offsets", offs)) std::exit(2);
        p.layer_mult  = upload_raw(lm.data(), lm.size() * 8);
        p.vocab_sizes = upload_raw(vs.data(), vs.size() * 8);
        p.offsets     = upload_raw(offs.data(), offs.size() * 8);

        std::vector<uint16_t> wk, wv, nk, nq, nc, cw;
        if (!repo.read_bf16_slice0(prefix + "key_proj.weight", 0, -1, wk)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "value_proj.weight", 0, -1, wv)) std::exit(2);
        p.w_key_nz = upload_bf16_as_nz(wk.data(), cfg.hc_hidden(), cfg.hidden_size, 1);
        p.w_val_nz = upload_bf16_as_nz(wv.data(), cfg.hidden_size, cfg.hidden_size, 1);

        if (!repo.read_bf16_slice0(prefix + "norm_key.weight", 0, -1, nk)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "norm_query.weight", 0, -1, nq)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "norm_conv.weight", 0, -1, nc)) std::exit(2);
        p.norm_key_w   = upload_raw(nk.data(), nk.size() * 2);
        p.norm_query_w = upload_raw(nq.data(), nq.size() * 2);
        p.norm_conv_w  = upload_raw(nc.data(), nc.size() * 2);

        // conv1d.weight [hc_hidden, 1, 4] -> transpose to [4, hc_hidden]
        if (!repo.read_bf16_slice0(prefix + "conv1d.weight", 0, -1, cw)) std::exit(2);
        auto cw_t = transpose_bf16(cw, cfg.hc_hidden(), 4);
        p.conv_w = upload_raw(cw_t.data(), cw_t.size() * 2);
        return p;
    }

    // Load GDN layer weights
    GdnWeights load_gdn(SafetensorsRepo& repo, const std::string& prefix, int32_t gdn_idx) {
        GdnWeights g{};
        g.gdn_idx = gdn_idx;
        int32_t H = cfg.hidden_size;
        int32_t dk = cfg.linear_key_head_dim;
        int32_t dv = cfg.linear_value_head_dim;
        int32_t k_tot = cfg.linear_num_key_heads * dk;
        int32_t q_lo = rank * n_k_local * dk;
        int32_t q_cnt = n_k_local * dk;
        int32_t v_lo = rank * n_v_local * dv;
        int32_t v_cnt = n_v_local * dv;
        int32_t vh_lo = rank * n_v_local;

        std::vector<uint16_t> wq, wk, wv, wz, wb, wa;
        if (!repo.read_bf16_slice0(prefix + "in_proj_qkv.weight", q_lo, q_cnt, wq)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "in_proj_qkv.weight", k_tot + q_lo, q_cnt, wk)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "in_proj_qkv.weight", 2 * k_tot + v_lo, v_cnt, wv)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "in_proj_z.weight", v_lo, v_cnt, wz)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "in_proj_b.weight", vh_lo, n_v_local, wb)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "in_proj_a.weight", vh_lo, n_v_local, wa)) std::exit(2);

        std::vector<uint16_t> w_all;
        w_all.reserve(static_cast<size_t>(gdn_proj_dim_pad) * H);
        w_all.insert(w_all.end(), wq.begin(), wq.end());
        w_all.insert(w_all.end(), wk.begin(), wk.end());
        w_all.insert(w_all.end(), wv.begin(), wv.end());
        w_all.insert(w_all.end(), wz.begin(), wz.end());
        w_all.insert(w_all.end(), wb.begin(), wb.end());
        w_all.insert(w_all.end(), wa.begin(), wa.end());
        pad_rows_bf16(w_all, gdn_proj_dim, H, 32);
        g.w_qkvzba_nz = upload_bf16_as_nz(w_all.data(), gdn_proj_dim_pad, H, 1);

        // conv1d.weight [10240, 1, 4] -> slice Q,K,V -> [conv_dim, 4] -> transpose [4, conv_dim]
        std::vector<uint16_t> cq, ck, cv;
        if (!repo.read_bf16_slice0(prefix + "conv1d.weight", q_lo, q_cnt, cq)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "conv1d.weight", k_tot + q_lo, q_cnt, ck)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "conv1d.weight", 2 * k_tot + v_lo, v_cnt, cv)) std::exit(2);
        std::vector<uint16_t> cw_cat;
        cw_cat.reserve(static_cast<size_t>(gdn_conv_dim) * 4);
        cw_cat.insert(cw_cat.end(), cq.begin(), cq.end());
        cw_cat.insert(cw_cat.end(), ck.begin(), ck.end());
        cw_cat.insert(cw_cat.end(), cv.begin(), cv.end());
        auto cw_t = transpose_bf16(cw_cat, gdn_conv_dim, 4);
        g.conv_w = upload_raw(cw_t.data(), cw_t.size() * 2);

        std::vector<float> alog, dtb, nw;
        if (!repo.read_f32_slice0(prefix + "A_log", vh_lo, n_v_local, alog)) std::exit(2);
        if (!repo.read_f32_slice0(prefix + "dt_bias", vh_lo, n_v_local, dtb)) std::exit(2);
        if (!repo.read_f32_slice0(prefix + "norm.weight", 0, -1, nw)) std::exit(2);
        g.a_log   = upload_raw(alog.data(), alog.size() * 4);
        g.dt_bias = upload_raw(dtb.data(), dtb.size() * 4);
        g.norm_w  = upload_raw(nw.data(), nw.size() * 4);

        std::vector<uint16_t> w_out;
        int64_t out_rows = 0;
        if (!repo.read_bf16_col_slice(prefix + "out_proj.weight", v_lo, v_cnt, w_out, out_rows)) std::exit(2);
        g.w_out_nz = upload_bf16_as_nz(w_out.data(), static_cast<int32_t>(out_rows), v_cnt, 1);
        return g;
    }

    // Load QSA layer weights
    QsaWeights load_qsa(SafetensorsRepo& repo, const std::string& prefix, int32_t qsa_idx) {
        QsaWeights q{};
        q.qsa_idx = qsa_idx;
        int32_t H = cfg.hidden_size;
        int32_t hd = cfg.head_dim;
        int32_t q_lo = rank * n_q_local * 2 * hd;
        int32_t q_cnt = n_q_local * 2 * hd;
        int32_t kv_lo = kv_head_idx * hd;
        int32_t kv_cnt = n_kv_local * hd;
        int32_t o_lo = rank * q_out_local_dim;

        std::vector<uint16_t> wq, wk, wv, widx;
        if (!repo.read_bf16_slice0(prefix + "q_proj.weight", q_lo, q_cnt, wq)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "k_proj.weight", kv_lo, kv_cnt, wk)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "v_proj.weight", kv_lo, kv_cnt, wv)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "indexer.index_qk_proj.weight", 0, -1, widx)) std::exit(2);

        std::vector<uint16_t> w_all;
        w_all.reserve(static_cast<size_t>(qkv_idx_dim_pad) * H);
        w_all.insert(w_all.end(), wq.begin(), wq.end());
        w_all.insert(w_all.end(), wk.begin(), wk.end());
        w_all.insert(w_all.end(), wv.begin(), wv.end());
        w_all.insert(w_all.end(), widx.begin(), widx.end());
        pad_rows_bf16(w_all, qkv_idx_dim, H, 32);
        q.w_qkv_idx_nz = upload_bf16_as_nz(w_all.data(), qkv_idx_dim_pad, H, 1);

        std::vector<uint16_t> qn, kn, iqn, ikn;
        if (!repo.read_bf16_slice0(prefix + "q_norm.weight", 0, -1, qn)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "k_norm.weight", 0, -1, kn)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "indexer.q_layernorm.weight", 0, -1, iqn)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "indexer.k_layernorm.weight", 0, -1, ikn)) std::exit(2);
        q.q_norm_w     = upload_raw(qn.data(), qn.size() * 2);
        q.k_norm_w     = upload_raw(kn.data(), kn.size() * 2);
        q.idx_q_norm_w = upload_raw(iqn.data(), iqn.size() * 2);
        q.idx_k_norm_w = upload_raw(ikn.data(), ikn.size() * 2);

        std::vector<uint16_t> wo;
        int64_t o_rows = 0;
        if (!repo.read_bf16_col_slice(prefix + "o_proj.weight", o_lo, q_out_local_dim, wo, o_rows)) std::exit(2);
        q.w_o_nz = upload_bf16_as_nz(wo.data(), static_cast<int32_t>(o_rows), q_out_local_dim, 1);
        return q;
    }

    // Load MoE weights + on-NPU W8A8 symmetric per-row INT8 quant & zZ fractal pack!
    MoeWeights load_moe(SafetensorsRepo& repo, const std::string& prefix) {
        MoeWeights m{};
        int32_t H = cfg.hidden_size;
        int32_t I = cfg.moe_intermediate_size;
        int32_t sh_lo = rank * sh_inter_local;

        std::vector<uint16_t> wg, wsg, wshg, wshu;
        if (!repo.read_bf16_slice0(prefix + "gate.weight", 0, -1, wg)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "shared_expert_gate.weight", 0, -1, wsg)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "shared_expert.gate_proj.weight", sh_lo, sh_inter_local, wshg)) std::exit(2);
        if (!repo.read_bf16_slice0(prefix + "shared_expert.up_proj.weight", sh_lo, sh_inter_local, wshu)) std::exit(2);

        int32_t rs_raw = cfg.num_experts + 1 + 2 * sh_inter_local;
        std::vector<uint16_t> w_rs;
        w_rs.reserve(static_cast<size_t>(moe_rs_dim_pad) * H);
        w_rs.insert(w_rs.end(), wg.begin(), wg.end());
        w_rs.insert(w_rs.end(), wsg.begin(), wsg.end());
        w_rs.insert(w_rs.end(), wshg.begin(), wshg.end());
        w_rs.insert(w_rs.end(), wshu.begin(), wshu.end());
        pad_rows_bf16(w_rs, rs_raw, H, 32);
        m.w_router_shared_nz = upload_bf16_as_nz(w_rs.data(), moe_rs_dim_pad, H, 1);

        std::vector<uint16_t> w_sh_dn;
        int64_t sh_dn_rows = 0;
        if (!repo.read_bf16_col_slice(prefix + "shared_expert.down_proj.weight", sh_lo, sh_inter_local, w_sh_dn, sh_dn_rows)) std::exit(2);
        m.w_shared_down_nz = upload_bf16_as_nz(w_sh_dn.data(), static_cast<int32_t>(sh_dn_rows), sh_inter_local, 1);

        // Local experts [e_lo, e_lo + e_per_rank) -> direct mmap H2D -> NPU W8A8 quant+pack!
        size_t w13_bf16_bytes = static_cast<size_t>(e_per_rank) * (2 * I) * H * 2;
        size_t w2_bf16_bytes  = static_cast<size_t>(e_per_rank) * H * I * 2;
        ensure_stage(std::max(w13_bf16_bytes, w2_bf16_bytes));

        std::string fused_gu = prefix + "experts.gate_up_proj";
        std::string fused_dn = prefix + "experts.down_proj";
        if (repo.has(fused_gu)) {
            const uint8_t* ptr = nullptr;
            TensorMeta tm;
            if (!repo.lookup(fused_gu, ptr, tm)) std::exit(2);
            size_t e_stride_bytes = static_cast<size_t>(2 * I) * H * 2;
            q4_acl_check(rt.aclrtMemcpy(d_stage, w13_bf16_bytes,
                                        ptr + static_cast<size_t>(e_lo) * e_stride_bytes,
                                        w13_bf16_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                         "H2D w13 experts", rank);
        } else {
            size_t half_bytes = static_cast<size_t>(I) * H * 2;
            std::vector<uint16_t> eg, eu;
            for (int32_t e = 0; e < e_per_rank; ++e) {
                std::string ep = prefix + "experts." + std::to_string(e_lo + e) + ".";
                if (!repo.read_bf16_slice0(ep + "gate_proj.weight", 0, -1, eg)) std::exit(2);
                if (!repo.read_bf16_slice0(ep + "up_proj.weight", 0, -1, eu)) std::exit(2);
                size_t off = static_cast<size_t>(e) * 2 * half_bytes;
                q4_acl_check(rt.aclrtMemcpy(q4_byte_off(d_stage, off), half_bytes, eg.data(), half_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D eg", rank);
                q4_acl_check(rt.aclrtMemcpy(q4_byte_off(d_stage, off + half_bytes), half_bytes, eu.data(), half_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D eu", rank);
            }
        }
        m.w13_nz = dalloc(static_cast<size_t>(e_per_rank) * (2 * I) * H, false);
        m.w13_sc = dalloc(static_cast<size_t>(e_per_rank) * (2 * I) * 4, false);
        {
            rawops_q4_quant_pack_w8a8_desc_t qd{};
            qd.struct_size = sizeof(qd);
            qd.src_bf16 = d_stage;
            qd.dst_nz_i8 = m.w13_nz;
            qd.dst_sc_f32 = m.w13_sc;
            qd.E = e_per_rank;
            qd.N = 2 * I;
            qd.K = H;
            qd.max_aiv = static_cast<int32_t>(info.aiv_cores);
            if (ops.q4_quant_pack_w8a8_nz(&qd, stream) != 0) {
                std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL w13 quant_pack failed\n", rank);
                std::exit(2);
            }
            q4_acl_check(rt.aclrtSynchronizeStream(stream), "w13 quant_pack sync", rank);
        }

        if (repo.has(fused_dn)) {
            const uint8_t* ptr = nullptr;
            TensorMeta tm;
            if (!repo.lookup(fused_dn, ptr, tm)) std::exit(2);
            size_t e_stride_bytes = static_cast<size_t>(H) * I * 2;
            q4_acl_check(rt.aclrtMemcpy(d_stage, w2_bf16_bytes,
                                        ptr + static_cast<size_t>(e_lo) * e_stride_bytes,
                                        w2_bf16_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                         "H2D w2 experts", rank);
        } else {
            size_t e_bytes = static_cast<size_t>(H) * I * 2;
            std::vector<uint16_t> ed;
            for (int32_t e = 0; e < e_per_rank; ++e) {
                std::string ep = prefix + "experts." + std::to_string(e_lo + e) + ".";
                if (!repo.read_bf16_slice0(ep + "down_proj.weight", 0, -1, ed)) std::exit(2);
                q4_acl_check(rt.aclrtMemcpy(q4_byte_off(d_stage, static_cast<size_t>(e) * e_bytes), e_bytes, ed.data(), e_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ed", rank);
            }
        }
        m.w2_nz = dalloc(static_cast<size_t>(e_per_rank) * H * I, false);
        m.w2_sc = dalloc(static_cast<size_t>(e_per_rank) * H * 4, false);
        {
            rawops_q4_quant_pack_w8a8_desc_t qd{};
            qd.struct_size = sizeof(qd);
            qd.src_bf16 = d_stage;
            qd.dst_nz_i8 = m.w2_nz;
            qd.dst_sc_f32 = m.w2_sc;
            qd.E = e_per_rank;
            qd.N = H;
            qd.K = I;
            qd.max_aiv = static_cast<int32_t>(info.aiv_cores);
            if (ops.q4_quant_pack_w8a8_nz(&qd, stream) != 0) {
                std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL w2 quant_pack failed\n", rank);
                std::exit(2);
            }
            q4_acl_check(rt.aclrtSynchronizeStream(stream), "w2 quant_pack sync", rank);
        }
        return m;
    }

    // Build BF16-exact NeoX partial RoPE table [max_pos, 64] FP32
    void build_cos_sin_table() {
        int32_t max_pos = max_model_len + 64;
        int32_t rdim = cfg.rotary_dim();  // 64
        int32_t half = rdim / 2;          // 32
        std::vector<double> inv_freq(half);
        for (int32_t i = 0; i < half; ++i) {
            inv_freq[i] = 1.0 / std::pow(cfg.rope_theta, static_cast<double>(2 * i) / static_cast<double>(rdim));
        }
        std::vector<float> tbl(static_cast<size_t>(max_pos) * rdim);
        for (int32_t p = 0; p < max_pos; ++p) {
            float* row = tbl.data() + static_cast<size_t>(p) * rdim;
            for (int32_t i = 0; i < half; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                // Round cos/sin to BF16 then back to FP32 to match HuggingFace & XEngine exactly!
                row[i]        = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(std::cos(ang))));
                row[half + i] = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(std::sin(ang))));
            }
        }
        cos_sin_table = upload_raw(tbl.data(), tbl.size() * 4);
    }

    bool init(
        const std::string& model_dir,
        const char* shm_name,
        int32_t r,
        int32_t ws,
        const ShmSuperblock& sb,
        int32_t kv_pages,
        const char* lib_path,
        bool graph_enabled,
        float gpu_mem_util = 0.90f)
    {
        auto t0 = std::chrono::steady_clock::now();
        rank = r;
        world_size = ws;
        max_seqs = static_cast<int32_t>(sb.max_seqs);
        max_step_tokens = static_cast<int32_t>(sb.max_step_tokens);
        max_pages_per_seq = static_cast<int32_t>(sb.max_pages_per_seq);
        page_block_tokens = static_cast<int32_t>(sb.page_block_tokens);
        num_kv_pages = kv_pages;
        dummy_kv_page = num_kv_pages;
        dummy_slot = max_seqs;
        use_graph = graph_enabled;
        if (const char* dsi = std::getenv("XENGINE_QWEN4_DISABLE_SPARSE_INDEXER"); dsi && std::atoi(dsi) != 0) {
            disable_sparse_indexer = true;
        }
        if (const char* gf = std::getenv("XENGINE_RAWOPS_GDN_FUSED"); gf && std::atoi(gf) == 0) {
            enable_gdn_fused = false;
        }

        if (world_size <= 0 || world_size > 16 || rank < 0 || rank >= world_size) {
            std::fprintf(stderr, "[qwen4_engine] FATAL invalid rank=%d world_size=%d\n", rank, world_size);
            return false;
        }
        if (max_seqs <= 0 || max_step_tokens <= 0 || max_pages_per_seq <= 0) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL invalid SHM sizes max_seqs=%d max_step_tokens=%d max_pages=%d\n",
                         rank, max_seqs, max_step_tokens, max_pages_per_seq);
            return false;
        }
        if (page_block_tokens != 16) {
            std::fprintf(stderr, "[qwen4_engine] FATAL requires page_block_tokens=16 (got %d)\n", page_block_tokens);
            return false;
        }
        if (!cfg.load_from_dir(model_dir)) return false;

        // Validate model & TP/EP geometry BEFORE any integer division or kernel launch
        if (cfg.hidden_size <= 0 || cfg.hidden_size > 4096 || (cfg.hidden_size % 256) != 0 ||
            cfg.num_hidden_layers <= 0 || cfg.head_dim <= 0 || cfg.vocab_size <= 0 ||
            cfg.indexer_compress_ratio <= 0) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL unsupported model geometry H=%d L=%d head_dim=%d vocab=%d\n",
                         rank, cfg.hidden_size, cfg.num_hidden_layers, cfg.head_dim, cfg.vocab_size);
            return false;
        }
        if (cfg.num_attention_heads <= 0 || (cfg.num_attention_heads % world_size) != 0 ||
            cfg.num_key_value_heads <= 0 ||
            ((cfg.num_key_value_heads % world_size) != 0 && (world_size % cfg.num_key_value_heads) != 0) ||
            cfg.linear_num_key_heads <= 0 || (cfg.linear_num_key_heads % world_size) != 0 ||
            cfg.linear_num_value_heads <= 0 || (cfg.linear_num_value_heads % world_size) != 0 ||
            cfg.shared_expert_intermediate_size <= 0 || (cfg.shared_expert_intermediate_size % world_size) != 0 ||
            (cfg.vocab_size % world_size) != 0 || (cfg.vocab_size / world_size) < 16) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL unsupported TP=%d sharding for model heads/vocab\n",
                         rank, world_size);
            return false;
        }
        if (cfg.num_experts <= 0 || (cfg.num_experts % world_size) != 0 ||
            (cfg.num_experts / world_size) > 128 ||
            cfg.num_experts_per_tok <= 0 || cfg.num_experts_per_tok > 16 ||
            static_cast<int64_t>(MOE_CHUNK) * cfg.num_experts_per_tok > 1024 ||
            cfg.moe_intermediate_size <= 0 || cfg.moe_intermediate_size > 1024 ||
            (cfg.moe_intermediate_size % 128) != 0) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL unsupported EP=%d MoE config (E=%d -> E_loc=%d, top_k=%d, I=%d)\n",
                         rank, world_size, cfg.num_experts,
                         (world_size > 0 ? cfg.num_experts / world_size : -1),
                         cfg.num_experts_per_tok, cfg.moe_intermediate_size);
            return false;
        }
        if (static_cast<int64_t>(world_size) * P2P_CHUNK * cfg.hidden_size * 2LL > 8LL * 1024 * 1024) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL P2P_CHUNK=%d exceeds 8MiB P2P slot for world=%d H=%d\n",
                         rank, P2P_CHUNK, world_size, cfg.hidden_size);
            return false;
        }

        // Derive TP/EP geometry
        n_q_local = cfg.num_attention_heads / world_size;
        q_out_local_dim = n_q_local * cfg.head_dim;
        n_kv_local = std::max(1, cfg.num_key_value_heads / world_size);
        kv_group = std::max(1, world_size / cfg.num_key_value_heads);
        kv_head_idx = ((rank / kv_group) * n_kv_local) % cfg.num_key_value_heads;
        n_k_local = cfg.linear_num_key_heads / world_size;
        n_v_local = cfg.linear_num_value_heads / world_size;
        gdn_conv_dim = (2 * n_k_local + n_v_local) * cfg.linear_key_head_dim;
        gdn_proj_dim = gdn_conv_dim + n_v_local * cfg.linear_value_head_dim + 2 * n_v_local;
        gdn_proj_dim_pad = q4_align(gdn_proj_dim, 32);
        qkv_idx_dim = n_q_local * 2 * cfg.head_dim + n_kv_local * 2 * cfg.head_dim +
                      (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        qkv_idx_dim_pad = q4_align(qkv_idx_dim, 32);
        sh_inter_local = cfg.shared_expert_intermediate_size / world_size;
        moe_rs_dim_pad = q4_align(cfg.num_experts + 1 + 2 * sh_inter_local, 32);
        e_per_rank = cfg.num_experts / world_size;
        e_lo = rank * e_per_rank;
        vocab_per_rank = cfg.vocab_size / world_size;
        max_model_len = std::min(cfg.max_position_embeddings, max_pages_per_seq * page_block_tokens);
        topk_blocks = cfg.indexer_budget / cfg.indexer_compress_ratio;
        max_idx_blocks = std::max(topk_blocks, (max_pages_per_seq * page_block_tokens) / cfg.indexer_compress_ratio);
        mask_words = (cfg.vocab_size + 31) / 32;
        sm_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        if (!rt.init()) return false;
        q4_acl_check(rt.aclInit(nullptr), "aclInit", rank);
        q4_acl_check(rt.aclrtSetDevice(rank), "aclrtSetDevice", rank);
        q4_acl_check(rt.aclrtCreateStream(&stream), "aclrtCreateStream", rank);

        if (!ops.load(lib_path)) return false;
        info.struct_size = sizeof(info);
        if (ops.get_info(&info) != 0) return false;
        constexpr uint64_t kReqCaps =
            RAWOPS_CAP_GEMM_NZ | RAWOPS_CAP_HC_DOWN | RAWOPS_CAP_MOE_W8A8 | RAWOPS_CAP_P2P_AR_HC_RMSNORM;
        if (info.abi_version < RAWOPS_ABI_VERSION || (info.capabilities & kReqCaps) != kReqCaps) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL incompatible rawops ABI=%u caps=0x%llx (need ABI>=%u caps=0x%llx)\n",
                         rank, info.abi_version, static_cast<unsigned long long>(info.capabilities),
                         static_cast<unsigned>(RAWOPS_ABI_VERSION), static_cast<unsigned long long>(kReqCaps));
            return false;
        }
        if (ops.abi_version_910c && ops.abi_version_910c() < 5) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL rawops_910c ABI=%d < 5\n",
                         rank, ops.abi_version_910c());
            return false;
        }
        if (!ops.has_qwen4()) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL library %s missing required rawops/rawops_q4_* symbols!\n",
                         rank, lib_path);
            return false;
        }
        if (!ops.q4_gdn_decode_fused) enable_gdn_fused = false;
        const bool qsa_cube_supported =
            (ops.q4_qsa_paged_gqa_cube != nullptr) && (n_q_local <= 16) && (cfg.head_dim == 256);
        enable_qsa_cube = qsa_cube_supported;
        if (const char* env = std::getenv("XENGINE_RAWOPS_QSA_CUBE")) {
            enable_qsa_cube = (std::atoi(env) != 0) && qsa_cube_supported;
        }
        if (const char* env = std::getenv("XENGINE_RAWOPS_QSA_CUBE_MIN_BATCH")) {
            qsa_cube_min_batch = std::max(1, std::atoi(env));
        }
        const bool idx_cube_supported =
            (ops.q4_qsa_sparse_idx_cube != nullptr) &&
            (cfg.indexer_n_heads == 4) && (cfg.indexer_head_dim == 128);
        enable_idx_cube = idx_cube_supported;
        if (const char* env = std::getenv("XENGINE_RAWOPS_IDX_CUBE")) {
            enable_idx_cube = (std::atoi(env) != 0) && idx_cube_supported;
        }
        const bool gdn_cube_supported =
            (ops.q4_gdn_prefill_cube != nullptr) &&
            (cfg.linear_key_head_dim == 128) && (cfg.linear_value_head_dim == 128) &&
            (n_k_local > 0) && (n_v_local > 0) && (n_v_local <= 32) &&
            (n_k_local <= n_v_local) && ((n_v_local % n_k_local) == 0) &&
            ((gdn_conv_dim & 15) == 0) && ((gdn_proj_dim_pad & 15) == 0);
        enable_gdn_cube = gdn_cube_supported;
        if (const char* env = std::getenv("XENGINE_RAWOPS_GDN_CUBE")) {
            enable_gdn_cube = (std::atoi(env) != 0) && gdn_cube_supported;
        }
        if (const char* env = std::getenv("XENGINE_RAWOPS_GDN_CUBE_MIN_ROWS")) {
            gdn_cube_min_rows = std::max(1, std::atoi(env));
        }

        // 1. Multi-process HCCS P2P IPC bootstrap (zero HCCL!)
        p2p_buf       = dalloc(RAWOPS_P2P_BUF_BYTES, true);
        epoch_buf     = dalloc(RAWOPS_P2P_EPOCH_BYTES, true);
        peer_ptrs_dev = dalloc(16 * sizeof(uint64_t), true);
        uint64_t peer_ptrs_host[16] = {};
        peer_ptrs_host[rank] = reinterpret_cast<uint64_t>(p2p_buf);

        if (world_size > 1) {
            if (!rt.aclrtIpcMemGetExportKey || !rt.aclrtIpcMemImportByKey) {
                std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL missing aclrtIpcMem APIs\n", rank);
                return false;
            }
            if (rt.aclrtDeviceEnablePeerAccess) {
                for (int32_t q = 0; q < world_size; ++q) {
                    if (q != rank) (void)rt.aclrtDeviceEnablePeerAccess(q, 0);
                }
            }
            char my_key[128] = {};
            q4_acl_check(rt.aclrtIpcMemGetExportKey(p2p_buf, RAWOPS_P2P_BUF_BYTES,
                                                    my_key, sizeof(my_key),
                                                    Q4_IPC_EXPORT_DISABLE_PID),
                         "aclrtIpcMemGetExportKey", rank);

            std::string base = std::string("/dev/shm/") +
                               (shm_name ? std::string(shm_name) : std::string("xe_q4"));
            std::string my_path = base + ".p2p_key_" + std::to_string(rank);
            std::string tmp_path = my_path + ".tmp";
            {
                FILE* f = std::fopen(tmp_path.c_str(), "wb");
                if (!f) { std::perror("fopen p2p_key"); return false; }
                std::fwrite(my_key, 1, std::strlen(my_key) + 1, f);
                std::fclose(f);
                ::rename(tmp_path.c_str(), my_path.c_str());
            }
            for (int32_t q = 0; q < world_size; ++q) {
                if (q == rank) continue;
                std::string p_path = base + ".p2p_key_" + std::to_string(q);
                char peer_key[128] = {};
                for (int tries = 0; tries < 12000; ++tries) {
                    FILE* f = std::fopen(p_path.c_str(), "rb");
                    if (f) {
                        size_t n = std::fread(peer_key, 1, sizeof(peer_key) - 1, f);
                        std::fclose(f);
                        if (n > 0) break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                if (peer_key[0] == '\0') {
                    std::fprintf(stderr, "[qwen4_engine][rank=%d] timeout waiting peer %d key\n", rank, q);
                    return false;
                }
                void* peer_ptr = nullptr;
                q4_acl_check(rt.aclrtIpcMemImportByKey(&peer_ptr, peer_key, Q4_IPC_IMPORT_ENABLE_PEER),
                             "aclrtIpcMemImportByKey", rank);
                peer_ptrs_host[q] = reinterpret_cast<uint64_t>(peer_ptr);
                imported_keys.emplace_back(peer_key);
            }
            std::string done_path = base + ".p2p_done_" + std::to_string(rank);
            if (FILE* f = std::fopen(done_path.c_str(), "wb")) { std::fclose(f); }
            for (int32_t q = 0; q < world_size; ++q) {
                std::string qd = base + ".p2p_done_" + std::to_string(q);
                for (int tries = 0; tries < 12000 && ::access(qd.c_str(), F_OK) != 0; ++tries) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
            if (rank == 0) {
                for (int32_t q = 0; q < world_size; ++q) {
                    ::unlink((base + ".p2p_key_" + std::to_string(q)).c_str());
                }
            }
        }
        q4_acl_check(rt.aclrtMemcpy(peer_ptrs_dev, 16 * sizeof(uint64_t),
                                    peer_ptrs_host, 16 * sizeof(uint64_t),
                                    ACL_MEMCPY_HOST_TO_DEVICE), "H2D peer_ptrs", rank);

        // 2. Load real weights from safetensors (direct mmap -> NPU H2D + on-NPU NZ/W8A8 pack)
        SafetensorsRepo repo;
        if (!repo.open(model_dir)) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] failed to open safetensors in %s\n",
                         rank, model_dir.c_str());
            return false;
        }
        std::string pfx = repo.has("model.language_model.embed_tokens.weight")
                              ? "model.language_model."
                              : "model.";

        // embed_tokens.weight [vocab_size, H] BF16 (direct mmap -> H2D)
        {
            const uint8_t* ptr = nullptr;
            TensorMeta tm;
            std::string ek = pfx + "embed_tokens.weight";
            if (!repo.lookup(ek, ptr, tm)) return false;
            size_t eb = static_cast<size_t>(cfg.vocab_size) * cfg.hidden_size * 2;
            embed_w = dalloc(eb, false);
            q4_acl_check(rt.aclrtMemcpy(embed_w, eb, ptr, eb, ACL_MEMCPY_HOST_TO_DEVICE),
                         "H2D embed_tokens", rank);
        }

        // lm_head.weight [vocab_per_rank, H] -> FRACTAL_NZ (trans_b=0)
        {
            std::string lmk = repo.has("lm_head.weight") ? "lm_head.weight" : (pfx + "lm_head.weight");
            const uint8_t* ptr = nullptr;
            TensorMeta tm;
            if (!repo.lookup(lmk, ptr, tm)) return false;
            size_t slice_bytes = static_cast<size_t>(vocab_per_rank) * cfg.hidden_size * 2;
            size_t src_off = static_cast<size_t>(rank) * slice_bytes;
            ensure_stage(slice_bytes);
            q4_acl_check(rt.aclrtMemcpy(d_stage, slice_bytes, ptr + src_off, slice_bytes,
                                        ACL_MEMCPY_HOST_TO_DEVICE), "H2D lm_head", rank);
            lm_head_nz = dalloc(slice_bytes, false);
            rawops_q4_nd_to_nz_desc_t d{};
            d.struct_size = sizeof(d);
            d.src_bf16 = d_stage;
            d.dst_nz = lm_head_nz;
            d.N = vocab_per_rank;
            d.K = cfg.hidden_size;
            d.transpose_to_kn = 1;
            d.max_aiv = static_cast<int32_t>(info.aiv_cores);
            if (ops.q4_bf16_nd_to_nz(&d, stream) != 0) return false;
            q4_acl_check(rt.aclrtSynchronizeStream(stream), "lm_head nz sync", rank);
        }

        final_hc = load_hc(repo, pfx + "hyper_connection_mixer.", false);

        layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        int32_t gdn_cnt = 0;
        int32_t qsa_cnt = 0;
        for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string lp = pfx + "layers." + std::to_string(i) + ".";
            if (i == cfg.ple_layer_idx && repo.has(lp + "ple.key_proj.weight")) {
                ple = load_ple(repo, lp + "ple.");
            }
            LayerWeights& lyr = layers[i];
            lyr.layer_idx = i;
            lyr.is_qsa = cfg.is_qsa_layer[i];
            lyr.attn_hc = load_hc(repo, lp + "attn_hyper_connection.", true);
            lyr.mlp_hc  = load_hc(repo, lp + "mlp_hyper_connection.", true);
            if (lyr.is_qsa) {
                lyr.qsa = load_qsa(repo, lp + "self_attn.", qsa_cnt++);
            } else {
                lyr.gdn = load_gdn(repo, lp + "linear_attn.", gdn_cnt++);
            }
            lyr.moe = load_moe(repo, lp + "mlp.");
            if (rank == 0 && ((i + 1) % 12 == 0 || i + 1 == cfg.num_hidden_layers)) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[qwen4_engine][rank=0] loaded %d/%d layers (%.1fs)\n",
                             i + 1, cfg.num_hidden_layers, el);
            }
        }
        num_gdn_layers = gdn_cnt;
        num_qsa_layers = qsa_cnt;
        repo.close_all();
        free_stage();

        // Auto-calibrate num_kv_pages from remaining HBM when xe-server serve passes 0
        if (num_kv_pages <= 0) {
            size_t free_b = 0, tot_b = 0;
            if (rt.aclrtGetMemInfo && rt.aclrtGetMemInfo(1, &free_b, &tot_b) == ACL_SUCCESS && free_b > 0) {
                double util = std::clamp(static_cast<double>(gpu_mem_util), 0.50, 0.95);
                // Reserve ~5 GiB for GDN/PLE recurrent states, activation workspaces, and ACLGraph overhead
                size_t state_ws_reserve = static_cast<size_t>(max_seqs + 1) * num_gdn_layers * n_v_local * 128 * 128 * 4 +
                                          (3ull * 1024ull * 1024ull * 1024ull);
                size_t budget = static_cast<size_t>(static_cast<double>(free_b) * util);
                size_t kv_budget = (budget > state_ws_reserve) ? (budget - state_ws_reserve) : (512ull * 1024 * 1024);
                size_t per_page = static_cast<size_t>(num_qsa_layers) *
                    (static_cast<size_t>(n_kv_local) * 2 * page_block_tokens * cfg.head_dim * 2 +
                     static_cast<size_t>(page_block_tokens / cfg.indexer_compress_ratio) * cfg.indexer_head_dim * 2);
                int32_t cal = static_cast<int32_t>(kv_budget / std::max<size_t>(1, per_page));
                cal = (cal / 1024) * 1024;
                int32_t min_p = std::max(1024, max_pages_per_seq * 2);
                num_kv_pages = std::clamp(cal, min_p, 65536);
            } else {
                num_kv_pages = std::max(16384, max_pages_per_seq * 4);
            }
            dummy_kv_page = num_kv_pages;
        }

        // Build long-context sparse decode tiers when max_model_len > indexer_budget + 3
        longctx_tiers.clear();
        if (!disable_sparse_indexer && max_model_len > cfg.indexer_budget + 3 && ops.q4_qsa_sparse_idx) {
            static const int32_t kCandTiers[] = {8192, 32768};
            for (int32_t ct : kCandTiers) {
                int32_t t = std::min(ct, max_model_len);
                if (t > cfg.indexer_budget + 3) {
                    if (longctx_tiers.empty() || longctx_tiers.back() != t) {
                        longctx_tiers.push_back(t);
                    }
                }
            }
        }

        // 3. Allocate RoPE table, KV/GDN/PLE caches, and forward workspaces
        build_cos_sin_table();
        alloc_caches_and_workspaces();

        // 4. Synchronize all ranks before ACLGraph capture so P2P epochs align across ranks!
        barrier_base = std::string("/dev/shm/") +
                       (shm_name ? std::string(shm_name) : std::string("xe_q4"));
        if (world_size > 1) {
            barrier_files.push_back(barrier_base + ".p2p_done_" + std::to_string(rank));
            shm_barrier("load_done");
        }

        // 5. Capture decode ACLGraphs (if enabled)
        if (use_graph && rt.has_graph()) {
            capture_decode_graphs();
        }
        if (world_size > 1) {
            size_t prev_n = barrier_files.size();
            shm_barrier("init_done");
            for (size_t i = 0; i < prev_n; ++i) {
                ::unlink(barrier_files[i].c_str());
            }
        }

        if (rt.aclrtGetMemInfo) {
            size_t free_b = 0, tot_b = 0;
            if (rt.aclrtGetMemInfo(1, &free_b, &tot_b) == ACL_SUCCESS) {
                free_vram_mb = static_cast<uint32_t>(free_b / (1024ull * 1024ull));
                total_vram_mb = static_cast<uint32_t>(tot_b / (1024ull * 1024ull));
            }
        }

        if (rank == 0) {
            double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "[qwen4_engine] READY in %.2fs | soc=%s TP=%d EP=%d L=%d (GDN=%d QSA=%d) "
                         "PLE=%d E_loc=%d kv_pages=%d max_ctx=%d free_hbm=%u/%u MiB "
                         "graphs=%zu lc_graphs=%zu sampler=%d\n",
                         total_s, info.soc_name, world_size, world_size,
                         cfg.num_hidden_layers, num_gdn_layers, num_qsa_layers,
                         ple.present ? 1 : 0, e_per_rank, num_kv_pages, max_model_len,
                         free_vram_mb, total_vram_mb, decode_graphs.size(),
                         longctx_decode_graphs.size(), ops.q4_tp_sample_prep ? 1 : 0);
        }
        return true;
    }

    void alloc_caches_and_workspaces() {
        int32_t num_pages = num_kv_pages + 1;
        int32_t state_slots = max_seqs + 1;
        int32_t mt = max_step_tokens;
        int32_t H = cfg.hidden_size;
        int32_t hc_h = cfg.hc_hidden();
        int32_t I = cfg.moe_intermediate_size;

        // QSA caches
        k_caches.resize(num_qsa_layers);
        v_caches.resize(num_qsa_layers);
        idx_k_comp_caches.resize(num_qsa_layers);
        idx_k_tails.resize(num_qsa_layers);
        size_t kv_bytes = static_cast<size_t>(n_kv_local) * num_pages * page_block_tokens * cfg.head_dim * 2;
        size_t ic_bytes = static_cast<size_t>(num_pages) * (page_block_tokens / cfg.indexer_compress_ratio) * cfg.indexer_head_dim * 2;
        size_t it_bytes = static_cast<size_t>(state_slots) * (cfg.indexer_compress_ratio - 1) * cfg.indexer_head_dim * 2;
        for (int32_t l = 0; l < num_qsa_layers; ++l) {
            k_caches[l]          = dalloc(kv_bytes, true);
            v_caches[l]          = dalloc(kv_bytes, true);
            idx_k_comp_caches[l] = dalloc(ic_bytes, true);
            idx_k_tails[l]       = dalloc(it_bytes, true);
        }

        // GDN states
        gdn_conv_states.resize(num_gdn_layers);
        gdn_ssm_states.resize(num_gdn_layers);
        size_t gdn_conv_slots = enable_gdn_fused ? 4u : 3u;
        size_t gc_bytes = static_cast<size_t>(state_slots) * gdn_conv_slots * gdn_conv_dim * 2;
        size_t gs_bytes = static_cast<size_t>(state_slots) * n_v_local * 128 * 128 * 4;
        for (int32_t l = 0; l < num_gdn_layers; ++l) {
            gdn_conv_states[l] = dalloc(gc_bytes, true);
            gdn_ssm_states[l]  = dalloc(gs_bytes, true);
        }

        // PLE states
        ple_conv_state = dalloc(static_cast<size_t>(state_slots) * 9 * hc_h * 2, true);
        ple_tok_hist   = dalloc(static_cast<size_t>(state_slots) * 2 * 8, false);
        {
            std::vector<int64_t> init_hist(static_cast<size_t>(state_slots) * 2, cfg.eos_token_id);
            q4_acl_check(rt.aclrtMemcpy(ple_tok_hist, init_hist.size() * 8,
                                        init_hist.data(), init_hist.size() * 8,
                                        ACL_MEMCPY_HOST_TO_DEVICE), "H2D ple_tok_hist", rank);
        }
        slot_last_tok_npu = dalloc(static_cast<size_t>(state_slots) * 8, true);

        // Metadata staging buffers
        token_ids_npu        = dalloc(static_cast<size_t>(mt) * 8, true);
        positions_npu        = dalloc(static_cast<size_t>(mt) * 4, true);
        req_slots_npu        = dalloc(static_cast<size_t>(max_seqs) * 4, true);
        sample_req_slots_npu = dalloc(static_cast<size_t>(max_seqs) * 4, true);
        slot_mapping_npu     = dalloc(static_cast<size_t>(mt) * 8, true);
        qsl_npu              = dalloc(static_cast<size_t>(max_seqs + 1) * 4, true);
        tok_to_seq_npu       = dalloc(static_cast<size_t>(mt) * 4, true);
        sample_rows_npu      = dalloc(static_cast<size_t>(max_seqs) * 8, true);
        block_table_npu      = dalloc(static_cast<size_t>(max_seqs) * max_pages_per_seq * 4, true);

        // Immutable identity decode_qsl & decode_tok_to_seq
        {
            std::vector<int32_t> dq(max_seqs + 1), dtts(max_seqs);
            for (int32_t i = 0; i <= max_seqs; ++i) dq[i] = i;
            for (int32_t i = 0; i < max_seqs; ++i) dtts[i] = i;
            decode_qsl_npu        = upload_raw(dq.data(), dq.size() * 4);
            decode_tok_to_seq_npu = upload_raw(dtts.data(), dtts.size() * 4);
        }

        h_tokens           = halloc_pinned<int64_t>(mt);
        h_positions        = halloc_pinned<int32_t>(mt);
        h_req_slots        = halloc_pinned<int32_t>(max_seqs);
        h_sample_req_slots = halloc_pinned<int32_t>(max_seqs);
        h_slot_mapping     = halloc_pinned<int64_t>(mt);
        h_qsl              = halloc_pinned<int32_t>(max_seqs + 1);
        h_tok_to_seq       = halloc_pinned<int32_t>(mt);
        h_sample_rows      = halloc_pinned<int64_t>(max_seqs);
        h_block_table      = halloc_pinned<int32_t>(static_cast<size_t>(max_seqs) * max_pages_per_seq);
        std::fill_n(h_block_table, static_cast<size_t>(max_seqs) * max_pages_per_seq, dummy_kv_page);
        h_out_tokens       = halloc_pinned<int32_t>(static_cast<size_t>(max_seqs) * 2);
        h_out_logprobs     = halloc_pinned<uint32_t>(static_cast<size_t>(max_seqs) * 2);

        // Activation workspaces
        hyper_buf    = dalloc(static_cast<size_t>(mt) * hc_h * 2, false);
        hc_norm_buf  = dalloc(static_cast<size_t>(mt) * hc_h * 2, false);
        hc_down_buf  = dalloc(static_cast<size_t>(mt) * 384 * 2, false);
        hc_low_buf   = dalloc(static_cast<size_t>(mt) * cfg.hc_lowrank * 2, false);
        hc_inj_buf   = dalloc(static_cast<size_t>(mt) * cfg.hc_count * 2, false);
        hc_up_buf    = dalloc(static_cast<size_t>(mt) * hc_h * 2, false);
        hc_mixed_buf = dalloc(static_cast<size_t>(mt) * H * 2, false);
        hc_ws        = dalloc(2ull * 1024 * 1024, true);

        ple_triples_buf = dalloc(static_cast<size_t>(mt) * 3 * 8, true);
        ple_emb_buf     = dalloc(static_cast<size_t>(mt) * H * 2, false);
        ple_ar_buf      = dalloc(static_cast<size_t>(mt) * H * 2, false);
        ple_key_buf     = dalloc(static_cast<size_t>(mt) * hc_h * 2, false);
        ple_val_buf     = dalloc(static_cast<size_t>(mt) * H * 2, false);
        ple_gv_buf      = dalloc(static_cast<size_t>(mt) * hc_h * 2, false);
        ple_gvn_buf     = dalloc(static_cast<size_t>(mt) * hc_h * 2, false);

        int32_t qkv_max = std::max(gdn_proj_dim_pad, qkv_idx_dim_pad);
        qkv_proj_buf     = dalloc(static_cast<size_t>(mt) * qkv_max * 2, false);
        gdn_conv_out_buf = dalloc(static_cast<size_t>(mt) * gdn_conv_dim * 2, false);
        gdn_y_raw_buf    = dalloc(static_cast<size_t>(mt) * n_v_local * cfg.linear_value_head_dim * 2, false);
        gdn_out_buf      = dalloc(static_cast<size_t>(mt) * n_v_local * cfg.linear_value_head_dim * 2, false);

        q_buf            = dalloc(static_cast<size_t>(mt) * n_q_local * cfg.head_dim * 2, false);
        gate_buf         = dalloc(static_cast<size_t>(mt) * n_q_local * cfg.head_dim * 2, false);
        idx_q_buf        = dalloc(static_cast<size_t>(mt) * cfg.indexer_n_heads * cfg.indexer_head_dim * 2, false);
        attn_out_buf     = dalloc(static_cast<size_t>(mt) * n_q_local * cfg.head_dim * 2, false);
        gqa_part_o       = dalloc(16ull * 16 * n_q_local * cfg.head_dim * 4, false);
        gqa_part_m       = dalloc(16ull * 16 * n_q_local * 4, false);
        gqa_part_l       = dalloc(16ull * 16 * n_q_local * 4, false);
        qsa_cube_ws_bytes = 24ull * 384ull * 1024ull;
        qsa_cube_ws      = dalloc(qsa_cube_ws_bytes, false);
        idx_scores_buf   = dalloc(static_cast<size_t>(LC_SCORE_CHUNK) * max_idx_blocks * 4, false);
        sparse_blks_buf  = dalloc(static_cast<size_t>(mt) * topk_blocks * 4, false);
        attn_partial_buf = dalloc(static_cast<size_t>(mt) * H * 2, false);

        moe_rs_buf      = dalloc(static_cast<size_t>(mt) * moe_rs_dim_pad * 2, false);
        moe_topk_w      = dalloc(static_cast<size_t>(mt) * cfg.num_experts_per_tok * 4, false);
        moe_topk_ids    = dalloc(static_cast<size_t>(mt) * cfg.num_experts_per_tok * 4, false);
        moe_shared_gate = dalloc(static_cast<size_t>(mt) * 2, false);
        moe_shared_act  = dalloc(static_cast<size_t>(mt) * sh_inter_local * 2, false);
        moe_partial_buf = dalloc(static_cast<size_t>(mt) * H * 2, false);

        moe_num_act  = dalloc(256, true);
        moe_slot_eid = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 4, true);
        moe_slot_cnt = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 4, true);
        moe_slot_xsc = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 16 * 4, true);
        moe_tok_map  = dalloc(static_cast<size_t>(MOE_CHUNK) * 16 * 4, true);
        moe_a13_zz   = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 16 * H, false);
        moe_c13_i32  = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 16 * (2 * I) * 4, false);
        moe_a2_zz    = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 16 * I, false);
        moe_a2_sc    = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 16 * 4, false);
        moe_c2_i32   = dalloc(static_cast<size_t>(MOE_MAX_SLOTS) * 16 * H * 4, false);

        sample_h_buf             = dalloc(static_cast<size_t>(max_seqs) * H * 2, false);
        local_logits_buf         = dalloc(static_cast<size_t>(max_seqs) * vocab_per_rank * 2, false);
        top2_pack_buf            = dalloc(static_cast<size_t>(max_seqs) * 8 * 4, false);
        out_tokens_npu           = dalloc(static_cast<size_t>(max_seqs) * 2 * 4, true);
        out_logprobs_npu         = dalloc(static_cast<size_t>(max_seqs) * 2 * 4, true);

        sample_pack_local_npu    = dalloc(static_cast<size_t>(max_seqs) * RAWOPS_Q4_SAMPLE_PACK_WORDS * 4, false);
        sample_pack_gathered_npu = dalloc(static_cast<size_t>(max_seqs) * world_size * RAWOPS_Q4_SAMPLE_PACK_WORDS * 4, false);
        samp_temps_npu           = dalloc(static_cast<size_t>(max_seqs) * 4, true);
        h_samp_temps             = halloc_pinned<float>(max_seqs);
        h_samp_gathered          = halloc_pinned<int32_t>(static_cast<size_t>(max_seqs) * world_size * RAWOPS_Q4_SAMPLE_PACK_WORDS);

        q4_acl_check(rt.aclrtSynchronizeStream(stream), "alloc sync", rank);
    }

    void zero_dummy_states() {
        int32_t hc_h = cfg.hc_hidden();
        for (int32_t l = 0; l < num_gdn_layers; ++l) {
            size_t s_off = static_cast<size_t>(dummy_slot) * n_v_local * 128 * 128 * 4;
            size_t s_sz  = static_cast<size_t>(n_v_local) * 128 * 128 * 4;
            rt.aclrtMemset(q4_byte_off(gdn_ssm_states[l], s_off), s_sz, 0, s_sz);
            size_t gdn_conv_slots = enable_gdn_fused ? 4u : 3u;
            size_t c_off = static_cast<size_t>(dummy_slot) * gdn_conv_slots * gdn_conv_dim * 2;
            size_t c_sz  = gdn_conv_slots * gdn_conv_dim * 2;
            rt.aclrtMemset(q4_byte_off(gdn_conv_states[l], c_off), c_sz, 0, c_sz);
        }
        for (int32_t l = 0; l < num_qsa_layers; ++l) {
            size_t t_off = static_cast<size_t>(dummy_slot) * (cfg.indexer_compress_ratio - 1) * cfg.indexer_head_dim * 2;
            size_t t_sz  = static_cast<size_t>(cfg.indexer_compress_ratio - 1) * cfg.indexer_head_dim * 2;
            rt.aclrtMemset(q4_byte_off(idx_k_tails[l], t_off), t_sz, 0, t_sz);
            size_t p_off = static_cast<size_t>(dummy_kv_page) * page_block_tokens * cfg.head_dim * 2;
            size_t p_sz  = static_cast<size_t>(page_block_tokens) * cfg.head_dim * 2;
            rt.aclrtMemset(q4_byte_off(k_caches[l], p_off), p_sz, 0, p_sz);
            rt.aclrtMemset(q4_byte_off(v_caches[l], p_off), p_sz, 0, p_sz);
            size_t c_off = static_cast<size_t>(dummy_kv_page) * (page_block_tokens / cfg.indexer_compress_ratio) * cfg.indexer_head_dim * 2;
            size_t c_sz  = static_cast<size_t>(page_block_tokens / cfg.indexer_compress_ratio) * cfg.indexer_head_dim * 2;
            rt.aclrtMemset(q4_byte_off(idx_k_comp_caches[l], c_off), c_sz, 0, c_sz);
        }
        size_t pc_off = static_cast<size_t>(dummy_slot) * 9 * hc_h * 2;
        size_t pc_sz  = static_cast<size_t>(9) * hc_h * 2;
        rt.aclrtMemset(q4_byte_off(ple_conv_state, pc_off), pc_sz, 0, pc_sz);
        int64_t eos2[2] = {cfg.eos_token_id, cfg.eos_token_id};
        rt.aclrtMemcpy(q4_byte_off(ple_tok_hist, static_cast<size_t>(dummy_slot) * 16), 16,
                       eos2, 16, ACL_MEMCPY_HOST_TO_DEVICE);
        q4_acl_check(rt.aclrtSynchronizeStream(stream), "zero_dummy sync", rank);
    }

    // ========================================================================
    // Device Launch Primitives (strict return-code checking on every op)
    // ========================================================================
    inline void q4_op_check(int32_t rc, const char* what) const {
        if (rc != 0) {
            std::fprintf(stderr, "[qwen4_engine][rank=%d] FATAL %s failed rc=%d\n", rank, what, rc);
            std::exit(2);
        }
    }

    void emit_gemm_nz_nt(const void* a, const void* b_nz, void* c, int32_t M, int32_t N, int32_t K) {
        rawops_gemm_bf16_desc_t d{};
        d.struct_size = sizeof(d);
        d.flags = RAWOPS_GEMM_B_IS_NZ;  // trans_b=0, b_is_nz=1
        d.a = a;
        d.b = b_nz;
        d.c = c;
        d.M = M;
        d.N = N;
        d.K = K;
        d.max_aic = static_cast<int32_t>(info.aic_cores);
        q4_op_check(ops.gemm_bf16(&d, stream), "gemm_bf16");
    }

    void emit_hc_pre_mix(const void* h_norm, const HcWeights& hc, int32_t rows) {
        int32_t hc_h = cfg.hc_hidden();
        int32_t hc_l = cfg.hc_lowrank;
        void* inj_ptr = hc.has_inject ? hc_inj_buf : nullptr;

        if (rows <= 48 && hc.down_n <= 384 && (hc.down_n / 32) * 2 <= static_cast<int32_t>(info.aic_cores)) {
            rawops_hc_down_desc_t hd{};
            hd.struct_size = sizeof(hd);
            hd.flags = RAWOPS_HC_DOWN_B_NT;
            hd.a = h_norm;
            hd.b_nz_t = hc.w_down_nz;
            hd.low_out = hc_low_buf;
            hd.inj_out = inj_ptr;
            hd.ws = hc_ws;
            hd.M = rows;
            hd.N = hc.down_n;
            hd.K = hc_h;
            hd.hc_low = hc_l;
            hd.max_aic = static_cast<int32_t>(info.aic_cores);
            q4_op_check(ops.hc_down_act(&hd, stream), "hc_down_act");
        } else {
            rawops_gemm_bf16_desc_t gd{};
            gd.struct_size = sizeof(gd);
            gd.flags = RAWOPS_GEMM_B_IS_NZ;
            gd.a = h_norm;
            gd.b = hc.w_down_nz;
            gd.c = hc_down_buf;
            gd.M = rows;
            gd.N = hc.down_n;
            gd.K = hc_h;
            gd.max_aic = static_cast<int32_t>(info.aic_cores);
            q4_op_check(ops.gemm_bf16(&gd, stream), "hc_down gemm_bf16");

            rawops_q4_hc_down_vec_desc_t vd{};
            vd.struct_size = sizeof(vd);
            vd.down_inj = hc_down_buf;
            vd.low_out = hc_low_buf;
            vd.inj_out = inj_ptr;
            vd.num_rows = rows;
            vd.stride = hc.down_n;
            vd.hc_low = hc_l;
            vd.max_aiv = static_cast<int32_t>(info.aiv_cores);
            q4_op_check(ops.q4_hc_down_act_vec(&vd, stream), "q4_hc_down_act_vec");
        }

        emit_gemm_nz_nt(hc_low_buf, hc.w_up_nz, hc_up_buf, rows, hc_h, hc_l);

        rawops_q4_hc_up_mix_desc_t ud{};
        ud.struct_size = sizeof(ud);
        ud.up = hc_up_buf;
        ud.h_norm = h_norm;
        ud.mixed_out = hc_mixed_buf;
        ud.num_rows = rows;
        ud.H = cfg.hidden_size;
        ud.max_aiv = static_cast<int32_t>(info.aiv_cores);
        q4_op_check(ops.q4_hc_up_mix_mean(&ud, stream), "q4_hc_up_mix_mean");
    }

    void emit_p2p_ar_hc_rmsnorm(
        const void* local_in,
        void* hyper_io,
        const void* inj,
        const void* next_w,
        void* next_h_norm,
        int32_t rows,
        bool do_norm)
    {
        int32_t H = cfg.hidden_size;
        int32_t hc_h = cfg.hc_hidden();
        for (int32_t r0 = 0; r0 < rows; r0 += P2P_CHUNK) {
            int32_t cur = std::min(P2P_CHUNK, rows - r0);
            rawops_p2p_ar_hc_rmsnorm_desc_t p{};
            p.struct_size = sizeof(p);
            p.flags = do_norm ? 1u : 0u;
            p.local_in = q4_cbyte_off(local_in, static_cast<size_t>(r0) * H * 2);
            p.peer_ptrs = peer_ptrs_dev;
            p.epoch_buf = epoch_buf;
            p.hyper_io = q4_byte_off(hyper_io, static_cast<size_t>(r0) * hc_h * 2);
            p.inj = q4_cbyte_off(inj, static_cast<size_t>(r0) * cfg.hc_count * 2);
            p.next_w = do_norm ? next_w : nullptr;
            p.next_h_norm = do_norm ? q4_byte_off(next_h_norm, static_cast<size_t>(r0) * hc_h * 2) : nullptr;
            p.T = cur;
            p.H = H;
            p.rank = rank;
            p.world_size = world_size;
            p.eps = cfg.rms_norm_eps;
            p.max_aiv = static_cast<int32_t>(info.aiv_cores);
            q4_op_check(ops.p2p_ar_hc_rmsnorm(&p, stream), "p2p_ar_hc_rmsnorm");
        }
    }

    void emit_p2p_ar_bf16(const void* local_in, void* out_bf16, int32_t rows) {
        int32_t H = cfg.hidden_size;
        for (int32_t r0 = 0; r0 < rows; r0 += P2P_CHUNK) {
            int32_t cur = std::min(P2P_CHUNK, rows - r0);
            rawops_q4_p2p_ar_bf16_desc_t d{};
            d.struct_size = sizeof(d);
            d.local_in = q4_cbyte_off(local_in, static_cast<size_t>(r0) * H * 2);
            d.peer_ptrs = peer_ptrs_dev;
            d.epoch_buf = epoch_buf;
            d.out_bf16 = q4_byte_off(out_bf16, static_cast<size_t>(r0) * H * 2);
            d.T = cur;
            d.H = H;
            d.rank = rank;
            d.world_size = world_size;
            d.max_aiv = static_cast<int32_t>(info.aiv_cores);
            q4_op_check(ops.q4_p2p_ar_bf16(&d, stream), "q4_p2p_ar_bf16");
        }
    }

    int32_t choose_gdn_v_splits(int32_t num_seqs, bool is_decode) const {
        // For single-token decode (q_len==1), 1-kernel fused recurrence avoids extra launch + y_raw GM round-trip;
        // for prefill (q_len > 1), 48-core pure AIV_ONLY Dv-split cuts 36-layer GDN prefill time dramatically!
        if (is_decode) return 1;
        int32_t base = num_seqs * n_v_local;
        int32_t aiv = static_cast<int32_t>(info.aiv_cores);
        if (base <= 0 || base >= aiv) return 1;
        if (base * 8 <= aiv) return 8;
        if (base * 4 <= aiv) return 4;
        if (base * 2 <= aiv) return 2;
        return 1;
    }

    int32_t choose_qsa_splits(int32_t rows, bool is_decode, bool is_longctx, int32_t max_kv_len) const {
        if (rows <= 0 || rows > 32) return 1;
        if (!is_decode && max_kv_len < 64) return 1;
        if (rows > 16) {
            // For B=17..32: short-ctx uses double-buffered fwd (avoids 12x splitk_reduce launches);
            // long-ctx (sparse 2048 tokens = 128 pages) uses num_splits=3 to saturate all 48 AIVs!
            if (!is_longctx) return 1;
            return (rows * 3 <= 256) ? 3 : 1;
        }
        int32_t s = static_cast<int32_t>(info.aiv_cores) / rows;
        if (s > 16) s = 16;
        if (s < 1) s = 1;
        return s;
    }

    // Full 48-layer backbone forward -> final hidden [rows, H] in hc_mixed_buf
    void emit_forward_backbone(
        int32_t rows,
        int32_t num_seqs,
        bool is_decode,
        bool is_longctx,
        int32_t max_kv_len)
    {
        int32_t H = cfg.hidden_size;
        int32_t hc_h = cfg.hc_hidden();
        const void* qsl_ptr = is_decode ? decode_qsl_npu : qsl_npu;
        const void* tts_ptr = is_decode ? decode_tok_to_seq_npu : tok_to_seq_npu;
        int32_t qsa_splits = choose_qsa_splits(rows, is_decode, is_longctx, max_kv_len);

        // 1. Token embedding + 4-stream broadcast
        {
            rawops_q4_embed_desc_t ed{};
            ed.struct_size = sizeof(ed);
            ed.tokens_i64 = token_ids_npu;
            ed.embed_w = embed_w;
            ed.hyper_out = hyper_buf;
            ed.T = rows;
            ed.H = H;
            ed.vocab_size = cfg.vocab_size;
            ed.max_aiv = static_cast<int32_t>(info.aiv_cores);
            q4_op_check(ops.q4_embed_hc_expand(&ed, stream), "q4_embed_hc_expand");
        }

        // 2. Initial GroupedGemmaRMSNorm for Layer 0 attn_hc
        {
            rawops_q4_grouped_rmsnorm_desc_t nd{};
            nd.struct_size = sizeof(nd);
            nd.x = hyper_buf;
            nd.w = layers[0].attn_hc.norm_w;
            nd.out = hc_norm_buf;
            nd.num_rows = rows;
            nd.H = H;
            nd.eps = cfg.rms_norm_eps;
            nd.max_aiv = static_cast<int32_t>(info.aiv_cores);
            q4_op_check(ops.q4_grouped_rmsnorm(&nd, stream), "q4_grouped_rmsnorm(init)");
        }

        // 3. 48-layer loop
        for (int32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerWeights& lyr = layers[i];

            // Layer-1 PLE before Layer-1 attn_hc norm
            if (i == cfg.ple_layer_idx && ple.present) {
                rawops_q4_ple_ngram_desc_t pd{};
                pd.struct_size = sizeof(pd);
                pd.tokens_i64 = token_ids_npu;
                pd.positions_i32 = positions_npu;
                pd.qsl_i32 = qsl_ptr;
                pd.req_slots_i32 = req_slots_npu;
                pd.tok_hist_i64 = ple_tok_hist;
                pd.tok_triples_i64 = ple_triples_buf;
                pd.layer_mult_i64 = ple.layer_mult;
                pd.vocab_sizes_i64 = ple.vocab_sizes;
                pd.offsets_i64 = ple.offsets;
                pd.ngram_shard_bf16 = ple.ngram_shard;
                pd.out_emb_bf16 = ple_emb_buf;
                pd.num_seqs = num_seqs;
                pd.num_rows = rows;
                pd.row_start = ple.row_start;
                pd.row_end = ple.row_end;
                pd.eos_id = cfg.eos_token_id;
                pd.is_decode = is_decode ? 1 : 0;
                pd.H = H;
                pd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                q4_op_check(ops.q4_ple_ngram_lookup(&pd, stream), "q4_ple_ngram_lookup");

                emit_p2p_ar_bf16(ple_emb_buf, ple_ar_buf, rows);
                emit_gemm_nz_nt(ple_ar_buf, ple.w_key_nz, ple_key_buf, rows, hc_h, H);
                emit_gemm_nz_nt(ple_ar_buf, ple.w_val_nz, ple_val_buf, rows, H, H);

                rawops_q4_ple_gate_norm_desc_t gd{};
                gd.struct_size = sizeof(gd);
                gd.key_raw = ple_key_buf;
                gd.val_raw = ple_val_buf;
                gd.hyper = hyper_buf;
                gd.norm_key_w = ple.norm_key_w;
                gd.norm_query_w = ple.norm_query_w;
                gd.norm_conv_w = ple.norm_conv_w;
                gd.gv_out = ple_gv_buf;
                gd.gvn_out = ple_gvn_buf;
                gd.num_rows = rows;
                gd.H = H;
                gd.eps = cfg.rms_norm_eps;
                gd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                q4_op_check(ops.q4_ple_gate_norm(&gd, stream), "q4_ple_gate_norm");

                rawops_q4_ple_conv_desc_t cd{};
                cd.struct_size = sizeof(cd);
                cd.gv = ple_gv_buf;
                cd.gvn = ple_gvn_buf;
                cd.conv_w = ple.conv_w;
                cd.conv_state = ple_conv_state;
                cd.hyper = hyper_buf;
                cd.qsl_i32 = qsl_ptr;
                cd.req_slots_i32 = req_slots_npu;
                cd.positions_i32 = positions_npu;
                cd.num_seqs = num_seqs;
                cd.num_rows = rows;
                cd.hc_hidden = hc_h;
                cd.is_decode = is_decode ? 1 : 0;
                cd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                q4_op_check(ops.q4_ple_dilated_conv1d_add(&cd, stream), "q4_ple_dilated_conv1d_add");

                {
                    rawops_q4_grouped_rmsnorm_desc_t nd{};
                    nd.struct_size = sizeof(nd);
                    nd.x = hyper_buf;
                    nd.w = lyr.attn_hc.norm_w;
                    nd.out = hc_norm_buf;
                    nd.num_rows = rows;
                    nd.H = H;
                    nd.eps = cfg.rms_norm_eps;
                    nd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                    q4_op_check(ops.q4_grouped_rmsnorm(&nd, stream), "q4_grouped_rmsnorm(ple)");
                }
            }

            // ---- Attention / GDN Sublayer ----
            emit_hc_pre_mix(hc_norm_buf, lyr.attn_hc, rows);

            if (lyr.is_qsa) {
                const QsaWeights& qsa = lyr.qsa;
                int32_t ql = qsa.qsa_idx;
                emit_gemm_nz_nt(hc_mixed_buf, qsa.w_qkv_idx_nz, qkv_proj_buf, rows, qkv_idx_dim_pad, H);

                rawops_q4_qsa_prologue_desc_t qpd{};
                qpd.struct_size = sizeof(qpd);
                qpd.qkv_idx = qkv_proj_buf;
                qpd.q_norm_w = qsa.q_norm_w;
                qpd.k_norm_w = qsa.k_norm_w;
                qpd.idx_q_norm_w = qsa.idx_q_norm_w;
                qpd.idx_k_norm_w = qsa.idx_k_norm_w;
                qpd.cos_sin_f32 = cos_sin_table;
                qpd.positions_i32 = positions_npu;
                qpd.slot_mapping_i64 = slot_mapping_npu;
                qpd.qsl_i32 = qsl_ptr;
                qpd.req_slots_i32 = req_slots_npu;
                qpd.q_out = q_buf;
                qpd.gate_out = gate_buf;
                qpd.idx_q_out = idx_q_buf;
                qpd.k_cache = k_caches[ql];
                qpd.v_cache = v_caches[ql];
                qpd.idx_k_tails = idx_k_tails[ql];
                qpd.idx_k_comp_cache = idx_k_comp_caches[ql];
                qpd.num_rows = rows;
                qpd.num_seqs = num_seqs;
                qpd.n_q = n_q_local;
                qpd.n_kv = n_kv_local;
                qpd.kv_head_stride = (n_kv_local > 1)
                    ? (static_cast<int64_t>(num_kv_pages + 1) * page_block_tokens * cfg.head_dim)
                    : 0;
                qpd.qkv_idx_dim = qkv_idx_dim_pad;
                qpd.eps = cfg.rms_norm_eps;
                qpd.is_decode = is_decode ? 1 : 0;
                qpd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                q4_op_check(ops.q4_qsa_prologue(&qpd, stream), "q4_qsa_prologue");

                const void* sparse_ptr = nullptr;
                int32_t sparse_k = 0;
                if (is_longctx && ops.q4_qsa_sparse_idx != nullptr) {
                    int32_t max_blks = std::clamp((max_kv_len + 3) / 4, topk_blocks, max_idx_blocks);
                    const bool use_cube_idx =
                        enable_idx_cube && ops.q4_qsa_sparse_idx_cube != nullptr &&
                        (!is_decode || (rows >= 8 && max_blks >= 4096) || rows >= 16);
                    for (int32_t r0 = 0; r0 < rows; r0 += LC_SCORE_CHUNK) {
                        int32_t cur = std::min(LC_SCORE_CHUNK, rows - r0);
                        if (use_cube_idx) {
                            rawops_q4_qsa_sparse_idx_cube_desc_t sid{};
                            sid.struct_size = sizeof(sid);
                            sid.flags = !is_decode ? RAWOPS_Q4_IDX_CUBE_GROUP_Q : 0u;
                            sid.idx_q = q4_cbyte_off(idx_q_buf, static_cast<size_t>(r0) * cfg.indexer_n_heads * cfg.indexer_head_dim * 2);
                            sid.idx_k_comp = idx_k_comp_caches[ql];
                            sid.block_table_i32 = block_table_npu;
                            sid.positions_i32 = q4_cbyte_off(positions_npu, static_cast<size_t>(r0) * 4);
                            sid.tok_to_seq_i32 = q4_cbyte_off(tts_ptr, static_cast<size_t>(r0) * 4);
                            sid.scores_f32 = idx_scores_buf;
                            sid.sparse_blks_i32 = q4_byte_off(sparse_blks_buf, static_cast<size_t>(r0) * topk_blocks * 4);
                            sid.ws = qsa_cube_ws;
                            sid.ws_bytes = qsa_cube_ws_bytes;
                            sid.num_rows = cur;
                            sid.max_pages = max_pages_per_seq;
                            sid.max_blks = max_blks;
                            sid.topk_blks = topk_blocks;
                            sid.max_aic = static_cast<int32_t>(info.aic_cores);
                            sid.max_aiv = static_cast<int32_t>(info.aiv_cores);
                            q4_op_check(ops.q4_qsa_sparse_idx_cube(&sid, stream), "q4_qsa_sparse_idx_cube");
                        } else {
                            rawops_q4_qsa_sparse_idx_desc_t sid{};
                            sid.struct_size = sizeof(sid);
                            sid.idx_q = q4_cbyte_off(idx_q_buf, static_cast<size_t>(r0) * cfg.indexer_n_heads * cfg.indexer_head_dim * 2);
                            sid.idx_k_comp = idx_k_comp_caches[ql];
                            sid.block_table_i32 = block_table_npu;
                            sid.positions_i32 = q4_cbyte_off(positions_npu, static_cast<size_t>(r0) * 4);
                            sid.tok_to_seq_i32 = q4_cbyte_off(tts_ptr, static_cast<size_t>(r0) * 4);
                            sid.scores_f32 = idx_scores_buf;
                            sid.sparse_blks_i32 = q4_byte_off(sparse_blks_buf, static_cast<size_t>(r0) * topk_blocks * 4);
                            sid.num_rows = cur;
                            sid.max_pages = max_pages_per_seq;
                            sid.max_blks = max_blks;
                            sid.topk_blks = topk_blocks;
                            sid.max_aiv = static_cast<int32_t>(info.aiv_cores);
                            q4_op_check(ops.q4_qsa_sparse_idx(&sid, stream), "q4_qsa_sparse_idx");
                        }
                    }
                    sparse_ptr = sparse_blks_buf;
                    sparse_k = topk_blocks;
                }

                const bool use_cube_qsa =
                    enable_qsa_cube && ops.q4_qsa_paged_gqa_cube != nullptr &&
                    (!is_decode || is_longctx || rows >= qsa_cube_min_batch);
                if (use_cube_qsa) {
                    int32_t cube_splits = 1;
                    if (is_decode && rows <= 16) {
                        int32_t eff_kv = is_longctx ? (sparse_k * 4) : max_kv_len;
                        int32_t kv_blks = (eff_kv + 63) / 64;
                        if (kv_blks >= 4) {
                            int32_t aic = static_cast<int32_t>(info.aic_cores);
                            cube_splits = std::min(16, std::max(1, aic / rows));
                            if (cube_splits > kv_blks) cube_splits = kv_blks;
                            if (rows * cube_splits > 256) cube_splits = 256 / rows;
                            if (cube_splits < 1) cube_splits = 1;
                        }
                    }
                    rawops_q4_qsa_gqa_cube_desc_t cqd{};
                    cqd.struct_size = sizeof(cqd);
                    cqd.flags = (!is_decode && !is_longctx) ? RAWOPS_Q4_QSA_CUBE_GROUP_Q : 0u;
                    cqd.q = q_buf;
                    cqd.gate = gate_buf;
                    cqd.k_cache = k_caches[ql];
                    cqd.v_cache = v_caches[ql];
                    cqd.block_table_i32 = block_table_npu;
                    cqd.positions_i32 = positions_npu;
                    cqd.tok_to_seq_i32 = tts_ptr;
                    cqd.sparse_blks_i32 = sparse_ptr;
                    cqd.part_o_f32 = (cube_splits > 1) ? gqa_part_o : nullptr;
                    cqd.part_m_f32 = (cube_splits > 1) ? gqa_part_m : nullptr;
                    cqd.part_l_f32 = (cube_splits > 1) ? gqa_part_l : nullptr;
                    cqd.out_bf16 = attn_out_buf;
                    cqd.ws = qsa_cube_ws;
                    cqd.ws_bytes = qsa_cube_ws_bytes;
                    cqd.num_rows = rows;
                    cqd.Hq = n_q_local;
                    cqd.max_pages = max_pages_per_seq;
                    cqd.max_sparse_blks = sparse_k;
                    cqd.num_splits = cube_splits;
                    cqd.sm_scale = sm_scale;
                    cqd.max_aic = static_cast<int32_t>(info.aic_cores);
                    cqd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                    q4_op_check(ops.q4_qsa_paged_gqa_cube(&cqd, stream), "q4_qsa_paged_gqa_cube");
                } else {
                    rawops_q4_qsa_gqa_desc_t gqd{};
                    gqd.struct_size = sizeof(gqd);
                    gqd.q = q_buf;
                    gqd.gate = gate_buf;
                    gqd.k_cache = k_caches[ql];
                    gqd.v_cache = v_caches[ql];
                    gqd.block_table_i32 = block_table_npu;
                    gqd.positions_i32 = positions_npu;
                    gqd.tok_to_seq_i32 = tts_ptr;
                    gqd.sparse_blks_i32 = sparse_ptr;
                    gqd.part_o_f32 = (qsa_splits > 1) ? gqa_part_o : nullptr;
                    gqd.part_m_f32 = (qsa_splits > 1) ? gqa_part_m : nullptr;
                    gqd.part_l_f32 = (qsa_splits > 1) ? gqa_part_l : nullptr;
                    gqd.out_bf16 = attn_out_buf;
                    gqd.num_rows = rows;
                    gqd.Hq = n_q_local;
                    gqd.max_pages = max_pages_per_seq;
                    gqd.max_sparse_blks = sparse_k;
                    gqd.num_splits = qsa_splits;
                    gqd.sm_scale = sm_scale;
                    gqd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                    q4_op_check(ops.q4_qsa_paged_gqa(&gqd, stream), "q4_qsa_paged_gqa");
                }

                emit_gemm_nz_nt(attn_out_buf, qsa.w_o_nz, attn_partial_buf, rows, H, q_out_local_dim);
            } else {
                const GdnWeights& gdn = lyr.gdn;
                int32_t gl = gdn.gdn_idx;
                emit_gemm_nz_nt(hc_mixed_buf, gdn.w_qkvzba_nz, qkv_proj_buf, rows, gdn_proj_dim_pad, H);

                if (is_decode && enable_gdn_fused) {
                    rawops_q4_gdn_decode_fused_desc_t fd{};
                    fd.struct_size = sizeof(fd);
                    fd.qkvzba = qkv_proj_buf;
                    fd.conv_w = gdn.conv_w;
                    fd.conv_states = gdn_conv_states[gl];
                    fd.ssm_states = gdn_ssm_states[gl];
                    fd.a_log = gdn.a_log;
                    fd.dt_bias = gdn.dt_bias;
                    fd.norm_w = gdn.norm_w;
                    fd.out_bf16 = gdn_out_buf;
                    fd.req_slots_i32 = req_slots_npu;
                    fd.positions_i32 = positions_npu;
                    fd.num_seqs = num_seqs;
                    fd.n_k = n_k_local;
                    fd.n_v = n_v_local;
                    fd.conv_dim = gdn_conv_dim;
                    fd.proj_dim = gdn_proj_dim_pad;
                    fd.eps = cfg.rms_norm_eps;
                    fd.gate_is_sigmoid = cfg.gate_is_sigmoid ? 1 : 0;
                    fd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                    q4_op_check(ops.q4_gdn_decode_fused(&fd, stream), "q4_gdn_decode_fused");
                } else {
                    rawops_q4_gdn_conv_desc_t gcd{};
                    gcd.struct_size = sizeof(gcd);
                    gcd.flags = enable_gdn_fused ? RAWOPS_Q4_GDN_RING4 : 0u;
                    gcd.qkvzba = qkv_proj_buf;
                    gcd.conv_w = gdn.conv_w;
                    gcd.conv_states = gdn_conv_states[gl];
                    gcd.out_bf16 = gdn_conv_out_buf;
                    gcd.qsl_i32 = qsl_ptr;
                    gcd.req_slots_i32 = req_slots_npu;
                    gcd.positions_i32 = positions_npu;
                    gcd.num_seqs = num_seqs;
                    gcd.num_rows = rows;
                    gcd.conv_dim = gdn_conv_dim;
                    gcd.proj_dim = gdn_proj_dim_pad;
                    gcd.is_decode = is_decode ? 1 : 0;
                    gcd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                    q4_op_check(ops.q4_gdn_conv1d(&gcd, stream), "q4_gdn_conv1d");

                    if (!is_decode && enable_gdn_cube && ops.q4_gdn_prefill_cube != nullptr &&
                        rows >= gdn_cube_min_rows && num_seqs > 0 && (rows / num_seqs) >= 32) {
                        rawops_q4_gdn_prefill_cube_desc_t gdc{};
                        gdc.struct_size = sizeof(gdc);
                        gdc.flags = 0u;
                        gdc.qkv_conv = gdn_conv_out_buf;
                        gdc.qkvzba = qkv_proj_buf;
                        gdc.ssm_states = gdn_ssm_states[gl];
                        gdc.a_log = gdn.a_log;
                        gdc.dt_bias = gdn.dt_bias;
                        gdc.norm_w = gdn.norm_w;
                        gdc.y_raw = gdn_y_raw_buf;
                        gdc.out_bf16 = gdn_out_buf;
                        gdc.qsl_i32 = qsl_ptr;
                        gdc.req_slots_i32 = req_slots_npu;
                        gdc.positions_i32 = positions_npu;
                        gdc.ws = qsa_cube_ws;
                        gdc.ws_bytes = qsa_cube_ws_bytes;
                        gdc.num_seqs = num_seqs;
                        gdc.num_rows = rows;
                        gdc.n_k = n_k_local;
                        gdc.n_v = n_v_local;
                        gdc.conv_dim = gdn_conv_dim;
                        gdc.proj_dim = gdn_proj_dim_pad;
                        gdc.eps = cfg.rms_norm_eps;
                        gdc.gate_is_sigmoid = cfg.gate_is_sigmoid ? 1 : 0;
                        gdc.max_aic = static_cast<int32_t>(info.aic_cores);
                        gdc.max_aiv = static_cast<int32_t>(info.aiv_cores);
                        q4_op_check(ops.q4_gdn_prefill_cube(&gdc, stream), "q4_gdn_prefill_cube");
                    } else {
                        rawops_q4_gdn_rec_desc_t grd{};
                        grd.struct_size = sizeof(grd);
                        grd.qkv_conv = gdn_conv_out_buf;
                        grd.qkvzba = qkv_proj_buf;
                        grd.ssm_states = gdn_ssm_states[gl];
                        grd.a_log = gdn.a_log;
                        grd.dt_bias = gdn.dt_bias;
                        grd.norm_w = gdn.norm_w;
                        grd.out_bf16 = gdn_out_buf;
                        grd.qsl_i32 = qsl_ptr;
                        grd.req_slots_i32 = req_slots_npu;
                        grd.positions_i32 = positions_npu;
                        grd.y_raw = gdn_y_raw_buf;
                        grd.num_seqs = num_seqs;
                        grd.num_rows = rows;
                        grd.n_k = n_k_local;
                        grd.n_v = n_v_local;
                        grd.conv_dim = gdn_conv_dim;
                        grd.proj_dim = gdn_proj_dim_pad;
                        grd.eps = cfg.rms_norm_eps;
                        grd.gate_is_sigmoid = cfg.gate_is_sigmoid ? 1 : 0;
                        grd.is_decode = is_decode ? 1 : 0;
                        grd.v_splits = choose_gdn_v_splits(num_seqs, is_decode);
                        grd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                        q4_op_check(ops.q4_gdn_recurrence(&grd, stream), "q4_gdn_recurrence");
                    }
                }

                emit_gemm_nz_nt(gdn_out_buf, gdn.w_out_nz, attn_partial_buf, rows, H, n_v_local * cfg.linear_value_head_dim);
            }

            // P2P AllReduce + Attn HC combine + MLP HC norm
            emit_p2p_ar_hc_rmsnorm(attn_partial_buf, hyper_buf, hc_inj_buf,
                                   lyr.mlp_hc.norm_w, hc_norm_buf, rows, true);

            // ---- MoE Sublayer ----
            emit_hc_pre_mix(hc_norm_buf, lyr.mlp_hc, rows);

            const MoeWeights& moe = lyr.moe;
            emit_gemm_nz_nt(hc_mixed_buf, moe.w_router_shared_nz, moe_rs_buf, rows, moe_rs_dim_pad, H);

            {
                rawops_q4_router_desc_t rd{};
                rd.struct_size = sizeof(rd);
                rd.router_shared = moe_rs_buf;
                rd.topk_w_f32 = moe_topk_w;
                rd.topk_ids_i32 = moe_topk_ids;
                rd.shared_gate_f32 = moe_shared_gate;  // BF16 [rows, 1]
                rd.shared_act_bf16 = moe_shared_act;
                rd.num_rows = rows;
                rd.num_experts = cfg.num_experts;
                rd.top_k = cfg.num_experts_per_tok;
                rd.sh_inter = sh_inter_local;
                rd.row_stride = moe_rs_dim_pad;
                rd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                q4_op_check(ops.q4_router_topk_shared(&rd, stream), "q4_router_topk_shared");
            }

            emit_gemm_nz_nt(moe_shared_act, moe.w_shared_down_nz, attn_partial_buf, rows, H, sh_inter_local);

            // Chunked W8A8 MoE (<= 64 rows/call guarantees <= 640 hits <= 1024 and <= 104 slots <= 256)
            for (int32_t r0 = 0; r0 < rows; r0 += MOE_CHUNK) {
                int32_t cur = std::min(MOE_CHUNK, rows - r0);
                rawops_moe_w8a8_desc_t md{};
                md.struct_size = sizeof(md);
                md.flags = RAWOPS_MOE_HAS_SHARED;
                md.x = q4_cbyte_off(hc_mixed_buf, static_cast<size_t>(r0) * H * 2);
                md.topk_ids = q4_cbyte_off(moe_topk_ids, static_cast<size_t>(r0) * cfg.num_experts_per_tok * 4);
                md.topk_w = q4_cbyte_off(moe_topk_w, static_cast<size_t>(r0) * cfg.num_experts_per_tok * 4);
                md.shared_partial = q4_cbyte_off(attn_partial_buf, static_cast<size_t>(r0) * H * 2);
                md.shared_gate = q4_cbyte_off(moe_shared_gate, static_cast<size_t>(r0) * 2);
                md.w13_nz = moe.w13_nz;
                md.w13_sc = moe.w13_sc;
                md.w2_nz = moe.w2_nz;
                md.w2_sc = moe.w2_sc;
                md.num_act = moe_num_act;
                md.slot_eid = moe_slot_eid;
                md.slot_cnt = moe_slot_cnt;
                md.slot_xsc = moe_slot_xsc;
                md.tok_map = moe_tok_map;
                md.a13_zz = moe_a13_zz;
                md.c13_i32 = moe_c13_i32;
                md.a2_zz = moe_a2_zz;
                md.a2_sc = moe_a2_sc;
                md.c2_i32 = moe_c2_i32;
                md.out = q4_byte_off(moe_partial_buf, static_cast<size_t>(r0) * H * 2);
                md.T = cur;
                md.H = H;
                md.I = cfg.moe_intermediate_size;
                md.e_lo = e_lo;
                md.E_loc = e_per_rank;
                md.top_k = cfg.num_experts_per_tok;
                md.max_slots = MOE_MAX_SLOTS;
                md.max_aic = static_cast<int32_t>(info.aic_cores);
                q4_op_check(ops.moe_w8a8(&md, stream), "moe_w8a8");
            }

            // P2P AllReduce + MLP HC combine + next layer's Attn HC norm (skip norm before PLE layer!)
            bool do_next_norm = true;
            const void* next_w = nullptr;
            void* next_hn = hc_norm_buf;
            if (i + 1 == cfg.ple_layer_idx && ple.present) {
                do_next_norm = false;
                next_w = nullptr;
                next_hn = nullptr;
            } else if (i + 1 < cfg.num_hidden_layers) {
                next_w = layers[i + 1].attn_hc.norm_w;
            } else {
                next_w = final_hc.norm_w;
            }
            emit_p2p_ar_hc_rmsnorm(moe_partial_buf, hyper_buf, hc_inj_buf,
                                   next_w, next_hn, rows, do_next_norm);
        }

        // 4. Final HC collapse (`has_inject=false`) -> [rows, H] in hc_mixed_buf
        emit_hc_pre_mix(hc_norm_buf, final_hc, rows);
    }

    void emit_lm_head_and_top2(const void* hidden_in, int32_t num_out) {
        emit_gemm_nz_nt(hidden_in, lm_head_nz, local_logits_buf, num_out, vocab_per_rank, cfg.hidden_size);

        rawops_q4_tp_top2_desc_t td{};
        td.struct_size = sizeof(td);
        td.local_logits_bf16 = local_logits_buf;
        td.peer_ptrs = peer_ptrs_dev;
        td.epoch_buf = epoch_buf;
        td.local_pack_buf = top2_pack_buf;
        td.out_tokens_i32 = out_tokens_npu;
        td.out_logprobs_u32 = out_logprobs_npu;
        td.T = num_out;
        td.vocab_per_rank = vocab_per_rank;
        td.rank = rank;
        td.world_size = world_size;
        td.max_aiv = static_cast<int32_t>(info.aiv_cores);
        q4_op_check(ops.q4_tp_top2_argmax(&td, stream), "q4_tp_top2_argmax");
    }

    // Lightweight POSIX /dev/shm inter-rank barrier (used only during init & ACLGraph capture)
    std::string barrier_base;
    void shm_barrier(const std::string& tag) {
        if (world_size <= 1) return;
        std::string my_f = barrier_base + "." + tag + "_" + std::to_string(rank);
        if (FILE* f = std::fopen(my_f.c_str(), "wb")) { std::fclose(f); }
        for (int32_t q = 0; q < world_size; ++q) {
            std::string qf = barrier_base + "." + tag + "_" + std::to_string(q);
            for (int tries = 0; tries < 60000 && ::access(qf.c_str(), F_OK) != 0; ++tries) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        // Second-phase clean-up isn't needed if tags are unique; rank 0 unlinks previous tag at shutdown or after next barrier
        barrier_files.push_back(my_f);
    }
    std::vector<std::string> barrier_files;

    void capture_decode_graphs() {
        static const int32_t kBuckets[] = {1, 2, 4, 8, 16, 32};
        for (int32_t b : kBuckets) {
            if (b > max_seqs) continue;
            // Fill dummy metadata so warmup & capture touch only dummy_slot / dummy_kv_page
            std::fill_n(h_tokens, b, 0);
            std::fill_n(h_positions, b, 1);
            std::fill_n(h_req_slots, b, dummy_slot);
            std::fill_n(h_slot_mapping, b, -1);
            std::fill_n(h_block_table, static_cast<size_t>(b) * max_pages_per_seq, dummy_kv_page);

            q4_acl_check(rt.aclrtMemcpy(token_ids_npu, b * 8, h_tokens, b * 8, ACL_MEMCPY_HOST_TO_DEVICE), "cap tok", rank);
            q4_acl_check(rt.aclrtMemcpy(positions_npu, b * 4, h_positions, b * 4, ACL_MEMCPY_HOST_TO_DEVICE), "cap pos", rank);
            q4_acl_check(rt.aclrtMemcpy(req_slots_npu, b * 4, h_req_slots, b * 4, ACL_MEMCPY_HOST_TO_DEVICE), "cap rs", rank);
            q4_acl_check(rt.aclrtMemcpy(slot_mapping_npu, b * 8, h_slot_mapping, b * 8, ACL_MEMCPY_HOST_TO_DEVICE), "cap sm", rank);
            q4_acl_check(rt.aclrtMemcpy(block_table_npu, static_cast<size_t>(b) * max_pages_per_seq * 4,
                                        h_block_table, static_cast<size_t>(b) * max_pages_per_seq * 4,
                                        ACL_MEMCPY_HOST_TO_DEVICE), "cap bt", rank);

            shm_barrier("cap_w_" + std::to_string(b));
            // Warmup once
            emit_forward_backbone(b, b, true, false, 2048);
            emit_lm_head_and_top2(hc_mixed_buf, b);
            q4_acl_check(rt.aclrtSynchronizeStream(stream), "cap warmup sync", rank);

            // Capture ACLGraph
            aclmdlRI g = nullptr;
            q4_acl_check(rt.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL), "cap begin", rank);
            emit_forward_backbone(b, b, true, false, 2048);
            emit_lm_head_and_top2(hc_mixed_buf, b);
            q4_acl_check(rt.aclmdlRICaptureEnd(stream, &g), "cap end", rank);

            shm_barrier("cap_r_" + std::to_string(b));
            // Test replay once
            q4_acl_check(rt.aclmdlRIExecuteAsync(g, stream), "cap test replay", rank);
            q4_acl_check(rt.aclrtSynchronizeStream(stream), "cap test sync", rank);
            decode_graphs[b] = g;
        }

        // Capture long-context Block-4 sparse decode ACLGraphs for tiers > 2051
        static const int32_t kLcBuckets[] = {1, 4, 8, 16, 32};
        for (int32_t tier : longctx_tiers) {
            for (int32_t b : kLcBuckets) {
                if (b > max_seqs) continue;
                std::fill_n(h_tokens, b, 0);
                std::fill_n(h_positions, b, cfg.indexer_budget + 8);
                std::fill_n(h_req_slots, b, dummy_slot);
                std::fill_n(h_slot_mapping, b, -1);
                std::fill_n(h_block_table, static_cast<size_t>(b) * max_pages_per_seq, dummy_kv_page);

                q4_acl_check(rt.aclrtMemcpy(token_ids_npu, b * 8, h_tokens, b * 8, ACL_MEMCPY_HOST_TO_DEVICE), "lc cap tok", rank);
                q4_acl_check(rt.aclrtMemcpy(positions_npu, b * 4, h_positions, b * 4, ACL_MEMCPY_HOST_TO_DEVICE), "lc cap pos", rank);
                q4_acl_check(rt.aclrtMemcpy(req_slots_npu, b * 4, h_req_slots, b * 4, ACL_MEMCPY_HOST_TO_DEVICE), "lc cap rs", rank);
                q4_acl_check(rt.aclrtMemcpy(slot_mapping_npu, b * 8, h_slot_mapping, b * 8, ACL_MEMCPY_HOST_TO_DEVICE), "lc cap sm", rank);
                q4_acl_check(rt.aclrtMemcpy(block_table_npu, static_cast<size_t>(b) * max_pages_per_seq * 4,
                                            h_block_table, static_cast<size_t>(b) * max_pages_per_seq * 4,
                                            ACL_MEMCPY_HOST_TO_DEVICE), "lc cap bt", rank);

                shm_barrier("lc_w_" + std::to_string(tier) + "_" + std::to_string(b));
                emit_forward_backbone(b, b, true, true, tier);
                emit_lm_head_and_top2(hc_mixed_buf, b);
                q4_acl_check(rt.aclrtSynchronizeStream(stream), "lc cap warmup sync", rank);

                aclmdlRI g = nullptr;
                q4_acl_check(rt.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL), "lc cap begin", rank);
                emit_forward_backbone(b, b, true, true, tier);
                emit_lm_head_and_top2(hc_mixed_buf, b);
                q4_acl_check(rt.aclmdlRICaptureEnd(stream, &g), "lc cap end", rank);

                shm_barrier("lc_r_" + std::to_string(tier) + "_" + std::to_string(b));
                q4_acl_check(rt.aclmdlRIExecuteAsync(g, stream), "lc cap test replay", rank);
                q4_acl_check(rt.aclrtSynchronizeStream(stream), "lc cap test sync", rank);
                longctx_decode_graphs[(static_cast<uint64_t>(tier) << 16) | static_cast<uint64_t>(b)] = g;
            }
        }
        shm_barrier("cap_done");
        zero_dummy_states();
    }

    int32_t select_decode_bucket(int32_t num_seqs) const {
        static const int32_t kBuckets[] = {1, 2, 4, 8, 16, 32};
        for (int32_t b : kBuckets) {
            if (b >= num_seqs && decode_graphs.find(b) != decode_graphs.end()) return b;
        }
        return 0;
    }

    aclmdlRI select_longctx_decode_graph(int32_t num_seqs, int32_t max_kv_len, int32_t& out_bucket) const {
        int32_t tier = 0;
        for (int32_t t : longctx_tiers) {
            if (t >= max_kv_len) { tier = t; break; }
        }
        if (tier == 0) return nullptr;
        static const int32_t kLcBuckets[] = {1, 4, 8, 16, 32};
        for (int32_t b : kLcBuckets) {
            if (b >= num_seqs) {
                uint64_t key = (static_cast<uint64_t>(tier) << 16) | static_cast<uint64_t>(b);
                auto it = longctx_decode_graphs.find(key);
                if (it != longctx_decode_graphs.end()) {
                    out_bucket = b;
                    return it->second;
                }
            }
        }
        return nullptr;
    }

    // Exact SplitMix64 uniform matching XEngine `sampler.py` bit-for-bit
    static float splitmix64_uniform_f32(uint64_t seed) {
        uint64_t x = seed + 0x9E3779B97F4A7C15ull;
        uint64_t z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z = z ^ (z >> 31);
        uint32_t u23 = static_cast<uint32_t>((z >> 41) & 0x7FFFFFu);
        return (static_cast<float>(u23) + 0.5f) * (1.0f / 8388608.0f);
    }

    void ensure_penalty_buffers() {
        if (samp_pen_cols_npu != nullptr) return;
        samp_pen_cols_npu = dalloc(static_cast<size_t>(max_seqs) * MAX_PEN_PER_ROW * 4, true);
        samp_pen_vals_npu = dalloc(static_cast<size_t>(max_seqs) * MAX_PEN_PER_ROW * 4, true);
        samp_pen_cnt_npu  = dalloc(static_cast<size_t>(max_seqs) * 4, true);
        h_pen_cols = halloc_pinned<int32_t>(static_cast<size_t>(max_seqs) * MAX_PEN_PER_ROW);
        h_pen_vals = halloc_pinned<float>(static_cast<size_t>(max_seqs) * MAX_PEN_PER_ROW);
        h_pen_cnt  = halloc_pinned<int32_t>(max_seqs);
        slot_pen_hist.resize(static_cast<size_t>(max_seqs + 1));
    }

    void ensure_mask_buffers() {
        if (samp_mask_flags_npu != nullptr) return;
        samp_mask_flags_npu = dalloc(static_cast<size_t>(max_seqs), true);
        samp_mask_bits_npu  = dalloc(static_cast<size_t>(max_seqs) * mask_words * 4, true);
        h_mask_flags = halloc_pinned<uint8_t>(max_seqs);
        h_mask_bits  = halloc_pinned<uint32_t>(static_cast<size_t>(max_seqs) * mask_words);
    }

    // Exact zero-HCCL distributed TP8 stochastic sampler (temperature, top_p, top_k,
    // SplitMix64 rng_seed, OpenAI presence/frequency penalties, and structured logit bitmasks).
    // Runs identically on all ranks so slot_last_tok & penalty histories stay 100% in sync!
    void run_stochastic_sampler(
        const ShmClient& shm,
        const StepHeader& hdr,
        int32_t num_out,
        bool use_penalty,
        bool use_logit_mask)
    {
        const float*    temps_p  = shm.plan_temperatures(hdr.step_id);
        const float*    top_p_p  = shm.plan_top_p(hdr.step_id);
        const int32_t*  top_k_p  = shm.plan_top_k(hdr.step_id);
        const uint64_t* seeds_p  = shm.plan_rng_seeds(hdr.step_id);
        const float*    pres_p   = use_penalty ? shm.plan_presence_penalties(hdr.step_id) : nullptr;
        const float*    freq_p   = use_penalty ? shm.plan_frequency_penalties(hdr.step_id) : nullptr;
        const uint8_t*  reset_p  = use_penalty ? shm.plan_penalty_reset_mask(hdr.step_id) : nullptr;
        const uint8_t*  mflag_p  = use_logit_mask ? shm.plan_logit_mask_row_flags(hdr.step_id) : nullptr;
        const uint32_t* mbits_p  = use_logit_mask ? shm.plan_logit_mask_bits(hdr.step_id) : nullptr;

        auto h2d = [&](void* dst, const void* src, size_t bytes) {
            if (bytes == 0) return;
            if (rt.aclrtMemcpyAsync) {
                q4_acl_check(rt.aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream), "samp H2D", rank);
            } else {
                q4_acl_check(rt.aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "samp H2D", rank);
            }
        };

        for (int32_t i = 0; i < num_out; ++i) {
            h_samp_temps[i] = temps_p[i];
        }
        h2d(samp_temps_npu, h_samp_temps, static_cast<size_t>(num_out) * 4);

        uint32_t prep_flags = 0u;
        int32_t v_lo = rank * vocab_per_rank;
        int32_t v_hi = v_lo + vocab_per_rank;

        if (use_penalty) {
            ensure_penalty_buffers();
            bool any_pen = false;
            for (int32_t i = 0; i < num_out; ++i) {
                int32_t sl = h_sample_req_slots[i];
                if (sl < 0 || sl >= max_seqs) { h_pen_cnt[i] = 0; continue; }
                if (reset_p[i] != 0) slot_pen_hist[sl].clear();
                float pp = pres_p[i];
                float fp = freq_p[i];
                int32_t cnt = 0;
                if ((pp != 0.0f || fp != 0.0f) && !slot_pen_hist[sl].empty()) {
                    int32_t* c_dst = h_pen_cols + static_cast<size_t>(i) * MAX_PEN_PER_ROW;
                    float*   v_dst = h_pen_vals + static_cast<size_t>(i) * MAX_PEN_PER_ROW;
                    for (const auto& kv : slot_pen_hist[sl]) {
                        if (kv.first >= v_lo && kv.first < v_hi && cnt < MAX_PEN_PER_ROW) {
                            c_dst[cnt] = kv.first - v_lo;
                            v_dst[cnt] = fp * static_cast<float>(kv.second) + pp;
                            ++cnt;
                        }
                    }
                    if (cnt > 0) any_pen = true;
                }
                h_pen_cnt[i] = cnt;
            }
            if (any_pen) {
                prep_flags |= 1u;
                h2d(samp_pen_cnt_npu, h_pen_cnt, static_cast<size_t>(num_out) * 4);
                h2d(samp_pen_cols_npu, h_pen_cols, static_cast<size_t>(num_out) * MAX_PEN_PER_ROW * 4);
                h2d(samp_pen_vals_npu, h_pen_vals, static_cast<size_t>(num_out) * MAX_PEN_PER_ROW * 4);
            }
        }

        if (use_logit_mask) {
            ensure_mask_buffers();
            bool any_mask = false;
            int32_t src_stride = static_cast<int32_t>(LOGIT_MASK_WORDS);
            int32_t copy_w = std::min(mask_words, src_stride);
            for (int32_t i = 0; i < num_out; ++i) {
                uint8_t fl = mflag_p[i];
                if (fl != 0) {
                    const uint32_t* src_row = mbits_p + static_cast<size_t>(i) * src_stride;
                    uint32_t* dst_row = h_mask_bits + static_cast<size_t>(i) * mask_words;
                    uint32_t any_bit = 0u;
                    for (int32_t w = 0; w < copy_w; ++w) {
                        dst_row[w] = src_row[w];
                        any_bit |= src_row[w];
                    }
                    for (int32_t w = copy_w; w < mask_words; ++w) dst_row[w] = 0u;
                    if (any_bit == 0u) fl = 0u;  // Guard against empty mask
                    else any_mask = true;
                }
                h_mask_flags[i] = fl;
            }
            if (any_mask) {
                prep_flags |= 2u;
                h2d(samp_mask_flags_npu, h_mask_flags, static_cast<size_t>(num_out));
                h2d(samp_mask_bits_npu, h_mask_bits, static_cast<size_t>(num_out) * mask_words * 4);
            }
        }

        rawops_q4_tp_sample_prep_desc_t sp{};
        sp.struct_size = sizeof(sp);
        sp.flags = prep_flags;
        sp.local_logits_bf16 = local_logits_buf;
        sp.temps_f32 = samp_temps_npu;
        sp.pen_cols_i32 = (prep_flags & 1u) ? samp_pen_cols_npu : nullptr;
        sp.pen_vals_f32 = (prep_flags & 1u) ? samp_pen_vals_npu : nullptr;
        sp.pen_cnt_i32 = (prep_flags & 1u) ? samp_pen_cnt_npu : nullptr;
        sp.mask_flags_u8 = (prep_flags & 2u) ? samp_mask_flags_npu : nullptr;
        sp.mask_bits_u32 = (prep_flags & 2u) ? samp_mask_bits_npu : nullptr;
        sp.peer_ptrs = peer_ptrs_dev;
        sp.epoch_buf = epoch_buf;
        sp.local_pack_buf = sample_pack_local_npu;
        sp.gathered_out_buf = sample_pack_gathered_npu;
        sp.T = num_out;
        sp.vocab_per_rank = vocab_per_rank;
        sp.max_pen = MAX_PEN_PER_ROW;
        sp.mask_stride_words = mask_words;
        sp.rank = rank;
        sp.world_size = world_size;
        sp.max_aiv = static_cast<int32_t>(info.aiv_cores);
        q4_op_check(ops.q4_tp_sample_prep(&sp, stream), "q4_tp_sample_prep");

        size_t g_bytes = static_cast<size_t>(num_out) * world_size * RAWOPS_Q4_SAMPLE_PACK_WORDS * 4;
        if (rt.aclrtMemcpyAsync) {
            q4_acl_check(rt.aclrtMemcpyAsync(h_samp_gathered, g_bytes, sample_pack_gathered_npu, g_bytes,
                                             ACL_MEMCPY_DEVICE_TO_HOST, stream), "samp D2H", rank);
        } else {
            q4_acl_check(rt.aclrtSynchronizeStream(stream), "samp pre-D2H sync", rank);
            q4_acl_check(rt.aclrtMemcpy(h_samp_gathered, g_bytes, sample_pack_gathered_npu, g_bytes,
                                        ACL_MEMCPY_DEVICE_TO_HOST), "samp D2H", rank);
        }
        q4_acl_check(rt.aclrtSynchronizeStream(stream), "samp sync", rank);

        struct Cand { float val; int32_t id; };
        std::vector<Cand> cands;
        cands.reserve(static_cast<size_t>(world_size) * RAWOPS_Q4_SAMPLE_TOPK);
        std::vector<double> probs;
        probs.reserve(static_cast<size_t>(world_size) * RAWOPS_Q4_SAMPLE_TOPK);

        auto bits_to_f32 = [](int32_t b) -> float {
            float f = 0.0f;
            std::memcpy(&f, &b, sizeof(f));
            return f;
        };
        auto f32_to_u32 = [](float f) -> uint32_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, sizeof(u));
            return u;
        };

        for (int32_t r = 0; r < num_out; ++r) {
            cands.clear();
            double global_max = -1.0e38;
            float r_max[16] = {};
            float r_sum[16] = {};
            for (int32_t q = 0; q < world_size; ++q) {
                const int32_t* pk = h_samp_gathered +
                    (static_cast<size_t>(r) * world_size + q) * RAWOPS_Q4_SAMPLE_PACK_WORDS;
                r_max[q] = bits_to_f32(pk[256]);
                r_sum[q] = bits_to_f32(pk[257]);
                if (static_cast<double>(r_max[q]) > global_max) global_max = static_cast<double>(r_max[q]);
                for (int32_t j = 0; j < RAWOPS_Q4_SAMPLE_TOPK; ++j) {
                    float v = bits_to_f32(pk[j]);
                    if (std::isnan(v)) v = -3.4028234e38f;
                    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0 -> +0.0
                    int32_t gid = pk[RAWOPS_Q4_SAMPLE_TOPK + j];
                    if (gid >= 0 && gid < cfg.vocab_size) {
                        cands.push_back(Cand{v, gid});
                    }
                }
            }
            // Strict deterministic (-logit, +global_id) order matching XEngine sampler.py
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
                if (a.val != b.val) return a.val > b.val;
                return a.id < b.id;
            });

            int32_t greedy_tok = cands.empty() ? 0 : cands[0].id;
            float   greedy_val = cands.empty() ? 0.0f : cands[0].val;
            int32_t second_tok = (cands.size() >= 2) ? cands[1].id : (greedy_tok == 0 ? 1 : 0);
            float   second_val = (cands.size() >= 2) ? cands[1].val : -3.4028234e38f;

            float temp = temps_p[r];
            float top_p = top_p_p[r];
            int32_t top_k = top_k_p[r];
            uint64_t seed = seeds_p[r];

            int32_t final_tok = greedy_tok;
            float   final_val = greedy_val;

            if (temp > 0.0f && !cands.empty() && global_max > -1.0e30) {
                double safe_temp = std::max(static_cast<double>(temp), 1.0e-6);
                int32_t n_cand = static_cast<int32_t>(cands.size());
                int32_t eff_k = (top_k > 0) ? std::min(top_k, n_cand) : n_cand;

                probs.resize(static_cast<size_t>(eff_k));
                double sum_cand = 0.0;
                for (int32_t j = 0; j < eff_k; ++j) {
                    if (cands[j].val <= -1.0e30f) {
                        probs[j] = 0.0;
                    } else {
                        double p = std::exp((static_cast<double>(cands[j].val) - global_max) / safe_temp);
                        probs[j] = p;
                        sum_cand += p;
                    }
                }
                // When top_k == 0, normalize against the exact full-vocab partition function Z!
                double denom = sum_cand;
                if (top_k <= 0) {
                    double full_z = 0.0;
                    for (int32_t q = 0; q < world_size; ++q) {
                        if (r_sum[q] > 0.0f && r_max[q] > -1.0e30f) {
                            full_z += static_cast<double>(r_sum[q]) *
                                      std::exp((static_cast<double>(r_max[q]) - global_max) / safe_temp);
                        }
                    }
                    if (full_z > sum_cand) denom = full_z;
                }

                if (denom > 0.0 && std::isfinite(denom)) {
                    double prior_cum = 0.0;
                    double filtered_total = 0.0;
                    int32_t keep_n = 0;
                    for (int32_t j = 0; j < eff_k; ++j) {
                        double pj = probs[j] / denom;
                        if (j == 0 || prior_cum < static_cast<double>(top_p)) {
                            probs[j] = pj;
                            filtered_total += pj;
                            keep_n = j + 1;
                        } else {
                            probs[j] = 0.0;
                        }
                        prior_cum += pj;
                    }
                    if (filtered_total > 0.0 && std::isfinite(filtered_total)) {
                        double u = static_cast<double>(splitmix64_uniform_f32(seed));
                        double thr = u * filtered_total;
                        double acc = 0.0;
                        int32_t picked = keep_n - 1;
                        for (int32_t j = 0; j < keep_n; ++j) {
                            acc += probs[j];
                            if (acc >= thr) { picked = j; break; }
                        }
                        final_tok = cands[picked].id;
                        final_val = cands[picked].val;
                    }
                }
            }

            int32_t ru_tok = (final_tok == greedy_tok) ? second_tok : greedy_tok;
            float   ru_val = (final_tok == greedy_tok) ? second_val : greedy_val;

            h_out_tokens[r * 2 + 0] = final_tok;
            h_out_tokens[r * 2 + 1] = ru_tok;
            h_out_logprobs[r * 2 + 0] = f32_to_u32(final_val);
            h_out_logprobs[r * 2 + 1] = f32_to_u32(ru_val);

            if (use_penalty) {
                int32_t sl = h_sample_req_slots[r];
                if (sl >= 0 && sl < max_seqs) {
                    slot_pen_hist[sl][final_tok] += 1;
                }
            }
        }

        // Sync sampled tokens back to device so slot_last_tok stays 100% consistent across all ranks!
        h2d(out_tokens_npu, h_out_tokens, static_cast<size_t>(num_out) * 2 * 4);
    }

    // ========================================================================
    // Execute One XEngine StepPlan
    // ========================================================================
    uint32_t execute_plan(
        const ShmClient& shm,
        const StepHeader& hdr,
        std::vector<SeqStepOutput>& out_results,
        uint32_t& out_num_results)
    {
        auto t0 = std::chrono::steady_clock::now();
        out_num_results = 0;

        int32_t total_tokens = static_cast<int32_t>(hdr.num_encoder_tokens);
        int32_t num_seqs     = static_cast<int32_t>(hdr.num_seqs);
        int32_t num_sample   = static_cast<int32_t>(hdr.num_sample_rows);
        if (total_tokens <= 0 || num_seqs <= 0) return 1;
        if (total_tokens > max_step_tokens) total_tokens = max_step_tokens;
        if (num_seqs > max_seqs) num_seqs = max_seqs;
        if (num_sample > max_seqs) num_sample = max_seqs;

        bool is_decode      = ((hdr.flags & STEP_FLAG_DECODE_ONLY) != 0) && (total_tokens == num_seqs);
        bool use_dev_tok    = ((hdr.flags & STEP_FLAG_DEVICE_TOKENS) != 0) && is_decode;
        bool is_sampling    = ((hdr.flags & STEP_FLAG_SAMPLING) != 0);
        bool is_penalty     = ((hdr.flags & STEP_FLAG_PENALTY) != 0);
        bool is_logit_mask  = ((hdr.flags & STEP_FLAG_LOGIT_MASK) != 0);
        bool need_stochastic = (is_sampling || is_penalty || is_logit_mask) &&
                               (num_sample > 0) && (ops.q4_tp_sample_prep != nullptr);

        const int32_t* tok_p  = shm.plan_token_ids(hdr.step_id);
        const int32_t* pos_p  = shm.plan_positions(hdr.step_id);
        const int32_t* slot_p = shm.plan_req_slot_ids(hdr.step_id);
        const int32_t* qsl_p  = shm.plan_query_start_loc(hdr.step_id);
        const int32_t* slen_p = shm.plan_seq_lens(hdr.step_id);
        const int32_t* srow_p = shm.plan_sample_row_indices(hdr.step_id);
        const int32_t* pt_p   = shm.plan_global_kv_page_table(hdr.step_id);

        int32_t max_kv_len = 1;
        for (int32_t s = 0; s < num_seqs; ++s) {
            if (slen_p[s] > max_kv_len) max_kv_len = slen_p[s];
        }
        bool is_longctx = (!disable_sparse_indexer) &&
                          (max_kv_len > cfg.indexer_budget + 3) &&
                          (ops.q4_qsa_sparse_idx != nullptr);

        int32_t bucket = 0;
        aclmdlRI chosen_graph = nullptr;
        if (is_decode && num_sample == num_seqs) {
            if (!is_longctx) {
                bucket = select_decode_bucket(num_seqs);
                if (bucket > 0) chosen_graph = decode_graphs[bucket];
            } else {
                chosen_graph = select_longctx_decode_graph(num_seqs, max_kv_len, bucket);
            }
        }

        if (chosen_graph != nullptr && bucket > 0) {
            // ---- Fast Captured ACLGraph Decode Path (both Dense & Long-Context Sparse!) ----
            int32_t act_pages = std::min(max_pages_per_seq, (max_kv_len / page_block_tokens) + 2);
            for (int32_t i = 0; i < num_seqs; ++i) {
                int32_t sl = slot_p[i];
                int32_t ps = pos_p[i];
                h_req_slots[i] = sl;
                h_sample_req_slots[i] = sl;
                h_positions[i] = ps;
                if (!use_dev_tok) h_tokens[i] = static_cast<int64_t>(tok_p[i]);
                int32_t p_col = std::clamp(ps / page_block_tokens, 0, max_pages_per_seq - 1);
                const int32_t* pt_row = pt_p + static_cast<size_t>(sl) * max_pages_per_seq;
                int64_t phys_p = pt_row[p_col];
                h_slot_mapping[i] = phys_p * page_block_tokens + (ps % page_block_tokens);
                std::memcpy(h_block_table + static_cast<size_t>(i) * max_pages_per_seq,
                            pt_row, static_cast<size_t>(act_pages) * 4);
            }
            for (int32_t i = num_seqs; i < bucket; ++i) {
                h_req_slots[i] = dummy_slot;
                h_positions[i] = 1;
                h_tokens[i] = 0;
                h_slot_mapping[i] = -1;
                std::fill_n(h_block_table + static_cast<size_t>(i) * max_pages_per_seq,
                            act_pages, dummy_kv_page);
            }

            auto h2d = [&](void* dst, const void* src, size_t bytes) {
                if (rt.aclrtMemcpyAsync) {
                    q4_acl_check(rt.aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
                                 "H2D async", rank);
                } else {
                    q4_acl_check(rt.aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                                 "H2D sync", rank);
                }
            };
            h2d(req_slots_npu, h_req_slots, static_cast<size_t>(bucket) * 4);
            h2d(positions_npu, h_positions, static_cast<size_t>(bucket) * 4);
            h2d(slot_mapping_npu, h_slot_mapping, static_cast<size_t>(bucket) * 8);
            size_t bt_bytes = (bucket == 1)
                ? (static_cast<size_t>(act_pages) * 4)
                : (static_cast<size_t>(bucket) * max_pages_per_seq * 4);
            h2d(block_table_npu, h_block_table, bt_bytes);

            if (use_dev_tok) {
                rawops_q4_dev_tok_desc_t dt{};
                dt.struct_size = sizeof(dt);
                dt.slot_last_tok_i64 = slot_last_tok_npu;
                dt.req_slots_i32 = req_slots_npu;
                dt.tokens_i64 = token_ids_npu;
                dt.out_tokens_i32 = nullptr;
                dt.num_seqs = num_seqs;
                dt.bucket = bucket;
                dt.mode = 0;
                q4_op_check(ops.q4_device_tokens(&dt, stream), "q4_device_tokens(read)");
            } else {
                h2d(token_ids_npu, h_tokens, static_cast<size_t>(bucket) * 8);
            }

            q4_acl_check(rt.aclmdlRIExecuteAsync(chosen_graph, stream), "decode graph replay", rank);

            if (need_stochastic) {
                run_stochastic_sampler(shm, hdr, num_seqs, is_penalty, is_logit_mask);
            }

            // Update slot_last_tok on-device for subsequent STEP_FLAG_DEVICE_TOKENS steps
            {
                rawops_q4_dev_tok_desc_t dt{};
                dt.struct_size = sizeof(dt);
                dt.slot_last_tok_i64 = slot_last_tok_npu;
                dt.req_slots_i32 = req_slots_npu;
                dt.tokens_i64 = nullptr;
                dt.out_tokens_i32 = out_tokens_npu;
                dt.num_seqs = num_seqs;
                dt.bucket = num_seqs;
                dt.mode = 1;
                q4_op_check(ops.q4_device_tokens(&dt, stream), "q4_device_tokens(write)");
            }
        } else {
            // ---- Eager Prefill / Mixed / Large-Batch Decode Path ----
            int32_t act_pages = std::min(max_pages_per_seq, (max_kv_len / page_block_tokens) + 2);
            for (int32_t s = 0; s < num_seqs; ++s) {
                int32_t beg = is_decode ? s : qsl_p[s];
                int32_t end = is_decode ? (s + 1) : qsl_p[s + 1];
                h_qsl[s] = beg;
                int32_t sl = slot_p[beg];
                h_req_slots[s] = sl;
                const int32_t* pt_row = pt_p + static_cast<size_t>(sl) * max_pages_per_seq;
                std::memcpy(h_block_table + static_cast<size_t>(s) * max_pages_per_seq,
                            pt_row, static_cast<size_t>(act_pages) * 4);
                for (int32_t t = beg; t < end; ++t) {
                    h_tok_to_seq[t] = s;
                    int32_t ps = pos_p[t];
                    h_positions[t] = ps;
                    if (!use_dev_tok) h_tokens[t] = static_cast<int64_t>(tok_p[t]);
                    int32_t p_col = std::clamp(ps / page_block_tokens, 0, max_pages_per_seq - 1);
                    int64_t phys_p = pt_row[p_col];
                    h_slot_mapping[t] = phys_p * page_block_tokens + (ps % page_block_tokens);
                }
            }
            h_qsl[num_seqs] = total_tokens;

            bool sample_is_identity = (num_sample == total_tokens);
            for (int32_t i = 0; i < num_sample; ++i) {
                int32_t sr = srow_p[i];
                if (sr != i) sample_is_identity = false;
                h_sample_rows[i] = static_cast<int64_t>(sr);
                h_sample_req_slots[i] = slot_p[sr];
            }

            auto h2d = [&](void* dst, const void* src, size_t bytes) {
                if (bytes == 0) return;
                if (rt.aclrtMemcpyAsync) {
                    q4_acl_check(rt.aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
                                 "H2D async", rank);
                } else {
                    q4_acl_check(rt.aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                                 "H2D sync", rank);
                }
            };
            h2d(req_slots_npu, h_req_slots, static_cast<size_t>(num_seqs) * 4);
            h2d(positions_npu, h_positions, static_cast<size_t>(total_tokens) * 4);
            h2d(slot_mapping_npu, h_slot_mapping, static_cast<size_t>(total_tokens) * 8);
            h2d(qsl_npu, h_qsl, static_cast<size_t>(num_seqs + 1) * 4);
            h2d(tok_to_seq_npu, h_tok_to_seq, static_cast<size_t>(total_tokens) * 4);
            size_t bt_bytes = (num_seqs == 1)
                ? (static_cast<size_t>(act_pages) * 4)
                : (static_cast<size_t>(num_seqs) * max_pages_per_seq * 4);
            h2d(block_table_npu, h_block_table, bt_bytes);
            if (num_sample > 0) {
                h2d(sample_req_slots_npu, h_sample_req_slots, static_cast<size_t>(num_sample) * 4);
                if (!sample_is_identity) {
                    h2d(sample_rows_npu, h_sample_rows, static_cast<size_t>(num_sample) * 8);
                }
            }

            if (use_dev_tok) {
                rawops_q4_dev_tok_desc_t dt{};
                dt.struct_size = sizeof(dt);
                dt.slot_last_tok_i64 = slot_last_tok_npu;
                dt.req_slots_i32 = req_slots_npu;
                dt.tokens_i64 = token_ids_npu;
                dt.out_tokens_i32 = nullptr;
                dt.num_seqs = num_seqs;
                dt.bucket = num_seqs;
                dt.mode = 0;
                q4_op_check(ops.q4_device_tokens(&dt, stream), "q4_device_tokens(eager read)");
            } else {
                h2d(token_ids_npu, h_tokens, static_cast<size_t>(total_tokens) * 8);
            }

            emit_forward_backbone(total_tokens, num_seqs, is_decode, is_longctx, max_kv_len);

            if (num_sample > 0) {
                const void* samp_h = hc_mixed_buf;
                if (!sample_is_identity) {
                    rawops_q4_gather_rows_desc_t gd{};
                    gd.struct_size = sizeof(gd);
                    gd.src_bf16 = hc_mixed_buf;
                    gd.indices_i64 = sample_rows_npu;
                    gd.dst_bf16 = sample_h_buf;
                    gd.num_out = num_sample;
                    gd.D = cfg.hidden_size;
                    gd.max_aiv = static_cast<int32_t>(info.aiv_cores);
                    q4_op_check(ops.q4_gather_rows_bf16(&gd, stream), "q4_gather_rows_bf16");
                    samp_h = sample_h_buf;
                }
                if (need_stochastic) {
                    emit_gemm_nz_nt(samp_h, lm_head_nz, local_logits_buf, num_sample, vocab_per_rank, cfg.hidden_size);
                    run_stochastic_sampler(shm, hdr, num_sample, is_penalty, is_logit_mask);
                } else {
                    emit_lm_head_and_top2(samp_h, num_sample);
                }

                rawops_q4_dev_tok_desc_t dt{};
                dt.struct_size = sizeof(dt);
                dt.slot_last_tok_i64 = slot_last_tok_npu;
                dt.req_slots_i32 = sample_req_slots_npu;
                dt.tokens_i64 = nullptr;
                dt.out_tokens_i32 = out_tokens_npu;
                dt.num_seqs = num_sample;
                dt.bucket = num_sample;
                dt.mode = 1;
                q4_op_check(ops.q4_device_tokens(&dt, stream), "q4_device_tokens(eager write)");
            }
        }

        // D2H Top-2 outputs on rank 0 (when greedy path ran; stochastic path already populated h_out_*)
        if (rank == 0 && num_sample > 0 && !need_stochastic) {
            size_t b = static_cast<size_t>(num_sample) * 2 * 4;
            if (rt.aclrtMemcpyAsync) {
                q4_acl_check(rt.aclrtMemcpyAsync(h_out_tokens, b, out_tokens_npu, b, ACL_MEMCPY_DEVICE_TO_HOST, stream), "D2H tok", rank);
                q4_acl_check(rt.aclrtMemcpyAsync(h_out_logprobs, b, out_logprobs_npu, b, ACL_MEMCPY_DEVICE_TO_HOST, stream), "D2H lp", rank);
            } else {
                q4_acl_check(rt.aclrtSynchronizeStream(stream), "pre D2H sync", rank);
                q4_acl_check(rt.aclrtMemcpy(h_out_tokens, b, out_tokens_npu, b, ACL_MEMCPY_DEVICE_TO_HOST), "D2H tok", rank);
                q4_acl_check(rt.aclrtMemcpy(h_out_logprobs, b, out_logprobs_npu, b, ACL_MEMCPY_DEVICE_TO_HOST), "D2H lp", rank);
            }
        }
        q4_acl_check(rt.aclrtSynchronizeStream(stream), "step sync", rank);

        if (rank == 0 && num_sample > 0) {
            out_num_results = static_cast<uint32_t>(num_sample);
            for (int32_t i = 0; i < num_sample; ++i) {
                SeqStepOutput& o = out_results[i];
                o.req_slot = static_cast<uint32_t>(h_sample_req_slots[i]);
                o.num_accepted = 1;
                o.accepted_tokens[0] = h_out_tokens[i * 2 + 0];
                o.accepted_tokens[1] = h_out_tokens[i * 2 + 1];
                for (int k = 2; k < 8; ++k) o.accepted_tokens[k] = -1;
                for (int k = 0; k < 8; ++k) o.next_draft_tokens[k] = -1;
                o.accepted_logprobs_bits[0] = h_out_logprobs[i * 2 + 0];
                o.accepted_logprobs_bits[1] = h_out_logprobs[i * 2 + 1];
                for (int k = 2; k < 8; ++k) o.accepted_logprobs_bits[k] = 0u;
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        return static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    }

    void shutdown(const char* shm_name) {
        for (auto& kv : decode_graphs) {
            if (kv.second) rt.aclmdlRIDestroy(kv.second);
        }
        decode_graphs.clear();
        for (auto& kv : longctx_decode_graphs) {
            if (kv.second) rt.aclmdlRIDestroy(kv.second);
        }
        longctx_decode_graphs.clear();
        if (rt.aclrtIpcMemClose) {
            for (const auto& k : imported_keys) (void)rt.aclrtIpcMemClose(k.c_str());
        }
        free_stage();
        for (void* p : owned_dev_ptrs) {
            if (p) rt.aclrtFree(p);
        }
        owned_dev_ptrs.clear();
        for (void* p : owned_host_ptrs) {
            if (!p) continue;
            if (rt.aclrtFreeHost) rt.aclrtFreeHost(p);
            else std::free(p);
        }
        owned_host_ptrs.clear();
        if (stream) rt.aclrtDestroyStream(stream);
        rt.aclrtResetDevice(rank);
        for (const auto& f : barrier_files) {
            ::unlink(f.c_str());
        }
        barrier_files.clear();
        if (shm_name) {
            std::string base = std::string("/dev/shm/") + shm_name;
            ::unlink((base + ".p2p_done_" + std::to_string(rank)).c_str());
            ::unlink((base + ".load_done_" + std::to_string(rank)).c_str());
        }
    }
};

}  // namespace qwen4_native
