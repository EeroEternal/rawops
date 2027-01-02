// Unified Cross-SoC Descriptor C-ABI for rawops (ABI v5).
// Designed for zero-overhead dlopen / ftlc -fdlopen invocation:
//   - Every entry point takes <= 2 pointer arguments (well under Linux 15-arg limit).
//   - Pure C POD structs (passed by pointer only, never by value).
//   - Zero PyTorch, zero torch_npu, zero aclnn, zero C++ STL ABI coupling.

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_ABI_VERSION 5u

enum rawops_soc_t {
    RAWOPS_SOC_UNKNOWN       = 0,
    RAWOPS_SOC_ASCEND_910B   = 1,
    RAWOPS_SOC_ASCEND_910C   = 2,
    RAWOPS_SOC_ASCEND_950PR  = 3,
    RAWOPS_SOC_NVIDIA_SM120  = 4,
};

enum rawops_cap_flags_t {
    RAWOPS_CAP_PROBE             = (1u << 0),
    RAWOPS_CAP_GEMM_BF16         = (1u << 1),
    RAWOPS_CAP_GEMM_NZ           = (1u << 2),
    RAWOPS_CAP_HC_DOWN           = (1u << 3),
    RAWOPS_CAP_MOE_W8A8          = (1u << 4),
    RAWOPS_CAP_P2P_AR_HC_RMSNORM = (1u << 5),
    RAWOPS_CAP_MOE_W8A8_PREFILL  = (1u << 6),
    RAWOPS_CAP_MOE_W4A8          = (1u << 7),
};

#define RAWOPS_P2P_FLAG_SLOT_BYTES   2048ull
#define RAWOPS_P2P_DATA_BASE_OFF     8192ull
#define RAWOPS_P2P_DATA_SLOT_BYTES   (8ull * 1024ull * 1024ull)
#define RAWOPS_P2P_BUF_BYTES         (RAWOPS_P2P_DATA_BASE_OFF + 4ull * RAWOPS_P2P_DATA_SLOT_BYTES)
#define RAWOPS_P2P_EPOCH_BYTES       4096ull

enum rawops_probe_mode_t {
    RAWOPS_PROBE_AIV_NOOP     = 0,
    RAWOPS_PROBE_AIC_NOOP     = 1,
    RAWOPS_PROBE_MIX_NOOP     = 2,
    RAWOPS_PROBE_MIX_SYNCALL  = 3,
    RAWOPS_PROBE_AIV_HBM_COPY = 4,
    RAWOPS_PROBE_AIV_HBM_READ = 5,
};

enum rawops_gemm_flags_t {
    RAWOPS_GEMM_TRANS_B = (1u << 0),
    RAWOPS_GEMM_B_IS_NZ = (1u << 1),
    RAWOPS_GEMM_OUT_F32 = (1u << 2),
};

enum rawops_moe_flags_t {
    RAWOPS_MOE_HAS_SHARED      = (1u << 0),
    RAWOPS_MOE_W4A8_SCALE_BIAS = (1u << 1),  // w13_sc/w2_sc have 2 planes: [scale, 8*scale*sum(W)] (ModelSlim)
};

enum rawops_hc_down_flags_t {
    RAWOPS_HC_DOWN_B_NT = (1u << 0),  // b_nz_t is FRACTAL_NZ [N/16, K/16, 16, 16] (trans_b=0, 40KB bursts)
};

typedef struct rawops_info_t {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t soc;
    uint32_t aic_cores;
    uint32_t aiv_cores;
    uint32_t ub_bytes;
    uint32_t l1_bytes;
    uint32_t l0c_bytes;
    uint32_t capabilities;
    uint32_t reserved;
    char     soc_name[64];
} rawops_info_t;

typedef struct rawops_probe_desc_t {
    uint32_t struct_size;
    uint32_t flags;
    const void* src;
    void*       dst;
    uint64_t    bytes;
    int32_t     mode;
    int32_t     block_dim;
    int32_t     sync_iters;
    int32_t     reserved;
} rawops_probe_desc_t;

typedef struct rawops_gemm_bf16_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* a;
    const void* b;
    void*       c;
    int32_t     M;
    int32_t     N;
    int32_t     K;
    int32_t     max_aic;
    int32_t     reserved;
} rawops_gemm_bf16_desc_t;

typedef struct rawops_hc_down_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* a;
    const void* b_nz_t;
    void*       low_out;
    void*       inj_out;
    void*       ws;
    int32_t     M;
    int32_t     N;
    int32_t     K;
    int32_t     hc_low;
    int32_t     max_aic;
} rawops_hc_down_desc_t;

typedef struct rawops_moe_w8a8_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;
    const void* x;
    const void* topk_ids;
    const void* topk_w;
    const void* shared_partial;
    const void* shared_gate;
    const void* w13_nz;
    const void* w13_sc;
    const void* w2_nz;
    const void* w2_sc;
    void*       num_act;
    void*       slot_eid;
    void*       slot_cnt;
    void*       slot_xsc;
    void*       tok_map;
    void*       a13_zz;
    void*       c13_i32;
    void*       a2_zz;
    void*       a2_sc;
    void*       c2_i32;
    void*       out;
    int32_t     T;
    int32_t     H;
    int32_t     I;
    int32_t     e_lo;
    int32_t     E_loc;
    int32_t     top_k;
    int32_t     max_slots;
    int32_t     max_aic;
} rawops_moe_w8a8_desc_t;

typedef struct rawops_moe_w4a8_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;          // bit0=RAWOPS_MOE_HAS_SHARED, bit1=RAWOPS_MOE_W4A8_SCALE_BIAS (scale_planes=2)
    const void* x;              // [T, H] BF16
    const void* topk_ids;       // [T, top_k] int32
    const void* topk_w;         // [T, top_k] f32
    const void* shared_partial; // [T, H] BF16 (optional)
    const void* shared_gate;    // [T] BF16 (optional)
    const void* w13_nz;         // [E_loc, (2*I)/256, H/256, 16, 4, 16, 32] int8 (packed INT4)
    const void* w13_sc;         // [E_loc, scale_planes, 2*I] f32
    const void* w2_nz;          // [E_loc, H/256, I/256, 16, 4, 16, 32] int8 (packed INT4)
    const void* w2_sc;          // [E_loc, scale_planes, H] f32
    void*       num_act;        // [8] int32
    void*       slot_eid;       // [2 * max_slots] int32
    void*       slot_cnt;       // [max_slots] int32
    void*       slot_xsc;       // [max_slots * 8] f32
    void*       tok_map;        // [T, 16] int32
    void*       a13_zz;         // [max_slots, 16 * (H / 2)] int8 (packed hi/lo INT4)
    void*       c13_i32;        // [max_slots, 2*I, 16] int32
    void*       a2_zz;          // [max_slots, 16 * (I / 2)] int8 (packed hi/lo INT4)
    void*       a2_sc;          // [max_slots * 8] f32
    void*       c2_i32;         // [max_slots, H, 16] int32
    void*       out;            // [T, H] BF16
    int32_t     T;
    int32_t     H;
    int32_t     I;
    int32_t     e_lo;
    int32_t     E_loc;
    int32_t     top_k;
    int32_t     max_slots;
    int32_t     max_aic;
    float       swiglu_limit;   // <= 0 unclamped (Qwen3.8), > 0 clamped gate<=limit, |up|<=limit (DeepSeek-V4.1)
    int32_t     reserved;
} rawops_moe_w4a8_desc_t;

typedef struct rawops_p2p_ar_hc_rmsnorm_desc_t {
    uint32_t    struct_size;
    uint32_t    flags;          // bit0=do_rmsnorm
    const void* local_in;       // [T, H] BF16 local partial sum
    const void* peer_ptrs;      // [world_size] uint64_t device addresses of per-rank P2P staging bufs
    void*       epoch_buf;      // [RAWOPS_P2P_EPOCH_BYTES] device int64 epoch state (zero-initialized)
    void*       hyper_io;       // [T, 4, H] BF16 hyper-connection residual streams (updated in-place)
    const void* inj;            // [T, 4] BF16 injection gates
    const void* next_w;         // [4, H] BF16 Gemma RMSNorm weights (optional if !do_rmsnorm)
    void*       next_h_norm;    // [T, 4, H] BF16 normalized output (optional if !do_rmsnorm)
    int32_t     T;
    int32_t     H;
    int32_t     rank;
    int32_t     world_size;
    float       eps;
    int32_t     max_aiv;
} rawops_p2p_ar_hc_rmsnorm_desc_t;

// Constraints:
//   - rawops_moe_w8a8:
//     * Common scratch layout (both paths): num_act [8] int32, slot_eid [2 * max_slots] int32
//       (lower half: slot expert IDs; upper half at [max_slots..]: Cube group descriptors),
//       slot_cnt [max_slots] int32, slot_xsc [max_slots * 16] f32, tok_map [T, 16] int32,
//       max_slots >= 256 and (max_slots & 7) == 0 (32B-aligned grpDesc base).
//     * Decode/verify fast path: 1 <= T <= 128, 1 <= top_k <= 16, T * top_k <= 1024, 1 <= E_loc <= 128,
//       Stage 1 AIV capacity 2 * cap * 8 >= min(256, min(T * top_k, E_loc + (T * top_k - 1) / 16)).
//     * Large-T prefill path (when RAWOPS_CAP_MOE_W8A8_PREFILL is reported, T > 128 or T * top_k > 1024):
//       1 <= T <= 2048, 1 <= top_k <= 16, 1 <= E_loc <= 128, 256 <= max_slots <= 2048,
//       max_slots >= min(T * top_k, E_loc + (T * top_k - 1) / 16).
//     * Both paths: max_aic >= 0 (0 defaults to target build's AIC core count, clamped to it;
//       query rawops_get_info().aic_cores); when RAWOPS_MOE_HAS_SHARED is set, both shared_partial
//       and shared_gate must be non-null.
//   - rawops_moe_w4a8: 1 <= T <= 128, 1 <= top_k <= 16, 1 <= E_loc <= 128,
//     H % 256 == 0 (H <= 5120), I % 256 == 0 (I <= 2560),
//     256 <= max_slots <= 1024, (max_slots & 7) == 0,
//     max_slots >= min(T * top_k, E_loc + (T * top_k - 1) / 8);
//     num_act [8], slot_eid [2 * max_slots], slot_cnt [max_slots], slot_xsc [max_slots * 8],
//     tok_map [T, 16], a13_zz [max_slots, 16*(H/2)], a2_zz [max_slots, 16*(I/2)], a2_sc [max_slots * 8];
//     flags bit0=RAWOPS_MOE_HAS_SHARED, bit1=RAWOPS_MOE_W4A8_SCALE_BIAS (scale_planes=2).
//   - rawops_p2p_ar_hc_rmsnorm: when world_size > 1, world_size * T * H * 2 <= 8 MiB (P2P slot);
//     T <= INT32_MAX / 4, H <= 4096, (H % 64) == 0.
// Unified C-ABI v5 entry points (all <= 2 pointer args, ftlc -fdlopen compatible)
int32_t rawops_get_info(rawops_info_t* out);
int32_t rawops_probe(const rawops_probe_desc_t* desc, void* stream);
int32_t rawops_gemm_bf16(const rawops_gemm_bf16_desc_t* desc, void* stream);
int32_t rawops_hc_down_act(const rawops_hc_down_desc_t* desc, void* stream);
int32_t rawops_moe_w8a8(const rawops_moe_w8a8_desc_t* desc, void* stream);
int32_t rawops_moe_w4a8(const rawops_moe_w4a8_desc_t* desc, void* stream);
int32_t rawops_p2p_ar_hc_rmsnorm(const rawops_p2p_ar_hc_rmsnorm_desc_t* desc, void* stream);

#ifdef __cplusplus
}
#endif
