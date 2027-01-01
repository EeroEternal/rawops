// Public C-ABI implementation for rawops_910c (zero aclnn / zero PyTorch dependency).
// Supports ND and direct FRACTAL_NZ (format=29) weights for BOTH trans_b=1 and trans_b=0.

#include "rawops/rawops_910c.h"
#include "rawops/rawops_abi.h"
#include "acl/acl.h"
#include <cstring>

#include "aclrtlaunch_raw_910c_cube_16x96_k512.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256.h"
#include "aclrtlaunch_raw_910c_cube_16x96_k512_nt.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_48x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_16x96_k512_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_16x112_k768_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_48x112_k512_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_16x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_48x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x96_k512_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x96_k1024_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_32x96_k768_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x112_k768_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x112_k896_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_32x112_k768_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_48x112_k512_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x224_k384_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_32x224_k384_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_48x224_k384_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x448_k320_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_32x448_k320_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_16x112_k768_1w_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_32x112_k768_1w_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_16x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_32x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_48x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_16x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_32x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_48x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_aiv_splitk2_reduce_bf16.h"
#include "aclrtlaunch_raw_910c_aiv_splitk2_hc_down_act.h"
#include "aclrtlaunch_raw_910c_aiv_moe_route_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_swiglu_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_dequant_reduce_shared.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_k256.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_k128.h"
#include "aclrtlaunch_raw_910c_aiv_noop.h"
#include "aclrtlaunch_raw_910c_aic_noop.h"
#include "aclrtlaunch_raw_910c_mix_noop.h"
#include "aclrtlaunch_raw_910c_mix_syncall.h"
#include "aclrtlaunch_raw_910c_aiv_hbm_copy.h"
#include "aclrtlaunch_raw_910c_aiv_hbm_read.h"
#include "aclrtlaunch_raw_910c_p2p_ar_push_sync.h"
#include "aclrtlaunch_raw_910c_p2p_ar_reduce_hc_rmsnorm.h"

#include <cstdlib>
#include <mutex>

namespace {
inline uint32_t rawops_grid(int32_t M, int32_t N, int32_t BM, int32_t BN, int32_t cap) {
    int32_t tasks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    return static_cast<uint32_t>(tasks < cap ? tasks : cap);
}

constexpr size_t RAWOPS_SCRATCH_BYTES = 2 * 1024 * 1024;  // 2 MiB per device
static std::mutex g_rawops_ws_mu;
static void* g_rawops_ws_ptrs[32] = {nullptr};

inline void* rawops_get_scratch(void* user_ws) {
    if (user_ws != nullptr) return user_ws;
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS || dev_id < 0 || dev_id >= 32) {
        return nullptr;
    }
    if (g_rawops_ws_ptrs[dev_id] != nullptr) {
        return g_rawops_ws_ptrs[dev_id];
    }
    std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
    if (g_rawops_ws_ptrs[dev_id] == nullptr) {
        void* p = nullptr;
        if (aclrtMalloc(&p, RAWOPS_SCRATCH_BYTES, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) {
            g_rawops_ws_ptrs[dev_id] = p;
        }
    }
    return g_rawops_ws_ptrs[dev_id];
}
}  // namespace

extern "C" {

int32_t rawops_910c_abi_version(void) {
    return RAWOPS_910C_ABI_VERSION;
}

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
    void* stream)
{
    if (!a || !b || !c) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;
    if (out_f32 != 0) return -1;
    if ((N & 15) != 0 || (K & 15) != 0) return -1;
    if (K > 65535) return -1;
    if (b_is_nz) {
        // DataCopyParams srcStride fits in uint16_t:
        //   trans_b=1 -> (N/16 - cur_n/16)*16 < N <= 65535
        //   trans_b=0 -> (K/16 - cur_k/16)*16 < K <= 65535 (any N works!)
        if (trans_b && N > 65535) return -1;
    } else {
        if (!trans_b && N > 65535) return -1;
    }

    int32_t cap = (max_aic > 0) ? max_aic : 24;
    void* a_mut = const_cast<void*>(a);
    void* b_mut = const_cast<void*>(b);
    auto st = reinterpret_cast<aclrtStream>(stream);

    int32_t tasks_16 = ((M + 15) / 16) * ((N + 95) / 96);
    int32_t tasks_48 = ((M + 47) / 48) * ((N + 95) / 96);
    int32_t tasks_256 = ((M + 127) / 128) * ((N + 255) / 256);
    int32_t tasks_128 = ((M + 127) / 128) * ((N + 127) / 128);
    bool use_256 = (N >= 256) && (M >= 128 || tasks_256 >= cap);

    if (b_is_nz) {
        if (trans_b != 0) {
            if (M <= 16) {
                if (N <= 768) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x32_k1280_nz_t)(
                        rawops_grid(M, N, 16, 32, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N <= 2304) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nz_t)(
                        rawops_grid(M, N, 16, 96, cap), st, a_mut, b_mut, c, M, N, K);
                } else {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k768_nz_t)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K);
                }
            } else if (M <= 48 || (M <= 96 && N <= 768)) {
                if (N <= 768) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x32_k1280_nz_t)(
                        rawops_grid(M, N, 48, 32, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N <= 2304) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nz_t)(
                        rawops_grid(M, N, 48, 96, cap), st, a_mut, b_mut, c, M, N, K);
                } else {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x112_k512_nz_t)(
                        rawops_grid(M, N, 48, 112, cap), st, a_mut, b_mut, c, M, N, K);
                }
            } else if (use_256) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nz_t)(
                    static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K);
            } else {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nz_t)(
                    static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K);
            }
            return 0;
        } else {
            if (M <= 16) {
                if (N <= 768) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x32_k1280_nz_nt)(
                        rawops_grid(M, N, 16, 32, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N > 4096 && K <= 320) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x448_k320_nz_nt)(
                        rawops_grid(M, N, 16, 448, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N > 2688 && K <= 384) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x224_k384_nz_nt)(
                        rawops_grid(M, N, 16, 224, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N <= 2304) {
                    if (K > 512) {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k1024_nz_nt)(
                            rawops_grid(M, N, 16, 96, cap), st, a_mut, b_mut, c, M, N, K);
                    } else {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nz_nt)(
                            rawops_grid(M, N, 16, 96, cap), st, a_mut, b_mut, c, M, N, K);
                    }
                } else if (K <= 768 && N <= 2688) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k768_1w_nz_nt)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (K <= 768) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k768_nz_nt)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K);
                } else {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k896_nz_nt)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K);
                }
            } else if (M <= 48 || (M <= 96 && N <= 768)) {
                if (N <= 768) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x32_k1280_nz_nt)(
                        rawops_grid(M, N, 48, 32, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N > 4096 && K <= 320 && M <= 32) {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x448_k320_nz_nt)(
                        rawops_grid(M, N, 32, 448, cap), st, a_mut, b_mut, c, M, N, K);
                } else if (N > 2688 && K <= 384) {
                    if (M <= 32) {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x224_k384_nz_nt)(
                            rawops_grid(M, N, 32, 224, cap), st, a_mut, b_mut, c, M, N, K);
                    } else {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x224_k384_nz_nt)(
                            rawops_grid(M, N, 48, 224, cap), st, a_mut, b_mut, c, M, N, K);
                    }
                } else if (N <= 2304) {
                    if (M <= 32) {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x96_k768_nz_nt)(
                            rawops_grid(M, N, 32, 96, cap), st, a_mut, b_mut, c, M, N, K);
                    } else {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nz_nt)(
                            rawops_grid(M, N, 48, 96, cap), st, a_mut, b_mut, c, M, N, K);
                    }
                } else if (M <= 32) {
                    if (K <= 768 && N <= 2688) {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x112_k768_1w_nz_nt)(
                            rawops_grid(M, N, 32, 112, cap), st, a_mut, b_mut, c, M, N, K);
                    } else {
                        ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x112_k768_nz_nt)(
                            rawops_grid(M, N, 32, 112, cap), st, a_mut, b_mut, c, M, N, K);
                    }
                } else {
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x112_k512_nz_nt)(
                        rawops_grid(M, N, 48, 112, cap), st, a_mut, b_mut, c, M, N, K);
                }
            } else if (use_256) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nz_nt)(
                    static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K);
            } else {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nz_nt)(
                    static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K);
            }
            return 0;
        }
    }

    if (trans_b != 0) {
        if (M <= 16) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512)(
                static_cast<uint32_t>(tasks_16 < cap ? tasks_16 : cap), st, a_mut, b_mut, c, M, N, K);
        } else if (M <= 48) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512)(
                static_cast<uint32_t>(tasks_48 < cap ? tasks_48 : cap), st, a_mut, b_mut, c, M, N, K);
        } else if (use_256) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256)(
                static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K);
        } else {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256)(
                static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K);
        }
    } else {
        if (M <= 16) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nt)(
                static_cast<uint32_t>(tasks_16 < cap ? tasks_16 : cap), st, a_mut, b_mut, c, M, N, K);
        } else if (M <= 48) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nt)(
                static_cast<uint32_t>(tasks_48 < cap ? tasks_48 : cap), st, a_mut, b_mut, c, M, N, K);
        } else if (use_256) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nt)(
                static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K);
        } else {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nt)(
                static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K);
        }
    }
    return 0;
}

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
    void* stream)
{
    return rawops_910c_bf16_gemm_ex(a, b, c, M, N, K, trans_b, 0, out_f32, max_aic, stream);
}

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
    void* stream)
{
    if (!a || !b_nz_t || !low_out) return -1;
    if (M <= 0 || M > 48 || N <= 0 || N > 384 || K < 64 || K > 65535) return -1;
    if ((N & 31) != 0 || (K & 31) != 0 || (hc_low & 15) != 0 || hc_low <= 0 || hc_low > N) return -1;
    int32_t cap = (max_aic > 0) ? max_aic : 24;
    int32_t n_tiles = N / 32;
    int32_t grid = n_tiles * 2;
    if (grid > cap) return -1;  // requires 2*n_tiles AIC cores so each AIC does 1 tile x 1 K-half

    void* ws_ptr = rawops_get_scratch(ws);
    if (!ws_ptr) return -1;

    void* a_mut = const_cast<void*>(a);
    void* b_mut = const_cast<void*>(b_nz_t);
    auto st = reinterpret_cast<aclrtStream>(stream);

    if (M <= 16) {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_16x32_k1280_nz_t)(
            static_cast<uint32_t>(grid), st, a_mut, b_mut, ws_ptr, M, N, K);
    } else if (M <= 32) {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_32x32_k1280_nz_t)(
            static_cast<uint32_t>(grid), st, a_mut, b_mut, ws_ptr, M, N, K);
    } else {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_48x32_k1280_nz_t)(
            static_cast<uint32_t>(grid), st, a_mut, b_mut, ws_ptr, M, N, K);
    }
    int32_t aiv_cap = cap * 2;
    uint32_t aiv_grid = static_cast<uint32_t>(M < aiv_cap ? M : aiv_cap);
    ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk2_hc_down_act)(
        aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low);
    return 0;
}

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
    void* stream)
{
    if (!x || !topk_ids || !topk_w || !w13_nz || !w13_sc || !w2_nz || !w2_sc || !out) return -1;
    if (!num_act || !slot_eid || !slot_cnt || !slot_xsc || !tok_map) return -1;
    if (!a13_zz || !c13_i32 || !a2_zz || !a2_sc || !c2_i32) return -1;
    if (T <= 0 || T > 128 || E_loc <= 0 || E_loc > 128 || top_k <= 0 || top_k > 16) return -1;
    if (H <= 0 || H > 4096 || (H & 255) != 0) return -1;
    if (I <= 0 || I > 1024 || (I & 127) != 0 || ((2 * I) & 255) != 0) return -1;
    if (max_slots < 256) return -1;

    int32_t cap = (max_aic > 0) ? max_aic : 24;
    uint32_t aic_grid = static_cast<uint32_t>(cap);
    uint32_t aiv_grid = static_cast<uint32_t>(cap * 2);
    auto st = reinterpret_cast<aclrtStream>(stream);

    void* x_m      = const_cast<void*>(x);
    void* tids_m   = const_cast<void*>(topk_ids);
    void* tw_m     = const_cast<void*>(topk_w);
    void* shp_m    = const_cast<void*>(shared_partial);
    void* shg_m    = const_cast<void*>(shared_gate);
    void* w13_m    = const_cast<void*>(w13_nz);
    void* w13s_m   = const_cast<void*>(w13_sc);
    void* w2_m     = const_cast<void*>(w2_nz);
    void* w2s_m    = const_cast<void*>(w2_sc);

    // Stage 1 (AIV_ONLY, 0 SyncAll): Replicated UB routing + fused per-slot INT8 quant & ZZ pack
    ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_route_quant_zz)(
        aiv_grid, st,
        x_m, tids_m, num_act, slot_eid, slot_cnt, slot_xsc, tok_map, a13_zz,
        T, H, e_lo, E_loc, top_k, max_slots);

    // Stage 2 (AIC_ONLY, 0 SyncAll): Adaptive NT=64/128 24-core Cube W8A8 GMM13
    if ((H & 255) == 0) {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k256)(
            aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots);
    } else {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k128)(
            aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots);
    }

    // Stage 3 (AIV_ONLY, 0 SyncAll): Single-pass Dequant + Unclamped SwiGLU + INT8 Quant & a2_zz
    ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_swiglu_quant_zz)(
        aiv_grid, st,
        num_act, slot_eid, slot_cnt, slot_xsc, w13s_m, c13_i32, a2_zz, a2_sc, I);

    // Stage 4 (AIC_ONLY, 0 SyncAll): Adaptive NT=64/128 24-core Cube W8A8 GMM2
    if ((I & 255) == 0) {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k256)(
            aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots);
    } else {
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k128)(
            aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots);
    }

    // Stage 5 (AIV_ONLY, 0 SyncAll): Direct c2_i32 Dequant + Weighted Reduce + Shared Add
    int32_t tile_h = (T >= 16 && (H & 511) == 0) ? 512 : 256;
    int32_t total_htasks = T * (H / tile_h);
    uint32_t k5_grid = static_cast<uint32_t>(
        total_htasks < static_cast<int32_t>(aiv_grid) ? total_htasks : static_cast<int32_t>(aiv_grid));
    ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_dequant_reduce_shared)(
        k5_grid, st,
        num_act, slot_eid, a2_sc, tok_map, tw_m, w2s_m, c2_i32, shp_m, shg_m, out,
        T, H, top_k, has_shared);
    return 0;
}

// ============================================================================
// Unified Cross-SoC Descriptor C-ABI v5 (<= 2 pointer args, ftlc -fdlopen ready)
// ============================================================================

int32_t rawops_get_info(rawops_info_t* out) {
    if (!out || out->struct_size < sizeof(rawops_info_t)) return -1;
    out->abi_version  = RAWOPS_ABI_VERSION;
    out->soc          = RAWOPS_SOC_ASCEND_910C;
    out->aic_cores    = 24;
    out->aiv_cores    = 48;
    out->ub_bytes     = 196608;
    out->l1_bytes     = 524288;
    out->l0c_bytes    = 131072;
    out->capabilities = RAWOPS_CAP_PROBE | RAWOPS_CAP_GEMM_BF16 |
                        RAWOPS_CAP_GEMM_NZ | RAWOPS_CAP_HC_DOWN |
                        RAWOPS_CAP_MOE_W8A8 | RAWOPS_CAP_P2P_AR_HC_RMSNORM;
    out->reserved     = 0;
    std::strncpy(out->soc_name, "Ascend910_9392", sizeof(out->soc_name) - 1);
    out->soc_name[sizeof(out->soc_name) - 1] = '\0';
    return 0;
}

int32_t rawops_probe(const rawops_probe_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_probe_desc_t)) return -1;
    auto st = reinterpret_cast<aclrtStream>(stream);
    void* src = const_cast<void*>(d->src);
    void* dst = d->dst;
    uint32_t blk = (d->block_dim > 0) ? static_cast<uint32_t>(d->block_dim) : 24u;

    switch (d->mode) {
        case RAWOPS_PROBE_AIV_NOOP:
            ACLRT_LAUNCH_KERNEL(raw_910c_aiv_noop)(blk, st, dst);
            return 0;
        case RAWOPS_PROBE_AIC_NOOP:
            ACLRT_LAUNCH_KERNEL(raw_910c_aic_noop)(blk, st, dst);
            return 0;
        case RAWOPS_PROBE_MIX_NOOP:
            ACLRT_LAUNCH_KERNEL(raw_910c_mix_noop)(blk, st, dst);
            return 0;
        case RAWOPS_PROBE_MIX_SYNCALL:
            // On Ascend 910C (dav-c220), SyncAll inside a MIX kernel without AIC payload
            // faults (507035); real MIX SyncAll cost was separately measured at ~3.5 us/barrier.
            return -3;
        case RAWOPS_PROBE_AIV_HBM_COPY:
            if (!src || !dst || d->bytes == 0) return -2;
            ACLRT_LAUNCH_KERNEL(raw_910c_aiv_hbm_copy)(blk, st, src, dst, d->bytes);
            return 0;
        case RAWOPS_PROBE_AIV_HBM_READ:
            if (!src || !dst || d->bytes == 0) return -2;
            ACLRT_LAUNCH_KERNEL(raw_910c_aiv_hbm_read)(blk, st, src, dst, d->bytes);
            return 0;
        default:
            return -3;
    }
}

int32_t rawops_gemm_bf16(const rawops_gemm_bf16_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_gemm_bf16_desc_t)) return -1;
    int32_t trans_b = (d->flags & RAWOPS_GEMM_TRANS_B) ? 1 : 0;
    int32_t b_is_nz = (d->flags & RAWOPS_GEMM_B_IS_NZ) ? 1 : 0;
    int32_t out_f32 = (d->flags & RAWOPS_GEMM_OUT_F32) ? 1 : 0;
    return rawops_910c_bf16_gemm_ex(
        d->a, d->b, d->c, d->M, d->N, d->K, trans_b, b_is_nz, out_f32, d->max_aic, stream);
}

int32_t rawops_hc_down_act(const rawops_hc_down_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_hc_down_desc_t)) return -1;
    if ((d->flags & RAWOPS_HC_DOWN_B_NT) != 0) {
        if (!d->a || !d->b_nz_t || !d->low_out) return -1;
        if (d->M <= 0 || d->M > 48 || d->N <= 0 || d->N > 384 || d->K < 64 || d->K > 65535) return -1;
        if ((d->N & 31) != 0 || (d->K & 31) != 0 || (d->hc_low & 15) != 0 ||
            d->hc_low <= 0 || d->hc_low > d->N) return -1;
        int32_t cap = (d->max_aic > 0) ? d->max_aic : 24;
        int32_t grid = (d->N / 32) * 2;
        if (grid > cap) return -1;
        void* ws_ptr = rawops_get_scratch(d->ws);
        if (!ws_ptr) return -1;
        void* a_mut = const_cast<void*>(d->a);
        void* b_mut = const_cast<void*>(d->b_nz_t);
        auto st = reinterpret_cast<aclrtStream>(stream);
        if (d->M <= 16) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_16x32_k1280_nz_nt)(
                static_cast<uint32_t>(grid), st, a_mut, b_mut, ws_ptr, d->M, d->N, d->K);
        } else if (d->M <= 32) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_32x32_k1280_nz_nt)(
                static_cast<uint32_t>(grid), st, a_mut, b_mut, ws_ptr, d->M, d->N, d->K);
        } else {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_48x32_k1280_nz_nt)(
                static_cast<uint32_t>(grid), st, a_mut, b_mut, ws_ptr, d->M, d->N, d->K);
        }
        int32_t aiv_cap = cap * 2;
        uint32_t aiv_grid = static_cast<uint32_t>(d->M < aiv_cap ? d->M : aiv_cap);
        ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk2_hc_down_act)(
            aiv_grid, st, ws_ptr, d->low_out, d->inj_out, d->M, d->N, d->hc_low);
        return 0;
    }
    return rawops_910c_hc_down_act_bf16(
        d->a, d->b_nz_t, d->low_out, d->inj_out, d->ws,
        d->M, d->N, d->K, d->hc_low, d->max_aic, stream);
}

int32_t rawops_moe_w8a8(const rawops_moe_w8a8_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_moe_w8a8_desc_t)) return -1;
    int32_t has_shared = (d->flags & RAWOPS_MOE_HAS_SHARED) ? 1 : 0;
    return rawops_910c_moe_w8a8(
        d->x, d->topk_ids, d->topk_w, d->shared_partial, d->shared_gate,
        d->w13_nz, d->w13_sc, d->w2_nz, d->w2_sc,
        d->num_act, d->slot_eid, d->slot_cnt, d->slot_xsc, d->tok_map,
        d->a13_zz, d->c13_i32, d->a2_zz, d->a2_sc, d->c2_i32, d->out,
        d->T, d->H, d->I, d->e_lo, d->E_loc, d->top_k, d->max_slots,
        has_shared, d->max_aic, stream);
}

int32_t rawops_p2p_ar_hc_rmsnorm(const rawops_p2p_ar_hc_rmsnorm_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_p2p_ar_hc_rmsnorm_desc_t)) return -1;
    if (!d->local_in || !d->hyper_io || !d->inj) return -1;
    if (d->T <= 0 || d->H <= 0 || d->H > 4096 || (d->H & 63) != 0) return -1;
    if (d->world_size <= 0 || d->world_size > 16 || d->rank < 0 || d->rank >= d->world_size) return -1;
    if (d->world_size > 1 && (!d->peer_ptrs || !d->epoch_buf)) return -1;

    auto st = reinterpret_cast<aclrtStream>(stream);
    void* in_m    = const_cast<void*>(d->local_in);
    void* p_m     = const_cast<void*>(d->peer_ptrs);
    void* ep_m    = d->epoch_buf;
    void* h_m     = d->hyper_io;
    void* inj_m   = const_cast<void*>(d->inj);
    bool do_norm  = ((d->flags & 1u) != 0) && d->next_w && d->next_h_norm;
    void* w_m     = do_norm ? const_cast<void*>(d->next_w) : nullptr;
    void* nh_m    = do_norm ? d->next_h_norm : nullptr;

    if (d->world_size > 1) {
        static int32_t s_max_ch = []() {
            const char* env = std::getenv("RAWOPS_P2P_MAX_CH");
            return env ? std::atoi(env) : 4;
        }();
        int32_t ch = 1;
        int32_t num_elems = d->T * d->H;
        if (d->world_size <= 8 && s_max_ch > 1 && (num_elems & 15) == 0) {
            if (num_elems >= 81920 && s_max_ch >= 4) {
                ch = 4;
            } else if (num_elems >= 20480 && s_max_ch >= 2) {
                ch = 2;
            }
        }
        ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_push_sync)(
            static_cast<uint32_t>(d->world_size * ch), st,
            in_m, p_m, ep_m, d->T, d->H, d->rank, d->world_size);
    }
    int32_t aiv_cap = (d->max_aiv > 0) ? d->max_aiv : 48;
    int32_t tasks = d->T * 4;
    uint32_t p2_grid = static_cast<uint32_t>(tasks < aiv_cap ? tasks : aiv_cap);
    ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_reduce_hc_rmsnorm)(
        p2_grid, st,
        in_m, p_m, ep_m, h_m, inj_m, w_m, nh_m,
        d->T, d->H, d->rank, d->world_size, d->eps);
    return 0;
}

}  // extern "C"
