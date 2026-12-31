// Public C-ABI implementation for rawops_910c (zero aclnn / zero PyTorch dependency).
// Supports ND and direct FRACTAL_NZ (format=29) weights for BOTH trans_b=1 and trans_b=0.

#include "rawops/rawops_910c.h"
#include "acl/acl.h"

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
#include "aclrtlaunch_raw_910c_cube_128x128_k256_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_16x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_32x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk2_48x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_aiv_splitk2_reduce_bf16.h"
#include "aclrtlaunch_raw_910c_aiv_splitk2_hc_down_act.h"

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
                    ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x112_k768_nz_nt)(
                        rawops_grid(M, N, 32, 112, cap), st, a_mut, b_mut, c, M, N, K);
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

}  // extern "C"
