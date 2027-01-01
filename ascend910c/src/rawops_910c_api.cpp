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
#include "aclrtlaunch_raw_910c_cube_splitk_16x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk_32x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk_48x32_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk_16x48_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk_32x48_k1280_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk_48x48_k1024_nz_t.h"
#include "aclrtlaunch_raw_910c_cube_splitk_16x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk_32x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk_48x32_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk_16x48_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk_32x48_k1280_nz_nt.h"
#include "aclrtlaunch_raw_910c_cube_splitk_48x48_k1024_nz_nt.h"
#include "aclrtlaunch_raw_910c_aiv_splitk2_reduce_bf16.h"
#include "aclrtlaunch_raw_910c_aiv_splitk2_hc_down_act.h"
#include "aclrtlaunch_raw_910c_aiv_splitk_hc_down_act.h"

#include <algorithm>
#include <mutex>
#include <vector>

namespace {
inline uint32_t rawops_grid(int32_t M, int32_t N, int32_t BM, int32_t BN, int32_t cap) {
    int32_t tasks = ((M + BM - 1) / BM) * ((N + BN - 1) / BN);
    return static_cast<uint32_t>(tasks < cap ? tasks : cap);
}

constexpr size_t RAWOPS_SCRATCH_MIN_BYTES = 2 * 1024 * 1024;  // 2 MiB default floor per stream
constexpr size_t RAWOPS_WS_ALIGN_BYTES = 512;

inline size_t rawops_align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

struct RawopsScratchEntry {
    int32_t dev_id = -1;
    aclrtContext ctx = nullptr;
    aclrtStream stream = nullptr;  // nullptr represents the ACL default stream
    void* ptr = nullptr;
    size_t bytes = 0;
};

static std::mutex g_rawops_ws_mu;
static std::vector<RawopsScratchEntry> g_rawops_ws_cache;

// Thread-safe per-(device, context, stream) scratchpad allocator.
// Eliminates multi-stream overwrite races when callers pass ws == nullptr.
// Growing a stream's buffer synchronizes that stream before freeing the old allocation.
inline void* rawops_get_stream_scratch(size_t needed_bytes, aclrtStream st) {
    if (needed_bytes == 0) return nullptr;
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS || dev_id < 0) {
        return nullptr;
    }
    aclrtContext ctx = nullptr;
    (void)aclrtGetCurrentContext(&ctx);

    size_t target_bytes = rawops_align_up(
        needed_bytes > RAWOPS_SCRATCH_MIN_BYTES ? needed_bytes : RAWOPS_SCRATCH_MIN_BYTES,
        RAWOPS_WS_ALIGN_BYTES);

    void* old_to_free = nullptr;
    void* result_ptr = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
        for (auto& e : g_rawops_ws_cache) {
            if (e.dev_id == dev_id && e.ctx == ctx && e.stream == st) {
                if (e.ptr != nullptr && e.bytes >= needed_bytes) {
                    return e.ptr;
                }
                void* new_ptr = nullptr;
                if (aclrtMalloc(&new_ptr, target_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                    return nullptr;
                }
                old_to_free = e.ptr;
                e.ptr = new_ptr;
                e.bytes = target_bytes;
                result_ptr = new_ptr;
                break;
            }
        }
        if (result_ptr == nullptr) {
            void* new_ptr = nullptr;
            if (aclrtMalloc(&new_ptr, target_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                return nullptr;
            }
            g_rawops_ws_cache.push_back(RawopsScratchEntry{dev_id, ctx, st, new_ptr, target_bytes});
            result_ptr = new_ptr;
        }
    }
    // Synchronize the owning stream outside the global mutex before freeing the replaced buffer
    // so in-flight kernels on `st` complete safely without blocking other streams.
    if (old_to_free != nullptr) {
        (void)aclrtSynchronizeStream(st);
        (void)aclrtFree(old_to_free);
    }
    return result_ptr;
}

struct HcDownPlan {
    int32_t bn = 32;
    int32_t n_splits = 2;
    int32_t grid = 0;
    size_t ws_bytes = 0;
    bool valid = false;
};

inline HcDownPlan select_hc_down_plan(
    int32_t M, int32_t N, int32_t K, int32_t max_aic, uint32_t flags)
{
    HcDownPlan p{};
    if (M <= 0 || M > 48 || N <= 0 || N > 384 || K < 64 || K > 65535) return p;
    if ((N & 31) != 0 || (K & 31) != 0) return p;
    int32_t cap = (max_aic > 0) ? max_aic : 24;
    if (cap <= 0) return p;

    const bool dynamic_split = (flags & RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT) != 0;
    const int32_t k_blks = K >> 4;  // 16-aligned blocks
    constexpr int32_t kMaxSplits = 12;
    // Require >= 256 K-elements per split when dynamically raising split > 2 so K-tiles stay healthy
    int32_t max_k_splits = std::min(kMaxSplits, std::max(2, K / 256));
    if (max_k_splits > k_blks) max_k_splits = k_blks;

    if (!dynamic_split || N < 256) {
        // Empirical 910C L2-cold full-chain (Cube+AIV) sweep shows N <= 192 (<= 3.9 MiB weights)
        // is already launch-shadowed at split=2; higher split counts only add AIV reduction work.
        // Raise split > 2 under DYNAMIC_SPLIT only for N >= 256 (e.g. N=256->3, N=288->BN48x4).
        int32_t nt32 = N / 32;
        if (nt32 * 2 > cap) return p;
        p.bn = 32;
        p.n_splits = 2;
        p.grid = nt32 * 2;
        p.ws_bytes = rawops_align_up(
            static_cast<size_t>(p.n_splits) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float),
            RAWOPS_WS_ALIGN_BYTES);
        p.valid = true;
        return p;
    }

    // Dynamic Split-K tiling (TileProjection-style): saturate AIC cores cleanly.
    // Evaluate BN=32 candidate first, and also BN=48 when N % 48 == 0 (e.g. N=288 -> 6x4=24 AIC).
    auto eval_bn = [&](int32_t bn) -> HcDownPlan {
        HcDownPlan cand{};
        if (N % bn != 0) return cand;
        int32_t nt = N / bn;
        if (nt <= 0) return cand;
        int32_t sp = cap / nt;
        if (sp < 2) return cand;
        if (sp > max_k_splits) sp = max_k_splits;
        cand.bn = bn;
        cand.n_splits = sp;
        cand.grid = nt * sp;
        cand.ws_bytes = rawops_align_up(
            static_cast<size_t>(sp) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float),
            RAWOPS_WS_ALIGN_BYTES);
        cand.valid = true;
        return cand;
    };

    HcDownPlan c32 = eval_bn(32);
    HcDownPlan c48 = eval_bn(48);
    if (c48.valid && (!c32.valid || c48.grid > c32.grid)) {
        return c48;
    }
    return c32;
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

size_t rawops_910c_hc_down_act_workspace_bytes(
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t max_aic,
    uint32_t flags)
{
    HcDownPlan plan = select_hc_down_plan(M, N, K, max_aic, flags);
    return plan.valid ? plan.ws_bytes : 0;
}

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
    void* stream)
{
    if (!a || !b_nz || !low_out) return -1;
    if ((hc_low & 15) != 0 || hc_low <= 0 || hc_low > N) return -1;

    HcDownPlan plan = select_hc_down_plan(M, N, K, max_aic, flags);
    if (!plan.valid) return -1;

    auto st = reinterpret_cast<aclrtStream>(stream);
    void* ws_ptr = nullptr;
    if (ws != nullptr) {
        // Explicit caller workspace (must be exclusive per concurrent stream).
        // Verify capacity against actual split count; fall back to split=2 if permitted.
        size_t raw_needed = static_cast<size_t>(plan.n_splits) * static_cast<size_t>(M) *
                            static_cast<size_t>(N) * sizeof(float);
        if (ws_bytes < raw_needed) {
            if ((flags & RAWOPS_910C_HC_DOWN_FLAG_STRICT_WS) != 0) {
                return -2;
            }
            HcDownPlan fb = select_hc_down_plan(
                M, N, K, max_aic, flags & ~RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT);
            size_t fb_raw = static_cast<size_t>(fb.n_splits) * static_cast<size_t>(M) *
                            static_cast<size_t>(N) * sizeof(float);
            if (!fb.valid || ws_bytes < fb_raw) {
                return -2;
            }
            plan = fb;
        }
        ws_ptr = ws;
    } else {
        ws_ptr = rawops_get_stream_scratch(plan.ws_bytes, st);
        if (!ws_ptr) return -1;
    }

    int32_t cap = (max_aic > 0) ? max_aic : 24;
    void* a_mut = const_cast<void*>(a);
    void* b_mut = const_cast<void*>(b_nz);
    const bool is_b_nt = (flags & RAWOPS_910C_HC_DOWN_FLAG_B_NT) != 0;

    // Preserve exact legacy splitk2_nz_t kernel for strict default path (BN=32, split=2, trans_b=1)
    if (!is_b_nt && plan.bn == 32 && plan.n_splits == 2) {
        if (M <= 16) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_16x32_k1280_nz_t)(
                static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K);
        } else if (M <= 32) {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_32x32_k1280_nz_t)(
                static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K);
        } else {
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_48x32_k1280_nz_t)(
                static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K);
        }
        int32_t aiv_cap = cap * 2;
        uint32_t aiv_grid = static_cast<uint32_t>(M < aiv_cap ? M : aiv_cap);
        ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk2_hc_down_act)(
            aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low);
        return 0;
    }

    if (is_b_nt) {
        if (plan.bn == 48) {
            if (M <= 16) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x48_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else if (M <= 32) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x48_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x48_k1024_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            }
        } else {
            if (M <= 16) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x32_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else if (M <= 32) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x32_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x32_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            }
        }
    } else {
        if (plan.bn == 48) {
            if (M <= 16) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x48_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else if (M <= 32) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x48_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x48_k1024_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            }
        } else {
            if (M <= 16) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x32_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else if (M <= 32) {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x32_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            } else {
                ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x32_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits);
            }
        }
    }

    int32_t aiv_cap = cap * 2;
    uint32_t aiv_grid = static_cast<uint32_t>(M < aiv_cap ? M : aiv_cap);
    if (plan.n_splits == 2) {
        ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk2_hc_down_act)(
            aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low);
    } else {
        ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk_hc_down_act)(
            aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low, plan.n_splits);
    }
    return 0;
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
    // ABI v3 contract: caller guarantees ws >= 2 * M * N * 4 bytes when ws != nullptr;
    // keep strict split=2 semantics, while ws == nullptr gets per-stream isolated scratch.
    size_t assumed_v3_bytes = (M > 0 && N > 0)
        ? (static_cast<size_t>(2) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float))
        : 0;
    return rawops_910c_hc_down_act_bf16_ex(
        a, b_nz_t, low_out, inj_out, ws, assumed_v3_bytes,
        M, N, K, hc_low, max_aic, RAWOPS_910C_HC_DOWN_FLAG_NONE, stream);
}

int32_t rawops_910c_release_stream_scratch(void* stream) {
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS || dev_id < 0) return -1;
    aclrtContext ctx = nullptr;
    (void)aclrtGetCurrentContext(&ctx);
    auto st = reinterpret_cast<aclrtStream>(stream);

    void* to_free = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
        for (size_t i = 0; i < g_rawops_ws_cache.size(); ++i) {
            auto& e = g_rawops_ws_cache[i];
            if (e.dev_id == dev_id && e.ctx == ctx && e.stream == st) {
                to_free = e.ptr;
                g_rawops_ws_cache.erase(g_rawops_ws_cache.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
    }
    if (to_free != nullptr) {
        (void)aclrtSynchronizeStream(st);
        (void)aclrtFree(to_free);
    }
    return 0;
}

int32_t rawops_910c_release_device_scratch(void) {
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS || dev_id < 0) return -1;
    aclrtContext ctx = nullptr;
    (void)aclrtGetCurrentContext(&ctx);

    std::vector<RawopsScratchEntry> victims;
    {
        std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
        for (auto it = g_rawops_ws_cache.begin(); it != g_rawops_ws_cache.end(); ) {
            if (it->dev_id == dev_id && it->ctx == ctx) {
                victims.push_back(*it);
                it = g_rawops_ws_cache.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (const auto& v : victims) {
        if (v.ptr != nullptr) {
            (void)aclrtSynchronizeStream(v.stream);
            (void)aclrtFree(v.ptr);
        }
    }
    return 0;
}

}  // extern "C"
