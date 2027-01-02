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
#include "aclrtlaunch_raw_910c_aiv_moe_route_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_swiglu_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_dequant_reduce_shared.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_k256.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_k128.h"
#include "aclrtlaunch_raw_910c_aiv_moe_pf_route.h"
#include "aclrtlaunch_raw_910c_aiv_moe_pf_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_pf_swiglu_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_pf_dequant_reduce_shared.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_pf_k256_s8.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_pf_k128_s8.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_pf_k256_s4.h"
#include "aclrtlaunch_raw_910c_cube_moe_w8a8_gmm_pf_k128_s4.h"
#include "aclrtlaunch_raw_910c_aiv_moe_w4a8_route.h"
#include "aclrtlaunch_raw_910c_aiv_moe_w4a8_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_w4a8_swiglu_quant_zz.h"
#include "aclrtlaunch_raw_910c_aiv_moe_w4a8_dequant_reduce_shared.h"
#include "aclrtlaunch_raw_910c_cube_moe_w4a8_gmm_k256.h"
#include "aclrtlaunch_raw_910c_aiv_noop.h"
#include "aclrtlaunch_raw_910c_aic_noop.h"
#include "aclrtlaunch_raw_910c_mix_noop.h"
#include "aclrtlaunch_raw_910c_mix_syncall.h"
#include "aclrtlaunch_raw_910c_aiv_hbm_copy.h"
#include "aclrtlaunch_raw_910c_aiv_hbm_read.h"
#include "aclrtlaunch_raw_910c_p2p_ar_push_sync.h"
#include "aclrtlaunch_raw_910c_p2p_ar_reduce_hc_rmsnorm.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

namespace {
#ifndef RAWOPS_BUILD_SOC_NAME
#define RAWOPS_BUILD_SOC_NAME "Ascend910_9392"
#endif
#ifndef RAWOPS_BUILD_IS_910B
#define RAWOPS_BUILD_IS_910B 0
#endif
#ifndef RAWOPS_BUILD_AIC_CORES
#define RAWOPS_BUILD_AIC_CORES 24
#endif
#ifndef RAWOPS_BUILD_AIV_CORES
#define RAWOPS_BUILD_AIV_CORES 48
#endif
constexpr int32_t kDefaultAic = RAWOPS_BUILD_AIC_CORES;
constexpr int32_t kDefaultAiv = RAWOPS_BUILD_AIV_CORES;

#define RAWOPS_CHECK_LAUNCH(...)                                          \
    do {                                                                  \
        if (static_cast<aclError>(__VA_ARGS__) != ACL_SUCCESS) return -1; \
    } while (0)

inline uint32_t rawops_grid(int32_t M, int32_t N, int32_t BM, int32_t BN, int32_t cap) {
    int64_t tasks = (static_cast<int64_t>(M) + BM - 1) / BM *
                    ((static_cast<int64_t>(N) + BN - 1) / BN);
    int64_t c = (cap > 0) ? cap : kDefaultAic;
    return static_cast<uint32_t>(tasks < c ? tasks : c);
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
    std::mutex submit_mu;          // serializes same-stream scratch growth, Cube+AIV launches, and release
    void* ptr = nullptr;
    size_t bytes = 0;
    bool retired = false;          // set under both submit_mu and g_rawops_ws_mu upon removal
};

static std::mutex g_rawops_ws_mu;
static std::vector<std::shared_ptr<RawopsScratchEntry>> g_rawops_ws_cache;

// Lock ordering: never acquire entry->submit_mu while holding g_rawops_ws_mu.
// Valid order when nested: entry->submit_mu -> g_rawops_ws_mu.
struct RawopsScratchLease {
    std::shared_ptr<RawopsScratchEntry> entry;
    std::unique_lock<std::mutex> lock;
    void* ptr = nullptr;
};

// Thread-safe per-(device, context, stream) scratchpad lease.
// Holds entry->submit_mu across lookup/growth through both Cube and AIV launches so:
//   - Concurrent host threads on the SAME stream cannot interleave CubeA -> CubeB -> AIVA.
//   - Concurrent release_*_scratch() calls wait for in-flight launches before syncing & freeing.
//   - Different streams never block each other during allocation or synchronization.
inline RawopsScratchLease rawops_acquire_stream_scratch(size_t needed_bytes, aclrtStream st) {
    RawopsScratchLease lease{};
    if (needed_bytes == 0) return lease;
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS || dev_id < 0) {
        return lease;
    }
    aclrtContext ctx = nullptr;
    if (aclrtGetCurrentContext(&ctx) != ACL_SUCCESS) {
        return lease;
    }

    size_t target_bytes = rawops_align_up(
        needed_bytes > RAWOPS_SCRATCH_MIN_BYTES ? needed_bytes : RAWOPS_SCRATCH_MIN_BYTES,
        RAWOPS_WS_ALIGN_BYTES);

    for (;;) {
        std::shared_ptr<RawopsScratchEntry> entry;
        {
            std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
            for (const auto& e : g_rawops_ws_cache) {
                if (e->dev_id == dev_id && e->ctx == ctx && e->stream == st) {
                    entry = e;
                    break;
                }
            }
            if (!entry) {
                entry = std::make_shared<RawopsScratchEntry>();
                entry->dev_id = dev_id;
                entry->ctx = ctx;
                entry->stream = st;
                g_rawops_ws_cache.push_back(entry);
            }
        }

        std::unique_lock<std::mutex> submit_lk(entry->submit_mu);
        if (entry->retired) {
            // Concurrently retired by release_*_scratch(); retry lookup to get/create live entry.
            continue;
        }

        if (entry->ptr == nullptr || entry->bytes < needed_bytes) {
            void* new_ptr = nullptr;
            if (aclrtMalloc(&new_ptr, target_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
                return lease;
            }
            if (entry->ptr != nullptr) {
                // Ensure in-flight kernels on `st` finished reading the old buffer before replacing.
                // If synchronize or free fails, retain the existing entry intact for caller retry.
                if (aclrtSynchronizeStream(st) != ACL_SUCCESS) {
                    (void)aclrtFree(new_ptr);
                    return lease;
                }
                if (aclrtFree(entry->ptr) != ACL_SUCCESS) {
                    (void)aclrtFree(new_ptr);
                    return lease;
                }
            }
            entry->ptr = new_ptr;
            entry->bytes = target_bytes;
        }

        lease.ptr = entry->ptr;
        lease.entry = std::move(entry);
        lease.lock = std::move(submit_lk);
        return lease;
    }
}

inline int32_t release_scratch_entry(const std::shared_ptr<RawopsScratchEntry>& entry) {
    if (!entry) return 0;
    std::lock_guard<std::mutex> submit_lk(entry->submit_mu);
    if (entry->retired) return 0;
    if (entry->ptr != nullptr) {
        if (aclrtSynchronizeStream(entry->stream) != ACL_SUCCESS) {
            return -1;
        }
        if (aclrtFree(entry->ptr) != ACL_SUCCESS) {
            return -1;
        }
        entry->ptr = nullptr;
        entry->bytes = 0;
    }
    std::lock_guard<std::mutex> cache_lk(g_rawops_ws_mu);
    entry->retired = true;
    auto it = std::find(g_rawops_ws_cache.begin(), g_rawops_ws_cache.end(), entry);
    if (it != g_rawops_ws_cache.end()) {
        g_rawops_ws_cache.erase(it);
    }
    return 0;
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
    if ((flags & ~RAWOPS_910C_HC_DOWN_FLAG_VALID_MASK) != 0u) return p;
    if (M <= 0 || M > 48 || N <= 0 || N > 384 || K < 64 || K > 65535) return p;
    if ((N & 31) != 0 || (K & 31) != 0) return p;
    int32_t cap = (max_aic > 0) ? max_aic : kDefaultAic;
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

    int32_t cap = (max_aic > 0) ? max_aic : kDefaultAic;
    void* a_mut = const_cast<void*>(a);
    void* b_mut = const_cast<void*>(b);
    auto st = reinterpret_cast<aclrtStream>(stream);

    int64_t tasks_16 = ((static_cast<int64_t>(M) + 15) / 16) * ((static_cast<int64_t>(N) + 95) / 96);
    int64_t tasks_48 = ((static_cast<int64_t>(M) + 47) / 48) * ((static_cast<int64_t>(N) + 95) / 96);
    int64_t tasks_256 = ((static_cast<int64_t>(M) + 127) / 128) * ((static_cast<int64_t>(N) + 255) / 256);
    int64_t tasks_128 = ((static_cast<int64_t>(M) + 127) / 128) * ((static_cast<int64_t>(N) + 127) / 128);
    bool use_256 = (N >= 256) && (M >= 128 || tasks_256 >= cap);

    if (b_is_nz) {
        if (trans_b != 0) {
            if (M <= 16) {
                if (N <= 768) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x32_k1280_nz_t)(
                        rawops_grid(M, N, 16, 32, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N <= 2304) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nz_t)(
                        rawops_grid(M, N, 16, 96, cap), st, a_mut, b_mut, c, M, N, K));
                } else {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k768_nz_t)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K));
                }
            } else if (M <= 48 || (M <= 96 && N <= 768)) {
                if (N <= 768) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x32_k1280_nz_t)(
                        rawops_grid(M, N, 48, 32, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N <= 2304) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nz_t)(
                        rawops_grid(M, N, 48, 96, cap), st, a_mut, b_mut, c, M, N, K));
                } else {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x112_k512_nz_t)(
                        rawops_grid(M, N, 48, 112, cap), st, a_mut, b_mut, c, M, N, K));
                }
            } else if (use_256) {
                RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nz_t)(
                    static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K));
            } else {
                RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nz_t)(
                    static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K));
            }
            return 0;
        } else {
            if (M <= 16) {
                if (N <= 768) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x32_k1280_nz_nt)(
                        rawops_grid(M, N, 16, 32, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N > 4096 && K <= 320) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x448_k320_nz_nt)(
                        rawops_grid(M, N, 16, 448, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N > 2688 && K <= 384) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x224_k384_nz_nt)(
                        rawops_grid(M, N, 16, 224, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N <= 2304) {
                    if (K > 512) {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k1024_nz_nt)(
                            rawops_grid(M, N, 16, 96, cap), st, a_mut, b_mut, c, M, N, K));
                    } else {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nz_nt)(
                            rawops_grid(M, N, 16, 96, cap), st, a_mut, b_mut, c, M, N, K));
                    }
                } else if (K <= 768 && N <= 2688) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k768_1w_nz_nt)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (K <= 768) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k768_nz_nt)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K));
                } else {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x112_k896_nz_nt)(
                        rawops_grid(M, N, 16, 112, cap), st, a_mut, b_mut, c, M, N, K));
                }
            } else if (M <= 48 || (M <= 96 && N <= 768)) {
                if (N <= 768) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x32_k1280_nz_nt)(
                        rawops_grid(M, N, 48, 32, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N > 4096 && K <= 320 && M <= 32) {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x448_k320_nz_nt)(
                        rawops_grid(M, N, 32, 448, cap), st, a_mut, b_mut, c, M, N, K));
                } else if (N > 2688 && K <= 384) {
                    if (M <= 32) {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x224_k384_nz_nt)(
                            rawops_grid(M, N, 32, 224, cap), st, a_mut, b_mut, c, M, N, K));
                    } else {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x224_k384_nz_nt)(
                            rawops_grid(M, N, 48, 224, cap), st, a_mut, b_mut, c, M, N, K));
                    }
                } else if (N <= 2304) {
                    if (M <= 32) {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x96_k768_nz_nt)(
                            rawops_grid(M, N, 32, 96, cap), st, a_mut, b_mut, c, M, N, K));
                    } else {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nz_nt)(
                            rawops_grid(M, N, 48, 96, cap), st, a_mut, b_mut, c, M, N, K));
                    }
                } else if (M <= 32) {
                    if (K <= 768 && N <= 2688) {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x112_k768_1w_nz_nt)(
                            rawops_grid(M, N, 32, 112, cap), st, a_mut, b_mut, c, M, N, K));
                    } else {
                        RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_32x112_k768_nz_nt)(
                            rawops_grid(M, N, 32, 112, cap), st, a_mut, b_mut, c, M, N, K));
                    }
                } else {
                    RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x112_k512_nz_nt)(
                        rawops_grid(M, N, 48, 112, cap), st, a_mut, b_mut, c, M, N, K));
                }
            } else if (use_256) {
                RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nz_nt)(
                    static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K));
            } else {
                RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nz_nt)(
                    static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K));
            }
            return 0;
        }
    }

    if (trans_b != 0) {
        if (M <= 16) {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512)(
                static_cast<uint32_t>(tasks_16 < cap ? tasks_16 : cap), st, a_mut, b_mut, c, M, N, K));
        } else if (M <= 48) {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512)(
                static_cast<uint32_t>(tasks_48 < cap ? tasks_48 : cap), st, a_mut, b_mut, c, M, N, K));
        } else if (use_256) {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256)(
                static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K));
        } else {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256)(
                static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K));
        }
    } else {
        if (M <= 16) {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nt)(
                static_cast<uint32_t>(tasks_16 < cap ? tasks_16 : cap), st, a_mut, b_mut, c, M, N, K));
        } else if (M <= 48) {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nt)(
                static_cast<uint32_t>(tasks_48 < cap ? tasks_48 : cap), st, a_mut, b_mut, c, M, N, K));
        } else if (use_256) {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nt)(
                static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap), st, a_mut, b_mut, c, M, N, K));
        } else {
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nt)(
                static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap), st, a_mut, b_mut, c, M, N, K));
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
    RawopsScratchLease scratch_lease{};
    void* ws_ptr = nullptr;
    if (ws != nullptr) {
        // Explicit caller workspace (caller owns exclusive stream/thread synchronization).
        // Verify capacity against raw byte requirement; fall back to split=2 if permitted.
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
        scratch_lease = rawops_acquire_stream_scratch(plan.ws_bytes, st);
        if (!scratch_lease.ptr) return -1;
        ws_ptr = scratch_lease.ptr;
    }

    int32_t cap = (max_aic > 0) ? max_aic : kDefaultAic;
    void* a_mut = const_cast<void*>(a);
    void* b_mut = const_cast<void*>(b_nz);
    const bool is_b_nt = (flags & RAWOPS_910C_HC_DOWN_FLAG_B_NT) != 0;
    aclError launch_err = ACL_SUCCESS;

    // Preserve exact legacy splitk2_nz_t kernel for strict default path (BN=32, split=2, trans_b=1)
    if (!is_b_nt && plan.bn == 32 && plan.n_splits == 2) {
        if (M <= 16) {
            launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_16x32_k1280_nz_t)(
                static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K));
        } else if (M <= 32) {
            launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_32x32_k1280_nz_t)(
                static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K));
        } else {
            launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk2_48x32_k1280_nz_t)(
                static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K));
        }
        if (launch_err != ACL_SUCCESS) return -1;
        int64_t aiv_cap = static_cast<int64_t>(cap) * 2LL;
        uint32_t aiv_grid = static_cast<uint32_t>(M < aiv_cap ? M : aiv_cap);
        launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk2_hc_down_act)(
            aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low));
        return (launch_err == ACL_SUCCESS) ? 0 : -1;
    }

    if (is_b_nt) {
        if (plan.bn == 48) {
            if (M <= 16) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x48_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else if (M <= 32) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x48_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x48_k1024_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            }
        } else {
            if (M <= 16) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x32_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else if (M <= 32) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x32_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x32_k1280_nz_nt)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            }
        }
    } else {
        if (plan.bn == 48) {
            if (M <= 16) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x48_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else if (M <= 32) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x48_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x48_k1024_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            }
        } else {
            if (M <= 16) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_16x32_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else if (M <= 32) {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_32x32_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            } else {
                launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_splitk_48x32_k1280_nz_t)(
                    static_cast<uint32_t>(plan.grid), st, a_mut, b_mut, ws_ptr, M, N, K, plan.n_splits));
            }
        }
    }
    if (launch_err != ACL_SUCCESS) return -1;

    int64_t aiv_cap = static_cast<int64_t>(cap) * 2LL;
    uint32_t aiv_grid = static_cast<uint32_t>(M < aiv_cap ? M : aiv_cap);
    if (plan.n_splits == 2) {
        launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk2_hc_down_act)(
            aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low));
    } else {
        launch_err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_splitk_hc_down_act)(
            aiv_grid, st, ws_ptr, low_out, inj_out, M, N, hc_low, plan.n_splits));
    }
    return (launch_err == ACL_SUCCESS) ? 0 : -1;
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
    if (aclrtGetCurrentContext(&ctx) != ACL_SUCCESS) return -1;
    auto st = reinterpret_cast<aclrtStream>(stream);

    std::shared_ptr<RawopsScratchEntry> target;
    {
        std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
        for (const auto& e : g_rawops_ws_cache) {
            if (e->dev_id == dev_id && e->ctx == ctx && e->stream == st) {
                target = e;
                break;
            }
        }
    }
    return release_scratch_entry(target);
}

int32_t rawops_910c_release_device_scratch(void) {
    int32_t dev_id = 0;
    if (aclrtGetDevice(&dev_id) != ACL_SUCCESS || dev_id < 0) return -1;
    aclrtContext ctx = nullptr;
    if (aclrtGetCurrentContext(&ctx) != ACL_SUCCESS) return -1;

    std::vector<std::shared_ptr<RawopsScratchEntry>> targets;
    {
        std::lock_guard<std::mutex> lk(g_rawops_ws_mu);
        for (const auto& e : g_rawops_ws_cache) {
            if (e->dev_id == dev_id && e->ctx == ctx) {
                targets.push_back(e);
            }
        }
    }
    int32_t rc = 0;
    for (const auto& entry : targets) {
        if (release_scratch_entry(entry) != 0) {
            rc = -1;
        }
    }
    return rc;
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
    if (has_shared != 0 && (!shared_partial || !shared_gate)) return -1;
    if (T <= 0 || T > 2048 || E_loc <= 0 || E_loc > 128 || top_k <= 0 || top_k > 16) return -1;
    if (H <= 0 || H > 4096 || (H & 255) != 0) return -1;
    if (I <= 0 || I > 1024 || (I & 127) != 0 || ((2 * I) & 255) != 0) return -1;
    if (max_slots < 256 || (max_slots & 7) != 0) return -1;
    if (max_aic < 0) return -1;

    int32_t cap = (max_aic > 0) ? std::min(max_aic, kDefaultAic) : kDefaultAic;
    int64_t n_hits = static_cast<int64_t>(T) * static_cast<int64_t>(top_k);
    int64_t aiv_cores = static_cast<int64_t>(cap) * 2LL;
    uint32_t aic_grid = static_cast<uint32_t>(cap);
    uint32_t aiv_grid = static_cast<uint32_t>(aiv_cores);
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

    // Large-T Prefill Path (T > 128 or T * top_k > 1024): single-pass Cube W8A8 MoE up to T=2048
    if (T > 128 || n_hits > 1024) {
        if (max_slots > 2048 || (max_slots & 7) != 0) return -1;
        int64_t worst_slots = std::min<int64_t>(
            n_hits, static_cast<int64_t>(E_loc) + (n_hits - 1) / 16);
        if (static_cast<int64_t>(max_slots) < worst_slots) return -1;

        const int32_t max_sub = (H <= 2560) ? 8 : 4;
        aclError err = ACL_SUCCESS;

        // Stage 1a (1 AIV): chunked route + MAX_SUB=4/8 group desc + temp slot_tok in c13_i32
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_pf_route)(
            1u, st,
            tids_m, num_act, slot_eid, slot_cnt, tok_map, c13_i32,
            T, e_lo, E_loc, top_k, max_slots, max_sub));
        if (err != ACL_SUCCESS) return -1;

        // Stage 1b (all AIV): per-slot BF16 -> INT8 quant + ZZ burst pack
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_pf_quant_zz)(
            aiv_grid, st,
            x_m, num_act, slot_cnt, c13_i32, slot_xsc, a13_zz,
            H, max_slots));
        if (err != ACL_SUCCESS) return -1;

        // Stage 2 (all AIC): Large-T NT=128 MAX_SUB=8 (H<=2560) / MAX_SUB=4 (H>2560) Cube W8A8 GMM13
        if (max_sub == 8) {
            err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_pf_k256_s8)(
                aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots));
        } else {
            err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_pf_k256_s4)(
                aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots));
        }
        if (err != ACL_SUCCESS) return -1;

        // Stage 3 (all AIV): Dequant + Unclamped SwiGLU + INT8 Quant & a2_zz
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_pf_swiglu_quant_zz)(
            aiv_grid, st,
            num_act, slot_eid, slot_cnt, slot_xsc, w13s_m, c13_i32, a2_zz, a2_sc, I, max_slots));
        if (err != ACL_SUCCESS) return -1;

        // Stage 4 (all AIC): Large-T Cube W8A8 GMM2
        if (max_sub == 8) {
            if ((I & 255) == 0) {
                err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_pf_k256_s8)(
                    aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
            } else {
                err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_pf_k128_s8)(
                    aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
            }
        } else {
            if ((I & 255) == 0) {
                err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_pf_k256_s4)(
                    aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
            } else {
                err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_pf_k128_s4)(
                    aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
            }
        }
        if (err != ACL_SUCCESS) return -1;

        // Stage 5 (all AIV): Direct c2_i32 Dequant + Weighted Reduce + Shared Add
        int32_t tile_h = ((H & 511) == 0) ? 512 : 256;
        int32_t total_htasks = T * (H / tile_h);
        uint32_t k5_grid = static_cast<uint32_t>(
            total_htasks < static_cast<int32_t>(aiv_grid) ? total_htasks : static_cast<int32_t>(aiv_grid));
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_pf_dequant_reduce_shared)(
            k5_grid, st,
            num_act, slot_eid, a2_sc, tok_map, tw_m, w2s_m, c2_i32, shp_m, shg_m, out,
            T, H, top_k, max_slots, has_shared));
        return (err == ACL_SUCCESS) ? 0 : -1;
    }

    // Fast Decode/Verify Path (T <= 128 && T * top_k <= 1024): untouched zero-regression kernels
    // Stage 1 (raw_910c_aiv_moe_route_quant_zz) processes at most MAX_MY_SLOTS=8 slots per AIV.
    // Enforce aiv_grid * 8 >= worst_slots so Stage 1 never drops any routed slot.
    int64_t worst_slots = std::min<int64_t>(
        256, std::min<int64_t>(n_hits, static_cast<int64_t>(E_loc) + (n_hits - 1) / 16));
    if (aiv_cores * 8LL < worst_slots) return -1;

    aclError err = ACL_SUCCESS;
    // Stage 1 (AIV_ONLY, 0 SyncAll): Replicated UB routing + fused per-slot INT8 quant & ZZ pack
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_route_quant_zz)(
        aiv_grid, st,
        x_m, tids_m, num_act, slot_eid, slot_cnt, slot_xsc, tok_map, a13_zz,
        T, H, e_lo, E_loc, top_k, max_slots));
    if (err != ACL_SUCCESS) return -1;

    // Stage 2 (AIC_ONLY, 0 SyncAll): Adaptive NT=64/128 24-core Cube W8A8 GMM13
    if ((H & 255) == 0) {
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k256)(
            aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots));
    } else {
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k128)(
            aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots));
    }
    if (err != ACL_SUCCESS) return -1;

    // Stage 3 (AIV_ONLY, 0 SyncAll): Single-pass Dequant + Unclamped SwiGLU + INT8 Quant & a2_zz
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_swiglu_quant_zz)(
        aiv_grid, st,
        num_act, slot_eid, slot_cnt, slot_xsc, w13s_m, c13_i32, a2_zz, a2_sc, I));
    if (err != ACL_SUCCESS) return -1;

    // Stage 4 (AIC_ONLY, 0 SyncAll): Adaptive NT=64/128 24-core Cube W8A8 GMM2
    if ((I & 255) == 0) {
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k256)(
            aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
    } else {
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w8a8_gmm_k128)(
            aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
    }
    if (err != ACL_SUCCESS) return -1;

    // Stage 5 (AIV_ONLY, 0 SyncAll): Direct c2_i32 Dequant + Weighted Reduce + Shared Add
    int32_t tile_h = (T >= 8 && (H & 511) == 0) ? 512 : 256;
    int32_t total_htasks = T * (H / tile_h);
    uint32_t k5_grid = static_cast<uint32_t>(
        total_htasks < static_cast<int32_t>(aiv_grid) ? total_htasks : static_cast<int32_t>(aiv_grid));
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_dequant_reduce_shared)(
        k5_grid, st,
        num_act, slot_eid, a2_sc, tok_map, tw_m, w2s_m, c2_i32, shp_m, shg_m, out,
        T, H, top_k, has_shared));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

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
    void* stream)
{
    if (!x || !topk_ids || !topk_w || !w13_nz || !w13_sc || !w2_nz || !w2_sc ||
        !num_act || !slot_eid || !slot_cnt || !slot_xsc || !tok_map ||
        !a13_zz || !c13_i32 || !a2_zz || !a2_sc || !c2_i32 || !out) {
        return -1;
    }
    if (has_shared != 0 && (!shared_partial || !shared_gate)) return -1;
    if (T <= 0 || T > 128 || E_loc <= 0 || E_loc > 128 || top_k <= 0 || top_k > 16) return -1;
    if (H <= 0 || H > 5120 || (H & 255) != 0) return -1;
    if (I <= 0 || I > 2560 || (I & 255) != 0) return -1;
    if (scale_planes != 1 && scale_planes != 2) return -1;
    if (max_slots < 256 || max_slots > 1024 || (max_slots & 7) != 0) return -1;
    if (max_aic < 0) return -1;

    int64_t n_hits = static_cast<int64_t>(T) * static_cast<int64_t>(top_k);
    int64_t worst_slots = std::min<int64_t>(
        n_hits, static_cast<int64_t>(E_loc) + (n_hits - 1) / 8);
    if (static_cast<int64_t>(max_slots) < worst_slots) return -1;

    int32_t cap = (max_aic > 0) ? std::min(max_aic, kDefaultAic) : kDefaultAic;
    uint32_t aic_grid = static_cast<uint32_t>(cap);
    uint32_t aiv_grid = static_cast<uint32_t>(cap * 2);
    auto st = reinterpret_cast<aclrtStream>(stream);

    void* x_m    = const_cast<void*>(x);
    void* tids_m = const_cast<void*>(topk_ids);
    void* tw_m   = const_cast<void*>(topk_w);
    void* shp_m  = const_cast<void*>(shared_partial);
    void* shg_m  = const_cast<void*>(shared_gate);
    void* w13_m  = const_cast<void*>(w13_nz);
    void* w13s_m = const_cast<void*>(w13_sc);
    void* w2_m   = const_cast<void*>(w2_nz);
    void* w2s_m  = const_cast<void*>(w2_sc);

    aclError err = ACL_SUCCESS;
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_w4a8_route)(
        1u, st,
        tids_m, num_act, slot_eid, slot_cnt, tok_map, c13_i32,
        T, e_lo, E_loc, top_k, max_slots));
    if (err != ACL_SUCCESS) return -1;

    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_w4a8_quant_zz)(
        aiv_grid, st,
        x_m, num_act, slot_cnt, c13_i32, slot_xsc, a13_zz,
        H, max_slots, scale_planes));
    if (err != ACL_SUCCESS) return -1;

    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w4a8_gmm_k256)(
        aic_grid, st, num_act, slot_eid, a13_zz, w13_m, c13_i32, 2 * I, H, max_slots));
    if (err != ACL_SUCCESS) return -1;

    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_w4a8_swiglu_quant_zz)(
        aiv_grid, st,
        num_act, slot_eid, slot_cnt, slot_xsc, w13s_m, c13_i32, a2_zz, a2_sc,
        I, max_slots, scale_planes, swiglu_limit));
    if (err != ACL_SUCCESS) return -1;

    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_cube_moe_w4a8_gmm_k256)(
        aic_grid, st, num_act, slot_eid, a2_zz, w2_m, c2_i32, H, I, max_slots));
    if (err != ACL_SUCCESS) return -1;

    int32_t total_htasks = T * (H / 256);
    uint32_t k5_grid = static_cast<uint32_t>(
        total_htasks < static_cast<int32_t>(aiv_grid) ? total_htasks : static_cast<int32_t>(aiv_grid));
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_moe_w4a8_dequant_reduce_shared)(
        k5_grid, st,
        num_act, slot_eid, a2_sc, tok_map, tw_m, w2s_m, c2_i32, shp_m, shg_m, out,
        T, H, top_k, max_slots, scale_planes, has_shared));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

// ============================================================================
// Unified Cross-SoC Descriptor C-ABI v5 (<= 2 pointer args, ftlc -fdlopen ready)
// ============================================================================

int32_t rawops_get_info(rawops_info_t* out) {
    if (!out || out->struct_size < sizeof(rawops_info_t)) return -1;
    out->abi_version  = RAWOPS_ABI_VERSION;
    out->soc          = (RAWOPS_BUILD_IS_910B != 0) ? RAWOPS_SOC_ASCEND_910B : RAWOPS_SOC_ASCEND_910C;
    out->aic_cores    = static_cast<uint32_t>(kDefaultAic);
    out->aiv_cores    = static_cast<uint32_t>(kDefaultAiv);
    out->ub_bytes     = 196608;
    out->l1_bytes     = 524288;
    out->l0c_bytes    = 131072;
    out->capabilities = RAWOPS_CAP_PROBE | RAWOPS_CAP_GEMM_BF16 |
                        RAWOPS_CAP_GEMM_NZ | RAWOPS_CAP_HC_DOWN |
                        RAWOPS_CAP_MOE_W8A8 | RAWOPS_CAP_P2P_AR_HC_RMSNORM |
                        RAWOPS_CAP_MOE_W8A8_PREFILL | RAWOPS_CAP_MOE_W4A8;
    out->reserved     = 0;
    std::strncpy(out->soc_name, RAWOPS_BUILD_SOC_NAME, sizeof(out->soc_name) - 1);
    out->soc_name[sizeof(out->soc_name) - 1] = '\0';
    return 0;
}

int32_t rawops_probe(const rawops_probe_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_probe_desc_t)) return -1;
    auto st = reinterpret_cast<aclrtStream>(stream);
    void* src = const_cast<void*>(d->src);
    void* dst = d->dst;
    uint32_t blk = (d->block_dim > 0) ? static_cast<uint32_t>(d->block_dim) : static_cast<uint32_t>(kDefaultAic);

    switch (d->mode) {
        case RAWOPS_PROBE_AIV_NOOP:
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_noop)(blk, st, dst));
            return 0;
        case RAWOPS_PROBE_AIC_NOOP:
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_aic_noop)(blk, st, dst));
            return 0;
        case RAWOPS_PROBE_MIX_NOOP:
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_mix_noop)(blk, st, dst));
            return 0;
        case RAWOPS_PROBE_MIX_SYNCALL:
            // On Ascend 910C (dav-c220), SyncAll inside a MIX kernel without AIC payload
            // faults (507035); real MIX SyncAll cost was separately measured at ~3.5 us/barrier.
            return -3;
        case RAWOPS_PROBE_AIV_HBM_COPY:
            if (!src || !dst || d->bytes == 0) return -2;
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_hbm_copy)(blk, st, src, dst, d->bytes));
            return 0;
        case RAWOPS_PROBE_AIV_HBM_READ:
            if (!src || !dst || d->bytes == 0) return -2;
            RAWOPS_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_910c_aiv_hbm_read)(blk, st, src, dst, d->bytes));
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
    if ((d->flags & ~static_cast<uint32_t>(RAWOPS_HC_DOWN_B_NT)) != 0u) return -1;
    uint32_t ex_flags = (d->flags & RAWOPS_HC_DOWN_B_NT)
        ? RAWOPS_910C_HC_DOWN_FLAG_B_NT
        : RAWOPS_910C_HC_DOWN_FLAG_NONE;
    size_t assumed_v3_bytes = (d->M > 0 && d->N > 0)
        ? (static_cast<size_t>(2) * static_cast<size_t>(d->M) * static_cast<size_t>(d->N) * sizeof(float))
        : 0;
    return rawops_910c_hc_down_act_bf16_ex(
        d->a, d->b_nz_t, d->low_out, d->inj_out, d->ws, assumed_v3_bytes,
        d->M, d->N, d->K, d->hc_low, d->max_aic, ex_flags, stream);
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

int32_t rawops_moe_w4a8(const rawops_moe_w4a8_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_moe_w4a8_desc_t)) return -1;
    if ((d->flags & ~(RAWOPS_MOE_HAS_SHARED | RAWOPS_MOE_W4A8_SCALE_BIAS)) != 0u) return -1;
    int32_t has_shared   = (d->flags & RAWOPS_MOE_HAS_SHARED) ? 1 : 0;
    int32_t scale_planes = (d->flags & RAWOPS_MOE_W4A8_SCALE_BIAS) ? 2 : 1;
    return rawops_910c_moe_w4a8(
        d->x, d->topk_ids, d->topk_w, d->shared_partial, d->shared_gate,
        d->w13_nz, d->w13_sc, d->w2_nz, d->w2_sc,
        d->num_act, d->slot_eid, d->slot_cnt, d->slot_xsc, d->tok_map,
        d->a13_zz, d->c13_i32, d->a2_zz, d->a2_sc, d->c2_i32, d->out,
        d->T, d->H, d->I, d->e_lo, d->E_loc, d->top_k, d->max_slots,
        scale_planes, has_shared, d->swiglu_limit, d->max_aic, stream);
}

int32_t rawops_p2p_ar_hc_rmsnorm(const rawops_p2p_ar_hc_rmsnorm_desc_t* d, void* stream) {
    constexpr int64_t kP2pDataSlotBytes = 8LL * 1024 * 1024;
    if (!d || d->struct_size < sizeof(rawops_p2p_ar_hc_rmsnorm_desc_t)) return -1;
    if (!d->local_in || !d->hyper_io || !d->inj) return -1;
    if (d->T <= 0 || d->T > (INT_MAX / 4) || d->H <= 0 || d->H > 4096 || (d->H & 63) != 0) return -1;
    if (d->world_size <= 0 || d->world_size > 16 || d->rank < 0 || d->rank >= d->world_size) return -1;
    if (d->world_size > 1 && (!d->peer_ptrs || !d->epoch_buf)) return -1;
    int64_t num_elems = static_cast<int64_t>(d->T) * static_cast<int64_t>(d->H);
    if (num_elems > INT_MAX) return -1;
    if (d->world_size > 1 &&
        static_cast<int64_t>(d->world_size) * num_elems * 2LL > kP2pDataSlotBytes) {
        return -1;
    }

    auto st = reinterpret_cast<aclrtStream>(stream);
    void* in_m    = const_cast<void*>(d->local_in);
    void* p_m     = const_cast<void*>(d->peer_ptrs);
    void* ep_m    = d->epoch_buf;
    void* h_m     = d->hyper_io;
    void* inj_m   = const_cast<void*>(d->inj);
    bool do_norm  = ((d->flags & 1u) != 0) && d->next_w && d->next_h_norm;
    void* w_m     = do_norm ? const_cast<void*>(d->next_w) : nullptr;
    void* nh_m    = do_norm ? d->next_h_norm : nullptr;

    aclError err = ACL_SUCCESS;
    if (d->world_size > 1) {
        static int32_t s_max_ch = []() {
            const char* env = std::getenv("RAWOPS_P2P_MAX_CH");
            return env ? std::atoi(env) : 4;
        }();
        int32_t ch = 1;
        if (d->world_size <= 8 && s_max_ch > 1 && (num_elems & 15) == 0) {
            if (num_elems >= 81920 && s_max_ch >= 4) {
                ch = 4;
            } else if (num_elems >= 20480 && s_max_ch >= 2) {
                ch = 2;
            }
        }
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_push_sync)(
            static_cast<uint32_t>(d->world_size * ch), st,
            in_m, p_m, ep_m, d->T, d->H, d->rank, d->world_size));
        if (err != ACL_SUCCESS) return -1;
    }
    int64_t aiv_cap = (d->max_aiv > 0) ? d->max_aiv : kDefaultAiv;
    int64_t tasks = static_cast<int64_t>(d->T) * 4LL;
    uint32_t p2_grid = static_cast<uint32_t>(tasks < aiv_cap ? tasks : aiv_cap);
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_910c_p2p_ar_reduce_hc_rmsnorm)(
        p2_grid, st,
        in_m, p_m, ep_m, h_m, inj_m, w_m, nh_m,
        d->T, d->H, d->rank, d->world_size, d->eps));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

}  // extern "C"
