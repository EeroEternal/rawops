// Static SM120 (Blackwell RTX 5090 / RTX 6000D) BF16 GEMM tactic validator & dispatch table.
// Zero PyTorch, zero Python, zero runtime autotuner overhead.
//
// Preconditions enforced by select_sm120_plan():
//   - M > 0, N > 0, K > 0, sm_count > 0
//   - (N % 2) == 0 : MMA / Split-K epilogues write packed bf16x2 / float2 row pairs
//   - (K % 8) == 0 : cp.async 16-byte loads require 8-bf16 K alignment
//   - int64_t(M) * int64_t(N) <= INT32_MAX (and partial grid/index bounds do not overflow int32)
//   - Device pointer alignment required by caller:
//       * A, B     : 16-byte aligned (for 16B cp.async / uint4 loads)
//       * C        : 4-byte aligned (for packed bf16x2 stores)
//       * partial  : 8-byte aligned (for float2 Split-K partial stores/loads)

#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>

namespace rawops::sm120 {

constexpr size_t kMaxOptInSmemBytes = 101376;  // 99 KB opt-in SMEM per CTA on SM120

constexpr size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

constexpr size_t warp_splitk_smem_bytes(int bn, int bm, int bk, int stages) {
    if (bn <= 0 || bm <= 0 || bk <= 0 || stages <= 0) return kMaxOptInSmemBytes + 1;
    size_t off = align_up(static_cast<size_t>(stages) * static_cast<size_t>(bn) * static_cast<size_t>(bk) * 2, 1024);
    off = align_up(off + static_cast<size_t>(stages) * static_cast<size_t>(bm) * static_cast<size_t>(bk) * 2, 16);
    size_t partial_stride = (static_cast<size_t>(bn) * static_cast<size_t>(bm) / 32) * 34;
    off = align_up(off + 4 * partial_stride * 4, 8);
    off = align_up(off + static_cast<size_t>(stages) * 8, 8);
    return off + static_cast<size_t>(stages) * 8;
}

enum class KernelId : uint8_t {
    L2_GEMV_M1 = 0,
    WSK_N16_M8_K256_S6,
    WSK_N16_M8_K128_S5,
    WSK_N16_M16_K256_S5,
    WSK_N16_M16_K128_S4,
    WSK_N16_M32_K128_S5,
    WSK_N32_M8_K256_S4,
    L3_SPLITK_16x64,
    L3_SPLITK_64x64,
    L3_MMA_64x32,
    L3_MMA_32x64,
    L3_MMA_64x64,
    L3_MMA_128x128,
    L3_TMA_128x128,
};

struct WarpSplitKTacticSpec {
    const char* name;
    int bn;
    int bm;
    int bk;
    int stages;
    unsigned int block_x;
    KernelId id;
    uint8_t _pad[3];
};

// Exact set of Warp Split-K kernels instantiated in src/gemm_kernels.cu.
constexpr WarpSplitKTacticSpec kInstantiatedWarpSplitKTactics[] = {
    {"WSK 16x8 k256 s6",  16,  8, 256, 6, 224, KernelId::WSK_N16_M8_K256_S6,  {}},
    {"WSK 16x8 k128 s5",  16,  8, 128, 5, 224, KernelId::WSK_N16_M8_K128_S5,  {}},
    {"WSK 16x16 k256 s5", 16, 16, 256, 5, 256, KernelId::WSK_N16_M16_K256_S5, {}},
    {"WSK 16x16 k128 s4", 16, 16, 128, 4, 256, KernelId::WSK_N16_M16_K128_S4, {}},
    {"WSK 16x32 k128 s5", 16, 32, 128, 5, 256, KernelId::WSK_N16_M32_K128_S5, {}},
    {"WSK 32x8 k256 s4",  32,  8, 256, 4, 224, KernelId::WSK_N32_M8_K256_S4,  {}},
};

constexpr bool is_instantiated_warp_splitk_tactic(int bn, int bm, int bk, int stages) {
    for (const auto& t : kInstantiatedWarpSplitKTactics) {
        if (t.bn == bn && t.bm == bm && t.bk == bk && t.stages == stages) {
            return true;
        }
    }
    return false;
}

struct DispatchPlan {
    const char* name = "L3 MMA 64x64";
    unsigned int gx = 1;
    unsigned int gy = 1;
    unsigned int gz = 1;
    unsigned int block_x = 128;
    unsigned int smem_bytes = 0;
    int split_k = 1;
    KernelId kernel = KernelId::L3_MMA_64x64;
    bool needs_reduce = false;
    bool uses_tma = false;
    bool valid = false;
    uint8_t _pad[4] = {};
};

constexpr bool validate_warp_splitk(
    int bn, int bm, int bk, int stages, int M, int N, int K)
{
    if (bn <= 0 || bm <= 0 || bk <= 0 || stages < 2) return false;
    if (!is_instantiated_warp_splitk_tactic(bn, bm, bk, stages)) return false;
    if (M <= 0 || M > bm || M > 32 || N <= 0 || K <= 0) return false;
    if ((N % bn) != 0 || (K % bk) != 0) return false;
    int k_tiles = K / bk;
    if (k_tiles <= 0) return false;
    // FlashInfer ptxas 13.0+ guard: avoid 2-tile BK=256 schedule with hinted LDGSTS
    if (bk == 256 && k_tiles == 2) return false;
    if (warp_splitk_smem_bytes(bn, bm, bk, stages) > kMaxOptInSmemBytes) return false;
    return true;
}

inline DispatchPlan select_sm120_plan(int M, int N, int K, int sm_count = 156, bool use_tma = false) {
    DispatchPlan p{};
    if (M <= 0 || N <= 0 || K <= 0 || sm_count <= 0) return p;
    if (K > INT_MAX - 64 || M > INT_MAX - 128 || N > INT_MAX - 128) return p;
    // Require even N (packed bf16x2 / float2 row writes) and K % 8 == 0 (16B cp.async / uint4)
    if ((N & 1) != 0 || (K & 7) != 0) return p;
    // Guard against signed 32-bit overflow in elems = M * N and grid dimensions
    const int64_t m64 = static_cast<int64_t>(M);
    const int64_t n64 = static_cast<int64_t>(N);
    if (m64 > INT_MAX / n64) return p;

    auto finalize = [](DispatchPlan out) -> DispatchPlan {
        if (out.gx == 0 || out.gy == 0 || out.gy > 65535u || out.gz == 0 || out.gz > 65535u) {
            out.valid = false;
        }
        return out;
    };

    auto make_wsk = [&](const WarpSplitKTacticSpec& t) -> DispatchPlan {
        DispatchPlan out{};
        out.kernel = t.id;
        out.name = t.name;
        out.gx = static_cast<unsigned int>(N / t.bn);
        out.gy = 1;
        out.gz = 1;
        out.block_x = t.block_x;
        out.smem_bytes = static_cast<unsigned int>(warp_splitk_smem_bytes(t.bn, t.bm, t.bk, t.stages));
        out.split_k = 1;
        out.needs_reduce = false;
        out.valid = true;
        return finalize(out);
    };

    // 1. M == 1..8 decode: single-launch PTX Warp Split-K (zero dPartial, zero 2nd launch)
    //    Use BN=32 only when N >= 4096 so N=2048 keeps 128 CTAs (18.43 us / 111.1% on RTX 5090).
    //    Falls back to L2 Decode GEMV for M == 1 when K is not 128-aligned.
    if (M <= 8) {
        if (N >= 4096 && validate_warp_splitk(32, 8, 256, 4, M, N, K)) {
            return make_wsk(kInstantiatedWarpSplitKTactics[5]);
        }
        if (validate_warp_splitk(16, 8, 256, 6, M, N, K)) {
            return make_wsk(kInstantiatedWarpSplitKTactics[0]);
        }
        if (validate_warp_splitk(16, 8, 128, 5, M, N, K)) {
            return make_wsk(kInstantiatedWarpSplitKTactics[1]);
        }
        if (M == 1 && N >= 256) {
            p.kernel = KernelId::L2_GEMV_M1;
            p.name = "L2 Decode GEMV (M1)";
            p.gx = static_cast<unsigned int>(N);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 128;
            p.smem_bytes = 0;
            p.valid = true;
            return finalize(p);
        }
    } else if (M <= 16) {
        if (validate_warp_splitk(16, 16, 256, 5, M, N, K)) {
            return make_wsk(kInstantiatedWarpSplitKTactics[2]);
        }
        if (validate_warp_splitk(16, 16, 128, 4, M, N, K)) {
            return make_wsk(kInstantiatedWarpSplitKTactics[3]);
        }
    }

    // 2. Fallback for tiny M <= 16 when K is not 128-aligned or N is not 16-aligned
    if (M <= 16) {
        int64_t gx64 = (n64 + 63) / 64;
        int64_t gy64 = (m64 + 15) / 16;
        int64_t k_tiles64 = (static_cast<int64_t>(K) + 63) / 64;
        int sk = (K >= 2048) ? 16 : (K >= 1024 ? 8 : 4);
        if (sk > k_tiles64) sk = static_cast<int>(k_tiles64 > 0 ? k_tiles64 : 1);
        p.kernel = KernelId::L3_SPLITK_16x64;
        p.name = "L3 SplitK 16x64";
        p.gx = static_cast<unsigned int>(gx64);
        p.gy = static_cast<unsigned int>(gy64);
        p.gz = static_cast<unsigned int>(sk);
        p.block_x = 128;
        p.smem_bytes = 3 * (16 * 64 + 64 * 64) * 2;
        p.split_k = sk;
        p.needs_reduce = true;
        p.valid = true;
        return finalize(p);
    }

    // 3. Medium M (17..256): 64x64 Split-K saturating 1- or 2-CTA/SM waves (48 KB SMEM -> 2 CTAs/SM)
    int64_t tiles_m64 = (m64 + 63) / 64;
    int64_t tiles_n64 = (n64 + 63) / 64;
    int64_t tiles_64x64 = tiles_m64 * tiles_n64;
    int64_t sm64 = static_cast<int64_t>(sm_count);
    if (M <= 256 && tiles_64x64 < (3 * sm64) / 2) {
        int64_t max_sk = (static_cast<int64_t>(K) / 64) / 8;
        if (max_sk < 1) max_sk = 1;
        int64_t target_sk = 1;
        if (tiles_64x64 * 3 <= sm64) {
            // Avoid spilling a thin tail wave on 170-SM RTX 5090 (e.g. 32*6=192 > 170);
            // only round up to ceil when floor leaves >= 75% of a tile idle (e.g. 156%32=28 on 6000D).
            int64_t fl = sm64 / tiles_64x64;
            int64_t rem = sm64 % tiles_64x64;
            target_sk = (rem * 4 >= tiles_64x64 * 3) ? (fl + 1) : fl;
            if (target_sk < 2) target_sk = 2;
        } else if (tiles_64x64 < sm64) {
            target_sk = (2 * sm64) / tiles_64x64;
            if (target_sk < 2) target_sk = 2;
        } else {
            target_sk = 3;
        }
        if (target_sk > max_sk) target_sk = max_sk;
        if (target_sk > 8) target_sk = 8;
        if (target_sk >= 2) {
            p.kernel = KernelId::L3_SPLITK_64x64;
            p.name = "L3 SplitK 64x64";
            p.gx = static_cast<unsigned int>(tiles_n64);
            p.gy = static_cast<unsigned int>(tiles_m64);
            p.gz = static_cast<unsigned int>(target_sk);
            p.block_x = 128;
            p.smem_bytes = 3 * (64 * 64 + 64 * 64) * 2;
            p.split_k = static_cast<int>(target_sk);
            p.needs_reduce = true;
            p.valid = true;
            return finalize(p);
        }
    }

    // 4. Large M (>= 512): persistent TMA 128x128 (when enabled) or cp.async 128x128
    int64_t tiles_m128 = (m64 + 127) / 128;
    int64_t tiles_n128 = (n64 + 127) / 128;
    int64_t tiles_128 = tiles_m128 * tiles_n128;
    if (M >= 512 && tiles_128 >= sm64 / 2) {
        if (use_tma && (K % 64) == 0) {
            p.kernel = KernelId::L3_TMA_128x128;
            p.name = "L3 TMA 128x128";
            p.gx = static_cast<unsigned int>(tiles_128);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 288;
            p.smem_bytes = 3 * (128 * 64 + 128 * 64) * 2 + 48;
            p.uses_tma = true;
            p.valid = true;
            return finalize(p);
        }
        p.kernel = KernelId::L3_MMA_128x128;
        p.name = "L3 MMA 128x128";
        p.gx = static_cast<unsigned int>(tiles_n128);
        p.gy = static_cast<unsigned int>(tiles_m128);
        p.gz = 1;
        p.block_x = 256;
        p.smem_bytes = 3 * (128 * 64 + 128 * 64) * 2;
        p.valid = true;
        return finalize(p);
    }

    p.kernel = KernelId::L3_MMA_64x64;
    p.name = "L3 MMA 64x64";
    p.gx = static_cast<unsigned int>(tiles_n64);
    p.gy = static_cast<unsigned int>(tiles_m64);
    p.gz = 1;
    p.block_x = 128;
    p.smem_bytes = 3 * (64 * 64 + 64 * 64) * 2;
    p.valid = true;
    return finalize(p);
}

// ============================================================================
// OCP MXFP8 (E4M3FN + block-32 UE8M0) Static Dispatch
// ============================================================================
constexpr size_t mxfp8_wsk_smem_bytes(int bn, int bm, int bk, int stages) {
    if (bn <= 0 || bm <= 0 || bk <= 0 || stages <= 0) return kMaxOptInSmemBytes + 1;
    size_t off = align_up(static_cast<size_t>(stages) * static_cast<size_t>(bn) * static_cast<size_t>(bk), 1024);
    off = align_up(off + static_cast<size_t>(stages) * static_cast<size_t>(bm) * static_cast<size_t>(bk), 16);
    size_t partial_stride = (static_cast<size_t>(bn) * static_cast<size_t>(bm) / 32) * 34;
    off = align_up(off + 4 * partial_stride * 4, 8);
    off = align_up(off + static_cast<size_t>(stages) * 8, 8);
    return off + static_cast<size_t>(stages) * 8;
}

enum class Mxfp8KernelId : uint8_t {
    WSK_N16_M8_K256_S6 = 0,
    WSK_N16_M16_K256_S6,
    WSK_N16_M32_K256_S5,
    WSK_N32_M8_K256_S5,
    SPLITK_64x64_K128,
    TMA_128x128_K128,
};

struct Mxfp8DispatchPlan {
    const char* name = "MXFP8 TMA 128x128";
    unsigned int gx = 1;
    unsigned int gy = 1;
    unsigned int gz = 1;
    unsigned int block_x = 288;
    unsigned int smem_bytes = 0;
    int split_k = 1;
    Mxfp8KernelId kernel = Mxfp8KernelId::TMA_128x128_K128;
    bool needs_reduce = false;
    bool uses_tma = false;
    bool valid = false;
    uint8_t _pad[4] = {};
};

inline Mxfp8DispatchPlan select_sm120_mxfp8_plan(
    int M, int N, int K, int sm_count = 156, bool use_tma = true)
{
    Mxfp8DispatchPlan p{};
    if (M <= 0 || N <= 0 || K <= 0 || sm_count <= 0) return p;
    if (K > INT_MAX - 256 || M > INT_MAX - 128 || N > INT_MAX - 128) return p;
    if ((N & 15) != 0 || (K & 127) != 0) return p;
    const int64_t m64 = static_cast<int64_t>(M);
    const int64_t n64 = static_cast<int64_t>(N);
    if (m64 > INT_MAX / n64) return p;

    auto finalize = [](Mxfp8DispatchPlan out) -> Mxfp8DispatchPlan {
        if (out.gx == 0 || out.gy == 0 || out.gy > 65535u || out.gz == 0 || out.gz > 65535u) {
            out.valid = false;
        }
        return out;
    };

    auto can_wsk = [&](int bn, int bm, int stages) -> bool {
        if (M > bm || (N % bn) != 0 || (K % 256) != 0) return false;
        int k_tiles = K / 256;
        if (k_tiles <= 0 || k_tiles == 2) return false;
        return mxfp8_wsk_smem_bytes(bn, bm, 256, stages) <= kMaxOptInSmemBytes;
    };

    auto make_wsk = [&](const char* nm, Mxfp8KernelId id, int bn, int bm, int stages, unsigned int bx) {
        Mxfp8DispatchPlan out{};
        out.name = nm;
        out.kernel = id;
        out.gx = static_cast<unsigned int>(N / bn);
        out.gy = 1;
        out.gz = 1;
        out.block_x = bx;
        out.smem_bytes = static_cast<unsigned int>(mxfp8_wsk_smem_bytes(bn, bm, 256, stages));
        out.split_k = 1;
        out.needs_reduce = false;
        out.uses_tma = false;
        out.valid = true;
        return finalize(out);
    };

    // 1. Decode M <= 32: single-launch MXFP8 PTX Warp Split-K (zero dPartial)
    if (M <= 8) {
        if (N >= 4096 && can_wsk(32, 8, 5)) {
            return make_wsk("MXFP8 WSK 32x8 k256 s5", Mxfp8KernelId::WSK_N32_M8_K256_S5, 32, 8, 5, 224);
        }
        if (can_wsk(16, 8, 6)) {
            return make_wsk("MXFP8 WSK 16x8 k256 s6", Mxfp8KernelId::WSK_N16_M8_K256_S6, 16, 8, 6, 224);
        }
    } else if (M <= 16) {
        if (can_wsk(16, 16, 6)) {
            return make_wsk("MXFP8 WSK 16x16 k256 s6", Mxfp8KernelId::WSK_N16_M16_K256_S6, 16, 16, 6, 256);
        }
    } else if (M <= 32) {
        if (can_wsk(16, 32, 5)) {
            return make_wsk("MXFP8 WSK 16x32 k256 s5", Mxfp8KernelId::WSK_N16_M32_K256_S5, 16, 32, 5, 256);
        }
    }

    int64_t tiles_m64 = (m64 + 63) / 64;
    int64_t tiles_n64 = (n64 + 63) / 64;
    int64_t tiles_64 = tiles_m64 * tiles_n64;
    int64_t tiles_m128 = (m64 + 127) / 128;
    int64_t tiles_n128 = (n64 + 127) / 128;
    int64_t tiles_128 = tiles_m128 * tiles_n128;
    int64_t sm64 = static_cast<int64_t>(sm_count);

    // 2. Large M (>= 512) with TMA enabled: L2-swizzled TMA 128x128x128
    if (use_tma && M >= 512 && tiles_128 >= 32) {
        p.kernel = Mxfp8KernelId::TMA_128x128_K128;
        p.name = "MXFP8 TMA 128x128 k128";
        p.gx = static_cast<unsigned int>(tiles_128);
        p.gy = 1;
        p.gz = 1;
        p.block_x = 288;
        p.smem_bytes = 3 * (128 * 128 + 128 * 128) + 48;
        p.split_k = 1;
        p.needs_reduce = false;
        p.uses_tma = true;
        p.valid = true;
        return finalize(p);
    }

    // 3. Medium/fallback: 64x64x128 Split-K (48 KB SMEM -> 2 CTAs/SM)
    int64_t k_tiles128 = static_cast<int64_t>(K) / 128;
    int64_t max_sk = k_tiles128 / 4;
    if (max_sk < 1) max_sk = 1;
    int64_t target_sk = 1;
    if (tiles_64 < sm64) {
        int64_t fl = (2 * sm64) / tiles_64;
        target_sk = (fl < 1) ? 1 : fl;
    } else if (tiles_64 < (3 * sm64) / 2) {
        target_sk = 2;
    }
    if (target_sk > max_sk) target_sk = max_sk;
    if (target_sk > 8) target_sk = 8;
    if (target_sk < 1) target_sk = 1;

    p.kernel = Mxfp8KernelId::SPLITK_64x64_K128;
    p.name = "MXFP8 SplitK 64x64 k128";
    p.gx = static_cast<unsigned int>(tiles_n64);
    p.gy = static_cast<unsigned int>(tiles_m64);
    p.gz = static_cast<unsigned int>(target_sk);
    p.block_x = 128;
    p.smem_bytes = 3 * (64 * 128 + 64 * 128);
    p.split_k = static_cast<int>(target_sk);
    p.needs_reduce = true;
    p.uses_tma = false;
    p.valid = true;
    return finalize(p);
}

}  // namespace rawops::sm120
