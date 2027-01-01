// Static SM120 (Blackwell RTX 5090 / RTX 6000D) BF16 GEMM tactic validator & dispatch table.
// Zero PyTorch, zero Python, zero runtime autotuner overhead.
//
// Validates:
//   - SMEM budget (<= 101,376 B opt-in per CTA on SM120)
//   - Tile divisibility & ptxas 13.0+ Warp Split-K edge cases (e.g. BK=256 with K/BK == 2)
//   - Static offline-tuned dispatch policy selecting among:
//       * L2 Decode GEMV (M == 1)
//       * L3 Warp Split-K (single-launch PTX, M <= 32, zero dPartial / zero 2nd launch)
//       * L3 Split-K 16x64 / 64x64 (medium M or non-128-aligned K)
//       * L3 Direct MMA 64x32 / 32x64 / 64x64 / 128x128

#pragma once

#include <cstddef>
#include <cstdint>

namespace rawops::sm120 {

constexpr size_t kMaxOptInSmemBytes = 101376;  // 99 KB opt-in SMEM per CTA on SM120

constexpr size_t align_up(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

constexpr size_t warp_splitk_smem_bytes(int bn, int bm, int bk, int stages) {
    size_t off = align_up(static_cast<size_t>(stages) * bn * bk * 2, 1024);
    off = align_up(off + static_cast<size_t>(stages) * bm * bk * 2, 16);
    size_t partial_stride = static_cast<size_t>((bn * bm) / 32) * 34;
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
};

struct DispatchPlan {
    KernelId kernel = KernelId::L3_MMA_64x64;
    const char* name = "L3 MMA 64x64";
    unsigned int gx = 1;
    unsigned int gy = 1;
    unsigned int gz = 1;
    unsigned int block_x = 128;
    unsigned int smem_bytes = 0;
    int split_k = 1;
    bool needs_reduce = false;
    bool valid = false;
};

constexpr bool validate_warp_splitk(
    int bn, int bm, int bk, int stages, int M, int N, int K)
{
    if (M <= 0 || M > 32 || N <= 0 || K <= 0) return false;
    if ((N % bn) != 0 || (K % bk) != 0) return false;
    int k_tiles = K / bk;
    if (k_tiles <= 0) return false;
    // FlashInfer ptxas 13.0+ guard: avoid 2-tile BK=256 schedule with hinted LDGSTS
    if (bk == 256 && k_tiles == 2) return false;
    if (stages < 2) return false;
    if (warp_splitk_smem_bytes(bn, bm, bk, stages) > kMaxOptInSmemBytes) return false;
    return true;
}

inline DispatchPlan select_sm120_plan(int M, int N, int K, int sm_count = 156) {
    DispatchPlan p{};
    if (M <= 0 || N <= 0 || K <= 0) return p;

    // 1. M == 1..8 decode: single-launch PTX Warp Split-K (zero dPartial, zero 2nd launch)
    //    Falls back to L2 Decode GEMV for M == 1 when K is not 128-aligned.
    if (M <= 8) {
        if ((N >= 4096 || (M <= 6 && M > 1)) && validate_warp_splitk(32, 8, 256, 4, M, N, K)) {
            p.kernel = KernelId::WSK_N32_M8_K256_S4;
            p.name = "WSK 32x8 k256 s4";
            p.gx = static_cast<unsigned int>(N / 32);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 224;
            p.smem_bytes = static_cast<unsigned int>(warp_splitk_smem_bytes(32, 8, 256, 4));
            p.valid = true;
            return p;
        }
        if (validate_warp_splitk(16, 8, 256, 6, M, N, K)) {
            p.kernel = KernelId::WSK_N16_M8_K256_S6;
            p.name = "WSK 16x8 k256 s6";
            p.gx = static_cast<unsigned int>(N / 16);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 224;
            p.smem_bytes = static_cast<unsigned int>(warp_splitk_smem_bytes(16, 8, 256, 6));
            p.valid = true;
            return p;
        }
        if (validate_warp_splitk(16, 8, 128, 5, M, N, K)) {
            p.kernel = KernelId::WSK_N16_M8_K128_S5;
            p.name = "WSK 16x8 k128 s5";
            p.gx = static_cast<unsigned int>(N / 16);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 224;
            p.smem_bytes = static_cast<unsigned int>(warp_splitk_smem_bytes(16, 8, 128, 5));
            p.valid = true;
            return p;
        }
        if (M == 1 && (K & 7) == 0 && N >= 256) {
            p.kernel = KernelId::L2_GEMV_M1;
            p.name = "L2 Decode GEMV (M1)";
            p.gx = static_cast<unsigned int>(N);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 128;
            p.smem_bytes = 0;
            p.valid = true;
            return p;
        }
    } else if (M <= 16) {
        if (validate_warp_splitk(16, 16, 256, 5, M, N, K)) {
            p.kernel = KernelId::WSK_N16_M16_K256_S5;
            p.name = "WSK 16x16 k256 s5";
            p.gx = static_cast<unsigned int>(N / 16);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 256;
            p.smem_bytes = static_cast<unsigned int>(warp_splitk_smem_bytes(16, 16, 256, 5));
            p.valid = true;
            return p;
        }
        if (validate_warp_splitk(16, 16, 128, 4, M, N, K)) {
            p.kernel = KernelId::WSK_N16_M16_K128_S4;
            p.name = "WSK 16x16 k128 s4";
            p.gx = static_cast<unsigned int>(N / 16);
            p.gy = 1;
            p.gz = 1;
            p.block_x = 256;
            p.smem_bytes = static_cast<unsigned int>(warp_splitk_smem_bytes(16, 16, 128, 4));
            p.valid = true;
            return p;
        }
    }

    // 2. Fallback for tiny M <= 16 when K is not 128-aligned
    if (M <= 16) {
        int gx = (N + 63) / 64;
        int gy = (M + 15) / 16;
        int sk = (K >= 2048) ? 16 : (K >= 1024 ? 8 : 4);
        p.kernel = KernelId::L3_SPLITK_16x64;
        p.name = "L3 SplitK 16x64";
        p.gx = static_cast<unsigned int>(gx);
        p.gy = static_cast<unsigned int>(gy);
        p.gz = static_cast<unsigned int>(sk);
        p.block_x = 128;
        p.smem_bytes = 3 * (16 * 64 + 64 * 64) * 2;
        p.split_k = sk;
        p.needs_reduce = true;
        p.valid = true;
        return p;
    }

    // 3. Medium M (17..256): 64x64 Split-K saturating 1- or 2-CTA/SM waves (48 KB SMEM -> 2 CTAs/SM)
    //    Empirical SM120 sweep:
    //      - M=32..48, N=2048 (32 tiles): split_k=5 (160 CTAs -> 1 wave, reads weights 1x, 102.9% of Lt)
    //      - M=192,    N=2048 (96 tiles): split_k=3 (288 CTAs -> 2 CTAs/SM wave, no tail, 105-107% of Lt)
    //      - M=192,    N=4096 (192 tiles): 192 CTAs is a 1.23x tail wave on 156 SMs; split_k=3 -> 576 CTAs (~2 waves)
    int tiles_64x64 = ((M + 63) / 64) * ((N + 63) / 64);
    if (M <= 256 && tiles_64x64 < (3 * sm_count) / 2) {
        int max_sk = (K / 64) / 8;
        if (max_sk < 1) max_sk = 1;
        int target_sk = 1;
        if (tiles_64x64 * 3 <= sm_count) {
            target_sk = (sm_count + tiles_64x64 - 1) / tiles_64x64;
        } else if (tiles_64x64 < sm_count) {
            // Fill the 2-CTA/SM resident wave cleanly without creating a 3rd tail wave
            target_sk = (2 * sm_count) / tiles_64x64;
            if (target_sk < 2) target_sk = 2;
        } else {
            // Tail wave (sm_count <= tiles < 1.5*sm_count): split_k=3 fills ~2 full 2-CTA/SM waves
            target_sk = 3;
        }
        if (target_sk > max_sk) target_sk = max_sk;
        if (target_sk > 8) target_sk = 8;
        if (target_sk >= 2) {
            p.kernel = KernelId::L3_SPLITK_64x64;
            p.name = "L3 SplitK 64x64";
            p.gx = static_cast<unsigned int>((N + 63) / 64);
            p.gy = static_cast<unsigned int>((M + 63) / 64);
            p.gz = static_cast<unsigned int>(target_sk);
            p.block_x = 128;
            p.smem_bytes = 3 * (64 * 64 + 64 * 64) * 2;
            p.split_k = target_sk;
            p.needs_reduce = true;
            p.valid = true;
            return p;
        }
    }

    // 5. Large M (>= 512): 128x128 if enough CTAs to saturate SMs, else 64x64
    int tiles_128 = ((M + 127) / 128) * ((N + 127) / 128);
    if (M >= 512 && tiles_128 >= sm_count / 2) {
        p.kernel = KernelId::L3_MMA_128x128;
        p.name = "L3 MMA 128x128";
        p.gx = static_cast<unsigned int>((N + 127) / 128);
        p.gy = static_cast<unsigned int>((M + 127) / 128);
        p.gz = 1;
        p.block_x = 256;
        p.smem_bytes = 3 * (128 * 64 + 128 * 64) * 2;
        p.valid = true;
        return p;
    }

    p.kernel = KernelId::L3_MMA_64x64;
    p.name = "L3 MMA 64x64";
    p.gx = static_cast<unsigned int>((N + 63) / 64);
    p.gy = static_cast<unsigned int>((M + 63) / 64);
    p.gz = 1;
    p.block_x = 128;
    p.smem_bytes = 3 * (64 * 64 + 64 * 64) * 2;
    p.valid = true;
    return p;
}

}  // namespace rawops::sm120
