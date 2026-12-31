// RAW Low-Level Ascend 910C (dav-c220 / Ascend910_9392) Cube BF16 GEMM
// ZERO AscendC::Matmul high-level API — direct 4-stage asynchronous hardware pipeline:
//   Stage 1 (MTE2)   : DataCopy Nd2NzParams (GM -> L1)    with 2-deep A1/B1 ping-pong
//   Stage 2 (MTE1)   : LoadData2DParams     (L1 -> L0A/B) with 2-deep A2/B2 ping-pong
//   Stage 3 (CUBE M) : Mmad                 (L0A x L0B -> L0C FP32)
//   Stage 4 (FIXPIPE): Fixpipe CFG_ROW_MAJOR + F322BF16 (L0C -> GM) with optional 2-deep L0C
//
// Supports BOTH weight layouts:
//   TRANS_B = true  : B stored row-major [N, K] -> C = A @ B^T
//   TRANS_B = false : B stored row-major [K, N] -> C = A @ B
// Assumes N and K are multiples of 16.

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"

namespace {

__aicore__ inline void raw_swizzle_tile(
    int32_t tid,
    int32_t m_tiles,
    int32_t n_tiles,
    int32_t group_m,
    int32_t& mt,
    int32_t& nt)
{
    int32_t group_size = group_m * n_tiles;
    int32_t group_id = tid / group_size;
    int32_t first_m = group_id * group_m;
    int32_t gm = m_tiles - first_m;
    if (gm > group_m) gm = group_m;
    int32_t in_group = tid % group_size;
    mt = first_m + (in_group % gm);
    nt = in_group / gm;
}

template <int32_t BM, int32_t BN, int32_t BK_L1, bool TRANS_B, bool B_IS_NZ>
__aicore__ inline void raw_enqueue_l1_k(
    AscendC::TQue<AscendC::QuePosition::A1, 2>& inQA1,
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQB1,
    const AscendC::GlobalTensor<bfloat16_t>& aG,
    const AscendC::GlobalTensor<bfloat16_t>& bG,
    int32_t N,
    int32_t K,
    int32_t m0,
    int32_t cur_m,
    int32_t n0,
    int32_t cur_n,
    int32_t kt)
{
    int32_t k0 = kt * BK_L1;
    int32_t cur_k = (K - k0 > BK_L1) ? BK_L1 : (K - k0);

    auto aL1 = inQA1.AllocTensor<bfloat16_t>();
    AscendC::Nd2NzParams pA;
    pA.ndNum = 1;
    pA.nValue = static_cast<uint16_t>(cur_m);
    pA.dValue = static_cast<uint16_t>(cur_k);
    pA.srcNdMatrixStride = 0;
    pA.srcDValue = static_cast<uint16_t>(K);
    pA.dstNzC0Stride = static_cast<uint16_t>(BM);
    pA.dstNzNStride = 1;
    pA.dstNzMatrixStride = 0;
    AscendC::DataCopy(aL1, aG[static_cast<int64_t>(m0) * K + k0], pA);
    inQA1.EnQue(aL1);

    auto bL1 = inQB1.AllocTensor<bfloat16_t>();
    if constexpr (B_IS_NZ) {
        // Direct GM FRACTAL_NZ -> L1 FRACTAL_NZ burst copy (zero ND2NZ conversion!)
        int32_t n_blks = N >> 4;
        int32_t k_blks = K >> 4;
        int32_t n0_blk = n0 >> 4;
        int32_t k0_blk = k0 >> 4;
        int32_t cur_n_blks = cur_n >> 4;
        int32_t cur_k_blks = cur_k >> 4;
        AscendC::DataCopyParams cp;
        if constexpr (TRANS_B) {
            // Logical [N, K] in FRACTAL_NZ -> physical [K/16, N/16, 16, 16]
            constexpr int32_t BN_BLKS = BN >> 4;
            cp.blockCount = static_cast<uint16_t>(cur_k_blks);
            cp.blockLen = static_cast<uint16_t>(cur_n_blks * 16);
            cp.srcStride = static_cast<uint16_t>((n_blks - cur_n_blks) * 16);
            cp.dstStride = static_cast<uint16_t>((BN_BLKS - cur_n_blks) * 16);
            int64_t gm_off = (static_cast<int64_t>(k0_blk) * n_blks + n0_blk) * 256;
            AscendC::DataCopy(bL1, bG[gm_off], cp);
        } else {
            // Logical [K, N] in FRACTAL_NZ -> physical [N/16, K/16, 16, 16]
            constexpr int32_t KL1_BLKS = BK_L1 >> 4;
            cp.blockCount = static_cast<uint16_t>(cur_n_blks);
            cp.blockLen = static_cast<uint16_t>(cur_k_blks * 16);
            cp.srcStride = static_cast<uint16_t>((k_blks - cur_k_blks) * 16);
            cp.dstStride = static_cast<uint16_t>((KL1_BLKS - cur_k_blks) * 16);
            int64_t gm_off = (static_cast<int64_t>(n0_blk) * k_blks + k0_blk) * 256;
            AscendC::DataCopy(bL1, bG[gm_off], cp);
        }
    } else {
        AscendC::Nd2NzParams pB;
        pB.ndNum = 1;
        pB.srcNdMatrixStride = 0;
        pB.dstNzNStride = 1;
        pB.dstNzMatrixStride = 0;
        if constexpr (TRANS_B) {
            pB.nValue = static_cast<uint16_t>(cur_n);
            pB.dValue = static_cast<uint16_t>(cur_k);
            pB.srcDValue = static_cast<uint16_t>(K);
            pB.dstNzC0Stride = static_cast<uint16_t>(BN);
            AscendC::DataCopy(bL1, bG[static_cast<int64_t>(n0) * K + k0], pB);
        } else {
            pB.nValue = static_cast<uint16_t>(cur_k);
            pB.dValue = static_cast<uint16_t>(cur_n);
            pB.srcDValue = static_cast<uint16_t>(N);
            pB.dstNzC0Stride = static_cast<uint16_t>(BK_L1);
            AscendC::DataCopy(bL1, bG[static_cast<int64_t>(k0) * N + n0], pB);
        }
    }
    inQB1.EnQue(bL1);
}

template <int32_t BM, int32_t L0C_DEPTH>
__aicore__ inline void raw_drain_fixpipe(
    AscendC::TQue<AscendC::QuePosition::CO1, L0C_DEPTH>& outQCO1,
    const AscendC::GlobalTensor<bfloat16_t>& cG,
    int32_t N,
    int32_t m0,
    int32_t n0,
    int32_t cur_m,
    int32_t cur_n)
{
    auto l0cOut = outQCO1.template DeQue<float>();
    AscendC::FixpipeParamsV220 fp;
    fp.nSize = static_cast<uint16_t>(cur_n);
    fp.mSize = static_cast<uint16_t>(cur_m);
    fp.srcStride = static_cast<uint16_t>(BM);
    fp.dstStride = static_cast<uint32_t>(N);
    fp.quantPre = QuantMode_t::F322BF16;
    fp.ndNum = 1;
    fp.srcNdStride = 0;
    fp.dstNdStride = 0;
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(
        cG[static_cast<int64_t>(m0) * N + n0], l0cOut, fp);
    outQCO1.FreeTensor(l0cOut);
}

template <int32_t BM, int32_t BN, int32_t BK_L1, int32_t BK_L0, int32_t L0C_DEPTH, int32_t GROUP_M, bool TRANS_B, bool B_IS_NZ = false>
__aicore__ inline void run_raw_cube_gemm(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t M,
    int32_t N,
    int32_t K)
{
    static_assert(BM % 16 == 0 && BN % 16 == 0);
    static_assert(BK_L1 % BK_L0 == 0 && BK_L0 % 16 == 0);
    constexpr int32_t BM_BLKS = BM / 16;
    constexpr int32_t BN_BLKS = BN / 16;
    constexpr int32_t KL1_BLKS = BK_L1 / 16;
    constexpr int32_t KL0_BLKS = BK_L0 / 16;

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    int32_t m_tiles = (M + BM - 1) / BM;
    int32_t n_tiles = (N + BN - 1) / BN;
    int32_t total_tasks = m_tiles * n_tiles;
    if (bid >= total_tasks) return;

    AscendC::GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_gm));

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TQue<AscendC::QuePosition::B1, 2> inQB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, L0C_DEPTH> outQCO1;

    pipe.InitBuffer(inQA1, 2, BM * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB1, 2, BN * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, BM * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, BN * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, L0C_DEPTH, BM * BN * sizeof(float));

    AscendC::LoadData2DParams ldpA;
    ldpA.repeatTimes = static_cast<uint8_t>(KL0_BLKS);
    ldpA.srcStride = static_cast<uint16_t>(BM_BLKS);
    ldpA.dstGap = 0;
    ldpA.ifTranspose = false;

    AscendC::LoadData2DParams ldpB;
    ldpB.repeatTimes = static_cast<uint8_t>(BN_BLKS);
    ldpB.dstGap = 0;
    if constexpr (TRANS_B) {
        ldpB.srcStride = 1;
        ldpB.ifTranspose = false;
    } else {
        ldpB.srcStride = static_cast<uint16_t>(KL1_BLKS);
        ldpB.ifTranspose = true;
    }

    int32_t k_tiles = (K + BK_L1 - 1) / BK_L1;

    // Prefetch first K-tile of our very first output tile
    int32_t first_mt = 0, first_nt = 0;
    raw_swizzle_tile(bid, m_tiles, n_tiles, GROUP_M, first_mt, first_nt);
    {
        int32_t m0 = first_mt * BM;
        int32_t n0 = first_nt * BN;
        int32_t cur_m = (M - m0 > BM) ? BM : (M - m0);
        int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);
        raw_enqueue_l1_k<BM, BN, BK_L1, TRANS_B, B_IS_NZ>(inQA1, inQB1, aG, bG, N, K, m0, cur_m, n0, cur_n, 0);
    }

    bool has_pending_fix = false;
    int32_t pend_m0 = 0, pend_n0 = 0, pend_m = 0, pend_n = 0;

    for (int32_t tid = bid; tid < total_tasks; tid += nblocks) {
        int32_t mt = 0, nt = 0;
        raw_swizzle_tile(tid, m_tiles, n_tiles, GROUP_M, mt, nt);
        int32_t m0 = mt * BM;
        int32_t n0 = nt * BN;
        int32_t cur_m = (M - m0 > BM) ? BM : (M - m0);
        int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);

        int32_t next_tid = tid + nblocks;
        bool has_next_tile = (next_tid < total_tasks);
        int32_t next_m0 = 0, next_n0 = 0, next_cur_m = 0, next_cur_n = 0;
        if (has_next_tile) {
            int32_t nmt = 0, nnt = 0;
            raw_swizzle_tile(next_tid, m_tiles, n_tiles, GROUP_M, nmt, nnt);
            next_m0 = nmt * BM;
            next_n0 = nnt * BN;
            next_cur_m = (M - next_m0 > BM) ? BM : (M - next_m0);
            next_cur_n = (N - next_n0 > BN) ? BN : (N - next_n0);
        }

        auto l0c = outQCO1.template AllocTensor<float>();
        bool first_k = true;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) {
                raw_enqueue_l1_k<BM, BN, BK_L1, TRANS_B, B_IS_NZ>(inQA1, inQB1, aG, bG, N, K, m0, cur_m, n0, cur_n, kt + 1);
            } else if (has_next_tile) {
                raw_enqueue_l1_k<BM, BN, BK_L1, TRANS_B, B_IS_NZ>(
                    inQA1, inQB1, aG, bG, N, K, next_m0, next_cur_m, next_n0, next_cur_n, 0);
            }

            if constexpr (L0C_DEPTH == 2) {
                if (kt == 0 && has_pending_fix) {
                    raw_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, pend_m0, pend_n0, pend_m, pend_n);
                    has_pending_fix = false;
                }
            }

            auto aL1 = inQA1.DeQue<bfloat16_t>();
            auto bL1 = inQB1.DeQue<bfloat16_t>();

            int32_t cur_k = (K - kt * BK_L1 > BK_L1) ? BK_L1 : (K - kt * BK_L1);
            if (cur_k == BK_L1) {
                #pragma unroll
                for (int32_t ks = 0; ks < BK_L1 / BK_L0; ++ks) {
                    int32_t c0_blk = ks * KL0_BLKS;

                    auto l0a = inQA2.AllocTensor<bfloat16_t>();
                    #pragma unroll
                    for (int32_t rm = 0; rm < BM_BLKS; ++rm) {
                        AscendC::LoadData(
                            l0a[rm * KL0_BLKS * 256],
                            aL1[(c0_blk * BM_BLKS + rm) * 256],
                            ldpA);
                    }
                    inQA2.EnQue(l0a);

                    auto l0b = inQB2.AllocTensor<bfloat16_t>();
                    #pragma unroll
                    for (int32_t rk = 0; rk < KL0_BLKS; ++rk) {
                        if constexpr (TRANS_B) {
                            AscendC::LoadData(
                                l0b[rk * BN_BLKS * 256],
                                bL1[(c0_blk + rk) * BN_BLKS * 256],
                                ldpB);
                        } else {
                            AscendC::LoadData(
                                l0b[rk * BN_BLKS * 256],
                                bL1[(c0_blk + rk) * 256],
                                ldpB);
                        }
                    }
                    inQB2.EnQue(l0b);

                    auto l0aC = inQA2.DeQue<bfloat16_t>();
                    auto l0bC = inQB2.DeQue<bfloat16_t>();

                    AscendC::MmadParams mp;
                    mp.m = static_cast<uint16_t>(BM);
                    mp.n = static_cast<uint16_t>(BN);
                    mp.k = static_cast<uint16_t>(BK_L0);
                    mp.cmatrixInitVal = first_k;
                    mp.cmatrixSource = false;
                    AscendC::Mmad(l0c, l0aC, l0bC, mp);

                    inQA2.FreeTensor(l0aC);
                    inQB2.FreeTensor(l0bC);
                    first_k = false;
                }
            } else {
                int32_t n_subs = (cur_k + BK_L0 - 1) / BK_L0;
                for (int32_t ks = 0; ks < n_subs; ++ks) {
                    int32_t sub_k = cur_k - ks * BK_L0;
                    if (sub_k > BK_L0) sub_k = BK_L0;
                    int32_t sub_k_blks = (sub_k + 15) / 16;
                    int32_t c0_blk = ks * KL0_BLKS;

                    auto l0a = inQA2.AllocTensor<bfloat16_t>();
                    AscendC::LoadData2DParams curLdpA = ldpA;
                    curLdpA.repeatTimes = static_cast<uint8_t>(sub_k_blks);
                    for (int32_t rm = 0; rm < BM_BLKS; ++rm) {
                        AscendC::LoadData(
                            l0a[rm * sub_k_blks * 256],
                            aL1[(c0_blk * BM_BLKS + rm) * 256],
                            curLdpA);
                    }
                    inQA2.EnQue(l0a);

                    auto l0b = inQB2.AllocTensor<bfloat16_t>();
                    for (int32_t rk = 0; rk < sub_k_blks; ++rk) {
                        if constexpr (TRANS_B) {
                            AscendC::LoadData(
                                l0b[rk * BN_BLKS * 256],
                                bL1[(c0_blk + rk) * BN_BLKS * 256],
                                ldpB);
                        } else {
                            AscendC::LoadData(
                                l0b[rk * BN_BLKS * 256],
                                bL1[(c0_blk + rk) * 256],
                                ldpB);
                        }
                    }
                    inQB2.EnQue(l0b);

                    auto l0aC = inQA2.DeQue<bfloat16_t>();
                    auto l0bC = inQB2.DeQue<bfloat16_t>();

                    AscendC::MmadParams mp;
                    mp.m = static_cast<uint16_t>(BM);
                    mp.n = static_cast<uint16_t>(BN);
                    mp.k = static_cast<uint16_t>(sub_k_blks * 16);
                    mp.cmatrixInitVal = first_k;
                    mp.cmatrixSource = false;
                    AscendC::Mmad(l0c, l0aC, l0bC, mp);

                    inQA2.FreeTensor(l0aC);
                    inQB2.FreeTensor(l0bC);
                    first_k = false;
                }
            }

            inQA1.FreeTensor(aL1);
            inQB1.FreeTensor(bL1);
        }

        outQCO1.EnQue(l0c);
        pend_m0 = m0;
        pend_n0 = n0;
        pend_m = cur_m;
        pend_n = cur_n;
        has_pending_fix = true;

        if constexpr (L0C_DEPTH == 1) {
            raw_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, pend_m0, pend_n0, pend_m, pend_n);
            has_pending_fix = false;
        }
    }

    if constexpr (L0C_DEPTH == 2) {
        if (has_pending_fix) {
            raw_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, pend_m0, pend_n0, pend_m, pend_n);
        }
    }
}

}  // namespace

// --- trans_b = 1 (B stored row-major [N, K]) ---
extern "C" __global__ __aicore__ void raw_910c_cube_16x96_k512(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 96, 512, 128, 2, 4, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x96_k512(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 96, 512, 128, 2, 4, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x128_k256(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 128, 256, 64, 2, 8, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x256_k256(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 256, 256, 64, 1, 8, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_256x128_k256(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<256, 128, 256, 64, 1, 4, true>(a_gm, b_gm, c_gm, M, N, K);
}

// --- trans_b = 0 (B stored row-major [K, N]) ---
extern "C" __global__ __aicore__ void raw_910c_cube_16x96_k512_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 96, 512, 128, 2, 4, false>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x96_k512_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 96, 512, 128, 2, 4, false>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x128_k256_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 128, 256, 64, 2, 8, false>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x256_k256_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 256, 256, 64, 1, 8, false, false>(a_gm, b_gm, c_gm, M, N, K);
}

// --- FRACTAL_NZ weights (format=29), trans_b = 1 (logical [N, K], physical [K/16, N/16, 16, 16]) ---
extern "C" __global__ __aicore__ void raw_910c_cube_16x96_k512_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 96, 512, 128, 2, 4, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x96_k512_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 96, 512, 128, 2, 4, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x128_k256_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 128, 256, 64, 2, 8, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x256_k256_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 256, 256, 64, 1, 8, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

// --- FRACTAL_NZ weights (format=29), trans_b = 0 (logical [K, N], physical [N/16, K/16, 16, 16]) ---
extern "C" __global__ __aicore__ void raw_910c_cube_16x96_k512_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 96, 512, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x96_k512_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 96, 512, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x128_k256_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 128, 256, 64, 2, 8, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_128x256_k256_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<128, 256, 256, 64, 1, 8, false, true>(a_gm, b_gm, c_gm, M, N, K);
}
