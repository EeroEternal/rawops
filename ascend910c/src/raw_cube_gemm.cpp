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
__aicore__ inline void raw_enqueue_a_l1(
    AscendC::TQue<AscendC::QuePosition::A1, 2>& inQA1,
    const AscendC::GlobalTensor<bfloat16_t>& aG,
    int32_t K,
    int32_t m0,
    int32_t cur_m,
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
}

template <int32_t BM, int32_t BN, int32_t BK_L1, bool TRANS_B, bool B_IS_NZ, bool COMPACT_K = false>
__aicore__ inline void raw_enqueue_b_l1(
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQB1,
    const AscendC::GlobalTensor<bfloat16_t>& bG,
    int32_t N,
    int32_t K,
    int32_t n0,
    int32_t cur_n,
    int32_t kt)
{
    int32_t k0 = kt * BK_L1;
    int32_t cur_k = (K - k0 > BK_L1) ? BK_L1 : (K - k0);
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
            int64_t gm_off = (static_cast<int64_t>(n0_blk) * k_blks + k0_blk) * 256;
            if constexpr (COMPACT_K) {
                // k_tiles == 1 (cur_k == K): entire [cur_n_blks, k_blks, 16, 16] is 1 contiguous burst!
                cp.blockCount = 1;
                cp.blockLen = static_cast<uint16_t>(cur_n_blks * cur_k_blks * 16);
                cp.srcStride = 0;
                cp.dstStride = 0;
            } else {
                constexpr int32_t KL1_BLKS = BK_L1 >> 4;
                cp.blockCount = static_cast<uint16_t>(cur_n_blks);
                cp.blockLen = static_cast<uint16_t>(cur_k_blks * 16);
                cp.srcStride = static_cast<uint16_t>((k_blks - cur_k_blks) * 16);
                cp.dstStride = static_cast<uint16_t>((KL1_BLKS - cur_k_blks) * 16);
            }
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
    raw_enqueue_a_l1<BM, BN, BK_L1, TRANS_B, B_IS_NZ>(inQA1, aG, K, m0, cur_m, kt);
    raw_enqueue_b_l1<BM, BN, BK_L1, TRANS_B, B_IS_NZ, false>(inQB1, bG, N, K, n0, cur_n, kt);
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

    // Fast path for decode / single-M-tile with K fitting in L1 (k_tiles == 1):
    // - Load A into L1 ONCE per core and reuse across all assigned N-tiles
    // - Contiguous N-tile range per core for sequential HBM reads & Fixpipe writes
    // - Single contiguous burst DataCopy (blockCount=1) for FRACTAL_NZ trans_b=0 weights
    if (m_tiles == 1 && k_tiles == 1) {
        int32_t base = total_tasks / nblocks;
        int32_t rem = total_tasks % nblocks;
        int32_t t_beg = bid * base + (bid < rem ? bid : rem);
        int32_t t_end = t_beg + base + (bid < rem ? 1 : 0);
        if (t_beg >= t_end) return;

        constexpr bool USE_COMPACT = (B_IS_NZ && !TRANS_B);
        int32_t k_blks = K >> 4;
        AscendC::LoadData2DParams curLdpB = ldpB;
        if constexpr (USE_COMPACT) {
            curLdpB.srcStride = static_cast<uint16_t>(k_blks);
        }

        // Load A once into L1 and hold it across all N-tiles on this core
        raw_enqueue_a_l1<BM, BN, BK_L1, TRANS_B, B_IS_NZ>(inQA1, aG, K, 0, M, 0);
        auto aL1 = inQA1.DeQue<bfloat16_t>();

        // Prefetch first B tile
        {
            int32_t n0 = t_beg * BN;
            int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);
            raw_enqueue_b_l1<BM, BN, BK_L1, TRANS_B, B_IS_NZ, USE_COMPACT>(
                inQB1, bG, N, K, n0, cur_n, 0);
        }

        bool has_pending_fix = false;
        int32_t pend_n0 = 0, pend_n = 0;
        int32_t n_subs = (K + BK_L0 - 1) / BK_L0;

        for (int32_t t = t_beg; t < t_end; ++t) {
            int32_t n0 = t * BN;
            int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);

            if (t + 1 < t_end) {
                int32_t next_n0 = (t + 1) * BN;
                int32_t next_cur_n = (N - next_n0 > BN) ? BN : (N - next_n0);
                raw_enqueue_b_l1<BM, BN, BK_L1, TRANS_B, B_IS_NZ, USE_COMPACT>(
                    inQB1, bG, N, K, next_n0, next_cur_n, 0);
            }

            auto l0c = outQCO1.template AllocTensor<float>();

            if constexpr (L0C_DEPTH == 2) {
                if (has_pending_fix) {
                    raw_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, 0, pend_n0, M, pend_n);
                    has_pending_fix = false;
                }
            }

            auto bL1 = inQB1.DeQue<bfloat16_t>();
            bool first_k = true;
            for (int32_t ks = 0; ks < n_subs; ++ks) {
                int32_t sub_k = K - ks * BK_L0;
                if (sub_k > BK_L0) sub_k = BK_L0;
                int32_t sub_k_blks = (sub_k + 15) >> 4;
                int32_t c0_blk = ks * KL0_BLKS;

                auto l0a = inQA2.AllocTensor<bfloat16_t>();
                AscendC::LoadData2DParams curLdpA = ldpA;
                curLdpA.repeatTimes = static_cast<uint8_t>(sub_k_blks);
                #pragma unroll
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
                            curLdpB);
                    } else {
                        AscendC::LoadData(
                            l0b[rk * BN_BLKS * 256],
                            bL1[(c0_blk + rk) * 256],
                            curLdpB);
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

            inQB1.FreeTensor(bL1);
            outQCO1.EnQue(l0c);
            pend_n0 = n0;
            pend_n = cur_n;
            has_pending_fix = true;

            if constexpr (L0C_DEPTH == 1) {
                raw_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, 0, pend_n0, M, pend_n);
                has_pending_fix = false;
            }
        }

        if constexpr (L0C_DEPTH == 2) {
            if (has_pending_fix) {
                raw_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, 0, pend_n0, M, pend_n);
            }
        }
        inQA1.FreeTensor(aL1);
        return;
    }

    // For single-M-tile multi-K (decode), assign contiguous N-tile ranges per core
    // for sequential HBM streaming & coalesced Fixpipe writes.
    int32_t tid_start = bid;
    int32_t tid_end = total_tasks;
    int32_t tid_step = nblocks;
    if (m_tiles == 1) {
        int32_t base = total_tasks / nblocks;
        int32_t rem = total_tasks % nblocks;
        tid_start = bid * base + (bid < rem ? bid : rem);
        tid_end = tid_start + base + (bid < rem ? 1 : 0);
        tid_step = 1;
        if (tid_start >= tid_end) return;
    }

    // Prefetch first K-tile of our very first output tile
    int32_t first_mt = 0, first_nt = 0;
    raw_swizzle_tile(tid_start, m_tiles, n_tiles, GROUP_M, first_mt, first_nt);
    {
        int32_t m0 = first_mt * BM;
        int32_t n0 = first_nt * BN;
        int32_t cur_m = (M - m0 > BM) ? BM : (M - m0);
        int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);
        raw_enqueue_l1_k<BM, BN, BK_L1, TRANS_B, B_IS_NZ>(inQA1, inQB1, aG, bG, N, K, m0, cur_m, n0, cur_n, 0);
    }

    bool has_pending_fix = false;
    int32_t pend_m0 = 0, pend_n0 = 0, pend_m = 0, pend_n = 0;

    for (int32_t tid = tid_start; tid < tid_end; tid += tid_step) {
        int32_t mt = 0, nt = 0;
        raw_swizzle_tile(tid, m_tiles, n_tiles, GROUP_M, mt, nt);
        int32_t m0 = mt * BM;
        int32_t n0 = nt * BN;
        int32_t cur_m = (M - m0 > BM) ? BM : (M - m0);
        int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);

        int32_t next_tid = tid + tid_step;
        bool has_next_tile = (next_tid < tid_end);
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

// Pure AIC_ONLY 2-way Split-K FRACTAL_NZ (trans_b=1) Cube GEMM -> FP32 partials [2, M, N]
template <int32_t BM, int32_t BN, int32_t BK_L1, int32_t BK_L0>
__aicore__ inline void run_raw_cube_splitk2_nz_t(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR ws_fp32_gm,
    int32_t M,
    int32_t N,
    int32_t K)
{
    static_assert(BM % 16 == 0 && BN == 32);
    static_assert(BK_L1 % BK_L0 == 0 && BK_L0 % 16 == 0);
    constexpr int32_t BM_BLKS = BM / 16;
    constexpr int32_t BN_BLKS = BN / 16;
    constexpr int32_t KL0_BLKS = BK_L0 / 16;

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nt = bid >> 1;
    int32_t ksplit = bid & 1;
    int32_t n0 = nt * BN;
    if (n0 >= N) return;
    int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);

    int32_t k_half = ((K / 2) + 15) & ~15;
    int32_t k_beg = (ksplit == 0) ? 0 : k_half;
    int32_t k_end = (ksplit == 0) ? k_half : K;
    int32_t k_len = k_end - k_beg;
    if (k_len <= 0) return;

    AscendC::GlobalTensor<bfloat16_t> aG, bG;
    AscendC::GlobalTensor<float> wsG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_fp32_gm));

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TQue<AscendC::QuePosition::B1, 2> inQB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

    pipe.InitBuffer(inQA1, 2, BM * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB1, 2, BN * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, BM * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, BN * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 1, BM * BN * sizeof(float));

    AscendC::LoadData2DParams ldpA;
    ldpA.repeatTimes = static_cast<uint8_t>(KL0_BLKS);
    ldpA.srcStride = static_cast<uint16_t>(BM_BLKS);
    ldpA.dstGap = 0;
    ldpA.ifTranspose = false;

    AscendC::LoadData2DParams ldpB;
    ldpB.repeatTimes = static_cast<uint8_t>(BN_BLKS);
    ldpB.srcStride = 1;
    ldpB.dstGap = 0;
    ldpB.ifTranspose = false;

    int32_t n_blks = N >> 4;
    int32_t n0_blk = n0 >> 4;
    int32_t cur_n_blks = cur_n >> 4;
    int32_t k_tiles = (k_len + BK_L1 - 1) / BK_L1;

    // Prefetch kt=0
    {
        int32_t k0 = k_beg;
        int32_t cur_k = (k_end - k0 > BK_L1) ? BK_L1 : (k_end - k0);
        auto aL1 = inQA1.AllocTensor<bfloat16_t>();
        AscendC::Nd2NzParams pA;
        pA.ndNum = 1;
        pA.nValue = static_cast<uint16_t>(M);
        pA.dValue = static_cast<uint16_t>(cur_k);
        pA.srcNdMatrixStride = 0;
        pA.srcDValue = static_cast<uint16_t>(K);
        pA.dstNzC0Stride = static_cast<uint16_t>(BM);
        pA.dstNzNStride = 1;
        pA.dstNzMatrixStride = 0;
        AscendC::DataCopy(aL1, aG[k0], pA);
        inQA1.EnQue(aL1);

        auto bL1 = inQB1.AllocTensor<bfloat16_t>();
        int32_t k0_blk = k0 >> 4;
        int32_t cur_k_blks = cur_k >> 4;
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(cur_k_blks);
        cp.blockLen = static_cast<uint16_t>(cur_n_blks * 16);
        cp.srcStride = static_cast<uint16_t>((n_blks - cur_n_blks) * 16);
        cp.dstStride = static_cast<uint16_t>((BN_BLKS - cur_n_blks) * 16);
        int64_t gm_off = (static_cast<int64_t>(k0_blk) * n_blks + n0_blk) * 256;
        AscendC::DataCopy(bL1, bG[gm_off], cp);
        inQB1.EnQue(bL1);
    }

    auto l0c = outQCO1.template AllocTensor<float>();
    bool first_k = true;

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            int32_t k0 = k_beg + (kt + 1) * BK_L1;
            int32_t cur_k = (k_end - k0 > BK_L1) ? BK_L1 : (k_end - k0);
            auto aL1 = inQA1.AllocTensor<bfloat16_t>();
            AscendC::Nd2NzParams pA;
            pA.ndNum = 1;
            pA.nValue = static_cast<uint16_t>(M);
            pA.dValue = static_cast<uint16_t>(cur_k);
            pA.srcNdMatrixStride = 0;
            pA.srcDValue = static_cast<uint16_t>(K);
            pA.dstNzC0Stride = static_cast<uint16_t>(BM);
            pA.dstNzNStride = 1;
            pA.dstNzMatrixStride = 0;
            AscendC::DataCopy(aL1, aG[k0], pA);
            inQA1.EnQue(aL1);

            auto bL1 = inQB1.AllocTensor<bfloat16_t>();
            int32_t k0_blk = k0 >> 4;
            int32_t cur_k_blks = cur_k >> 4;
            AscendC::DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(cur_k_blks);
            cp.blockLen = static_cast<uint16_t>(cur_n_blks * 16);
            cp.srcStride = static_cast<uint16_t>((n_blks - cur_n_blks) * 16);
            cp.dstStride = static_cast<uint16_t>((BN_BLKS - cur_n_blks) * 16);
            int64_t gm_off = (static_cast<int64_t>(k0_blk) * n_blks + n0_blk) * 256;
            AscendC::DataCopy(bL1, bG[gm_off], cp);
            inQB1.EnQue(bL1);
        }

        auto aL1 = inQA1.DeQue<bfloat16_t>();
        auto bL1 = inQB1.DeQue<bfloat16_t>();

        int32_t cur_k = (k_end - (k_beg + kt * BK_L1) > BK_L1) ? BK_L1 : (k_end - (k_beg + kt * BK_L1));
        int32_t n_subs = (cur_k + BK_L0 - 1) / BK_L0;
        for (int32_t ks = 0; ks < n_subs; ++ks) {
            int32_t sub_k = cur_k - ks * BK_L0;
            if (sub_k > BK_L0) sub_k = BK_L0;
            int32_t sub_k_blks = sub_k >> 4;
            int32_t c0_blk = ks * KL0_BLKS;

            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            AscendC::LoadData2DParams curLdpA = ldpA;
            curLdpA.repeatTimes = static_cast<uint8_t>(sub_k_blks);
            #pragma unroll
            for (int32_t rm = 0; rm < BM_BLKS; ++rm) {
                AscendC::LoadData(
                    l0a[rm * sub_k_blks * 256],
                    aL1[(c0_blk * BM_BLKS + rm) * 256],
                    curLdpA);
            }
            inQA2.EnQue(l0a);

            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t rk = 0; rk < sub_k_blks; ++rk) {
                AscendC::LoadData(
                    l0b[rk * BN_BLKS * 256],
                    bL1[(c0_blk + rk) * BN_BLKS * 256],
                    ldpB);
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
            AscendC::PipeBarrier<PIPE_M>();

            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            first_k = false;
        }

        inQA1.FreeTensor(aL1);
        inQB1.FreeTensor(bL1);
    }

    outQCO1.EnQue(l0c);
    auto l0cOut = outQCO1.template DeQue<float>();
    AscendC::FixpipeParamsV220 fp;
    fp.nSize = static_cast<uint16_t>(cur_n);
    fp.mSize = static_cast<uint16_t>(M);
    fp.srcStride = static_cast<uint16_t>(BM);
    fp.dstStride = static_cast<uint32_t>(N);
    fp.quantPre = QuantMode_t::NoQuant;
    fp.ndNum = 1;
    fp.srcNdStride = 0;
    fp.dstNdStride = 0;
    int64_t ws_off = static_cast<int64_t>(ksplit) * M * N + n0;
    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsG[ws_off], l0cOut, fp);
    outQCO1.FreeTensor(l0cOut);
}

// Pure AIC_ONLY General S-way Split-K FRACTAL_NZ Cube GEMM -> FP32 partials [S, M, N]
// Supports BOTH TRANS_B=true ([K/16, N/16, 16, 16]) and TRANS_B=false ([N/16, K/16, 16, 16]),
// BN=32 or BN=48, and dynamic S >= 2 splits (16-aligned K partitioning).
template <int32_t BM, int32_t BN, int32_t BK_L1, int32_t BK_L0, bool TRANS_B>
__aicore__ inline void run_raw_cube_splitk_nz(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR ws_fp32_gm,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t n_splits)
{
    static_assert(BM % 16 == 0 && (BN == 32 || BN == 48));
    static_assert(BK_L1 % BK_L0 == 0 && BK_L0 % 16 == 0);
    constexpr int32_t BM_BLKS = BM / 16;
    constexpr int32_t BN_BLKS = BN / 16;
    constexpr int32_t KL0_BLKS = BK_L0 / 16;

    if (n_splits <= 0) return;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nt = bid / n_splits;
    int32_t ksplit = bid % n_splits;
    int32_t n0 = nt * BN;
    if (n0 >= N) return;
    int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);

    int32_t k_blks = K >> 4;
    int32_t base_kb = k_blks / n_splits;
    int32_t rem_kb = k_blks % n_splits;
    int32_t kb_beg = ksplit * base_kb + (ksplit < rem_kb ? ksplit : rem_kb);
    int32_t kb_end = kb_beg + base_kb + (ksplit < rem_kb ? 1 : 0);
    int32_t k_beg = kb_beg << 4;
    int32_t k_end = kb_end << 4;
    int32_t k_len = k_end - k_beg;
    if (k_len <= 0) return;

    AscendC::GlobalTensor<bfloat16_t> aG, bG;
    AscendC::GlobalTensor<float> wsG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_fp32_gm));

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TQue<AscendC::QuePosition::B1, 2> inQB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

    pipe.InitBuffer(inQA1, 2, BM * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB1, 2, BN * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, BM * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, BN * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 1, BM * BN * sizeof(float));

    AscendC::LoadData2DParams ldpA;
    ldpA.repeatTimes = static_cast<uint8_t>(KL0_BLKS);
    ldpA.srcStride = static_cast<uint16_t>(BM_BLKS);
    ldpA.dstGap = 0;
    ldpA.ifTranspose = false;

    AscendC::LoadData2DParams ldpB_t;
    ldpB_t.repeatTimes = static_cast<uint8_t>(BN_BLKS);
    ldpB_t.srcStride = 1;
    ldpB_t.dstGap = 0;
    ldpB_t.ifTranspose = false;

    int32_t n_blks = N >> 4;
    int32_t n0_blk = n0 >> 4;
    int32_t cur_n_blks = cur_n >> 4;
    int32_t k_tiles = (k_len + BK_L1 - 1) / BK_L1;

    // Prefetch kt=0
    {
        int32_t k0 = k_beg;
        int32_t cur_k = (k_end - k0 > BK_L1) ? BK_L1 : (k_end - k0);
        auto aL1 = inQA1.AllocTensor<bfloat16_t>();
        AscendC::Nd2NzParams pA;
        pA.ndNum = 1;
        pA.nValue = static_cast<uint16_t>(M);
        pA.dValue = static_cast<uint16_t>(cur_k);
        pA.srcNdMatrixStride = 0;
        pA.srcDValue = static_cast<uint16_t>(K);
        pA.dstNzC0Stride = static_cast<uint16_t>(BM);
        pA.dstNzNStride = 1;
        pA.dstNzMatrixStride = 0;
        AscendC::DataCopy(aL1, aG[k0], pA);
        inQA1.EnQue(aL1);

        auto bL1 = inQB1.AllocTensor<bfloat16_t>();
        int32_t k0_blk = k0 >> 4;
        int32_t cur_k_blks = cur_k >> 4;
        AscendC::DataCopyParams cp;
        if constexpr (TRANS_B) {
            cp.blockCount = static_cast<uint16_t>(cur_k_blks);
            cp.blockLen = static_cast<uint16_t>(cur_n_blks * 16);
            cp.srcStride = static_cast<uint16_t>((n_blks - cur_n_blks) * 16);
            cp.dstStride = static_cast<uint16_t>((BN_BLKS - cur_n_blks) * 16);
            int64_t gm_off = (static_cast<int64_t>(k0_blk) * n_blks + n0_blk) * 256;
            AscendC::DataCopy(bL1, bG[gm_off], cp);
        } else {
            cp.blockCount = static_cast<uint16_t>(cur_n_blks);
            cp.blockLen = static_cast<uint16_t>(cur_k_blks * 16);
            cp.srcStride = static_cast<uint16_t>((k_blks - cur_k_blks) * 16);
            cp.dstStride = 0;
            int64_t gm_off = (static_cast<int64_t>(n0_blk) * k_blks + k0_blk) * 256;
            AscendC::DataCopy(bL1, bG[gm_off], cp);
        }
        inQB1.EnQue(bL1);
    }

    auto l0c = outQCO1.template AllocTensor<float>();
    bool first_k = true;

    for (int32_t kt = 0; kt < k_tiles; ++kt) {
        if (kt + 1 < k_tiles) {
            int32_t k0 = k_beg + (kt + 1) * BK_L1;
            int32_t cur_k = (k_end - k0 > BK_L1) ? BK_L1 : (k_end - k0);
            auto aL1 = inQA1.AllocTensor<bfloat16_t>();
            AscendC::Nd2NzParams pA;
            pA.ndNum = 1;
            pA.nValue = static_cast<uint16_t>(M);
            pA.dValue = static_cast<uint16_t>(cur_k);
            pA.srcNdMatrixStride = 0;
            pA.srcDValue = static_cast<uint16_t>(K);
            pA.dstNzC0Stride = static_cast<uint16_t>(BM);
            pA.dstNzNStride = 1;
            pA.dstNzMatrixStride = 0;
            AscendC::DataCopy(aL1, aG[k0], pA);
            inQA1.EnQue(aL1);

            auto bL1 = inQB1.AllocTensor<bfloat16_t>();
            int32_t k0_blk = k0 >> 4;
            int32_t cur_k_blks = cur_k >> 4;
            AscendC::DataCopyParams cp;
            if constexpr (TRANS_B) {
                cp.blockCount = static_cast<uint16_t>(cur_k_blks);
                cp.blockLen = static_cast<uint16_t>(cur_n_blks * 16);
                cp.srcStride = static_cast<uint16_t>((n_blks - cur_n_blks) * 16);
                cp.dstStride = static_cast<uint16_t>((BN_BLKS - cur_n_blks) * 16);
                int64_t gm_off = (static_cast<int64_t>(k0_blk) * n_blks + n0_blk) * 256;
                AscendC::DataCopy(bL1, bG[gm_off], cp);
            } else {
                cp.blockCount = static_cast<uint16_t>(cur_n_blks);
                cp.blockLen = static_cast<uint16_t>(cur_k_blks * 16);
                cp.srcStride = static_cast<uint16_t>((k_blks - cur_k_blks) * 16);
                cp.dstStride = 0;
                int64_t gm_off = (static_cast<int64_t>(n0_blk) * k_blks + k0_blk) * 256;
                AscendC::DataCopy(bL1, bG[gm_off], cp);
            }
            inQB1.EnQue(bL1);
        }

        auto aL1 = inQA1.DeQue<bfloat16_t>();
        auto bL1 = inQB1.DeQue<bfloat16_t>();

        int32_t cur_k = (k_end - (k_beg + kt * BK_L1) > BK_L1) ? BK_L1 : (k_end - (k_beg + kt * BK_L1));
        int32_t cur_k_blks = cur_k >> 4;
        int32_t n_subs = (cur_k + BK_L0 - 1) / BK_L0;

        AscendC::LoadData2DParams curLdpB_nt;
        curLdpB_nt.startIndex = 0;
        curLdpB_nt.repeatTimes = static_cast<uint8_t>(cur_n_blks);
        curLdpB_nt.srcStride = static_cast<uint16_t>(cur_k_blks);
        curLdpB_nt.dstGap = 0;
        curLdpB_nt.ifTranspose = true;

        for (int32_t ks = 0; ks < n_subs; ++ks) {
            int32_t sub_k = cur_k - ks * BK_L0;
            if (sub_k > BK_L0) sub_k = BK_L0;
            int32_t sub_k_blks = sub_k >> 4;
            int32_t c0_blk = ks * KL0_BLKS;

            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            AscendC::LoadData2DParams curLdpA = ldpA;
            curLdpA.repeatTimes = static_cast<uint8_t>(sub_k_blks);
            #pragma unroll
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
                        ldpB_t);
                } else {
                    AscendC::LoadData(
                        l0b[rk * BN_BLKS * 256],
                        bL1[(c0_blk + rk) * 256],
                        curLdpB_nt);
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
            AscendC::PipeBarrier<PIPE_M>();

            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            first_k = false;
        }

        inQA1.FreeTensor(aL1);
        inQB1.FreeTensor(bL1);
    }

    outQCO1.EnQue(l0c);
    auto l0cOut = outQCO1.template DeQue<float>();
    AscendC::FixpipeParamsV220 fp;
    fp.nSize = static_cast<uint16_t>(cur_n);
    fp.mSize = static_cast<uint16_t>(M);
    fp.srcStride = static_cast<uint16_t>(BM);
    fp.dstStride = static_cast<uint32_t>(N);
    fp.quantPre = QuantMode_t::NoQuant;
    fp.ndNum = 1;
    fp.srcNdStride = 0;
    fp.dstNdStride = 0;
    int64_t ws_off = static_cast<int64_t>(ksplit) * M * N + n0;
    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsG[ws_off], l0cOut, fp);
    outQCO1.FreeTensor(l0cOut);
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
extern "C" __global__ __aicore__ void raw_910c_cube_16x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 32, 1280, 256, 1, 4, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 32, 1280, 256, 1, 4, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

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

extern "C" __global__ __aicore__ void raw_910c_cube_16x112_k768_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 112, 768, 128, 2, 4, true, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x112_k512_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 112, 512, 128, 2, 4, true, true>(a_gm, b_gm, c_gm, M, N, K);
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
extern "C" __global__ __aicore__ void raw_910c_cube_16x32_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 32, 1280, 256, 1, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x32_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 32, 1280, 256, 1, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x96_k512_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 96, 512, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x96_k1024_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 96, 1024, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_32x96_k768_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<32, 96, 768, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x96_k512_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 96, 512, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x112_k768_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 112, 768, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x112_k896_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 112, 896, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_32x112_k768_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<32, 112, 768, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x112_k512_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 112, 512, 128, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x224_k384_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<16, 224, 384, 64, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_32x224_k384_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<32, 224, 384, 64, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_48x224_k384_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_gemm<48, 224, 384, 64, 2, 4, false, true>(a_gm, b_gm, c_gm, M, N, K);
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

// --- Pure AIC_ONLY 1-Wave Single-K-Burst FRACTAL_NZ (trans_b=0) for wide-N small-K (e.g. hc_up N=10240, K=320) ---
template <int32_t BM, int32_t BN, int32_t BK_L1, int32_t BK_L0>
__aicore__ inline void run_raw_cube_1wave_k1_nz_nt(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t M,
    int32_t N,
    int32_t K)
{
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t m_tiles = (M + BM - 1) / BM;
    int32_t n_tiles = (N + BN - 1) / BN;
    int32_t total_tiles = m_tiles * n_tiles;
    if (bid >= total_tiles || K > BK_L1) return;

    constexpr int32_t BM_BLKS = BM / 16;
    constexpr int32_t BN_BLKS = BN / 16;
    constexpr int32_t KL0_BLKS = BK_L0 / 16;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 1> inQA1;
    AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> outQCO1;

    pipe.InitBuffer(inQA1, 1, BM * BK_L1 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB1, 1, BK_L1 * BN * sizeof(bfloat16_t));
    pipe.InitBuffer(inQA2, 2, BM * BK_L0 * sizeof(bfloat16_t));
    pipe.InitBuffer(inQB2, 2, BK_L0 * BN * sizeof(bfloat16_t));
    pipe.InitBuffer(outQCO1, 1, BM * BN * sizeof(float));

    AscendC::GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_gm));

    int32_t k_blks = K >> 4;
    int32_t n_subs = (K + BK_L0 - 1) / BK_L0;

    AscendC::LoadData2DParams ldpA;
    ldpA.startIndex = 0;
    ldpA.repeatTimes = static_cast<uint8_t>(KL0_BLKS);
    ldpA.srcStride = static_cast<uint16_t>(BM_BLKS);
    ldpA.dstGap = 0;
    ldpA.ifTranspose = false;

    AscendC::LoadData2DParams ldpB;
    ldpB.startIndex = 0;
    ldpB.repeatTimes = static_cast<uint8_t>(BN_BLKS);
    ldpB.srcStride = static_cast<uint16_t>(k_blks);
    ldpB.dstGap = 0;
    ldpB.ifTranspose = true;

    for (int32_t tid = bid; tid < total_tiles; tid += nblocks) {
        int32_t mt = tid / n_tiles;
        int32_t nt = tid % n_tiles;
        int32_t m0 = mt * BM;
        int32_t n0 = nt * BN;
        int32_t cur_m = (M - m0 > BM) ? BM : (M - m0);
        int32_t cur_n = (N - n0 > BN) ? BN : (N - n0);
        int32_t cur_n_blks = cur_n >> 4;

        auto aL1W = inQA1.AllocTensor<bfloat16_t>();
        AscendC::Nd2NzParams pA;
        pA.ndNum = 1;
        pA.nValue = static_cast<uint16_t>(cur_m);
        pA.dValue = static_cast<uint16_t>(K);
        pA.srcNdMatrixStride = 0;
        pA.srcDValue = static_cast<uint16_t>(K);
        pA.dstNzC0Stride = static_cast<uint16_t>(BM);
        pA.dstNzNStride = 1;
        pA.dstNzMatrixStride = 0;
        AscendC::DataCopy(aL1W, aG[static_cast<int64_t>(m0) * K], pA);
        inQA1.EnQue(aL1W);

        auto bL1W = inQB1.AllocTensor<bfloat16_t>();
        AscendC::DataCopyParams cpB;
        cpB.blockCount = 1;
        cpB.blockLen = static_cast<uint16_t>(cur_n_blks * k_blks * 16);
        cpB.srcStride = 0;
        cpB.dstStride = 0;
        int64_t b_off = static_cast<int64_t>(n0 >> 4) * k_blks * 256;
        AscendC::DataCopy(bL1W, bG[b_off], cpB);
        inQB1.EnQue(bL1W);

        auto aL1 = inQA1.DeQue<bfloat16_t>();
        auto bL1 = inQB1.DeQue<bfloat16_t>();
        auto l0c = outQCO1.AllocTensor<float>();

        AscendC::LoadData2DParams curLdpB = ldpB;
        curLdpB.repeatTimes = static_cast<uint8_t>(cur_n_blks);

        for (int32_t ks = 0; ks < n_subs; ++ks) {
            int32_t sub_k = K - ks * BK_L0;
            if (sub_k > BK_L0) sub_k = BK_L0;
            int32_t sub_k_blks = (sub_k + 15) >> 4;
            int32_t c0_blk = ks * KL0_BLKS;

            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            AscendC::LoadData2DParams curLdpA = ldpA;
            curLdpA.repeatTimes = static_cast<uint8_t>(sub_k_blks);
            #pragma unroll
            for (int32_t rm = 0; rm < BM_BLKS; ++rm) {
                AscendC::LoadData(
                    l0a[rm * sub_k_blks * 256],
                    aL1[(c0_blk * BM_BLKS + rm) * 256],
                    curLdpA);
            }
            inQA2.EnQue(l0a);

            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t rk = 0; rk < sub_k_blks; ++rk) {
                AscendC::LoadData(
                    l0b[rk * BN_BLKS * 256],
                    bL1[(c0_blk + rk) * 256],
                    curLdpB);
            }
            inQB2.EnQue(l0b);

            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();

            AscendC::MmadParams mp;
            mp.m = static_cast<uint16_t>(BM);
            mp.n = static_cast<uint16_t>(BN);
            mp.k = static_cast<uint16_t>(sub_k);
            mp.cmatrixInitVal = (ks == 0);
            mp.cmatrixSource = false;
            AscendC::Mmad(l0c, l0aC, l0bC, mp);

            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
        }

        inQA1.FreeTensor(aL1);
        inQB1.FreeTensor(bL1);

        outQCO1.EnQue(l0c);
        auto l0cOut = outQCO1.DeQue<float>();
        AscendC::FixpipeParamsV220 fp;
        fp.nSize = static_cast<uint16_t>(cur_n);
        fp.mSize = static_cast<uint16_t>(cur_m);
        fp.srcStride = static_cast<uint16_t>(BM);
        fp.dstStride = static_cast<uint32_t>(N);
        fp.quantPre = QuantMode_t::F322BF16;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        AscendC::Fixpipe(cG[static_cast<int64_t>(m0) * N + n0], l0cOut, fp);
        outQCO1.FreeTensor(l0cOut);
    }
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x448_k320_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_1wave_k1_nz_nt<16, 448, 320, 32>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_32x448_k320_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_1wave_k1_nz_nt<32, 448, 320, 32>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_16x112_k768_1w_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_1wave_k1_nz_nt<16, 112, 768, 128>(a_gm, b_gm, c_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_32x112_k768_1w_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_1wave_k1_nz_nt<32, 112, 768, 128>(a_gm, b_gm, c_gm, M, N, K);
}

// --- Pure AIC_ONLY 2-Way Split-K FRACTAL_NZ (trans_b=1) -> FP32 partials [2, M, N] ---
extern "C" __global__ __aicore__ void raw_910c_cube_splitk2_16x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk2_nz_t<16, 32, 1280, 256>(a_gm, b_gm, ws_fp32_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk2_32x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk2_nz_t<32, 32, 1280, 256>(a_gm, b_gm, ws_fp32_gm, M, N, K);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk2_48x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk2_nz_t<48, 32, 1280, 256>(a_gm, b_gm, ws_fp32_gm, M, N, K);
}

// --- Pure AIC_ONLY Dynamic S-way Split-K FRACTAL_NZ (trans_b=1 & trans_b=0, BN=32 & BN=48) ---
extern "C" __global__ __aicore__ void raw_910c_cube_splitk_16x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<16, 32, 1280, 256, true>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_32x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<32, 32, 1280, 256, true>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_48x32_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<48, 32, 1280, 256, true>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_16x48_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<16, 48, 1280, 256, true>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_32x48_k1280_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<32, 48, 1280, 256, true>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_48x48_k1024_nz_t(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<48, 48, 1024, 256, true>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_16x32_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<16, 32, 1280, 256, false>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_32x32_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<32, 32, 1280, 256, false>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_48x32_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<48, 32, 1280, 256, false>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_16x48_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<16, 48, 1280, 256, false>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_32x48_k1280_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<32, 48, 1280, 256, false>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}

extern "C" __global__ __aicore__ void raw_910c_cube_splitk_48x48_k1024_nz_nt(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR ws_fp32_gm, int32_t M, int32_t N, int32_t K, int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_raw_cube_splitk_nz<48, 48, 1024, 256, false>(a_gm, b_gm, ws_fp32_gm, M, N, K, n_splits);
}
