// RAW Low-Level Ascend 950PR (dav-c310 / Ascend950PR_957c) Cube BF16 GEMM
// Exploits 950PR's 28 AIC cores and 256 KiB L0C (enabling 2-deep L0C even on 128x256!).
// Direct 4-stage asynchronous hardware pipeline: MTE2 -> MTE1 -> Cube Mmad -> Fixpipe.

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"

namespace {

__aicore__ inline void raw950_swizzle_tile(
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

template <int32_t BM, int32_t BN, int32_t BK_L1, bool TRANS_B>
__aicore__ inline void raw950_enqueue_l1_k(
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
    inQB1.EnQue(bL1);
}

template <int32_t BM, int32_t L0C_DEPTH>
__aicore__ inline void raw950_drain_fixpipe(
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

template <int32_t BM, int32_t BN, int32_t BK_L1, int32_t BK_L0, int32_t L0C_DEPTH, int32_t GROUP_M, bool TRANS_B>
__aicore__ inline void run_raw950_cube_gemm(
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

    int32_t k_tiles = (K + BK_L1 - 1) / BK_L1;

    bool has_pending = false;
    int32_t pm0 = 0, pn0 = 0, pcm = 0, pcn = 0;

    // Prefetch first task's first K-tile
    int32_t mt0 = 0, nt0 = 0;
    raw950_swizzle_tile(bid, m_tiles, n_tiles, GROUP_M, mt0, nt0);
    int32_t m0_cur = mt0 * BM;
    int32_t n0_cur = nt0 * BN;
    int32_t cm_cur = (M - m0_cur > BM) ? BM : (M - m0_cur);
    int32_t cn_cur = (N - n0_cur > BN) ? BN : (N - n0_cur);
    raw950_enqueue_l1_k<BM, BN, BK_L1, TRANS_B>(
        inQA1, inQB1, aG, bG, N, K, m0_cur, cm_cur, n0_cur, cn_cur, 0);

    for (int32_t tid = bid; tid < total_tasks; tid += nblocks) {
        int32_t m0 = m0_cur, n0 = n0_cur, cur_m = cm_cur, cur_n = cn_cur;
        int32_t next_tid = tid + nblocks;
        int32_t nm0 = 0, nn0 = 0, ncm = 0, ncn = 0;
        if (next_tid < total_tasks) {
            int32_t nmt = 0, nnt = 0;
            raw950_swizzle_tile(next_tid, m_tiles, n_tiles, GROUP_M, nmt, nnt);
            nm0 = nmt * BM;
            nn0 = nnt * BN;
            ncm = (M - nm0 > BM) ? BM : (M - nm0);
            ncn = (N - nn0 > BN) ? BN : (N - nn0);
        }

        auto l0c = outQCO1.template AllocTensor<float>();
        bool first_acc = true;

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) {
                raw950_enqueue_l1_k<BM, BN, BK_L1, TRANS_B>(
                    inQA1, inQB1, aG, bG, N, K, m0, cur_m, n0, cur_n, kt + 1);
            } else if (next_tid < total_tasks) {
                raw950_enqueue_l1_k<BM, BN, BK_L1, TRANS_B>(
                    inQA1, inQB1, aG, bG, N, K, nm0, ncm, nn0, ncn, 0);
            }

            auto aL1 = inQA1.template DeQue<bfloat16_t>();
            auto bL1 = inQB1.template DeQue<bfloat16_t>();

            int32_t cur_k = (K - kt * BK_L1 > BK_L1) ? BK_L1 : (K - kt * BK_L1);
            int32_t sub_k_tiles = (cur_k + BK_L0 - 1) / BK_L0;

            for (int32_t sk = 0; sk < sub_k_tiles; ++sk) {
                int32_t k_sub_off = sk * BK_L0;
                int32_t sk_len = (cur_k - k_sub_off > BK_L0) ? BK_L0 : (cur_k - k_sub_off);
                int32_t sk_blks = sk_len / 16;

                auto aL0 = inQA2.template AllocTensor<bfloat16_t>();
                auto bL0 = inQB2.template AllocTensor<bfloat16_t>();

                // Ascend 950PR (dav-c310): L0A is native zN layout; LoadData2DParamsV2
                // loads the entire 2D tile in a single MTE1 hardware instruction!
                int32_t a_k_blk = k_sub_off / 16;
                AscendC::LoadData2DParamsV2 pA2;
                pA2.mStartPosition = 0;
                pA2.kStartPosition = static_cast<uint32_t>(a_k_blk);
                pA2.mStep          = static_cast<uint16_t>(BM_BLKS);
                pA2.kStep          = static_cast<uint16_t>(sk_blks);
                pA2.srcStride      = static_cast<int32_t>(BM_BLKS);
                pA2.dstStride      = static_cast<uint16_t>(BM_BLKS);
                pA2.ifTranspose    = false;
                AscendC::LoadData(aL0, aL1, pA2);

                AscendC::LoadData2DParamsV2 pB2;
                if constexpr (TRANS_B) {
                    pB2.mStartPosition = 0;
                    pB2.kStartPosition = static_cast<uint32_t>(a_k_blk);
                    pB2.mStep          = static_cast<uint16_t>(BN_BLKS);
                    pB2.kStep          = static_cast<uint16_t>(sk_blks);
                    pB2.srcStride      = static_cast<int32_t>(BN_BLKS);
                    pB2.dstStride      = static_cast<uint16_t>(BN_BLKS);
                    pB2.ifTranspose    = false;
                } else {
                    pB2.mStartPosition = static_cast<uint32_t>(a_k_blk);
                    pB2.kStartPosition = 0;
                    pB2.mStep          = static_cast<uint16_t>(sk_blks);
                    pB2.kStep          = static_cast<uint16_t>(BN_BLKS);
                    pB2.srcStride      = static_cast<int32_t>(KL1_BLKS);
                    pB2.dstStride      = static_cast<uint16_t>(BN_BLKS);
                    pB2.ifTranspose    = true;
                }
                AscendC::LoadData(bL0, bL1, pB2);

                inQA2.EnQue(aL0);
                inQB2.EnQue(bL0);

                auto aL0In = inQA2.template DeQue<bfloat16_t>();
                auto bL0In = inQB2.template DeQue<bfloat16_t>();

                AscendC::MmadParams mp;
                mp.m = static_cast<uint16_t>(BM);
                mp.n = static_cast<uint16_t>(BN);
                mp.k = static_cast<uint16_t>(sk_len);
                mp.cmatrixInitVal = first_acc;
                mp.cmatrixSource = false;
                AscendC::Mmad(l0c, aL0In, bL0In, mp);
                first_acc = false;

                inQA2.FreeTensor(aL0In);
                inQB2.FreeTensor(bL0In);
            }

            inQA1.FreeTensor(aL1);
            inQB1.FreeTensor(bL1);
        }

        outQCO1.EnQue(l0c);
        if constexpr (L0C_DEPTH == 2) {
            if (has_pending) {
                raw950_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, pm0, pn0, pcm, pcn);
            }
            pm0 = m0; pn0 = n0; pcm = cur_m; pcn = cur_n;
            has_pending = true;
        } else {
            raw950_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, m0, n0, cur_m, cur_n);
        }

        m0_cur = nm0; n0_cur = nn0; cm_cur = ncm; cn_cur = ncn;
    }

    if constexpr (L0C_DEPTH == 2) {
        if (has_pending) {
            raw950_drain_fixpipe<BM, L0C_DEPTH>(outQCO1, cG, N, pm0, pn0, pcm, pcn);
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void raw_950_cube_16x96_k512(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, int32_t M, int32_t N, int32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_raw950_cube_gemm<16, 96, 512, 64, 2, 1, true>(a, b, c, M, N, K);
}

extern "C" __global__ __aicore__ void raw_950_cube_48x96_k512(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, int32_t M, int32_t N, int32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_raw950_cube_gemm<48, 96, 512, 64, 2, 1, true>(a, b, c, M, N, K);
}

extern "C" __global__ __aicore__ void raw_950_cube_128x128_k256(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, int32_t M, int32_t N, int32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_raw950_cube_gemm<128, 128, 256, 64, 2, 4, true>(a, b, c, M, N, K);
}

// Exploits 950PR's 256 KiB L0C -> L0C_DEPTH=2 even for 128x256!
extern "C" __global__ __aicore__ void raw_950_cube_128x256_k256(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, int32_t M, int32_t N, int32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_raw950_cube_gemm<128, 256, 256, 64, 2, 4, true>(a, b, c, M, N, K);
}

extern "C" __global__ __aicore__ void raw_950_cube_16x96_k512_nt(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, int32_t M, int32_t N, int32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_raw950_cube_gemm<16, 96, 512, 64, 2, 1, false>(a, b, c, M, N, K);
}

extern "C" __global__ __aicore__ void raw_950_cube_128x256_k256_nt(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, int32_t M, int32_t N, int32_t K) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_raw950_cube_gemm<128, 256, 256, 64, 2, 4, false>(a, b, c, M, N, K);
}
