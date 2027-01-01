// Cube-Accelerated MIX_AIC_1_2 QSA Block-4 Sparse Indexer Scoring for Ascend 910C (Ascend910_9392).
//
// Computes FP32 Block-4 indexer scores for long-context sparse attention:
//   scores[r, b] = sum_{h=0..3} max(0, dot(idx_q[r, h, :], idx_k_comp[seq[r], b, :]))   (b < vis_blks[r])
//                = -1e30f                                                                (b >= vis_blks[r])
//
// Architecture (24 AIC Cube cores + 48 paired AIV cores, BN = 128 blocks = 32 KV pages, D = 128, H = 4):
//   - Prefill (RAWOPS_Q4_IDX_CUBE_GROUP_Q): groups up to 16 consecutive same-sequence rows (BM = 64 = 16x4)
//     into one Mmad(64, 128, 128) tile, cutting idx_k_comp HBM bandwidth by 16x and replacing AIV vector
//     dot products with Cube GEMM while skipping masked causal upper-triangle tiles completely.
//   - Decode (flags = 0): q_group = 1 (M = 4, m_pad = 16), splits block tiles across AICs via tile_splits.
//   - Paired AIV Lane 0 & Lane 1 gather K pages [0..15] and [16..31] in parallel into 2-slot L2 ping-pong
//     ws_K[2], overlapped with AIC Mmad and AIV ReLU + 4-head sum + causal mask + scores_out writeback.
//   - Per-AIC L2-resident workspace: 128 KiB/core (3.0 MiB for 24 AICs, reuses qsa_cube_ws directly).

#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_IDX_D          = 128;
constexpr int32_t RAW_IDX_H          = 4;
constexpr int32_t RAW_IDX_BN         = 128;   // 32 KV pages x 4 blocks/page
constexpr int32_t RAW_IDX_PAGES_TILE = 32;    // RAW_IDX_BN / 4
constexpr int32_t RAW_IDX_MAX_QG     = 16;    // max grouped rows -> BM = 64
constexpr int32_t RAW_IDX_MAX_BM     = RAW_IDX_MAX_QG * RAW_IDX_H;  // 64

// Per-AIC L2 workspace layout (total 128 KiB = 131072 B, all sections 32 KiB aligned):
//   [0,       64 KiB) : ws_S[2] (2 * 64 * 128 * 4B FP32)
//   [64 KiB, 128 KiB) : ws_K[2] (2 * 128 * 128 * 2B BF16)
constexpr int64_t RAW_IDX_WS_STRIDE  = 128 * 1024;
constexpr int64_t RAW_IDX_WS_S_OFF   = 0;
constexpr int64_t RAW_IDX_WS_K_OFF   = 64 * 1024;

constexpr int32_t RAW_IDX_S_ELEMS    = RAW_IDX_MAX_BM * RAW_IDX_BN;  // 8192 FP32 (32 KiB)
constexpr int32_t RAW_IDX_K_ELEMS    = RAW_IDX_BN * RAW_IDX_D;       // 16384 BF16 (32 KiB)

// CrossCore mode-2 flags (distinct per event x ping-pong slot, strict 1-to-1 Set/Wait matching)
constexpr uint16_t IDX_FLAG_K_0      = 4;
constexpr uint16_t IDX_FLAG_K_1      = 5;
constexpr uint16_t IDX_FLAG_S_0      = 6;
constexpr uint16_t IDX_FLAG_S_1      = 7;
constexpr uint16_t IDX_FLAG_SFREE_0  = 8;
constexpr uint16_t IDX_FLAG_SFREE_1  = 9;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_idx_ub_alloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, int32_t elems, uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(static_cast<uint32_t>(elems), off);
    uint32_t bytes = static_cast<uint32_t>(elems) * sizeof(T);
    off += (bytes + 31u) & ~31u;
    return t;
}

__aicore__ inline int32_t raw_idx_clamp_vis_blks(int32_t pos, int32_t max_pages, int32_t max_blks) {
    if (pos < 0 || max_pages <= 0 || max_blks <= 0) return 0;
    const int64_t page_cap = static_cast<int64_t>(max_pages) * 4;
    const int64_t cap = (page_cap < static_cast<int64_t>(max_blks)) ? page_cap : static_cast<int64_t>(max_blks);
    const int64_t vis = (static_cast<int64_t>(pos) + 1) >> 2;
    const int64_t clamped = (vis > cap) ? cap : vis;
    return static_cast<int32_t>(clamped > 2147483647ll ? 2147483647ll : clamped);
}

__aicore__ inline int32_t raw_idx_aic_read_i32(
    const AscendC::GlobalTensor<int32_t>& g, int64_t idx)
{
    AscendC::DataCacheCleanAndInvalid<
        int32_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(g[idx]);
    return g.GetValue(idx);
}

// AIC helper: run Cube Q [cur_m, 128] @ K [128, 128]^T across `n_active` active block tiles.
__aicore__ inline void raw_idx_aic_run_group(
    int32_t r0,
    int32_t ng,
    int32_t n_active,
    const AscendC::GlobalTensor<bfloat16_t>& iqG,
    const AscendC::GlobalTensor<float>& wsSG0,
    const AscendC::GlobalTensor<float>& wsSG1,
    const AscendC::GlobalTensor<bfloat16_t>& wsKG0,
    const AscendC::GlobalTensor<bfloat16_t>& wsKG1,
    AscendC::TQue<AscendC::QuePosition::A1, 1>& inQQ1,
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQK1,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1)
{
    if (n_active <= 0) return;

    const int32_t cur_m = ng * RAW_IDX_H;
    const int32_t m_pad = (cur_m + 15) & ~15;  // 16, 32, 48, or 64
    const int32_t mb = m_pad >> 4;             // 1..4 M-fractals
    const int64_t q_off = static_cast<int64_t>(r0) * RAW_IDX_H * RAW_IDX_D;

    // Load Q [cur_m, 128] once into L1 NZ (<= 16 KiB) for all active tiles in this group.
    {
        auto qL1W = inQQ1.AllocTensor<bfloat16_t>();
        AscendC::Nd2NzParams pQ;
        pQ.ndNum = 1;
        pQ.nValue = static_cast<uint16_t>(cur_m);
        pQ.dValue = static_cast<uint16_t>(RAW_IDX_D);
        pQ.srcNdMatrixStride = 0;
        pQ.srcDValue = static_cast<uint16_t>(RAW_IDX_D);
        pQ.dstNzC0Stride = static_cast<uint16_t>(m_pad);
        pQ.dstNzNStride = 1;
        pQ.dstNzMatrixStride = 0;
        AscendC::DataCopy(qL1W, iqG[q_off], pQ);
        inQQ1.EnQue(qL1W);
    }
    auto qL1 = inQQ1.DeQue<bfloat16_t>();

    AscendC::Nd2NzParams pK;
    pK.ndNum = 1;
    pK.nValue = static_cast<uint16_t>(RAW_IDX_BN);
    pK.dValue = static_cast<uint16_t>(RAW_IDX_D);
    pK.srcNdMatrixStride = 0;
    pK.srcDValue = static_cast<uint16_t>(RAW_IDX_D);
    pK.dstNzC0Stride = static_cast<uint16_t>(RAW_IDX_BN);
    pK.dstNzNStride = 1;
    pK.dstNzMatrixStride = 0;

    AscendC::LoadData2DParams ldpQ;
    ldpQ.startIndex = 0;
    ldpQ.repeatTimes = 8;                        // 128 / 16 K-fractals
    ldpQ.srcStride = static_cast<uint16_t>(mb);  // m_pad / 16 M-fractals
    ldpQ.dstGap = 0;
    ldpQ.ifTranspose = false;

    AscendC::LoadData2DParams ldpK;
    ldpK.startIndex = 0;
    ldpK.repeatTimes = 64;                       // (128/16) * (128/16)
    ldpK.srcStride = 1;
    ldpK.dstGap = 0;
    ldpK.ifTranspose = false;

    AscendC::MmadParams mpS;
    mpS.m = static_cast<uint16_t>(m_pad);
    mpS.n = static_cast<uint16_t>(RAW_IDX_BN);
    mpS.k = static_cast<uint16_t>(RAW_IDX_D);
    mpS.cmatrixInitVal = true;
    mpS.cmatrixSource = false;

    AscendC::FixpipeParamsV220 fpS;
    fpS.nSize = static_cast<uint16_t>(RAW_IDX_BN);
    fpS.mSize = static_cast<uint16_t>(cur_m);
    fpS.srcStride = static_cast<uint16_t>(m_pad);
    fpS.dstStride = static_cast<uint16_t>(RAW_IDX_BN);
    fpS.ndNum = 1;
    fpS.srcNdStride = 0;
    fpS.dstNdStride = 0;

    // Wait for tile 0 K in ws_K[0] and load into L1
    AscendC::CrossCoreWaitFlag(IDX_FLAG_K_0);
    {
        auto kL1W = inQK1.AllocTensor<bfloat16_t>();
        AscendC::DataCopy(kL1W, wsKG0[0], pK);
        inQK1.EnQue(kL1W);
    }

    for (int32_t b = 0; b < n_active; ++b) {
        const int32_t slot = b & 1;

        auto kL1 = inQK1.DeQue<bfloat16_t>();

        auto l0a = inQA2.AllocTensor<bfloat16_t>();
        auto l0b = inQB2.AllocTensor<bfloat16_t>();
        for (int32_t mi = 0; mi < mb; ++mi) {
            AscendC::LoadData(l0a[mi * 8 * 256], qL1[mi * 256], ldpQ);
        }
        AscendC::LoadData(l0b, kL1, ldpK);
        inQA2.EnQue(l0a);
        inQB2.EnQue(l0b);
        inQK1.FreeTensor(kL1);

        auto l0aC = inQA2.DeQue<bfloat16_t>();
        auto l0bC = inQB2.DeQue<bfloat16_t>();
        auto l0cS = outQCO1.AllocTensor<float>();
        AscendC::Mmad(l0cS, l0aC, l0bC, mpS);
        inQA2.FreeTensor(l0aC);
        inQB2.FreeTensor(l0bC);

        // Wait for AIV to finish reading previous ws_S[slot] from (b - 2) before overwriting it
        if (b >= 2) {
            if (slot == 0) AscendC::CrossCoreWaitFlag(IDX_FLAG_SFREE_0);
            else           AscendC::CrossCoreWaitFlag(IDX_FLAG_SFREE_1);
        }

        outQCO1.EnQue(l0cS);
        auto l0cOut = outQCO1.DeQue<float>();
        if (slot == 0) {
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsSG0[0], l0cOut, fpS);
            outQCO1.FreeTensor(l0cOut);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(IDX_FLAG_S_0);
        } else {
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsSG1[0], l0cOut, fpS);
            outQCO1.FreeTensor(l0cOut);
            AscendC::CrossCoreSetFlag<2, PIPE_FIX>(IDX_FLAG_S_1);
        }

        // Prefetch tile (b + 1) K from L2 into 2-deep L1 while AIV processes tile b
        if (b + 1 < n_active) {
            const int32_t nslot = (b + 1) & 1;
            if (nslot == 0) {
                AscendC::CrossCoreWaitFlag(IDX_FLAG_K_0);
                auto kL1W = inQK1.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(kL1W, wsKG0[0], pK);
                inQK1.EnQue(kL1W);
            } else {
                AscendC::CrossCoreWaitFlag(IDX_FLAG_K_1);
                auto kL1W = inQK1.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(kL1W, wsKG1[0], pK);
                inQK1.EnQue(kL1W);
            }
        }
    }

    // Drain remaining FLAG_SFREE signals (strict 1-to-1 sync + guarantees ws_S idle before next group)
    const int32_t drain_start = (n_active >= 2) ? (n_active - 2) : 0;
    for (int32_t d = drain_start; d < n_active; ++d) {
        if ((d & 1) == 0) AscendC::CrossCoreWaitFlag(IDX_FLAG_SFREE_0);
        else              AscendC::CrossCoreWaitFlag(IDX_FLAG_SFREE_1);
    }

    inQQ1.FreeTensor(qL1);
}

// AIV helper: Lane 0 gathers pages [0..15] (64 blocks = 16 KiB) and Lane 1 gathers pages [16..31]
// into L2 ping-pong buffer wsKG, zeroing any out-of-range trailing pages so Cube Mmad never sees NaN.
__aicore__ inline void raw_idx_aiv_gather_k_tile(
    int32_t lane,
    int32_t ti,
    int32_t max_vis_blks,
    int32_t bt_loaded_pages,
    int64_t bt_row,
    const AscendC::GlobalTensor<bfloat16_t>& ikG,
    const AscendC::GlobalTensor<bfloat16_t>& wsKG,
    const AscendC::GlobalTensor<int32_t>& btG,
    AscendC::LocalTensor<int32_t>& btCache,
    AscendC::LocalTensor<int32_t>& i32Tmp,
    AscendC::LocalTensor<bfloat16_t>& kHalfBuf)
{
    constexpr int32_t HALF_PAGES = RAW_IDX_PAGES_TILE / 2;          // 16
    constexpr int32_t HALF_ELEMS = HALF_PAGES * 4 * RAW_IDX_D;      // 8192 BF16 (16 KiB)
    const int32_t b_start = ti * RAW_IDX_BN;
    int32_t valid_blks = max_vis_blks - b_start;
    if (valid_blks > RAW_IDX_BN) valid_blks = RAW_IDX_BN;
    const int32_t n_p = (valid_blks > 0) ? ((valid_blks + 3) >> 2) : 0;
    const int32_t p_start = ti * RAW_IDX_PAGES_TILE;
    const int32_t p_lo = lane * HALF_PAGES;
    const int32_t p_hi = p_lo + HALF_PAGES;
    const int32_t my_valid_p = (n_p > p_lo) ? ((n_p < p_hi) ? (n_p - p_lo) : HALF_PAGES) : 0;

    if (my_valid_p < HALF_PAGES) {
        AscendC::Duplicate(kHalfBuf, static_cast<bfloat16_t>(0.0f), HALF_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
    }

    if (my_valid_p > 0) {
        AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
        AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
        for (int32_t lp = 0; lp < my_valid_p; ++lp) {
            int32_t pg = p_start + p_lo + lp;
            int32_t phys = 0;
            if (pg < bt_loaded_pages) {
                phys = btCache.GetValue(pg);
            } else {
                AscendC::DataCopyPad(i32Tmp, btG[bt_row + pg], cp1i32, pad32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                phys = i32Tmp.GetValue(0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
            }
            AscendC::DataCopy(
                kHalfBuf[lp * 4 * RAW_IDX_D],
                ikG[static_cast<int64_t>(phys) * 4 * RAW_IDX_D],
                4 * RAW_IDX_D);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
    }

    AscendC::DataCopy(wsKG[p_lo * 4 * RAW_IDX_D], kHalfBuf, HALF_ELEMS);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
}

__aicore__ inline void raw_idx_store_row(
    const AscendC::GlobalTensor<float>& scG,
    int64_t dst_off,
    const AscendC::LocalTensor<float>& src,
    int32_t b_cnt,
    bool aligned_full)
{
    if (aligned_full) {
        AscendC::DataCopy(scG[dst_off], src, RAW_IDX_BN);
    } else {
        AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(b_cnt * 4), 0, 0, 0};
        AscendC::DataCopyPad(scG[dst_off], src, cpOut);
    }
}

}  // namespace

extern "C" __global__ __aicore__ void raw_910c_mix_qsa_idx_score(
    GM_ADDR idx_q_gm,
    GM_ADDR idx_k_comp_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR scores_out_gm,
    GM_ADDR ws_gm,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_blks,
    int32_t q_group_arg,
    int32_t tile_splits_arg)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (num_rows <= 0 || max_pages <= 0 || max_blks <= 0) return;

    int32_t q_group = (q_group_arg > 1) ? q_group_arg : 1;
    if (q_group > RAW_IDX_MAX_QG) q_group = RAW_IDX_MAX_QG;
    const int32_t n_tiles = (max_blks + (RAW_IDX_BN - 1)) / RAW_IDX_BN;
    int32_t tile_splits = (tile_splits_arg > 1) ? tile_splits_arg : 1;
    if (tile_splits > n_tiles) tile_splits = n_tiles;

    const int64_t n_chunks = (static_cast<int64_t>(num_rows) + q_group - 1) / q_group;
    const int64_t total_tasks = n_chunks * static_cast<int64_t>(tile_splits);

    AscendC::InitSocState();
    int32_t n_aic = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t core = static_cast<int32_t>(AscendC::GetBlockIdx());
    if ASCEND_IS_AIV {
        core >>= 1;
    }
    if (static_cast<int64_t>(core) >= total_tasks) return;

    __gm__ uint8_t* ws_base =
        reinterpret_cast<__gm__ uint8_t*>(ws_gm) + static_cast<int64_t>(core) * RAW_IDX_WS_STRIDE;

    AscendC::GlobalTensor<bfloat16_t> iqG, ikG;
    AscendC::GlobalTensor<int32_t> btG, posG, seqG;
    AscendC::GlobalTensor<float> scG;
    iqG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_gm));
    ikG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_comp_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    seqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    scG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores_out_gm));

    AscendC::GlobalTensor<float> wsSG0, wsSG1;
    AscendC::GlobalTensor<bfloat16_t> wsKG0, wsKG1;
    wsSG0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + RAW_IDX_WS_S_OFF));
    wsSG1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + RAW_IDX_WS_S_OFF) + RAW_IDX_S_ELEMS);
    wsKG0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_IDX_WS_K_OFF));
    wsKG1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_IDX_WS_K_OFF) + RAW_IDX_K_ELEMS);

    const int32_t t_per = (n_tiles + (tile_splits - 1)) / tile_splits;

    if ASCEND_IS_AIC {
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::A1, 1> inQQ1;
        AscendC::TQue<AscendC::QuePosition::B1, 2> inQK1;
        AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
        AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

        pipe.InitBuffer(inQQ1, 1, RAW_IDX_MAX_BM * RAW_IDX_D * sizeof(bfloat16_t));   // 16 KiB
        pipe.InitBuffer(inQK1, 2, RAW_IDX_K_ELEMS * sizeof(bfloat16_t));              // 64 KiB
        pipe.InitBuffer(inQA2, 2, RAW_IDX_MAX_BM * RAW_IDX_D * sizeof(bfloat16_t));   // 32 KiB
        pipe.InitBuffer(inQB2, 2, RAW_IDX_K_ELEMS * sizeof(bfloat16_t));              // 64 KiB
        pipe.InitBuffer(outQCO1, 2, RAW_IDX_S_ELEMS * sizeof(float));                 // 64 KiB

        for (int64_t tid = core; tid < total_tasks; tid += n_aic) {
            int64_t chunk_id = tid / tile_splits;
            int32_t sp = static_cast<int32_t>(tid % tile_splits);
            int32_t t_beg = sp * t_per;
            int32_t t_end = t_beg + t_per;
            if (t_end > n_tiles) t_end = n_tiles;
            if (t_beg >= t_end) continue;

            int32_t r_beg = static_cast<int32_t>(chunk_id * q_group);
            int32_t r_end = r_beg + q_group;
            if (r_end > num_rows) r_end = num_rows;
            int32_t chunk_len = r_end - r_beg;

            int32_t seqs[RAW_IDX_MAX_QG];
            int32_t vis[RAW_IDX_MAX_QG];
            bool all_same_seq = (chunk_len > 1);
            for (int32_t i = 0; i < chunk_len; ++i) {
                int32_t pv = raw_idx_aic_read_i32(posG, r_beg + i);
                int32_t sv = raw_idx_aic_read_i32(seqG, r_beg + i);
                vis[i] = raw_idx_clamp_vis_blks(pv, max_pages, max_blks);
                seqs[i] = sv;
                if (i > 0 && sv != seqs[0]) all_same_seq = false;
            }

            int32_t n_sub = all_same_seq ? 1 : chunk_len;
            for (int32_t sg = 0; sg < n_sub; ++sg) {
                int32_t r0 = all_same_seq ? r_beg : (r_beg + sg);
                int32_t ng = all_same_seq ? chunk_len : 1;
                int32_t max_vis = 0;
                for (int32_t i = 0; i < ng; ++i) {
                    int32_t v = all_same_seq ? vis[i] : vis[sg];
                    if (v > max_vis) max_vis = v;
                }
                int32_t t_vis_end = (max_vis > 0) ? ((max_vis + (RAW_IDX_BN - 1)) / RAW_IDX_BN) : 0;
                int32_t t_act_end = (t_vis_end < t_end) ? t_vis_end : t_end;
                int32_t n_active = (t_act_end > t_beg) ? (t_act_end - t_beg) : 0;
                raw_idx_aic_run_group(
                    r0, ng, n_active, iqG, wsSG0, wsSG1, wsKG0, wsKG1,
                    inQQ1, inQK1, inQA2, inQB2, outQCO1);
            }
        }
        return;
    }

    // =========================================================================
    // AIV side (2 paired lanes per AIC core):
    //   - Parallel K-page gather into L2 ping-pong ws_K[0..1] (Lane 0 = first 16 pages, Lane 1 = next 16)
    //   - Vector ReLU + 4-head sum + causal mask + contiguous FP32 writeback to scores_out_gm
    //   - Direct -1e30f fill on masked causal upper-triangle tiles (zero AIC work)
    // =========================================================================
    const int32_t lane = static_cast<int32_t>(AscendC::GetSubBlockIdx());
    constexpr int32_t MAX_MY_R     = 8;
    constexpr int32_t BT_CACHE_CAP = 2048;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 96 * 1024);
    uint32_t off = 0;
    auto sF       = raw_idx_ub_alloc<float>(ub, MAX_MY_R * RAW_IDX_H * RAW_IDX_BN, off);   // 16 KiB
    auto outF     = raw_idx_ub_alloc<float>(ub, MAX_MY_R * RAW_IDX_BN, off);               // 4 KiB
    auto negInfF  = raw_idx_ub_alloc<float>(ub, RAW_IDX_BN, off);                          // 512 B
    auto kHalfBuf = raw_idx_ub_alloc<bfloat16_t>(ub, (RAW_IDX_K_ELEMS / 2), off);          // 16 KiB
    auto btCache  = raw_idx_ub_alloc<int32_t>(ub, BT_CACHE_CAP, off);                      // 8 KiB
    auto i32Buf   = raw_idx_ub_alloc<int32_t>(ub, 64, off);                                // 256 B

    AscendC::Duplicate(negInfF, -1.0e30f, RAW_IDX_BN);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    const bool stride_aligned = ((max_blks & 7) == 0);

    int32_t bt_loaded_seq = -1;
    int32_t bt_loaded_pages = 0;

    for (int64_t tid = core; tid < total_tasks; tid += n_aic) {
        int64_t chunk_id = tid / tile_splits;
        int32_t sp = static_cast<int32_t>(tid % tile_splits);
        int32_t t_beg = sp * t_per;
        int32_t t_end = t_beg + t_per;
        if (t_end > n_tiles) t_end = n_tiles;
        if (t_beg >= t_end) continue;

        int32_t r_beg = static_cast<int32_t>(chunk_id * q_group);
        int32_t r_end = r_beg + q_group;
        if (r_end > num_rows) r_end = num_rows;
        int32_t chunk_len = r_end - r_beg;

        {
            AscendC::DataCopyExtParams cpC{1, static_cast<uint32_t>(chunk_len * 4), 0, 0, 0};
            AscendC::DataCopyPad(i32Buf[0], posG[r_beg], cpC, pad32);
            AscendC::DataCopyPad(i32Buf[32], seqG[r_beg], cpC, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        int32_t seqs[RAW_IDX_MAX_QG];
        int32_t vis[RAW_IDX_MAX_QG];
        bool all_same_seq = (chunk_len > 1);
        for (int32_t i = 0; i < chunk_len; ++i) {
            int32_t pv = i32Buf.GetValue(i);
            int32_t sv = i32Buf.GetValue(32 + i);
            vis[i] = raw_idx_clamp_vis_blks(pv, max_pages, max_blks);
            seqs[i] = sv;
            if (i > 0 && sv != seqs[0]) all_same_seq = false;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        int32_t n_sub = all_same_seq ? 1 : chunk_len;
        for (int32_t sg = 0; sg < n_sub; ++sg) {
            int32_t r0 = all_same_seq ? r_beg : (r_beg + sg);
            int32_t ng = all_same_seq ? chunk_len : 1;
            int32_t seq_i = all_same_seq ? seqs[0] : seqs[sg];

            int32_t row_vis[RAW_IDX_MAX_QG];
            int32_t max_vis = 0;
            for (int32_t i = 0; i < ng; ++i) {
                int32_t v = all_same_seq ? vis[i] : vis[sg];
                row_vis[i] = v;
                if (v > max_vis) max_vis = v;
            }

            int32_t r_half = (ng + 1) >> 1;
            int32_t my_r0 = (lane == 0) ? 0 : r_half;
            int32_t my_ng = (lane == 0) ? r_half : (ng - r_half);

            int32_t t_vis_end = (max_vis > 0) ? ((max_vis + (RAW_IDX_BN - 1)) / RAW_IDX_BN) : 0;
            int32_t t_act_end = (t_vis_end < t_end) ? t_vis_end : t_end;
            int32_t n_active = (t_act_end > t_beg) ? (t_act_end - t_beg) : 0;

            if (n_active > 0) {
                int64_t bt_row = static_cast<int64_t>(seq_i) * max_pages;
                int32_t need_p = (max_vis + 3) >> 2;
                int32_t cap_p = (max_pages < BT_CACHE_CAP) ? max_pages : BT_CACHE_CAP;
                if (need_p > cap_p) need_p = cap_p;
                if (seq_i != bt_loaded_seq || need_p > bt_loaded_pages) {
                    AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(need_p * 4), 0, 0, 0};
                    AscendC::DataCopyPad(btCache, btG[bt_row], cpBt, pad32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                    bt_loaded_seq = seq_i;
                    bt_loaded_pages = need_p;
                }

                // Gather tile 0 into ws_K[0] and signal AIC
                raw_idx_aiv_gather_k_tile(
                    lane, t_beg, max_vis, bt_loaded_pages, bt_row,
                    ikG, wsKG0, btG, btCache, i32Buf, kHalfBuf);
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(IDX_FLAG_K_0);

                for (int32_t b = 0; b < n_active; ++b) {
                    const int32_t slot = b & 1;
                    const int32_t ti = t_beg + b;
                    const int32_t b_start = ti * RAW_IDX_BN;
                    int32_t b_cnt = max_blks - b_start;
                    if (b_cnt > RAW_IDX_BN) b_cnt = RAW_IDX_BN;

                    // Overlap gathering tile (b + 1) into ws_K[nslot] while AIC computes tile b!
                    // Safe for b >= 1 because in iteration (b - 1) we already waited IDX_FLAG_S[nslot],
                    // which guarantees AIC finished reading ws_K[nslot] in iteration (b - 1).
                    if (b + 1 < n_active) {
                        const int32_t nslot = (b + 1) & 1;
                        raw_idx_aiv_gather_k_tile(
                            lane, ti + 1, max_vis, bt_loaded_pages, bt_row,
                            ikG, (nslot == 0) ? wsKG0 : wsKG1, btG, btCache, i32Buf, kHalfBuf);
                        if (nslot == 0) AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(IDX_FLAG_K_0);
                        else            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(IDX_FLAG_K_1);
                    }

                    // Wait for AIC Q@K^T tile b in ws_S[slot]
                    if (slot == 0) AscendC::CrossCoreWaitFlag(IDX_FLAG_S_0);
                    else           AscendC::CrossCoreWaitFlag(IDX_FLAG_S_1);

                    if (my_ng > 0) {
                        if (slot == 0) {
                            AscendC::DataCopy(
                                sF, wsSG0[my_r0 * RAW_IDX_H * RAW_IDX_BN], my_ng * RAW_IDX_H * RAW_IDX_BN);
                        } else {
                            AscendC::DataCopy(
                                sF, wsSG1[my_r0 * RAW_IDX_H * RAW_IDX_BN], my_ng * RAW_IDX_H * RAW_IDX_BN);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    }

                    // Immediately release ws_S[slot] for AIC once MTE2 read finishes!
                    if (slot == 0) AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(IDX_FLAG_SFREE_0);
                    else           AscendC::CrossCoreSetFlag<2, PIPE_MTE2>(IDX_FLAG_SFREE_1);

                    if (my_ng > 0) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                        // Vector ReLU + 4-head sum across all my_ng rows
                        AscendC::Maxs(sF, sF, 0.0f, my_ng * RAW_IDX_H * RAW_IDX_BN);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (int32_t i = 0; i < my_ng; ++i) {
                            int32_t base = i * RAW_IDX_H * RAW_IDX_BN;
                            AscendC::Add(sF[base], sF[base], sF[base + RAW_IDX_BN], RAW_IDX_BN);
                            AscendC::Add(sF[base + 2 * RAW_IDX_BN],
                                         sF[base + 2 * RAW_IDX_BN], sF[base + 3 * RAW_IDX_BN], RAW_IDX_BN);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        for (int32_t i = 0; i < my_ng; ++i) {
                            int32_t base = i * RAW_IDX_H * RAW_IDX_BN;
                            AscendC::Add(outF[i * RAW_IDX_BN], sF[base], sF[base + 2 * RAW_IDX_BN], RAW_IDX_BN);
                        }
                        AscendC::PipeBarrier<PIPE_V>();

                        // Apply causal / visibility mask
                        bool any_partial = false;
                        for (int32_t i = 0; i < my_ng; ++i) {
                            int32_t vc = row_vis[my_r0 + i] - b_start;
                            if (vc <= 0) {
                                AscendC::Duplicate(outF[i * RAW_IDX_BN], -1.0e30f, RAW_IDX_BN);
                            } else if (vc < b_cnt) {
                                any_partial = true;
                            }
                        }
                        if (any_partial) {
                            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                            for (int32_t i = 0; i < my_ng; ++i) {
                                int32_t vc = row_vis[my_r0 + i] - b_start;
                                if (vc > 0 && vc < b_cnt) {
                                    int32_t rbase = i * RAW_IDX_BN;
                                    for (int32_t j = vc; j < b_cnt; ++j) {
                                        outF.SetValue(rbase + j, -1.0e30f);
                                    }
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
                        } else {
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                        }

                        const bool aligned_full = (b_cnt == RAW_IDX_BN) && stride_aligned;
                        for (int32_t i = 0; i < my_ng; ++i) {
                            int64_t dst_off =
                                static_cast<int64_t>(r0 + my_r0 + i) * max_blks + b_start;
                            raw_idx_store_row(scG, dst_off, outF[i * RAW_IDX_BN], b_cnt, aligned_full);
                        }
                        if (any_partial) {
                            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    }
                }
            }

            // Fill remaining masked causal upper-triangle tiles [t_beg + n_active .. t_end) with -1e30f
            if (my_ng > 0 && (t_beg + n_active < t_end)) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                for (int32_t ti = t_beg + n_active; ti < t_end; ++ti) {
                    const int32_t b_start = ti * RAW_IDX_BN;
                    int32_t b_cnt = max_blks - b_start;
                    if (b_cnt > RAW_IDX_BN) b_cnt = RAW_IDX_BN;
                    const bool aligned_full = (b_cnt == RAW_IDX_BN) && stride_aligned;
                    for (int32_t i = 0; i < my_ng; ++i) {
                        int64_t dst_off =
                            static_cast<int64_t>(r0 + my_r0 + i) * max_blks + b_start;
                        raw_idx_store_row(scG, dst_off, negInfF, b_cnt, aligned_full);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            }
        }
    }
}
