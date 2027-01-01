// Cube-Accelerated MIX_AIC_1_2 Paged GQA & Block-4 Sparse Attention for Ascend 910C (Ascend910_9392).
//
// Exploits 24 AIC Cube cores + 48 paired AIV cores (KV_BLK = 64 tokens, D = 256, BM = 16):
//   - Dense Paged path (sparse_blks == nullptr):
//       * When num_splits == 1 and Hq <= 8, groups Q_GROUP = 16 / Hq consecutive same-sequence
//         query rows (e.g. 5 rows x 3 heads = 15 <= 16 for Qwen3.8-Flash-Next TP=8) into one
//         16x256 Cube tile with exact causal masking -> 5x lower KV HBM traffic in Prefill!
//       * AIC directly gathers 4 pages (64 KV tokens) from HBM into 2-deep L1 via Nd2NzParams
//         (zero AIV gather), executes Mmad(16, 64, 256) for Q@K^T and Mmad(16, 256, 64) for P@V.
//   - Sparse Block-4 path (sparse_blks != nullptr, max_sparse_blks > 0):
//       * Paired AIV Lane 0 gathers 16 Block-4 K blocks (64 tokens = 32 KB) and Lane 1 gathers
//         16 Block-4 V blocks (64 tokens = 32 KB) in parallel into 2-slot L2 ping-pong buffers,
//         overlapping gather(b+1) with AIC Cube P@V(b); trailing open-group (vis_len & 3) tokens
//         are included on the final split.
//   - Supports both num_splits == 1 (fused O/l -> BF16 -> * sigmoid(gate) -> out_gm) and
//     num_splits > 1 (writes part_o/part_m/part_l directly for qwen4_qsa_paged_gqa_splitk_reduce).
//
// Per-AIC L2-resident workspace: 192 KiB/core (4.5 MiB for 24 AICs << 192 MiB L2).

#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_QSA_D         = 256;
constexpr int32_t RAW_QSA_PAGE_TOK  = 16;
constexpr int32_t RAW_QSA_KV_BLK    = 64;   // 4 dense pages or 16 sparse Block-4 blocks
constexpr int32_t RAW_QSA_BM        = 16;
constexpr int32_t RAW_QSA_MAX_NQ    = 16;

// Per-AIC L2 workspace layout (total 192 KiB = 196608 B, all sections >= 4 KiB aligned):
//   [0,       8 KiB) : ws_S[2] (2 * 16 * 64 * 4B FP32)
//   [8 KiB,  12 KiB) : ws_P[2] (2 * 16 * 64 * 2B BF16)
//   [12 KiB, 44 KiB) : ws_O[2] (2 * 16 * 256 * 4B FP32)
//   [44 KiB,108 KiB) : ws_K[2] (2 * 64 * 256 * 2B BF16, sparse gather)
//   [108KiB,172 KiB) : ws_V[2] (2 * 64 * 256 * 2B BF16, sparse gather)
constexpr int64_t RAW_QSA_WS_STRIDE   = 192 * 1024;
constexpr int64_t RAW_QSA_WS_S_OFF    = 0;
constexpr int64_t RAW_QSA_WS_P_OFF    = 8 * 1024;
constexpr int64_t RAW_QSA_WS_O_OFF    = 12 * 1024;
constexpr int64_t RAW_QSA_WS_K_OFF    = 44 * 1024;
constexpr int64_t RAW_QSA_WS_V_OFF    = 108 * 1024;

constexpr int32_t RAW_QSA_S_ELEMS     = RAW_QSA_BM * RAW_QSA_KV_BLK;      // 1024
constexpr int32_t RAW_QSA_O_ELEMS     = RAW_QSA_BM * RAW_QSA_D;           // 4096
constexpr int32_t RAW_QSA_KV_ELEMS    = RAW_QSA_KV_BLK * RAW_QSA_D;       // 16384

// CrossCore mode-2 flags (distinct per event x ping-pong slot)
constexpr uint16_t FLAG_KV_0 = 4;
constexpr uint16_t FLAG_KV_1 = 5;
constexpr uint16_t FLAG_S_0  = 6;
constexpr uint16_t FLAG_S_1  = 7;
constexpr uint16_t FLAG_P_0  = 8;
constexpr uint16_t FLAG_P_1  = 9;
constexpr uint16_t FLAG_O_0  = 10;
constexpr uint16_t FLAG_O_1  = 11;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_qsa_ub_alloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, int32_t elems, uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(static_cast<uint32_t>(elems), off);
    uint32_t bytes = static_cast<uint32_t>(elems) * sizeof(T);
    off += (bytes + 31u) & ~31u;
    return t;
}

__aicore__ inline void raw_qsa_sigmoid(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    AscendC::Muls(tmp, src, -1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(tmp, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp, tmp, 1.0f, count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Reciprocal(dst, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline int32_t raw_qsa_clamp_vis(int32_t pos, int32_t max_pages) {
    if (pos < 0 || max_pages <= 0) return 0;
    const int64_t cap = static_cast<int64_t>(max_pages) * RAW_QSA_PAGE_TOK;
    const int64_t v = static_cast<int64_t>(pos) + 1;
    const int64_t clamped = (v > cap) ? cap : v;
    return static_cast<int32_t>(clamped > 2147483647ll ? 2147483647ll : clamped);
}

__aicore__ inline int32_t raw_qsa_aic_read_i32(
    const AscendC::GlobalTensor<int32_t>& g, int64_t idx)
{
    AscendC::DataCacheCleanAndInvalid<
        int32_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(g[idx]);
    return g.GetValue(idx);
}

// AIC helper: load 4 dense pages (up to 64 KV tokens) directly from paged HBM cache into L1 NZ.
// Unused trailing page slots reuse phys0 (guaranteed valid/finite) while AIV masks P=0 -> zero NaN.
__aicore__ inline void raw_qsa_aic_enqueue_dense_kv(
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQKV1,
    const AscendC::GlobalTensor<bfloat16_t>& kcG,
    const AscendC::GlobalTensor<bfloat16_t>& vcG,
    const AscendC::GlobalTensor<int32_t>& btG,
    int64_t bt_row,
    int32_t p_start,
    int32_t p_end,
    int32_t max_vis_len,
    int32_t phys_fallback)
{
    auto kvL1 = inQKV1.AllocTensor<bfloat16_t>();
    int32_t valid_phys = phys_fallback;
    for (int32_t j = 0; j < 4; ++j) {
        int32_t pg = p_start + j;
        int32_t phys = valid_phys;
        if (pg < p_end) {
            phys = raw_qsa_aic_read_i32(btG, bt_row + pg);
            if (j == 0) valid_phys = phys;
        }
        int64_t gm_off = static_cast<int64_t>(phys) * RAW_QSA_PAGE_TOK * RAW_QSA_D;
        AscendC::Nd2NzParams pKv;
        pKv.ndNum = 1;
        pKv.nValue = static_cast<uint16_t>(RAW_QSA_PAGE_TOK);
        pKv.dValue = static_cast<uint16_t>(RAW_QSA_D);
        pKv.srcNdMatrixStride = 0;
        pKv.srcDValue = static_cast<uint16_t>(RAW_QSA_D);
        pKv.dstNzC0Stride = static_cast<uint16_t>(RAW_QSA_KV_BLK);
        pKv.dstNzNStride = 1;
        pKv.dstNzMatrixStride = 0;
        AscendC::DataCopy(kvL1[j * 256], kcG[gm_off], pKv);
        AscendC::DataCopy(kvL1[RAW_QSA_KV_ELEMS + j * 256], vcG[gm_off], pKv);
    }
    (void)max_vis_len;
    inQKV1.EnQue(kvL1);
}

// AIC helper: load pre-gathered [64, 256] K and V from L2 workspace into L1 NZ (2 contiguous DMAs).
__aicore__ inline void raw_qsa_aic_enqueue_sparse_kv(
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQKV1,
    const AscendC::GlobalTensor<bfloat16_t>& wsKG,
    const AscendC::GlobalTensor<bfloat16_t>& wsVG)
{
    auto kvL1 = inQKV1.AllocTensor<bfloat16_t>();
    AscendC::Nd2NzParams pKv;
    pKv.ndNum = 1;
    pKv.nValue = static_cast<uint16_t>(RAW_QSA_KV_BLK);
    pKv.dValue = static_cast<uint16_t>(RAW_QSA_D);
    pKv.srcNdMatrixStride = 0;
    pKv.srcDValue = static_cast<uint16_t>(RAW_QSA_D);
    pKv.dstNzC0Stride = static_cast<uint16_t>(RAW_QSA_KV_BLK);
    pKv.dstNzNStride = 1;
    pKv.dstNzMatrixStride = 0;
    AscendC::DataCopy(kvL1[0], wsKG[0], pKv);
    AscendC::DataCopy(kvL1[RAW_QSA_KV_ELEMS], wsVG[0], pKv);
    inQKV1.EnQue(kvL1);
}

// AIC core: execute Q@K^T and P@V across `n_blks` 64-token KV blocks for `[r0 .. r0 + ng - 1]`.
__aicore__ inline void raw_qsa_aic_run_group(
    int32_t r0,
    int32_t ng,
    int32_t Hq,
    int32_t seq_i,
    int32_t max_pages,
    int32_t max_vis_len,
    int32_t p_beg,
    int32_t p_end,
    bool is_sparse,
    int32_t n_blks,
    const AscendC::GlobalTensor<bfloat16_t>& qG,
    const AscendC::GlobalTensor<bfloat16_t>& kcG,
    const AscendC::GlobalTensor<bfloat16_t>& vcG,
    const AscendC::GlobalTensor<int32_t>& btG,
    const AscendC::GlobalTensor<float>& wsSG0,
    const AscendC::GlobalTensor<float>& wsSG1,
    const AscendC::GlobalTensor<bfloat16_t>& wsPG0,
    const AscendC::GlobalTensor<bfloat16_t>& wsPG1,
    const AscendC::GlobalTensor<float>& wsOG0,
    const AscendC::GlobalTensor<float>& wsOG1,
    const AscendC::GlobalTensor<bfloat16_t>& wsKG0,
    const AscendC::GlobalTensor<bfloat16_t>& wsKG1,
    const AscendC::GlobalTensor<bfloat16_t>& wsVG0,
    const AscendC::GlobalTensor<bfloat16_t>& wsVG1,
    AscendC::TQue<AscendC::QuePosition::A1, 1>& inQQ1,
    AscendC::TQue<AscendC::QuePosition::A1, 1>& inQP1,
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQKV1,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1)
{
    if (n_blks <= 0) return;

    const int32_t cur_m = ng * Hq;
    const int64_t q_off = static_cast<int64_t>(r0) * Hq * RAW_QSA_D;
    const int64_t bt_row = static_cast<int64_t>(seq_i) * max_pages;

    // Load Q [cur_m, 256] once into L1 (8 KiB) for all KV blocks in this group.
    {
        auto qL1W = inQQ1.AllocTensor<bfloat16_t>();
        AscendC::Nd2NzParams pQ;
        pQ.ndNum = 1;
        pQ.nValue = static_cast<uint16_t>(cur_m);
        pQ.dValue = static_cast<uint16_t>(RAW_QSA_D);
        pQ.srcNdMatrixStride = 0;
        pQ.srcDValue = static_cast<uint16_t>(RAW_QSA_D);
        pQ.dstNzC0Stride = static_cast<uint16_t>(RAW_QSA_BM);
        pQ.dstNzNStride = 1;
        pQ.dstNzMatrixStride = 0;
        AscendC::DataCopy(qL1W, qG[q_off], pQ);
        inQQ1.EnQue(qL1W);
    }
    auto qL1 = inQQ1.DeQue<bfloat16_t>();

    int32_t phys_fallback = 0;
    if (!is_sparse) {
        phys_fallback = raw_qsa_aic_read_i32(btG, bt_row + p_beg);
        raw_qsa_aic_enqueue_dense_kv(
            inQKV1, kcG, vcG, btG, bt_row, p_beg, p_end, max_vis_len, phys_fallback);
    } else {
        AscendC::CrossCoreWaitFlag(FLAG_KV_0);
        raw_qsa_aic_enqueue_sparse_kv(inQKV1, wsKG0, wsVG0);
    }

    AscendC::LoadData2DParams ldpQ;
    ldpQ.startIndex = 0;
    ldpQ.repeatTimes = 16;  // 256 / 16
    ldpQ.srcStride = 1;
    ldpQ.dstGap = 0;
    ldpQ.ifTranspose = false;

    AscendC::LoadData2DParams ldpK;
    ldpK.startIndex = 0;
    ldpK.repeatTimes = 64;  // (256 / 16) * (64 / 16)
    ldpK.srcStride = 1;
    ldpK.dstGap = 0;
    ldpK.ifTranspose = false;

    AscendC::LoadData2DParams ldpP;
    ldpP.startIndex = 0;
    ldpP.repeatTimes = 4;   // 64 / 16
    ldpP.srcStride = 1;
    ldpP.dstGap = 0;
    ldpP.ifTranspose = false;

    AscendC::LoadData2DParams ldpV;
    ldpV.startIndex = 0;
    ldpV.repeatTimes = 16;  // 256 / 16 N-blocks
    ldpV.srcStride = 4;     // 64 / 16 K-blocks
    ldpV.dstGap = 0;
    ldpV.ifTranspose = true;

    for (int32_t b = 0; b < n_blks; ++b) {
        const int32_t slot = b & 1;

        // Dense path prefetches next block's 4 pages directly from HBM into L1 while computing block b.
        if (!is_sparse && (b + 1 < n_blks)) {
            raw_qsa_aic_enqueue_dense_kv(
                inQKV1, kcG, vcG, btG, bt_row,
                p_beg + (b + 1) * 4, p_end, max_vis_len, phys_fallback);
        }

        auto kvL1 = inQKV1.DeQue<bfloat16_t>();

        // 1. Cube S = Q [16, 256] @ K [64, 256]^T -> FP32 [cur_m, 64]
        {
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            AscendC::LoadData(l0a, qL1, ldpQ);
            AscendC::LoadData(l0b, kvL1[0], ldpK);
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);

            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0cS = outQCO1.AllocTensor<float>();

            AscendC::MmadParams mpS;
            mpS.m = RAW_QSA_BM;
            mpS.n = RAW_QSA_KV_BLK;
            mpS.k = RAW_QSA_D;
            mpS.cmatrixInitVal = true;
            mpS.cmatrixSource = false;
            AscendC::Mmad(l0cS, l0aC, l0bC, mpS);

            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);

            outQCO1.EnQue(l0cS);
            auto l0cOut = outQCO1.DeQue<float>();
            AscendC::FixpipeParamsV220 fpS;
            fpS.nSize = RAW_QSA_KV_BLK;
            fpS.mSize = static_cast<uint16_t>(cur_m);
            fpS.srcStride = RAW_QSA_BM;
            fpS.dstStride = RAW_QSA_KV_BLK;
            fpS.ndNum = 1;
            fpS.srcNdStride = 0;
            fpS.dstNdStride = 0;
            if (slot == 0) {
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsSG0[0], l0cOut, fpS);
                outQCO1.FreeTensor(l0cOut);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FLAG_S_0);
            } else {
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsSG1[0], l0cOut, fpS);
                outQCO1.FreeTensor(l0cOut);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FLAG_S_1);
            }
        }

        // 2. Wait for AIV softmax P_bf16 [cur_m, 64] in L2 workspace
        if (slot == 0) AscendC::CrossCoreWaitFlag(FLAG_P_0);
        else           AscendC::CrossCoreWaitFlag(FLAG_P_1);

        {
            auto pL1W = inQP1.AllocTensor<bfloat16_t>();
            AscendC::Nd2NzParams pP;
            pP.ndNum = 1;
            pP.nValue = static_cast<uint16_t>(cur_m);
            pP.dValue = static_cast<uint16_t>(RAW_QSA_KV_BLK);
            pP.srcNdMatrixStride = 0;
            pP.srcDValue = static_cast<uint16_t>(RAW_QSA_KV_BLK);
            pP.dstNzC0Stride = static_cast<uint16_t>(RAW_QSA_BM);
            pP.dstNzNStride = 1;
            pP.dstNzMatrixStride = 0;
            if (slot == 0) AscendC::DataCopy(pL1W, wsPG0[0], pP);
            else           AscendC::DataCopy(pL1W, wsPG1[0], pP);
            inQP1.EnQue(pL1W);
        }

        // 3. Cube O_tile = P [16, 64] @ V [64, 256] -> FP32 [cur_m, 256]
        {
            auto pL1 = inQP1.DeQue<bfloat16_t>();
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            AscendC::LoadData(l0a, pL1, ldpP);
            for (int32_t rk = 0; rk < 4; ++rk) {
                AscendC::LoadData(
                    l0b[rk * 16 * 256],
                    kvL1[RAW_QSA_KV_ELEMS + rk * 256],
                    ldpV);
            }
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            inQP1.FreeTensor(pL1);

            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0cO = outQCO1.AllocTensor<float>();

            AscendC::MmadParams mpO;
            mpO.m = RAW_QSA_BM;
            mpO.n = RAW_QSA_D;
            mpO.k = RAW_QSA_KV_BLK;
            mpO.cmatrixInitVal = true;
            mpO.cmatrixSource = false;
            AscendC::Mmad(l0cO, l0aC, l0bC, mpO);

            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            inQKV1.FreeTensor(kvL1);

            outQCO1.EnQue(l0cO);
            auto l0cOut = outQCO1.DeQue<float>();
            AscendC::FixpipeParamsV220 fpO;
            fpO.nSize = RAW_QSA_D;
            fpO.mSize = static_cast<uint16_t>(cur_m);
            fpO.srcStride = RAW_QSA_BM;
            fpO.dstStride = RAW_QSA_D;
            fpO.ndNum = 1;
            fpO.srcNdStride = 0;
            fpO.dstNdStride = 0;
            if (slot == 0) {
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsOG0[0], l0cOut, fpO);
                outQCO1.FreeTensor(l0cOut);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FLAG_O_0);
            } else {
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsOG1[0], l0cOut, fpO);
                outQCO1.FreeTensor(l0cOut);
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(FLAG_O_1);
            }
        }

        // Sparse path waits for AIV's overlapped gather of block (b + 1) and loads into L1.
        if (is_sparse && (b + 1 < n_blks)) {
            if (((b + 1) & 1) == 0) {
                AscendC::CrossCoreWaitFlag(FLAG_KV_0);
                raw_qsa_aic_enqueue_sparse_kv(inQKV1, wsKG0, wsVG0);
            } else {
                AscendC::CrossCoreWaitFlag(FLAG_KV_1);
                raw_qsa_aic_enqueue_sparse_kv(inQKV1, wsKG1, wsVG1);
            }
        }
    }

    inQQ1.FreeTensor(qL1);
}

// AIV helper: gather 1 sparse Cube block (up to 16 Block-4 blocks or 1 trailing open-group tail)
// into L2 workspace (Lane 0 -> ws_K, Lane 1 -> ws_V), zeroing unused rows to prevent NaN.
__aicore__ inline void raw_qsa_aiv_gather_sparse_blk(
    int32_t lane,
    int32_t blk_idx,
    int32_t n_sb_blks,
    int32_t sb_beg,
    int32_t sb_end,
    int32_t sb_cached,
    int32_t vis_len,
    int32_t full_blks,
    int32_t bt_loaded_pages,
    int64_t bt_row,
    int64_t sb_row,
    const AscendC::GlobalTensor<bfloat16_t>& cacheG,  // kcG for lane 0, vcG for lane 1
    const AscendC::GlobalTensor<bfloat16_t>& wsOutG,  // wsKG for lane 0, wsVG for lane 1
    const AscendC::GlobalTensor<int32_t>& btG,
    const AscendC::GlobalTensor<int32_t>& sbG,
    AscendC::LocalTensor<int32_t>& btCache,
    AscendC::LocalTensor<int32_t>& sbCache,
    AscendC::LocalTensor<int32_t>& i32Tmp,
    AscendC::LocalTensor<bfloat16_t>& kvBuf,
    uint8_t* valid_mask_16,
    int32_t& out_tail_valid)
{
    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    const bool is_tail_blk = (blk_idx >= n_sb_blks);
    int32_t valid_cnt = 0;
    out_tail_valid = -1;

    if (!is_tail_blk) {
        int32_t bi0 = sb_beg + blk_idx * 16;
        int32_t rem = sb_end - bi0;
        if (rem > 16) rem = 16;

        bool need_zero = (rem < 16);
        int32_t b_ids[16];
        for (int32_t j = 0; j < 16; ++j) {
            int32_t blk = -1;
            if (j < rem) {
                int32_t bi = bi0 + j;
                if (bi < sb_cached) {
                    blk = sbCache.GetValue(bi);
                } else {
                    AscendC::DataCopyPad(i32Tmp, sbG[sb_row + bi], cp1i32, pad32);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
                    blk = i32Tmp.GetValue(0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID5);
                }
            }
            if (blk >= 0 && blk < full_blks) {
                b_ids[j] = blk;
                valid_mask_16[j] = 1u;
                ++valid_cnt;
            } else {
                b_ids[j] = -1;
                valid_mask_16[j] = 0u;
                need_zero = true;
            }
        }

        if (need_zero) {
            AscendC::Duplicate(kvBuf, static_cast<bfloat16_t>(0.0f), RAW_QSA_KV_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        }

        if (valid_cnt > 0) {
            for (int32_t j = 0; j < 16; ++j) {
                int32_t blk = b_ids[j];
                if (blk < 0) continue;
                int32_t pg = blk >> 2;
                int32_t sub = (blk & 3) * 4;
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
                int64_t off = (static_cast<int64_t>(phys) * RAW_QSA_PAGE_TOK + sub) * RAW_QSA_D;
                AscendC::DataCopy(kvBuf[j * 4 * RAW_QSA_D], cacheG[off], 4 * RAW_QSA_D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        }
        AscendC::DataCopy(wsOutG[0], kvBuf, RAW_QSA_KV_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    } else {
        int32_t tail_cnt = vis_len & 3;
        out_tail_valid = tail_cnt;
        for (int32_t j = 0; j < 16; ++j) valid_mask_16[j] = 0u;
        AscendC::Duplicate(kvBuf, static_cast<bfloat16_t>(0.0f), RAW_QSA_KV_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        if (tail_cnt > 0) {
            int32_t tail_start = full_blks * 4;
            int32_t pg = tail_start >> 4;
            int32_t sub = tail_start & 15;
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
            int64_t off = (static_cast<int64_t>(phys) * RAW_QSA_PAGE_TOK + sub) * RAW_QSA_D;
            AscendC::DataCopy(kvBuf[0], cacheG[off], tail_cnt * RAW_QSA_D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID5);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
        }
        AscendC::DataCopy(wsOutG[0], kvBuf, RAW_QSA_KV_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    }
    (void)lane;
}

}  // namespace

extern "C" __global__ __aicore__ void raw_910c_mix_qsa_paged_gqa(
    GM_ADDR q_gm,
    GM_ADDR gate_gm,
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    GM_ADDR block_table_gm,
    GM_ADDR positions_gm,
    GM_ADDR tok_to_seq_gm,
    GM_ADDR sparse_blks_gm,
    GM_ADDR part_o_gm,
    GM_ADDR part_m_gm,
    GM_ADDR part_l_gm,
    GM_ADDR out_gm,
    GM_ADDR ws_gm,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t num_splits,
    int32_t q_group_arg,
    float sm_scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (num_rows <= 0 || Hq <= 0 || Hq > RAW_QSA_MAX_NQ || num_splits <= 0) return;

    const bool is_sparse = (sparse_blks_gm != nullptr && max_sparse_blks > 0);
    const int32_t max_qg = RAW_QSA_BM / Hq;
    int32_t q_group = (!is_sparse && num_splits == 1 && q_group_arg > 1) ? q_group_arg : 1;
    if (q_group > max_qg) q_group = max_qg;
    if (q_group < 1) q_group = 1;
    const int64_t n_chunks = (static_cast<int64_t>(num_rows) + q_group - 1) / q_group;
    const int64_t total_tasks = n_chunks * static_cast<int64_t>(num_splits);

    AscendC::InitSocState();
    int32_t n_aic = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t core = static_cast<int32_t>(AscendC::GetBlockIdx());
    if ASCEND_IS_AIV {
        core >>= 1;
    }
    if (static_cast<int64_t>(core) >= total_tasks) return;

    __gm__ uint8_t* ws_base =
        reinterpret_cast<__gm__ uint8_t*>(ws_gm) + static_cast<int64_t>(core) * RAW_QSA_WS_STRIDE;

    AscendC::GlobalTensor<bfloat16_t> qG, gG, kcG, vcG, outG;
    AscendC::GlobalTensor<int32_t> btG, posG, seqG, sbG;
    AscendC::GlobalTensor<float> poG, pmG, plG;
    qG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_gm));
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));
    btG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    seqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_to_seq_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    if (is_sparse) {
        sbG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparse_blks_gm));
    }
    if (num_splits > 1) {
        poG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_o_gm));
        pmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_m_gm));
        plG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(part_l_gm));
    }

    AscendC::GlobalTensor<float> wsSG0, wsSG1, wsOG0, wsOG1;
    AscendC::GlobalTensor<bfloat16_t> wsPG0, wsPG1, wsKG0, wsKG1, wsVG0, wsVG1;
    wsSG0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + RAW_QSA_WS_S_OFF));
    wsSG1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + RAW_QSA_WS_S_OFF) + RAW_QSA_S_ELEMS);
    wsPG0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_QSA_WS_P_OFF));
    wsPG1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_QSA_WS_P_OFF) + RAW_QSA_S_ELEMS);
    wsOG0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + RAW_QSA_WS_O_OFF));
    wsOG1.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + RAW_QSA_WS_O_OFF) + RAW_QSA_O_ELEMS);
    wsKG0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_QSA_WS_K_OFF));
    wsKG1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_QSA_WS_K_OFF) + RAW_QSA_KV_ELEMS);
    wsVG0.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_QSA_WS_V_OFF));
    wsVG1.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + RAW_QSA_WS_V_OFF) + RAW_QSA_KV_ELEMS);

    if ASCEND_IS_AIC {
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::A1, 1> inQQ1;
        AscendC::TQue<AscendC::QuePosition::A1, 1> inQP1;
        AscendC::TQue<AscendC::QuePosition::B1, 2> inQKV1;
        AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
        AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

        pipe.InitBuffer(inQQ1, 1, RAW_QSA_BM * RAW_QSA_D * sizeof(bfloat16_t));         // 8 KiB
        pipe.InitBuffer(inQP1, 1, RAW_QSA_BM * RAW_QSA_KV_BLK * sizeof(bfloat16_t));    // 2 KiB
        pipe.InitBuffer(inQKV1, 2, 2 * RAW_QSA_KV_ELEMS * sizeof(bfloat16_t));          // 128 KiB
        pipe.InitBuffer(inQA2, 2, RAW_QSA_BM * RAW_QSA_D * sizeof(bfloat16_t));         // 16 KiB
        pipe.InitBuffer(inQB2, 2, RAW_QSA_KV_ELEMS * sizeof(bfloat16_t));               // 64 KiB
        pipe.InitBuffer(outQCO1, 2, RAW_QSA_O_ELEMS * sizeof(float));                   // 32 KiB

        for (int64_t tid = core; tid < total_tasks; tid += n_aic) {
            int64_t chunk_id = tid / num_splits;
            int32_t sp = static_cast<int32_t>(tid % num_splits);
            int32_t r_beg = static_cast<int32_t>(chunk_id * q_group);
            int32_t r_end = r_beg + q_group;
            if (r_end > num_rows) r_end = num_rows;
            int32_t chunk_len = r_end - r_beg;

            int32_t seqs[RAW_QSA_BM];
            int32_t vis[RAW_QSA_BM];
            bool all_same_seq = (chunk_len > 1);
            for (int32_t i = 0; i < chunk_len; ++i) {
                int32_t p_val = raw_qsa_aic_read_i32(posG, r_beg + i);
                int32_t s_val = raw_qsa_aic_read_i32(seqG, r_beg + i);
                vis[i] = raw_qsa_clamp_vis(p_val, max_pages);
                seqs[i] = s_val;
                if (i > 0 && s_val != seqs[0]) all_same_seq = false;
            }

            if (all_same_seq) {
                int32_t max_vis = 0;
                for (int32_t i = 0; i < chunk_len; ++i) {
                    if (vis[i] > max_vis) max_vis = vis[i];
                }
                int32_t n_pages = (max_vis + (RAW_QSA_PAGE_TOK - 1)) / RAW_QSA_PAGE_TOK;
                if (n_pages > max_pages) n_pages = max_pages;
                int32_t n_blks = (n_pages + 3) / 4;
                raw_qsa_aic_run_group(
                    r_beg, chunk_len, Hq, seqs[0], max_pages, max_vis, 0, n_pages,
                    false, n_blks,
                    qG, kcG, vcG, btG,
                    wsSG0, wsSG1, wsPG0, wsPG1, wsOG0, wsOG1, wsKG0, wsKG1, wsVG0, wsVG1,
                    inQQ1, inQP1, inQKV1, inQA2, inQB2, outQCO1);
            } else {
                for (int32_t i = 0; i < chunk_len; ++i) {
                    int32_t r = r_beg + i;
                    int32_t vlen = vis[i];
                    if (vlen <= 0) continue;
                    if (!is_sparse) {
                        int32_t n_pages = (vlen + (RAW_QSA_PAGE_TOK - 1)) / RAW_QSA_PAGE_TOK;
                        if (n_pages > max_pages) n_pages = max_pages;
                        int32_t p_per = (n_pages + (num_splits - 1)) / num_splits;
                        int32_t p_beg = sp * p_per;
                        int32_t p_end = p_beg + p_per;
                        if (p_end > n_pages) p_end = n_pages;
                        int32_t n_blks = (p_end > p_beg) ? ((p_end - p_beg + 3) / 4) : 0;
                        raw_qsa_aic_run_group(
                            r, 1, Hq, seqs[i], max_pages, vlen, p_beg, p_end,
                            false, n_blks,
                            qG, kcG, vcG, btG,
                            wsSG0, wsSG1, wsPG0, wsPG1, wsOG0, wsOG1, wsKG0, wsKG1, wsVG0, wsVG1,
                            inQQ1, inQP1, inQKV1, inQA2, inQB2, outQCO1);
                    } else {
                        int32_t sb_per = (max_sparse_blks + (num_splits - 1)) / num_splits;
                        int32_t sb_beg = sp * sb_per;
                        int32_t sb_end = sb_beg + sb_per;
                        if (sb_end > max_sparse_blks) sb_end = max_sparse_blks;
                        int32_t sb_cnt = (sb_end > sb_beg) ? (sb_end - sb_beg) : 0;
                        int32_t n_sb_blks = (sb_cnt + 15) / 16;
                        bool has_tail = (sp == num_splits - 1) && ((vlen & 3) > 0);
                        int32_t n_blks = n_sb_blks + (has_tail ? 1 : 0);
                        raw_qsa_aic_run_group(
                            r, 1, Hq, seqs[i], max_pages, vlen, 0, 0,
                            true, n_blks,
                            qG, kcG, vcG, btG,
                            wsSG0, wsSG1, wsPG0, wsPG1, wsOG0, wsOG1, wsKG0, wsKG1, wsVG0, wsVG1,
                            inQQ1, inQP1, inQKV1, inQA2, inQB2, outQCO1);
                    }
                }
            }
        }
        return;
    }

    // =========================================================================
    // AIV side (2 paired lanes per AIC core):
    //   - Online FP32 softmax + P_bf16 writeback + O_acc accumulation (split across 2 lanes)
    //   - Sparse Block-4 parallel K (Lane 0) & V (Lane 1) L2 gather overlapped with Cube P@V
    //   - Final fused O/l -> BF16 -> * sigmoid(gate) or Split-K part_o/part_m/part_l writeback
    // =========================================================================
    const int32_t lane = static_cast<int32_t>(AscendC::GetSubBlockIdx());
    constexpr int32_t MAX_MY_M    = 8;
    constexpr int32_t BT_CACHE_CAP = 2048;
    constexpr int32_t SB_CACHE_CAP = 512;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 112 * 1024);
    uint32_t off = 0;
    auto oAcc     = raw_qsa_ub_alloc<float>(ub, MAX_MY_M * RAW_QSA_D, off);        // 8 KiB
    auto oTile    = raw_qsa_ub_alloc<float>(ub, MAX_MY_M * RAW_QSA_D, off);        // 8 KiB
    auto sF       = raw_qsa_ub_alloc<float>(ub, MAX_MY_M * RAW_QSA_KV_BLK, off);   // 2 KiB
    auto pF       = raw_qsa_ub_alloc<float>(ub, MAX_MY_M * RAW_QSA_KV_BLK, off);   // 2 KiB
    auto pB       = raw_qsa_ub_alloc<bfloat16_t>(ub, MAX_MY_M * RAW_QSA_KV_BLK, off); // 1 KiB
    auto gB       = raw_qsa_ub_alloc<bfloat16_t>(ub, MAX_MY_M * RAW_QSA_D, off);   // 4 KiB
    auto gF       = raw_qsa_ub_alloc<float>(ub, MAX_MY_M * RAW_QSA_D, off);        // 8 KiB
    auto outB     = raw_qsa_ub_alloc<bfloat16_t>(ub, MAX_MY_M * RAW_QSA_D, off);   // 4 KiB
    auto maxBuf   = raw_qsa_ub_alloc<float>(ub, 64, off);
    auto sumBuf   = raw_qsa_ub_alloc<float>(ub, 64, off);
    auto expBuf   = raw_qsa_ub_alloc<float>(ub, 64, off);
    auto i32Buf   = raw_qsa_ub_alloc<int32_t>(ub, 64, off);
    auto btCache  = raw_qsa_ub_alloc<int32_t>(ub, BT_CACHE_CAP, off);              // 8 KiB
    auto sbCache  = raw_qsa_ub_alloc<int32_t>(ub, SB_CACHE_CAP, off);              // 2 KiB
    auto kvBuf    = raw_qsa_ub_alloc<bfloat16_t>(ub, RAW_QSA_KV_ELEMS, off);       // 32 KiB
    auto mlOut    = raw_qsa_ub_alloc<float>(ub, 16, off);

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};

    int32_t bt_loaded_seq = -1;
    int32_t bt_loaded_pages = 0;

    for (int64_t tid = core; tid < total_tasks; tid += n_aic) {
        int64_t chunk_id = tid / num_splits;
        int32_t sp = static_cast<int32_t>(tid % num_splits);
        int32_t r_beg = static_cast<int32_t>(chunk_id * q_group);
        int32_t r_end = r_beg + q_group;
        if (r_end > num_rows) r_end = num_rows;
        int32_t chunk_len = r_end - r_beg;

        // Read chunk positions & seq IDs identically to AIC
        {
            AscendC::DataCopyExtParams cpC{1, static_cast<uint32_t>(chunk_len * 4), 0, 0, 0};
            AscendC::DataCopyPad(i32Buf[0], posG[r_beg], cpC, pad32);
            AscendC::DataCopyPad(i32Buf[32], seqG[r_beg], cpC, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        }
        int32_t seqs[RAW_QSA_BM];
        int32_t vis[RAW_QSA_BM];
        bool all_same_seq = (chunk_len > 1);
        for (int32_t i = 0; i < chunk_len; ++i) {
            int32_t pv = i32Buf.GetValue(i);
            int32_t sv = i32Buf.GetValue(32 + i);
            vis[i] = raw_qsa_clamp_vis(pv, max_pages);
            seqs[i] = sv;
            if (i > 0 && sv != seqs[0]) all_same_seq = false;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        int32_t n_sub_groups = all_same_seq ? 1 : chunk_len;
        for (int32_t sg = 0; sg < n_sub_groups; ++sg) {
            int32_t r0 = all_same_seq ? r_beg : (r_beg + sg);
            int32_t ng = all_same_seq ? chunk_len : 1;
            int32_t seq_i = all_same_seq ? seqs[0] : seqs[sg];
            int32_t cur_m = ng * Hq;

            int32_t row_vis[RAW_QSA_BM];
            int32_t max_vis = 0;
            for (int32_t g_i = 0; g_i < ng; ++g_i) {
                int32_t v = all_same_seq ? vis[g_i] : vis[sg];
                if (v > max_vis) max_vis = v;
                for (int32_t h = 0; h < Hq; ++h) {
                    row_vis[g_i * Hq + h] = v;
                }
            }

            int32_t m_half = (cur_m + 1) >> 1;
            int32_t my_m0 = (lane == 0) ? 0 : m_half;
            int32_t my_m  = (lane == 0) ? m_half : (cur_m - m_half);

            // Compute block range identically to AIC
            int32_t p_beg = 0, p_end = 0;
            int32_t sb_beg = 0, sb_end = 0, n_sb_blks = 0;
            int32_t n_blks = 0;
            if (max_vis > 0) {
                if (!is_sparse) {
                    int32_t n_pages = (max_vis + (RAW_QSA_PAGE_TOK - 1)) / RAW_QSA_PAGE_TOK;
                    if (n_pages > max_pages) n_pages = max_pages;
                    int32_t p_per = (n_pages + (num_splits - 1)) / num_splits;
                    p_beg = sp * p_per;
                    p_end = p_beg + p_per;
                    if (p_end > n_pages) p_end = n_pages;
                    n_blks = (p_end > p_beg) ? ((p_end - p_beg + 3) / 4) : 0;
                } else {
                    int32_t sb_per = (max_sparse_blks + (num_splits - 1)) / num_splits;
                    sb_beg = sp * sb_per;
                    sb_end = sb_beg + sb_per;
                    if (sb_end > max_sparse_blks) sb_end = max_sparse_blks;
                    int32_t sb_cnt = (sb_end > sb_beg) ? (sb_end - sb_beg) : 0;
                    n_sb_blks = (sb_cnt + 15) / 16;
                    bool has_tail = (sp == num_splits - 1) && ((max_vis & 3) > 0);
                    n_blks = n_sb_blks + (has_tail ? 1 : 0);
                }
            }

            float m_acc[MAX_MY_M];
            float l_acc[MAX_MY_M];
            for (int32_t i = 0; i < MAX_MY_M; ++i) {
                m_acc[i] = -1.0e30f;
                l_acc[i] = 0.0f;
            }
            if (my_m > 0) {
                AscendC::Duplicate(oAcc, 0.0f, my_m * RAW_QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (n_blks > 0) {
                int64_t bt_row = static_cast<int64_t>(seq_i) * max_pages;
                int64_t sb_row = static_cast<int64_t>(r0) * max_sparse_blks;
                int32_t full_blks = max_vis >> 2;
                if (full_blks > max_pages * 4) full_blks = max_pages * 4;
                int32_t sb_cached = 0;

                // Sparse path: preload btCache & sbCache and gather block 0 (Lane 0 = K, Lane 1 = V)
                uint8_t cur_vmask[16];
                uint8_t nxt_vmask[16];
                int32_t cur_tail_v = -1;
                int32_t nxt_tail_v = -1;

                if (is_sparse) {
                    int32_t n_pages = (max_vis + (RAW_QSA_PAGE_TOK - 1)) / RAW_QSA_PAGE_TOK;
                    int32_t cap_p = (max_pages < BT_CACHE_CAP) ? max_pages : BT_CACHE_CAP;
                    int32_t need_p = (n_pages < cap_p) ? n_pages : cap_p;
                    if (seq_i != bt_loaded_seq || need_p > bt_loaded_pages) {
                        AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(need_p * 4), 0, 0, 0};
                        AscendC::DataCopyPad(btCache, btG[bt_row], cpBt, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        bt_loaded_seq = seq_i;
                        bt_loaded_pages = need_p;
                    }
                    sb_cached = (max_sparse_blks <= SB_CACHE_CAP) ? max_sparse_blks : SB_CACHE_CAP;
                    if (sb_cached > 0) {
                        AscendC::DataCopyExtParams cpSb{1, static_cast<uint32_t>(sb_cached * 4), 0, 0, 0};
                        AscendC::DataCopyPad(sbCache, sbG[sb_row], cpSb, pad32);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
                    }
                    raw_qsa_aiv_gather_sparse_blk(
                        lane, 0, n_sb_blks, sb_beg, sb_end, sb_cached, max_vis, full_blks,
                        bt_loaded_pages, bt_row, sb_row,
                        (lane == 0) ? kcG : vcG,
                        (lane == 0) ? wsKG0 : wsVG0,
                        btG, sbG, btCache, sbCache, i32Buf, kvBuf,
                        cur_vmask, cur_tail_v);
                    AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FLAG_KV_0);
                }

                for (int32_t b = 0; b < n_blks; ++b) {
                    const int32_t slot = b & 1;

                    // 1. Wait for AIC Q@K^T scores S [cur_m, 64]
                    if (slot == 0) AscendC::CrossCoreWaitFlag(FLAG_S_0);
                    else           AscendC::CrossCoreWaitFlag(FLAG_S_1);

                    float alpha[MAX_MY_M];
                    for (int32_t i = 0; i < MAX_MY_M; ++i) alpha[i] = 1.0f;

                    if (my_m > 0) {
                        if (slot == 0) {
                            AscendC::DataCopy(sF, wsSG0[my_m0 * RAW_QSA_KV_BLK], my_m * RAW_QSA_KV_BLK);
                        } else {
                            AscendC::DataCopy(sF, wsSG1[my_m0 * RAW_QSA_KV_BLK], my_m * RAW_QSA_KV_BLK);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                        AscendC::Muls(sF, sF, sm_scale, my_m * RAW_QSA_KV_BLK);
                        AscendC::PipeBarrier<PIPE_V>();

                        // Apply causal / tail / sparse-invalid mask before ReduceMax
                        bool any_masked = false;
                        int32_t row_valid_cnt[MAX_MY_M];
                        if (!is_sparse) {
                            int32_t kv_start = (p_beg + b * 4) * RAW_QSA_PAGE_TOK;
                            int32_t blk_pages = p_end - (p_beg + b * 4);
                            if (blk_pages > 4) blk_pages = 4;
                            int32_t blk_cap = blk_pages * RAW_QSA_PAGE_TOK;
                            for (int32_t i = 0; i < my_m; ++i) {
                                int32_t vc = row_vis[my_m0 + i] - kv_start;
                                if (vc < 0) vc = 0;
                                if (vc > blk_cap) vc = blk_cap;
                                row_valid_cnt[i] = vc;
                                if (vc < RAW_QSA_KV_BLK) any_masked = true;
                            }
                            if (any_masked) {
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                for (int32_t i = 0; i < my_m; ++i) {
                                    int32_t vc = row_valid_cnt[i];
                                    if (vc < RAW_QSA_KV_BLK) {
                                        int32_t base = i * RAW_QSA_KV_BLK;
                                        for (int32_t t = vc; t < RAW_QSA_KV_BLK; ++t) {
                                            sF.SetValue(base + t, -1.0e30f);
                                        }
                                    }
                                }
                                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                            }
                        } else {
                            int32_t vc_total = 0;
                            if (cur_tail_v >= 0) {
                                vc_total = cur_tail_v;
                                any_masked = (cur_tail_v < RAW_QSA_KV_BLK);
                            } else {
                                for (int32_t j = 0; j < 16; ++j) {
                                    if (cur_vmask[j]) vc_total += 4;
                                    else any_masked = true;
                                }
                            }
                            for (int32_t i = 0; i < my_m; ++i) row_valid_cnt[i] = vc_total;
                            if (any_masked) {
                                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                                if (cur_tail_v >= 0) {
                                    for (int32_t i = 0; i < my_m; ++i) {
                                        int32_t base = i * RAW_QSA_KV_BLK;
                                        for (int32_t t = cur_tail_v; t < RAW_QSA_KV_BLK; ++t) {
                                            sF.SetValue(base + t, -1.0e30f);
                                        }
                                    }
                                } else {
                                    for (int32_t i = 0; i < my_m; ++i) {
                                        int32_t base = i * RAW_QSA_KV_BLK;
                                        for (int32_t j = 0; j < 16; ++j) {
                                            if (!cur_vmask[j]) {
                                                sF.SetValue(base + j * 4 + 0, -1.0e30f);
                                                sF.SetValue(base + j * 4 + 1, -1.0e30f);
                                                sF.SetValue(base + j * 4 + 2, -1.0e30f);
                                                sF.SetValue(base + j * 4 + 3, -1.0e30f);
                                            }
                                        }
                                    }
                                }
                                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                            }
                        }

                        // Row-wise ReduceMax on 64 floats
                        for (int32_t i = 0; i < my_m; ++i) {
                            AscendC::ReduceMax<float>(
                                maxBuf[i * 8], sF[i * RAW_QSA_KV_BLK], pF, RAW_QSA_KV_BLK, false);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                        float m_new_arr[MAX_MY_M];
                        for (int32_t i = 0; i < my_m; ++i) {
                            float m_old = m_acc[i];
                            if (row_valid_cnt[i] == 0) {
                                m_new_arr[i] = m_old;
                                expBuf.SetValue(i, 0.0f);  // exp(0) = 1.0 -> keep oAcc unchanged
                            } else {
                                float tmax = maxBuf.GetValue(i * 8);
                                float m_new = (tmax > m_old) ? tmax : m_old;
                                m_new_arr[i] = m_new;
                                m_acc[i] = m_new;
                                expBuf.SetValue(i, (m_old > -1.0e29f) ? (m_old - m_new) : -80.0f);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

                        AscendC::Exp(expBuf, expBuf, 16);
                        for (int32_t i = 0; i < my_m; ++i) {
                            if (row_valid_cnt[i] == 0) {
                                AscendC::Duplicate(pF[i * RAW_QSA_KV_BLK], 0.0f, RAW_QSA_KV_BLK);
                            } else {
                                AscendC::Adds(
                                    sF[i * RAW_QSA_KV_BLK], sF[i * RAW_QSA_KV_BLK],
                                    -m_new_arr[i], RAW_QSA_KV_BLK);
                            }
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        // Compute Exp on valid rows (zero rows keep 0.0f)
                        bool all_valid = true;
                        for (int32_t i = 0; i < my_m; ++i) {
                            if (row_valid_cnt[i] == 0) all_valid = false;
                        }
                        if (all_valid) {
                            AscendC::Exp(pF, sF, my_m * RAW_QSA_KV_BLK);
                        } else {
                            for (int32_t i = 0; i < my_m; ++i) {
                                if (row_valid_cnt[i] > 0) {
                                    AscendC::Exp(
                                        pF[i * RAW_QSA_KV_BLK], sF[i * RAW_QSA_KV_BLK], RAW_QSA_KV_BLK);
                                }
                            }
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::WholeReduceSum(sumBuf, pF, RAW_QSA_KV_BLK, my_m, 1, 1, 8);
                        AscendC::Cast(pB, pF, AscendC::RoundMode::CAST_RINT, my_m * RAW_QSA_KV_BLK);

                        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                        if (slot == 0) {
                            AscendC::DataCopy(wsPG0[my_m0 * RAW_QSA_KV_BLK], pB, my_m * RAW_QSA_KV_BLK);
                        } else {
                            AscendC::DataCopy(wsPG1[my_m0 * RAW_QSA_KV_BLK], pB, my_m * RAW_QSA_KV_BLK);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                        for (int32_t i = 0; i < my_m; ++i) {
                            float a = (row_valid_cnt[i] == 0) ? 1.0f : expBuf.GetValue(i);
                            alpha[i] = a;
                            if (row_valid_cnt[i] > 0) {
                                l_acc[i] = a * l_acc[i] + sumBuf.GetValue(i);
                            }
                        }
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                    }

                    // 2. Signal AIC that ws_P[slot] is ready for Cube P@V!
                    if (slot == 0) AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FLAG_P_0);
                    else           AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FLAG_P_1);

                    // 3. OVERLAP with AIC Cube P@V: rescale oAcc *= alpha AND (if sparse) gather block b+1!
                    if (my_m > 0 && b > 0) {
                        for (int32_t i = 0; i < my_m; ++i) {
                            if (alpha[i] != 1.0f) {
                                AscendC::Muls(oAcc[i * RAW_QSA_D], oAcc[i * RAW_QSA_D], alpha[i], RAW_QSA_D);
                            }
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    if (is_sparse && (b + 1 < n_blks)) {
                        const int32_t nslot = (b + 1) & 1;
                        raw_qsa_aiv_gather_sparse_blk(
                            lane, b + 1, n_sb_blks, sb_beg, sb_end, sb_cached, max_vis, full_blks,
                            bt_loaded_pages, bt_row, sb_row,
                            (lane == 0) ? kcG : vcG,
                            (nslot == 0) ? ((lane == 0) ? wsKG0 : wsVG0)
                                         : ((lane == 0) ? wsKG1 : wsVG1),
                            btG, sbG, btCache, sbCache, i32Buf, kvBuf,
                            nxt_vmask, nxt_tail_v);
                        if (nslot == 0) AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FLAG_KV_0);
                        else            AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(FLAG_KV_1);
                        for (int32_t j = 0; j < 16; ++j) cur_vmask[j] = nxt_vmask[j];
                        cur_tail_v = nxt_tail_v;
                    }

                    // 4. Wait for AIC Cube O_tile [cur_m, 256] and accumulate oAcc += oTile!
                    if (slot == 0) AscendC::CrossCoreWaitFlag(FLAG_O_0);
                    else           AscendC::CrossCoreWaitFlag(FLAG_O_1);

                    if (my_m > 0) {
                        if (slot == 0) {
                            AscendC::DataCopy(oTile, wsOG0[my_m0 * RAW_QSA_D], my_m * RAW_QSA_D);
                        } else {
                            AscendC::DataCopy(oTile, wsOG1[my_m0 * RAW_QSA_D], my_m * RAW_QSA_D);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                        AscendC::Add(oAcc, oAcc, oTile, my_m * RAW_QSA_D);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                }
            }

            // Epilogue: write final gated BF16 output (num_splits == 1) or Split-K partials (num_splits > 1)
            if (my_m > 0) {
                if (num_splits == 1) {
                    int64_t out_off = (static_cast<int64_t>(r0) * Hq + my_m0) * RAW_QSA_D;
                    AscendC::DataCopy(gB, gG[out_off], my_m * RAW_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);

                    for (int32_t i = 0; i < my_m; ++i) {
                        float inv_l = (l_acc[i] > 0.0f) ? (1.0f / l_acc[i]) : 0.0f;
                        AscendC::Muls(oAcc[i * RAW_QSA_D], oAcc[i * RAW_QSA_D], inv_l, RAW_QSA_D);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outB, oAcc, AscendC::RoundMode::CAST_RINT, my_m * RAW_QSA_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(oAcc, outB, AscendC::RoundMode::CAST_NONE, my_m * RAW_QSA_D);

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
                    AscendC::Cast(gF, gB, AscendC::RoundMode::CAST_NONE, my_m * RAW_QSA_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    raw_qsa_sigmoid(gF, gF, oTile, my_m * RAW_QSA_D);
                    AscendC::Mul(oAcc, oAcc, gF, my_m * RAW_QSA_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(outB, oAcc, AscendC::RoundMode::CAST_RINT, my_m * RAW_QSA_D);

                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::DataCopy(outG[out_off], outB, my_m * RAW_QSA_D);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                } else {
                    // Split-K writeback (ng == 1): part_o [num_rows, num_splits, Hq, 256], part_m/l [num_rows, num_splits, Hq]
                    int64_t sp_base = (static_cast<int64_t>(r0) * num_splits + sp) * Hq + my_m0;
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::DataCopy(poG[sp_base * RAW_QSA_D], oAcc, my_m * RAW_QSA_D);

                    for (int32_t i = 0; i < my_m; ++i) {
                        mlOut.SetValue(i, m_acc[i]);
                        mlOut.SetValue(8 + i, l_acc[i]);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID4);
                    AscendC::DataCopyExtParams cpMl{1, static_cast<uint32_t>(my_m * 4), 0, 0, 0};
                    AscendC::DataCopyPad(pmG[sp_base], mlOut[0], cpMl);
                    AscendC::DataCopyPad(plG[sp_base], mlOut[8], cpMl);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
                }
            }
        }
    }
}
