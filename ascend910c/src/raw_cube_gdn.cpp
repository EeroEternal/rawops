// Cube-Accelerated MIX_AIC_1_2 Chunkwise WY Gated DeltaNet Prefill for Ascend 910C (Ascend910_9392).
//
// Exact mathematically equivalent chunkwise WY formulation (BT = 64, DK = 128, DV = 128) of the
// token-by-token GDN delta recurrence:
//   S <- exp(g_t) * S;  u_t = beta_t * (v_t - S @ k_t);  S <- S + u_t @ k_t^T;  y_t = S @ q_t
//
// v3 Overlapped 3-round-trip MIX pipeline:
//   - Vectorized triMask init (64 Duplicate ops = 0.04 us) + vectorized Adds/Mins/Exp/Mul for A and P.
//   - Phase 1 overlap: AIV immediately normalizes K/Q -> wsKQ + c_len -> wsMeta and fires P1_IN;
//     while AIC runs [K; Q] @ K^T, AIV hides ba/beta/g/G, K_sc/K_tail, Q_dec/V_sc, S_hi/S_lo, and
//     exp(G_i - G_j)*triMask completely behind AIC Phase 1.
//   - Phase 2+3 overlap: paired AIV lanes invert two 16x16 diag blocks each using column-major
//     interleaved sweep (only 15 PIPE_V barriers/lane), fire P2_IN immediately; while AIC merges
//     T (16->32->64 with batched T10/T32) + W(F322BF16) + U + [W; Q_dec] @ (S_hi + S_lo)^T,
//     Lane 1 hides P = QK * exp(G_i - G_j) * triMask -> wsP completely behind AIC Phase 2+3.
//   - State S [128, 128] FP32 (64 KiB) stays split across Lane 0 (rows 0..63, 32 KiB) and Lane 1
//     (rows 64..127, 32 KiB) in UB for the entire sequence (1 HBM load + 1 HBM store per sequence/head).
//   - Per-AIC L2-resident workspace: 384 KiB/core (9.0 MiB for 24 AICs << 192 MiB L2).

#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_GDN_D        = 128;
constexpr int32_t RAW_GDN_BT       = 64;
constexpr int32_t RAW_GDN_HALF_D   = 64;
constexpr int32_t RAW_GDN_HALF_BT  = 32;
constexpr float   RAW_GDN_Q_SCALE  = 0.08838834764831845f;  // 1 / sqrt(128)

// Per-AIC L2 workspace layout (total 384 KiB = 393216 B, all sections >= 2 KiB aligned):
//   [0,       32 KiB) : Phase 1 ws_KQ [128, 128] BF16; Phase 2 reuses [0..8K) ws_negA + [8K..10K) ws_tmp32
//   [32 KiB,  64 KiB) : Phase 1 ws_KKQK [128, 64] FP32; Phase 4 reuses for ws_Ointra [64, 128] FP32
//   [64 KiB,  72 KiB) : ws_T [64, 64] BF16
//   [72 KiB,  80 KiB) : ws_P [64, 64] BF16
//   [80 KiB, 112 KiB) : ws_Ksc [64, 128] BF16 + ws_Vsc [64, 128] BF16
//   [112KiB, 176 KiB) : ws_Shi [128, 128] BF16 + ws_Slo [128, 128] BF16
//   [176KiB, 240 KiB) : Phase 2 ws_U [64, 128] FP32 at [208K..240K); Phase 4 reuses [176K..240K) ws_DS [128, 128] FP32
//   [240KiB, 272 KiB) : ws_WQ [128, 128] BF16 (top W written via F322BF16 Fixpipe, bottom Q_dec from Phase 1)
//   [272KiB, 336 KiB) : ws_WSQS [128, 128] FP32 (top W@S^T, bottom Q_dec@S^T)
//   [336KiB, 368 KiB) : ws_Delta [64, 128] BF16 + ws_Ktail [64, 128] BF16
//   [368KiB, 384 KiB) : ws_Meta [8] INT32 (c_len handoff AIV -> AIC, replaces 63 DCCI/chunk!)
constexpr int64_t RAW_GDN_WS_STRIDE  = 384 * 1024;
constexpr int64_t OFF_KQ             = 0;
constexpr int64_t OFF_NEGA           = 0;           // Phase 2 reuses dead ws_KQ [0..8K)
constexpr int64_t OFF_TMP32          = 8 * 1024;    // Phase 2 reuses dead ws_KQ [8K..10K)
constexpr int64_t OFF_KKQK           = 32 * 1024;
constexpr int64_t OFF_OINTRA         = 32 * 1024;   // Phase 4 reuses dead ws_KKQK
constexpr int64_t OFF_T              = 64 * 1024;
constexpr int64_t OFF_P              = 72 * 1024;
constexpr int64_t OFF_KSC            = 80 * 1024;
constexpr int64_t OFF_VSC            = 96 * 1024;
constexpr int64_t OFF_SHI            = 112 * 1024;
constexpr int64_t OFF_SLO            = 144 * 1024;
constexpr int64_t OFF_DS             = 176 * 1024;  // Phase 4 reuses [176K..240K)
constexpr int64_t OFF_U              = 208 * 1024;
constexpr int64_t OFF_WQ             = 240 * 1024;
constexpr int64_t OFF_QDEC           = 256 * 1024;
constexpr int64_t OFF_WSQS           = 272 * 1024;
constexpr int64_t OFF_DELTA          = 336 * 1024;
constexpr int64_t OFF_KTAIL          = 352 * 1024;
constexpr int64_t OFF_META           = 368 * 1024;

// CrossCore mode-2 flags (6 distinct flags = 3 round-trips per chunk, strict 1-to-1)
constexpr uint16_t GDN_FLAG_P1_IN   = 4;
constexpr uint16_t GDN_FLAG_P1_OUT  = 5;
constexpr uint16_t GDN_FLAG_P2_IN   = 6;
constexpr uint16_t GDN_FLAG_P2_OUT  = 7;
constexpr uint16_t GDN_FLAG_P4_IN   = 8;
constexpr uint16_t GDN_FLAG_P4_OUT  = 9;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_gdn_ub_alloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub, int32_t elems, uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(static_cast<uint32_t>(elems), off);
    uint32_t bytes = static_cast<uint32_t>(elems) * sizeof(T);
    off += (bytes + 31u) & ~31u;
    return t;
}

__aicore__ inline int32_t raw_gdn_aic_read_i32(
    const AscendC::GlobalTensor<int32_t>& g, int64_t idx)
{
    AscendC::DataCacheCleanAndInvalid<
        int32_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(g[idx]);
    return g.GetValue(idx);
}

__aicore__ inline AscendC::Nd2NzParams make_nd2nz_strided(
    uint16_t n, uint16_t d, uint16_t src_d, uint16_t c0_stride)
{
    AscendC::Nd2NzParams p;
    p.ndNum = 1;
    p.nValue = n;
    p.dValue = d;
    p.srcNdMatrixStride = 0;
    p.srcDValue = src_d;
    p.dstNzC0Stride = c0_stride;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    return p;
}

__aicore__ inline AscendC::Nd2NzParams make_nd2nz(uint16_t n, uint16_t d, uint16_t c0_stride) {
    return make_nd2nz_strided(n, d, d, c0_stride);
}

__aicore__ inline AscendC::LoadData2DParams make_ldp2d(uint8_t rep, uint16_t stride, bool trans) {
    AscendC::LoadData2DParams p;
    p.startIndex = 0;
    p.repeatTimes = rep;
    p.srcStride = stride;
    p.dstGap = 0;
    p.ifTranspose = trans;
    return p;
}

__aicore__ inline AscendC::MmadParams make_mmad(uint16_t m, uint16_t n, uint16_t k, bool init_zero) {
    AscendC::MmadParams p;
    p.m = m;
    p.n = n;
    p.k = k;
    p.cmatrixInitVal = init_zero;
    p.cmatrixSource = false;
    return p;
}

__aicore__ inline AscendC::FixpipeParamsV220 make_fixpipe(
    uint16_t n, uint16_t m, uint16_t src_s, uint32_t dst_s, bool to_bf16 = false)
{
    AscendC::FixpipeParamsV220 p;
    p.nSize = n;
    p.mSize = m;
    p.srcStride = src_s;
    p.dstStride = dst_s;
    p.quantPre = to_bf16 ? QuantMode_t::F322BF16 : QuantMode_t::NoQuant;
    p.ndNum = 1;
    p.srcNdStride = 0;
    p.dstNdStride = 0;
    return p;
}

// AIC helper: square BF16 matmul C[sz, sz] = A[sz, sz] @ B[sz, sz] (sz in {16, 32}) -> BF16 via Fixpipe
__aicore__ inline void raw_gdn_aic_mmad_sq_bf16(
    int32_t sz,
    const AscendC::GlobalTensor<bfloat16_t>& aG, int64_t a_off, uint16_t a_stride,
    const AscendC::GlobalTensor<bfloat16_t>& bG, int64_t b_off, uint16_t b_stride,
    const AscendC::GlobalTensor<bfloat16_t>& cG, int64_t c_off, uint32_t c_stride,
    AscendC::TQue<AscendC::QuePosition::A1, 1>& inQA1,
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQB1,
    AscendC::TQue<AscendC::QuePosition::A2, 1>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 1>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1)
{
    const uint16_t usz = static_cast<uint16_t>(sz);
    const int32_t nb = sz >> 4;  // 1 or 2

    auto aL1W = inQA1.AllocTensor<bfloat16_t>();
    auto bL1W = inQB1.AllocTensor<bfloat16_t>();
    auto pA = make_nd2nz_strided(usz, usz, a_stride, usz);
    auto pB = make_nd2nz_strided(usz, usz, b_stride, usz);
    AscendC::DataCopy(aL1W, aG[a_off], pA);
    AscendC::DataCopy(bL1W, bG[b_off], pB);
    inQA1.EnQue(aL1W);
    inQB1.EnQue(bL1W);

    auto aL1 = inQA1.DeQue<bfloat16_t>();
    auto bL1 = inQB1.DeQue<bfloat16_t>();
    auto l0a = inQA2.AllocTensor<bfloat16_t>();
    auto l0b = inQB2.AllocTensor<bfloat16_t>();
    auto ldpA = make_ldp2d(static_cast<uint8_t>(nb), static_cast<uint16_t>(nb), false);
    auto ldpB = make_ldp2d(static_cast<uint8_t>(nb), static_cast<uint16_t>(nb), true);
    for (int32_t mi = 0; mi < nb; ++mi) {
        AscendC::LoadData(l0a[mi * nb * 256], aL1[mi * 256], ldpA);
    }
    for (int32_t rk = 0; rk < nb; ++rk) {
        AscendC::LoadData(l0b[rk * nb * 256], bL1[rk * 256], ldpB);
    }
    inQA2.EnQue(l0a);
    inQB2.EnQue(l0b);
    inQA1.FreeTensor(aL1);
    inQB1.FreeTensor(bL1);

    auto l0aC = inQA2.DeQue<bfloat16_t>();
    auto l0bC = inQB2.DeQue<bfloat16_t>();
    auto l0c = outQCO1.AllocTensor<float>();
    auto mp = make_mmad(usz, usz, usz, true);
    AscendC::Mmad(l0c, l0aC, l0bC, mp);
    inQA2.FreeTensor(l0aC);
    inQB2.FreeTensor(l0bC);
    outQCO1.EnQue(l0c);

    auto l0cOut = outQCO1.DeQue<float>();
    auto fp = make_fixpipe(usz, usz, usz, c_stride, true);
    AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(cG[c_off], l0cOut, fp);
    outQCO1.FreeTensor(l0cOut);
}

// AIC helper: execute all Cube phases for one chunk (BT = 64, D = 128) in 3 round-trips.
// Returns c_len read once from wsMeta[0] after P1_IN (zero posG DCCI polling!).
__aicore__ inline int32_t raw_gdn_aic_run_chunk(
    const AscendC::GlobalTensor<int32_t>& wsMeta,
    const AscendC::GlobalTensor<bfloat16_t>& wsKQ,
    const AscendC::GlobalTensor<bfloat16_t>& wsNegA,
    const AscendC::GlobalTensor<bfloat16_t>& wsTmp32,
    const AscendC::GlobalTensor<float>& wsKKQK,
    const AscendC::GlobalTensor<float>& wsOintra,
    const AscendC::GlobalTensor<bfloat16_t>& wsT,
    const AscendC::GlobalTensor<bfloat16_t>& wsP,
    const AscendC::GlobalTensor<bfloat16_t>& wsKsc,
    const AscendC::GlobalTensor<bfloat16_t>& wsVsc,
    const AscendC::GlobalTensor<bfloat16_t>& wsShi,
    const AscendC::GlobalTensor<bfloat16_t>& wsSlo,
    const AscendC::GlobalTensor<float>& wsU,
    const AscendC::GlobalTensor<float>& wsDS,
    const AscendC::GlobalTensor<bfloat16_t>& wsWQ,
    const AscendC::GlobalTensor<float>& wsWSQS,
    const AscendC::GlobalTensor<bfloat16_t>& wsDelta,
    const AscendC::GlobalTensor<bfloat16_t>& wsKtail,
    AscendC::TQue<AscendC::QuePosition::A1, 1>& inQA1,
    AscendC::TQue<AscendC::QuePosition::B1, 2>& inQB1,
    AscendC::TQue<AscendC::QuePosition::A2, 1>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 1>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1)
{
    // ---- Phase 1: [K; Q] [128, 128] @ K [64, 128]^T -> [KK; QK] [128, 64] FP32 ----
    AscendC::CrossCoreWaitFlag(GDN_FLAG_P1_IN);
    {
        auto aL1W = inQA1.AllocTensor<bfloat16_t>();
        auto bL1W = inQB1.AllocTensor<bfloat16_t>();
        auto pA = make_nd2nz(128, 128, 128);
        auto pB = make_nd2nz(64, 128, 64);
        AscendC::DataCopy(aL1W, wsKQ[0], pA);
        AscendC::DataCopy(bL1W, wsKQ[0], pB);
        inQA1.EnQue(aL1W);
        inQB1.EnQue(bL1W);

        auto aL1 = inQA1.DeQue<bfloat16_t>();
        auto bL1 = inQB1.DeQue<bfloat16_t>();
        auto l0a = inQA2.AllocTensor<bfloat16_t>();
        auto l0b = inQB2.AllocTensor<bfloat16_t>();
        auto ldpA = make_ldp2d(8, 8, false);
        for (int32_t mi = 0; mi < 8; ++mi) {
            AscendC::LoadData(l0a[mi * 8 * 256], aL1[mi * 256], ldpA);
        }
        auto ldpB = make_ldp2d(32, 1, false);
        AscendC::LoadData(l0b, bL1, ldpB);
        inQA2.EnQue(l0a);
        inQB2.EnQue(l0b);
        inQA1.FreeTensor(aL1);
        inQB1.FreeTensor(bL1);

        auto l0aC = inQA2.DeQue<bfloat16_t>();
        auto l0bC = inQB2.DeQue<bfloat16_t>();
        auto l0c = outQCO1.AllocTensor<float>();
        auto mp = make_mmad(128, 64, 128, true);
        AscendC::Mmad(l0c, l0aC, l0bC, mp);
        inQA2.FreeTensor(l0aC);
        inQB2.FreeTensor(l0bC);
        outQCO1.EnQue(l0c);

        auto l0cOut = outQCO1.DeQue<float>();
        auto fp = make_fixpipe(64, 128, 128, 64, false);
        AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsKKQK[0], l0cOut, fp);
        outQCO1.FreeTensor(l0cOut);
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(GDN_FLAG_P1_OUT);
    }

    // Read c_len once while AIV is doing Phase 2 prep (completely off critical path!)
    const int32_t c_len = raw_gdn_aic_read_i32(wsMeta, 0);

    // ---- Phase 2+3 Fused: Merge T (16->32->64) + W(BF16), U(FP32) + [W; Q_dec] @ (S_hi + S_lo)^T ----
    AscendC::CrossCoreWaitFlag(GDN_FLAG_P2_IN);
    {
        // 2a. Batched 16->32->64 triangular block inversion merge in ws_T (4 PIPE_ALL instead of 6)
        if (c_len > 16) {
            // Step 1: X10 = T1 @ (-A10) -> wsTmp32[0]; X32 = T3 @ (-A32) -> wsTmp32[256] (independent!)
            raw_gdn_aic_mmad_sq_bf16(16, wsT, 16 * 64 + 16, 64, wsNegA, 16 * 64 + 0, 64, wsTmp32, 0, 16,
                                     inQA1, inQB1, inQA2, inQB2, outQCO1);
            if (c_len > 48) {
                raw_gdn_aic_mmad_sq_bf16(16, wsT, 48 * 64 + 48, 64, wsNegA, 48 * 64 + 32, 64, wsTmp32, 256, 16,
                                         inQA1, inQB1, inQA2, inQB2, outQCO1);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            // Step 2: T10 = X10 @ T0 -> wsT[16,0]; T32 = X32 @ T2 -> wsT[48,32] (independent!)
            raw_gdn_aic_mmad_sq_bf16(16, wsTmp32, 0, 16, wsT, 0, 64, wsT, 16 * 64 + 0, 64,
                                     inQA1, inQB1, inQA2, inQB2, outQCO1);
            if (c_len > 48) {
                raw_gdn_aic_mmad_sq_bf16(16, wsTmp32, 256, 16, wsT, 32 * 64 + 32, 64, wsT, 48 * 64 + 32, 64,
                                         inQA1, inQB1, inQA2, inQB2, outQCO1);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            if (c_len > 32) {
                // Step 3: X_bl = T_br @ (-A_bl) -> wsTmp32[0] (32x32)
                raw_gdn_aic_mmad_sq_bf16(32, wsT, 32 * 64 + 32, 64, wsNegA, 32 * 64 + 0, 64, wsTmp32, 0, 32,
                                         inQA1, inQB1, inQA2, inQB2, outQCO1);
                AscendC::PipeBarrier<PIPE_ALL>();
                // Step 4: T_bl = X_bl @ T_tl -> wsT[32,0] (32x32)
                raw_gdn_aic_mmad_sq_bf16(32, wsTmp32, 0, 32, wsT, 0, 64, wsT, 32 * 64 + 0, 64,
                                         inQA1, inQB1, inQA2, inQB2, outQCO1);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        // 2b. W = T @ K_sc -> BF16 directly into ws_WQ[0]; U = T @ V_sc -> FP32 into ws_U
        {
            auto tL1W = inQA1.AllocTensor<bfloat16_t>();
            auto kscL1W = inQB1.AllocTensor<bfloat16_t>();
            auto vscL1W = inQB1.AllocTensor<bfloat16_t>();
            auto pT = make_nd2nz(64, 64, 64);
            auto pKV = make_nd2nz(64, 128, 64);
            AscendC::DataCopy(tL1W, wsT[0], pT);
            AscendC::DataCopy(kscL1W, wsKsc[0], pKV);
            AscendC::DataCopy(vscL1W, wsVsc[0], pKV);
            inQA1.EnQue(tL1W);
            inQB1.EnQue(kscL1W);
            inQB1.EnQue(vscL1W);

            auto tL1 = inQA1.DeQue<bfloat16_t>();
            auto ldpT = make_ldp2d(4, 4, false);
            auto ldpKV = make_ldp2d(8, 4, true);
            auto mp = make_mmad(64, 128, 64, true);

            // W -> BF16 directly into ws_WQ[0]!
            {
                auto bL1 = inQB1.DeQue<bfloat16_t>();
                auto l0a = inQA2.AllocTensor<bfloat16_t>();
                auto l0b = inQB2.AllocTensor<bfloat16_t>();
                for (int32_t mi = 0; mi < 4; ++mi) AscendC::LoadData(l0a[mi * 4 * 256], tL1[mi * 256], ldpT);
                for (int32_t rk = 0; rk < 4; ++rk) AscendC::LoadData(l0b[rk * 8 * 256], bL1[rk * 256], ldpKV);
                inQA2.EnQue(l0a);
                inQB2.EnQue(l0b);
                inQB1.FreeTensor(bL1);

                auto l0aC = inQA2.DeQue<bfloat16_t>();
                auto l0bC = inQB2.DeQue<bfloat16_t>();
                auto l0c = outQCO1.AllocTensor<float>();
                AscendC::Mmad(l0c, l0aC, l0bC, mp);
                inQA2.FreeTensor(l0aC);
                inQB2.FreeTensor(l0bC);
                outQCO1.EnQue(l0c);

                auto l0cOut = outQCO1.DeQue<float>();
                auto fpW = make_fixpipe(128, 64, 64, 128, true);
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(wsWQ[0], l0cOut, fpW);
                outQCO1.FreeTensor(l0cOut);
            }

            // U -> FP32 into ws_U
            {
                auto bL1 = inQB1.DeQue<bfloat16_t>();
                auto l0a = inQA2.AllocTensor<bfloat16_t>();
                auto l0b = inQB2.AllocTensor<bfloat16_t>();
                for (int32_t mi = 0; mi < 4; ++mi) AscendC::LoadData(l0a[mi * 4 * 256], tL1[mi * 256], ldpT);
                for (int32_t rk = 0; rk < 4; ++rk) AscendC::LoadData(l0b[rk * 8 * 256], bL1[rk * 256], ldpKV);
                inQA2.EnQue(l0a);
                inQB2.EnQue(l0b);
                inQB1.FreeTensor(bL1);
                inQA1.FreeTensor(tL1);

                auto l0aC = inQA2.DeQue<bfloat16_t>();
                auto l0bC = inQB2.DeQue<bfloat16_t>();
                auto l0c = outQCO1.AllocTensor<float>();
                AscendC::Mmad(l0c, l0aC, l0bC, mp);
                inQA2.FreeTensor(l0aC);
                inQB2.FreeTensor(l0bC);
                outQCO1.EnQue(l0c);

                auto l0cOut = outQCO1.DeQue<float>();
                auto fpU = make_fixpipe(128, 64, 64, 128, false);
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsU[0], l0cOut, fpU);
                outQCO1.FreeTensor(l0cOut);
            }
        }

        // Flush W Fixpipe into L2 before reading ws_WQ in Phase 3 (zero AIV round-trip!)
        AscendC::PipeBarrier<PIPE_ALL>();

        // 3. [W; Q_dec] [128, 128] @ (S_hi + S_lo)^T [128, 128] -> [WS; QS] [128, 128] FP32
        {
            auto aL1W = inQA1.AllocTensor<bfloat16_t>();
            auto shiL1W = inQB1.AllocTensor<bfloat16_t>();
            auto sloL1W = inQB1.AllocTensor<bfloat16_t>();
            auto p128 = make_nd2nz(128, 128, 128);
            AscendC::DataCopy(aL1W, wsWQ[0], p128);
            AscendC::DataCopy(shiL1W, wsShi[0], p128);
            AscendC::DataCopy(sloL1W, wsSlo[0], p128);
            inQA1.EnQue(aL1W);
            inQB1.EnQue(shiL1W);
            inQB1.EnQue(sloL1W);

            auto aL1 = inQA1.DeQue<bfloat16_t>();
            auto shiL1 = inQB1.DeQue<bfloat16_t>();
            auto ldpA = make_ldp2d(8, 8, false);
            auto ldpS = make_ldp2d(64, 1, false);

            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            for (int32_t mi = 0; mi < 8; ++mi) AscendC::LoadData(l0a[mi * 8 * 256], aL1[mi * 256], ldpA);
            AscendC::LoadData(l0b, shiL1, ldpS);
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            inQB1.FreeTensor(shiL1);

            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            auto mp1 = make_mmad(128, 128, 128, true);
            AscendC::Mmad(l0c, l0aC, l0bC, mp1);
            inQB2.FreeTensor(l0bC);

            auto sloL1 = inQB1.DeQue<bfloat16_t>();
            auto l0b2 = inQB2.AllocTensor<bfloat16_t>();
            AscendC::LoadData(l0b2, sloL1, ldpS);
            inQB2.EnQue(l0b2);
            inQB1.FreeTensor(sloL1);
            inQA1.FreeTensor(aL1);

            auto l0b2C = inQB2.DeQue<bfloat16_t>();
            auto mp2 = make_mmad(128, 128, 128, false);
            AscendC::Mmad(l0c, l0aC, l0b2C, mp2);
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0b2C);

            outQCO1.EnQue(l0c);
            auto l0cOut = outQCO1.DeQue<float>();
            auto fp = make_fixpipe(128, 128, 128, 128, false);
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsWSQS[0], l0cOut, fp);
            outQCO1.FreeTensor(l0cOut);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(GDN_FLAG_P2_OUT);
    }

    // ---- Phase 4: O_intra = P [64, 64] @ Delta [64, 128], dS = Delta^T [128, 64] @ K_tail [64, 128] ----
    AscendC::CrossCoreWaitFlag(GDN_FLAG_P4_IN);
    {
        // 4a. O_intra = P @ Delta
        {
            auto pL1W = inQA1.AllocTensor<bfloat16_t>();
            auto dL1W = inQB1.AllocTensor<bfloat16_t>();
            auto pP = make_nd2nz(64, 64, 64);
            auto pD = make_nd2nz(64, 128, 64);
            AscendC::DataCopy(pL1W, wsP[0], pP);
            AscendC::DataCopy(dL1W, wsDelta[0], pD);
            inQA1.EnQue(pL1W);
            inQB1.EnQue(dL1W);

            auto pL1 = inQA1.DeQue<bfloat16_t>();
            auto dL1 = inQB1.DeQue<bfloat16_t>();
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            auto ldpP = make_ldp2d(4, 4, false);
            auto ldpD = make_ldp2d(8, 4, true);
            for (int32_t mi = 0; mi < 4; ++mi) AscendC::LoadData(l0a[mi * 4 * 256], pL1[mi * 256], ldpP);
            for (int32_t rk = 0; rk < 4; ++rk) AscendC::LoadData(l0b[rk * 8 * 256], dL1[rk * 256], ldpD);
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            inQA1.FreeTensor(pL1);
            inQB1.FreeTensor(dL1);

            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            auto mp = make_mmad(64, 128, 64, true);
            AscendC::Mmad(l0c, l0aC, l0bC, mp);
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);

            auto l0cOut = outQCO1.DeQue<float>();
            auto fp = make_fixpipe(128, 64, 64, 128, false);
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsOintra[0], l0cOut, fp);
            outQCO1.FreeTensor(l0cOut);
        }

        // 4b. dS = Delta^T [128, 64] @ K_tail [64, 128]
        {
            auto dL1W = inQA1.AllocTensor<bfloat16_t>();
            auto ktL1W = inQB1.AllocTensor<bfloat16_t>();
            auto p64x128 = make_nd2nz(64, 128, 64);
            AscendC::DataCopy(dL1W, wsDelta[0], p64x128);
            AscendC::DataCopy(ktL1W, wsKtail[0], p64x128);
            inQA1.EnQue(dL1W);
            inQB1.EnQue(ktL1W);

            auto dL1 = inQA1.DeQue<bfloat16_t>();
            auto ktL1 = inQB1.DeQue<bfloat16_t>();
            auto l0a = inQA2.AllocTensor<bfloat16_t>();
            auto l0b = inQB2.AllocTensor<bfloat16_t>();
            auto ldpDT = make_ldp2d(32, 1, true);
            AscendC::LoadData(l0a, dL1, ldpDT);
            auto ldpKT = make_ldp2d(8, 4, true);
            for (int32_t rk = 0; rk < 4; ++rk) AscendC::LoadData(l0b[rk * 8 * 256], ktL1[rk * 256], ldpKT);
            inQA2.EnQue(l0a);
            inQB2.EnQue(l0b);
            inQA1.FreeTensor(dL1);
            inQB1.FreeTensor(ktL1);

            auto l0aC = inQA2.DeQue<bfloat16_t>();
            auto l0bC = inQB2.DeQue<bfloat16_t>();
            auto l0c = outQCO1.AllocTensor<float>();
            auto mp = make_mmad(128, 128, 64, true);
            AscendC::Mmad(l0c, l0aC, l0bC, mp);
            inQA2.FreeTensor(l0aC);
            inQB2.FreeTensor(l0bC);
            outQCO1.EnQue(l0c);

            auto l0cOut = outQCO1.DeQue<float>();
            auto fp = make_fixpipe(128, 128, 128, 128, false);
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(wsDS[0], l0cOut, fp);
            outQCO1.FreeTensor(l0cOut);
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(GDN_FLAG_P4_OUT);
    }
    return c_len;
}

// AIV helper: invert TWO independent 16x16 unit lower-triangular diagonal blocks simultaneously
// using column-major interleaved sweep -> ONLY 15 PipeBarrier<PIPE_V>() total for BOTH blocks!
__aicore__ inline void raw_gdn_aiv_inv_two_diag16(
    const AscendC::LocalTensor<float>& aSrc,
    int32_t a_row0, int32_t col0, int32_t v0,
    int32_t a_row1, int32_t col1, int32_t v1,
    AscendC::LocalTensor<float>& tDst,
    int32_t t_row0, int32_t t_row1)
{
    int32_t vmax = (v0 > v1) ? v0 : v1;
    if (vmax <= 1) return;
    for (int32_t j = 0; j < vmax - 1; ++j) {
        if (j + 1 < v0) {
            auto srcRow0 = tDst[(t_row0 + j) * RAW_GDN_BT + col0];
            for (int32_t i = j + 1; i < v0; ++i) {
                float aij = aSrc.GetValue((a_row0 + i) * RAW_GDN_BT + col0 + j);
                AscendC::Axpy(tDst[(t_row0 + i) * RAW_GDN_BT + col0], srcRow0, -aij, 16);
            }
        }
        if (j + 1 < v1) {
            auto srcRow1 = tDst[(t_row1 + j) * RAW_GDN_BT + col1];
            for (int32_t i = j + 1; i < v1; ++i) {
                float aij = aSrc.GetValue((a_row1 + i) * RAW_GDN_BT + col1 + j);
                AscendC::Axpy(tDst[(t_row1 + i) * RAW_GDN_BT + col1], srcRow1, -aij, 16);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
}

}  // namespace

extern "C" __global__ __aicore__ void raw_910c_mix_gdn_prefill(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR y_raw_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    GM_ADDR ws_gm,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (num_seqs <= 0 || n_k <= 0 || n_v <= 0) return;

    const int64_t total_tasks = static_cast<int64_t>(num_seqs) * static_cast<int64_t>(n_v);

    AscendC::InitSocState();
    int32_t n_aic = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t core = static_cast<int32_t>(AscendC::GetBlockIdx());
    if ASCEND_IS_AIV {
        core >>= 1;
    }
    if (static_cast<int64_t>(core) >= total_tasks) return;

    __gm__ uint8_t* ws_base =
        reinterpret_cast<__gm__ uint8_t*>(ws_gm) + static_cast<int64_t>(core) * RAW_GDN_WS_STRIDE;

    AscendC::GlobalTensor<bfloat16_t> qkvG, qkvzbaG, yRawG;
    AscendC::GlobalTensor<float> ssmG, aLogG, dtG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG, wsMeta;
    qkvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_conv_gm));
    qkvzbaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    ssmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_states_gm));
    aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    yRawG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_raw_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    wsMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_base + OFF_META));

    AscendC::GlobalTensor<bfloat16_t> wsKQ, wsNegA, wsTmp32, wsT, wsP, wsKsc, wsVsc, wsShi, wsSlo, wsWQ, wsQdec, wsDelta, wsKtail;
    AscendC::GlobalTensor<float> wsKKQK, wsOintra, wsU, wsDS, wsWSQS;
    wsKQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_KQ));
    wsNegA.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_NEGA));
    wsTmp32.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_TMP32));
    wsKKQK.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + OFF_KKQK));
    wsOintra.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + OFF_OINTRA));
    wsT.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_T));
    wsP.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_P));
    wsKsc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_KSC));
    wsVsc.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_VSC));
    wsShi.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_SHI));
    wsSlo.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_SLO));
    wsU.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + OFF_U));
    wsDS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + OFF_DS));
    wsWQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_WQ));
    wsQdec.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_QDEC));
    wsWSQS.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_base + OFF_WSQS));
    wsDelta.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_DELTA));
    wsKtail.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ws_base + OFF_KTAIL));

    if ASCEND_IS_AIC {
        AscendC::TPipe pipe;
        AscendC::TQue<AscendC::QuePosition::A1, 1> inQA1;
        AscendC::TQue<AscendC::QuePosition::B1, 2> inQB1;
        AscendC::TQue<AscendC::QuePosition::A2, 1> inQA2;
        AscendC::TQue<AscendC::QuePosition::B2, 1> inQB2;
        AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

        pipe.InitBuffer(inQA1, 1, 128 * 128 * sizeof(bfloat16_t));   // 32 KiB
        pipe.InitBuffer(inQB1, 2, 128 * 128 * sizeof(bfloat16_t));   // 64 KiB
        pipe.InitBuffer(inQA2, 1, 128 * 128 * sizeof(bfloat16_t));   // 32 KiB
        pipe.InitBuffer(inQB2, 1, 128 * 128 * sizeof(bfloat16_t));   // 32 KiB
        pipe.InitBuffer(outQCO1, 2, 128 * 128 * sizeof(float));      // 128 KiB

        for (int64_t tid = core; tid < total_tasks; tid += n_aic) {
            int32_t s = static_cast<int32_t>(tid / n_v);
            int32_t q0 = raw_gdn_aic_read_i32(qslG, s);
            int32_t q1 = raw_gdn_aic_read_i32(qslG, s + 1);
            int32_t q_len = q1 - q0;
            if (q_len <= 0) continue;

            int32_t rel0 = 0;
            while (rel0 < q_len) {
                int32_t c_len = raw_gdn_aic_run_chunk(
                    wsMeta, wsKQ, wsNegA, wsTmp32, wsKKQK, wsOintra, wsT, wsP,
                    wsKsc, wsVsc, wsShi, wsSlo, wsU, wsDS, wsWQ, wsWSQS, wsDelta, wsKtail,
                    inQA1, inQB1, inQA2, inQB2, outQCO1);
                rel0 += c_len;
            }
        }
        return;
    }

    // =========================================================================
    // AIV side (2 paired lanes per AIC core, ~160 KiB UB << 192 KiB):
    //   - Lane 0: S[0..63], K prep, A[0..63] + diag16 D0/D1, top-half Delta/Y
    //   - Lane 1: S[64..127], Q/V prep, A[32..63] + diag16 D2/D3, P[0..63] (hidden behind P2+3!), bottom Delta/Y
    // =========================================================================
    const int32_t lane = static_cast<int32_t>(AscendC::GetSubBlockIdx());

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 168 * 1024);
    uint32_t off = 0;
    auto sHalf    = raw_gdn_ub_alloc<float>(ub, RAW_GDN_HALF_D * RAW_GDN_D, off);    // 32 KiB (resident!)
    auto triMask  = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT * RAW_GDN_BT, off);       // 16 KiB (constant!)
    auto bufA     = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT * RAW_GDN_D, off);        // 32 KiB
    auto bufB     = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT * RAW_GDN_D, off);        // 32 KiB
    auto bfBuf    = raw_gdn_ub_alloc<bfloat16_t>(ub, RAW_GDN_BT * RAW_GDN_D, off);   // 16 KiB
    auto bfBuf2   = raw_gdn_ub_alloc<bfloat16_t>(ub, RAW_GDN_BT * RAW_GDN_D, off);   // 16 KiB
    auto aLogBuf  = raw_gdn_ub_alloc<float>(ub, 64, off);
    auto dtBuf    = raw_gdn_ub_alloc<float>(ub, 64, off);
    auto posChunk = raw_gdn_ub_alloc<int32_t>(ub, RAW_GDN_BT, off);
    auto redBuf   = raw_gdn_ub_alloc<float>(ub, 2 * RAW_GDN_BT, off);
    auto bVec     = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto aVec     = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto betaVec  = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto gVec     = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto negGVec  = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto expGVec  = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto expTailV = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto tmpVec   = raw_gdn_ub_alloc<float>(ub, RAW_GDN_BT, off);
    auto i32Buf   = raw_gdn_ub_alloc<int32_t>(ub, 16, off);

    // Sub-views of bufA/bufB (32 KiB each = 8192 floats)
    auto matA     = bufA[0];        // [64, 64] FP32 (16 KiB)
    auto matTHalf = bufA[4096];     // [32, 64] FP32 (8 KiB) + spare
    auto matB0    = bufB[0];        // [64, 64] FP32 (16 KiB)
    auto matB1    = bufB[4096];     // [64, 64] FP32 (16 KiB)

    // Vectorized constant 64x64 triangular mask init ONCE per launch (64 Duplicate = 0.04 us!)
    // Lane 0: strict lower (i > j); Lane 1: lower incl. diagonal (i >= j)
    AscendC::Duplicate(triMask, 0.0f, 4096);
    AscendC::PipeBarrier<PIPE_V>();
    for (int32_t i = 0; i < RAW_GDN_BT; ++i) {
        int32_t j_end = (lane == 0) ? i : (i + 1);
        if (j_end > 0) {
            AscendC::Duplicate(triMask[i * RAW_GDN_BT], 1.0f, j_end);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp2i32{1, 8u, 0, 0, 0};
    AscendC::DataCopyExtParams cpNvF32{1, static_cast<uint32_t>(n_v * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    AscendC::Duplicate(aLogBuf, 0.0f, 64);
    AscendC::Duplicate(dtBuf, 0.0f, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopyPad(aLogBuf, aLogG[0], cpNvF32, padF32);
    AscendC::DataCopyPad(dtBuf, dtG[0], cpNvF32, padF32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Exp(aLogBuf, aLogBuf, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(aLogBuf, aLogBuf, -1.0f, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    float neg_exp_a[32], dt_b[32];
    for (int32_t h = 0; h < n_v && h < 32; ++h) {
        neg_exp_a[h] = aLogBuf.GetValue(h);
        dt_b[h] = dtBuf.GetValue(h);
    }

    const int32_t v_per_k = n_v / n_k;
    const int32_t k_base_off = n_k * RAW_GDN_D;
    const int32_t v_base_off = 2 * n_k * RAW_GDN_D;
    const int32_t ba_col_off = conv_dim + n_v * RAW_GDN_D;
    const int32_t ba_elems = 2 * n_v;
    const int32_t ba_stride = (ba_elems + 15) & ~15;

    float sp_raw[RAW_GDN_BT], beta_arr[RAW_GDN_BT], G_arr[RAW_GDN_BT];
    float expG_arr[RAW_GDN_BT], expTail_arr[RAW_GDN_BT];

    for (int64_t tid = core; tid < total_tasks; tid += n_aic) {
        int32_t s = static_cast<int32_t>(tid / n_v);
        int32_t vh = static_cast<int32_t>(tid % n_v);
        int32_t kh = vh / v_per_k;

        AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t q0 = i32Buf.GetValue(0);
        int32_t q1 = i32Buf.GetValue(1);
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        const int64_t ssm_off =
            (static_cast<int64_t>(slot) * n_v + vh) * (RAW_GDN_D * RAW_GDN_D) +
            static_cast<int64_t>(lane * RAW_GDN_HALF_D) * RAW_GDN_D;
        AscendC::DataCopy(sHalf, ssmG[ssm_off], RAW_GDN_HALF_D * RAW_GDN_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        int32_t rel0 = 0;
        while (rel0 < q_len) {
            int32_t c_max = q_len - rel0;
            if (c_max > RAW_GDN_BT) c_max = RAW_GDN_BT;
            const int64_t t_base = static_cast<int64_t>(q0 + rel0);

            AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(c_max * 4), 0, 0, 0};
            AscendC::DataCopyPad(posChunk, posG[t_base], cpPos, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            int32_t pos0 = posChunk.GetValue(0);
            int32_t c_len = c_max;
            for (int32_t j = 1; j < c_max; ++j) {
                if (posChunk.GetValue(j) == 0) {
                    c_len = j;
                    break;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

            // ---- Phase 1 Fast Kickoff: ONLY load & normalize K (Lane 0) / Q (Lane 1) -> wsKQ + c_len -> wsMeta! ----
            AscendC::DataCopyParams cp128{
                static_cast<uint16_t>(c_len),
                static_cast<uint16_t>(RAW_GDN_D / 16),
                static_cast<uint16_t>((conv_dim - RAW_GDN_D) / 16), 0};
            {
                if (lane == 0) {
                    i32Buf.SetValue(0, c_len);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(wsMeta[0], i32Buf, 8);
                }
                if (c_len < RAW_GDN_BT) {
                    AscendC::Duplicate(bfBuf, static_cast<bfloat16_t>(0.0f), RAW_GDN_BT * RAW_GDN_D);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                int64_t col_off = (lane == 0) ? (k_base_off + kh * RAW_GDN_D) : (kh * RAW_GDN_D);
                AscendC::DataCopy(bfBuf, qkvG[t_base * conv_dim + col_off], cp128);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(bufA, bfBuf, AscendC::RoundMode::CAST_NONE, RAW_GDN_BT * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(bufB, bufA, bufA, c_len * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                // Vectorized RMS norm: fold [0..63] + [64..127] -> WholeReduceSum(64) -> Adds(1e-6) -> Rsqrt!
                AscendC::Add(bufB, bufB, bufB[64], 64, static_cast<uint8_t>(c_len), {1, 1, 1, 16, 16, 16});
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(redBuf, bufB, 64, c_len, 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(redBuf, redBuf, 1.0e-6f, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Rsqrt(redBuf, redBuf, RAW_GDN_BT);
                if (lane == 1) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(redBuf, redBuf, RAW_GDN_Q_SCALE, RAW_GDN_BT);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                for (int32_t j = 0; j < c_len; ++j) {
                    float inv_n = redBuf.GetValue(j);
                    AscendC::Muls(bufA[j * RAW_GDN_D], bufA[j * RAW_GDN_D], inv_n, RAW_GDN_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf, bufA, AscendC::RoundMode::CAST_RINT, RAW_GDN_BT * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(wsKQ[lane * RAW_GDN_BT * RAW_GDN_D], bfBuf, RAW_GDN_BT * RAW_GDN_D);
                // Fire AIC Phase 1 IMMEDIATELY! (bufA still holds normalized FP32 K/Q!)
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(GDN_FLAG_P1_IN);
            }

            // ---- Phase 1 Shadow (100% overlapped while AIC computes [K; Q] @ K^T!): ----
            //   1. Compute beta, g, G, expG, expTail (uses bfBuf2 & bufB; leaves bufA untouched!)
            //   2. Write K_sc, K_tail (Lane 0) / Q_dec, V_sc (Lane 1)
            //   3. Zero sHalf if pos0==0, pack S_hi/S_lo -> wsShi/wsSlo
            //   4. Pre-build matB1 = exp(G_i - G_j) * triMask!
            {
                AscendC::Duplicate(bfBuf2, static_cast<bfloat16_t>(0.0f), c_len * ba_stride);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopyExtParams cpBa{
                    static_cast<uint16_t>(c_len),
                    static_cast<uint32_t>(ba_elems * 2),
                    static_cast<uint32_t>((proj_dim - ba_elems) * 2), 0, 0};
                AscendC::DataCopyPad(bfBuf2, qkvzbaG[t_base * proj_dim + ba_col_off], cpBa, padBf16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(bufB, bfBuf2, AscendC::RoundMode::CAST_NONE, c_len * ba_stride);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                for (int32_t j = 0; j < c_len; ++j) {
                    float b_raw = bufB.GetValue(j * ba_stride + vh);
                    float a_raw = bufB.GetValue(j * ba_stride + n_v + vh);
                    float sp_in = a_raw + dt_b[vh];
                    sp_raw[j] = sp_in;
                    bVec.SetValue(j, -b_raw);
                    aVec.SetValue(j, (sp_in > 20.0f) ? 20.0f : sp_in);
                }
                for (int32_t j = c_len; j < RAW_GDN_BT; ++j) {
                    bVec.SetValue(j, 0.0f);
                    aVec.SetValue(j, 0.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

                AscendC::Exp(tmpVec, bVec, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpVec, tmpVec, 1.0f, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(betaVec, tmpVec, RAW_GDN_BT);

                AscendC::Exp(tmpVec, aVec, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpVec, tmpVec, 1.0f, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Ln(tmpVec, tmpVec, RAW_GDN_BT);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

                float g_sum = 0.0f;
                for (int32_t j = 0; j < c_len; ++j) {
                    float sp = (sp_raw[j] > 20.0f) ? sp_raw[j] : tmpVec.GetValue(j);
                    float g_t = neg_exp_a[vh] * sp;
                    g_sum += g_t;
                    G_arr[j] = g_sum;
                    beta_arr[j] = betaVec.GetValue(j);
                    gVec.SetValue(j, g_sum);
                }
                const float g_last = g_sum;
                for (int32_t j = c_len; j < RAW_GDN_BT; ++j) {
                    G_arr[j] = g_last;
                    beta_arr[j] = 0.0f;
                    gVec.SetValue(j, g_last);
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::Muls(negGVec, gVec, -1.0f, RAW_GDN_BT);
                AscendC::Exp(expGVec, gVec, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(expTailV, negGVec, g_last, RAW_GDN_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(expTailV, expTailV, RAW_GDN_BT);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                for (int32_t j = 0; j < c_len; ++j) {
                    expG_arr[j] = expGVec.GetValue(j);
                    expTail_arr[j] = expTailV.GetValue(j);
                }
                for (int32_t j = c_len; j < RAW_GDN_BT; ++j) {
                    expG_arr[j] = 0.0f;
                    expTail_arr[j] = 0.0f;
                }
            }
            const float decay_chunk = expG_arr[c_len - 1];

            // Ensure wsKQ MTE3 finished before reusing bfBuf
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            if (lane == 0) {
                if (c_len < RAW_GDN_BT) {
                    AscendC::Duplicate(bufB, 0.0f, RAW_GDN_BT * RAW_GDN_D);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (int32_t j = 0; j < c_len; ++j) {
                    AscendC::Muls(bufB[j * RAW_GDN_D], bufA[j * RAW_GDN_D],
                                  beta_arr[j] * expG_arr[j], RAW_GDN_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf, bufB, AscendC::RoundMode::CAST_RINT, RAW_GDN_BT * RAW_GDN_D);
                for (int32_t j = 0; j < c_len; ++j) {
                    AscendC::Muls(bufB[j * RAW_GDN_D], bufA[j * RAW_GDN_D], expTail_arr[j], RAW_GDN_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf2, bufB, AscendC::RoundMode::CAST_RINT, RAW_GDN_BT * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(wsKsc[0], bfBuf, RAW_GDN_BT * RAW_GDN_D);
                AscendC::DataCopy(wsKtail[0], bfBuf2, RAW_GDN_BT * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                for (int32_t j = 0; j < c_len; ++j) {
                    AscendC::Muls(bufA[j * RAW_GDN_D], bufA[j * RAW_GDN_D], expG_arr[j], RAW_GDN_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf, bufA, AscendC::RoundMode::CAST_RINT, RAW_GDN_BT * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(wsQdec[0], bfBuf, RAW_GDN_BT * RAW_GDN_D);

                if (c_len < RAW_GDN_BT) {
                    AscendC::Duplicate(bfBuf2, static_cast<bfloat16_t>(0.0f), RAW_GDN_BT * RAW_GDN_D);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(bfBuf2, qkvG[t_base * conv_dim + v_base_off + vh * RAW_GDN_D], cp128);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(bufB, bfBuf2, AscendC::RoundMode::CAST_NONE, RAW_GDN_BT * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 0; j < c_len; ++j) {
                    AscendC::Muls(bufB[j * RAW_GDN_D], bufB[j * RAW_GDN_D], beta_arr[j], RAW_GDN_D);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf2, bufB, AscendC::RoundMode::CAST_RINT, RAW_GDN_BT * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(wsVsc[0], bfBuf2, RAW_GDN_BT * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }

            // Zero state on pos==0 and pack S_hi/S_lo (still hidden behind AIC Phase 1!)
            if (pos0 == 0) {
                AscendC::Duplicate(sHalf, 0.0f, RAW_GDN_HALF_D * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
            }
            {
                AscendC::Cast(bfBuf, sHalf, AscendC::RoundMode::CAST_RINT, RAW_GDN_HALF_D * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bufA, bfBuf, AscendC::RoundMode::CAST_NONE, RAW_GDN_HALF_D * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(bufA, sHalf, bufA, RAW_GDN_HALF_D * RAW_GDN_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf2, bufA, AscendC::RoundMode::CAST_RINT, RAW_GDN_HALF_D * RAW_GDN_D);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                int64_t sh_off = static_cast<int64_t>(lane) * RAW_GDN_HALF_D * RAW_GDN_D;
                AscendC::DataCopy(wsShi[sh_off], bfBuf, RAW_GDN_HALF_D * RAW_GDN_D);
                AscendC::DataCopy(wsSlo[sh_off], bfBuf2, RAW_GDN_HALF_D * RAW_GDN_D);
            }

            // Pre-build matB1 = exp(min(G_i - G_j, 0)) * triMask while AIC finishes Phase 1!
            for (int32_t i = 0; i < RAW_GDN_BT; ++i) {
                AscendC::Adds(matB1[i * RAW_GDN_BT], negGVec, G_arr[i], RAW_GDN_BT);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(matB1, matB1, 0.0f, 4096);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(matB1, matB1, 4096);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(matB1, matB1, triMask, 4096);
            AscendC::PipeBarrier<PIPE_V>();

            // Wait for AIC Phase 1 ([KK; QK] ready in L2) + S_hi/S_lo MTE3 done before reusing bfBuf
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::CrossCoreWaitFlag(GDN_FLAG_P1_OUT);

            // ---- Phase 2 Prep:
            //   Lane 0: A[0..63] -> ws_negA, invert D0 & D1 interleaved -> ws_T[0..31]
            //   Lane 1: A[32..63] -> invert D2 & D3 interleaved -> ws_T[32..63] (P deferred into P2+3 shadow!)
            if (lane == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::DataCopy(matB0, wsKKQK[0], 4096);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                AscendC::Mul(matA, matB0, matB1, 4096);
                AscendC::PipeBarrier<PIPE_V>();
                if (c_len < RAW_GDN_BT) {
                    AscendC::Duplicate(matA[c_len * RAW_GDN_BT], 0.0f, (RAW_GDN_BT - c_len) * RAW_GDN_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                for (int32_t i = 0; i < c_len; ++i) {
                    AscendC::Muls(matA[i * RAW_GDN_BT], matA[i * RAW_GDN_BT], beta_arr[i], RAW_GDN_BT);
                }
                AscendC::PipeBarrier<PIPE_V>();
                // Write -A [64, 64] BF16 -> ws_negA
                AscendC::Muls(matB0, matA, -1.0f, 4096);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(bfBuf, matB0, AscendC::RoundMode::CAST_RINT, 4096);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(wsNegA[0], bfBuf, 4096);

                // Initialize top half of T [32, 64] = I_32 while wsNegA MTE3 runs in background
                AscendC::Duplicate(matTHalf, 0.0f, 2048);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                for (int32_t i = 0; i < 32; ++i) matTHalf.SetValue(i * RAW_GDN_BT + i, 1.0f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

                int32_t v0 = (c_len < 16) ? c_len : 16;
                int32_t v1 = (c_len > 16) ? ((c_len - 16 < 16) ? (c_len - 16) : 16) : 0;
                raw_gdn_aiv_inv_two_diag16(matA, 0, 0, v0, 16, 16, v1, matTHalf, 0, 16);

                AscendC::Cast(bfBuf2, matTHalf, AscendC::RoundMode::CAST_RINT, 2048);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(wsT[0], bfBuf2, 2048);
                // Signal AIC Phase 2+3 fused!
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(GDN_FLAG_P2_IN);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            } else {
                // Initialize bottom half of T [32, 64] (rows 32..63) = I_32
                AscendC::Duplicate(matTHalf, 0.0f, 2048);
                if (c_len > 32) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    AscendC::DataCopy(matB0, wsKKQK[2048], 2048);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                for (int32_t i = 0; i < 32; ++i) matTHalf.SetValue(i * RAW_GDN_BT + 32 + i, 1.0f);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);

                if (c_len > 32) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::Mul(matA, matB0, matB1[2048], 2048);
                    AscendC::PipeBarrier<PIPE_V>();
                    int32_t bot_rows = c_len - 32;
                    for (int32_t i = 0; i < bot_rows; ++i) {
                        AscendC::Muls(matA[i * RAW_GDN_BT], matA[i * RAW_GDN_BT], beta_arr[32 + i], RAW_GDN_BT);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
                    int32_t v2 = (bot_rows < 16) ? bot_rows : 16;
                    int32_t v3 = (bot_rows > 16) ? (bot_rows - 16) : 0;
                    raw_gdn_aiv_inv_two_diag16(matA, 0, 32, v2, 16, 48, v3, matTHalf, 0, 16);
                }

                AscendC::Cast(bfBuf2, matTHalf, AscendC::RoundMode::CAST_RINT, 2048);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(wsT[2048], bfBuf2, 2048);
                // Signal AIC Phase 2+3 fused IMMEDIATELY!
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(GDN_FLAG_P2_IN);

                // ---- Phase 2+3 Shadow (100% hidden behind AIC's 7 matmuls!): Lane 1 builds P -> wsP ----
                // wsKKQK[4096..8191] (QK) is completely untouched until Phase 4!
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                AscendC::DataCopy(matB0, wsKKQK[4096], 4096);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Mul(matA, matB0, matB1, 4096);
                AscendC::PipeBarrier<PIPE_V>();
                if (c_len < RAW_GDN_BT) {
                    AscendC::Duplicate(matA[c_len * RAW_GDN_BT], 0.0f, (RAW_GDN_BT - c_len) * RAW_GDN_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(bfBuf, matA, AscendC::RoundMode::CAST_RINT, 4096);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::DataCopy(wsP[0], bfBuf, 4096);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            }

            AscendC::CrossCoreWaitFlag(GDN_FLAG_P2_OUT);

            // ---- Phase 4 Prep: Delta = U - W@S^T (split 32 rows per lane) -> ws_Delta BF16 ----
            {
                const int32_t half_elems = RAW_GDN_HALF_BT * RAW_GDN_D;  // 4096
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(bufA, wsU[lane * half_elems], half_elems);
                AscendC::DataCopy(bufB, wsWSQS[lane * half_elems], half_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Sub(bufA, bufA, bufB, half_elems);
                AscendC::PipeBarrier<PIPE_V>();
                int32_t r_lo = lane * RAW_GDN_HALF_BT;
                int32_t my_valid = c_len - r_lo;
                if (my_valid < 0) my_valid = 0;
                if (my_valid < RAW_GDN_HALF_BT) {
                    AscendC::Duplicate(bufA[my_valid * RAW_GDN_D], 0.0f,
                                       (RAW_GDN_HALF_BT - my_valid) * RAW_GDN_D);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(bfBuf, bufA, AscendC::RoundMode::CAST_RINT, half_elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(wsDelta[lane * half_elems], bfBuf, half_elems);
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(GDN_FLAG_P4_IN);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }

            // ---- Phase 4 Shadow: pre-scale sHalf *= decay_chunk AND pre-load QS while AIC runs O_intra & dS! ----
            const int32_t half_elems = RAW_GDN_HALF_BT * RAW_GDN_D;  // 4096
            const int32_t s_half_elems = RAW_GDN_HALF_D * RAW_GDN_D;  // 8192 FP32 (32 KiB)
            int32_t r_lo = lane * RAW_GDN_HALF_BT;
            int32_t my_valid = c_len - r_lo;
            if (my_valid < 0) my_valid = 0;
            if (my_valid > RAW_GDN_HALF_BT) my_valid = RAW_GDN_HALF_BT;

            AscendC::Muls(sHalf, sHalf, decay_chunk, s_half_elems);
            if (my_valid > 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(bufA, wsWSQS[RAW_GDN_BT * RAW_GDN_D + lane * half_elems], half_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }

            AscendC::CrossCoreWaitFlag(GDN_FLAG_P4_OUT);

            // ---- Phase 4 Final: Y = QS + O_intra -> y_raw_gm; S_half += dS ----
            {
                if (my_valid > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(bufB, wsOintra[lane * half_elems], half_elems);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                    AscendC::Add(bufA, bufA, bufB, my_valid * RAW_GDN_D);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(bfBuf, bufA, AscendC::RoundMode::CAST_RINT, my_valid * RAW_GDN_D);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopyParams cpY{
                        static_cast<uint16_t>(my_valid),
                        static_cast<uint16_t>(RAW_GDN_D / 16),
                        0,
                        static_cast<uint16_t>((n_v * RAW_GDN_D - RAW_GDN_D) / 16)};
                    AscendC::DataCopy(yRawG[((t_base + r_lo) * n_v + vh) * RAW_GDN_D], bfBuf, cpY);
                }

                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::DataCopy(bufA, wsDS[lane * s_half_elems], s_half_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::Add(sHalf, sHalf, bufA, s_half_elems);
                AscendC::PipeBarrier<PIPE_V>();
                if (my_valid > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
            }

            rel0 += c_len;
        }

        // Store updated state S_half [64, 128] FP32 back to HBM once per sequence/head
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::DataCopy(ssmG[ssm_off], sHalf, RAW_GDN_HALF_D * RAW_GDN_D);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }
}
