// Pure AIV-only (KERNEL_TYPE_AIV_ONLY) Zero-SyncAll Cube W4A8 Bit-Split MoE Kernels
// for Huawei Ascend 910C (24/48) & 910B4 (20/40).
//
// Supports BOTH:
//   - Online symmetric W4A8 (scale_planes=1, qmax=119, shift=0, zero bias; e.g. Qwen3.8 H=2560 I=512)
//   - ModelSlim W4A8        (scale_planes=2, qmax=127, shift=8, w_bias=8*scale*sum(W); e.g. DeepSeek-V4.1 H=5120 I=2304)
//   - Optional clamped SwiGLU (swiglu_limit > 0 for DeepSeek-V4.1, <= 0 unclamped for Qwen3.8)
//   - Optional fused shared expert (+ shared_partial * shared_gate)
//
// Slot packing: 8 tokens per 16-row Cube slot (rows 0..7 = hi_s4, rows 8..15 = lo_s4),
//               so c_combined = 16 * c[0..7] + c[8..15].

#include "kernel_operator.h"

#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)

namespace {

constexpr int32_t RAW_W4_MAX_T          = 128;
constexpr int32_t RAW_W4_MAX_E_LOC      = 128;
constexpr int32_t RAW_W4_MAX_TOPK       = 16;
constexpr int32_t RAW_W4_MAX_SLOTS      = 1024;
constexpr int32_t RAW_W4_MAP_STRIDE     = 16;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_w4_ub_alloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    int32_t elems,
    uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(static_cast<uint32_t>(elems), off);
    uint32_t bytes = static_cast<uint32_t>(elems) * sizeof(T);
    off += (bytes + 31u) & ~31u;
    return t;
}

}  // namespace

#endif  // !__DAV_C310__ && !XENGINE_ASCEND_950

// ============================================================================
// Stage 1a (1 AIV core): Route topk_ids into 8-token W4A8 slots + MAX_SUB=4 groups
// Writes temporary slot_tok [num_slots, 8] into slot_tok_gm (aliased to c13_i32_gm)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_aiv_moe_w4a8_route(
    GM_ADDR topk_ids_gm,
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR slot_tok_gm,
    int32_t T,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
    if (AscendC::GetBlockIdx() != 0) return;
    if (T <= 0 || T > RAW_W4_MAX_T || E_loc <= 0 || E_loc > RAW_W4_MAX_E_LOC ||
        top_k <= 0 || top_k > RAW_W4_MAX_TOPK || max_slots <= 0 || max_slots > RAW_W4_MAX_SLOTS) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    int32_t n_ids = T * top_k;
    int32_t n_ids_al = (n_ids + 7) & ~7;
    auto idsUb     = raw_w4_ub_alloc<int32_t>(ub, n_ids_al, off);
    auto numActUb  = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    auto slotEidUb = raw_w4_ub_alloc<int32_t>(ub, max_slots, off);
    auto grpDescUb = raw_w4_ub_alloc<int32_t>(ub, max_slots, off);
    auto slotCntUb = raw_w4_ub_alloc<int32_t>(ub, max_slots, off);
    auto tokMapUb  = raw_w4_ub_alloc<int32_t>(ub, T * RAW_W4_MAP_STRIDE, off);
    auto slotTokUb = raw_w4_ub_alloc<int32_t>(ub, max_slots * 8, off);

    AscendC::GlobalTensor<int32_t> idsG, numActG, slotEidG, slotCntG, tokMapG, slotTokG;
    idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
    tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
    slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));

    AscendC::Duplicate(tokMapUb, static_cast<int32_t>(-1), T * RAW_W4_MAP_STRIDE);
    AscendC::DataCopyExtParams cpIds{1, static_cast<uint32_t>(n_ids * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
    AscendC::DataCopyPad(idsUb, idsG, cpIds, padI32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    uint16_t e_cnt[RAW_W4_MAX_E_LOC];
    int16_t  e_slot_base[RAW_W4_MAX_E_LOC];
    uint16_t e_cur[RAW_W4_MAX_E_LOC];
    for (int32_t le = 0; le < E_loc; ++le) {
        e_cnt[le] = 0;
        e_slot_base[le] = -1;
        e_cur[le] = 0;
    }

    const uint32_t u_eloc = static_cast<uint32_t>(E_loc);
    int32_t total_hits = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        int32_t le = idsUb.GetValue(i) - e_lo;
        if (static_cast<uint32_t>(le) < u_eloc) {
            e_cnt[le] = static_cast<uint16_t>(e_cnt[le] + 1);
            total_hits += 1;
        }
    }

    int32_t num_slots = 0;
    int32_t num_groups = 0;
    if (total_hits > 0) {
        for (int32_t le = 0; le < E_loc; ++le) {
            int32_t cnt = static_cast<int32_t>(e_cnt[le]);
            if (cnt <= 0) continue;
            int32_t n_sl = (cnt + 7) >> 3;
            if (num_slots + n_sl > max_slots) n_sl = max_slots - num_slots;
            if (n_sl <= 0) continue;
            e_slot_base[le] = static_cast<int16_t>(num_slots);
            for (int32_t s = 0; s < n_sl; ++s) {
                int32_t rem = cnt - s * 8;
                if (rem > 8) rem = 8;
                slotEidUb.SetValue(num_slots + s, le);
                slotCntUb.SetValue(num_slots + s, rem);
            }
            int32_t rem_sl = n_sl;
            int32_t sb = num_slots;
            while (rem_sl > 0 && num_groups < max_slots) {
                int32_t take = (rem_sl > 4) ? 4 : rem_sl;
                grpDescUb.SetValue(num_groups, (le << 16) | (sb << 4) | take);
                num_groups += 1;
                sb += take;
                rem_sl -= take;
            }
            num_slots += n_sl;
        }
    }

    if (num_slots > 0) {
        int32_t idx = 0;
        for (int32_t t = 0; t < T; ++t) {
            int32_t row_base = t * RAW_W4_MAP_STRIDE;
            for (int32_t k = 0; k < top_k; ++k, ++idx) {
                int32_t le = idsUb.GetValue(idx) - e_lo;
                if (static_cast<uint32_t>(le) >= u_eloc) continue;
                int32_t sb = static_cast<int32_t>(e_slot_base[le]);
                if (sb < 0) continue;
                int32_t pos = static_cast<int32_t>(e_cur[le]);
                int32_t slot = sb + (pos >> 3);
                if (slot >= num_slots) continue;
                int32_t m = pos & 7;
                e_cur[le] = static_cast<uint16_t>(pos + 1);
                tokMapUb.SetValue(row_base + k, (slot << 4) | m);
                slotTokUb.SetValue(slot * 8 + m, t);
            }
        }
    }

    numActUb.SetValue(0, num_slots);
    numActUb.SetValue(1, num_groups);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    AscendC::DataCopy(numActG, numActUb, 8);
    AscendC::DataCopy(tokMapG, tokMapUb, T * RAW_W4_MAP_STRIDE);
    if (num_slots > 0) {
        int32_t n_al = (num_slots + 7) & ~7;
        int32_t g_al = (num_groups + 7) & ~7;
        AscendC::DataCopy(slotEidG, slotEidUb, n_al);
        AscendC::DataCopy(slotEidG[max_slots], grpDescUb, g_al);
        AscendC::DataCopy(slotCntG, slotCntUb, n_al);
        AscendC::DataCopy(slotTokG, slotTokUb, num_slots * 8);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
#else
    (void)topk_ids_gm; (void)num_act_gm; (void)slot_eid_gm; (void)slot_cnt_gm;
    (void)tok_map_gm; (void)slot_tok_gm; (void)T; (void)e_lo; (void)E_loc;
    (void)top_k; (void)max_slots;
#endif
}

// ============================================================================
// Stage 1b (all AIV cores): Per-slot BF16 -> INT8 quant + bit-split hi_s4 / lo_s4 ZZ pack
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_aiv_moe_w4a8_quant_zz(
    GM_ADDR x_gm,
    GM_ADDR num_act_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_tok_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR a13_zz_gm,
    int32_t H,
    int32_t max_slots,
    int32_t scale_planes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
    int32_t v_id  = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t v_num = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    auto numActUb = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    AscendC::GlobalTensor<int32_t> numActG, slotCntG, slotTokG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
    slotTokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_tok_gm));

    AscendC::DataCopy(numActUb, numActG, 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t num_slots = numActUb.GetValue(0);
    if (num_slots <= 0 || v_id >= num_slots) return;
    if (num_slots > max_slots) num_slots = max_slots;
    if (num_slots > RAW_W4_MAX_SLOTS) num_slots = RAW_W4_MAX_SLOTS;

    int32_t n_al = (num_slots + 7) & ~7;
    auto slotCntUb  = raw_w4_ub_alloc<int32_t>(ub, n_al, off);
    auto slotTokRow = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    AscendC::DataCopy(slotCntUb, slotCntG, n_al);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    auto xBf16_0   = raw_w4_ub_alloc<bfloat16_t>(ub, H, off);
    auto xBf16_1   = raw_w4_ub_alloc<bfloat16_t>(ub, H, off);
    auto xFp32     = raw_w4_ub_alloc<float>(ub, H, off);
    auto absFp32   = raw_w4_ub_alloc<float>(ub, H, off);
    auto workFp32  = raw_w4_ub_alloc<float>(ub, H, off);
    auto hiI32     = raw_w4_ub_alloc<int32_t>(ub, H, off);
    auto qHalf     = raw_w4_ub_alloc<half>(ub, H, off);
    auto loHalf    = raw_w4_ub_alloc<half>(ub, H, off);
    auto hiS4Bytes = raw_w4_ub_alloc<int8_t>(ub, H / 2, off);
    auto loS4Bytes = raw_w4_ub_alloc<int8_t>(ub, H / 2, off);
    auto maxBuf    = raw_w4_ub_alloc<float>(ub, 8, off);
    auto xscOut0   = raw_w4_ub_alloc<float>(ub, 8, off);
    auto xscOut1   = raw_w4_ub_alloc<float>(ub, 8, off);
    auto hiS4 = hiS4Bytes.ReinterpretCast<AscendC::int4b_t>();
    auto loS4 = loS4Bytes.ReinterpretCast<AscendC::int4b_t>();

    const float qmax  = (scale_planes == 2) ? 127.0f : 119.0f;
    const float shift = (scale_planes == 2) ? 8.0f   : 0.0f;

    AscendC::GlobalTensor<bfloat16_t> xG;
    AscendC::GlobalTensor<int8_t> aZzG;
    AscendC::GlobalTensor<float> slotXscG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));
    slotXscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));

    int32_t k_blocks = H / 64;
    AscendC::DataCopyParams sc_p;
    sc_p.blockCount = static_cast<uint16_t>(k_blocks);
    sc_p.blockLen = 1;
    sc_p.srcStride = 0;
    sc_p.dstStride = 15;

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);

    int32_t xsc_par = 0;
    for (int32_t slot = v_id; slot < num_slots; slot += v_num) {
        int32_t cnt = slotCntUb.GetValue(slot);
        if (cnt <= 0) continue;
        if (cnt > 8) cnt = 8;

        AscendC::DataCopy(slotTokRow, slotTokG[static_cast<int64_t>(slot) * 8], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);

        int32_t toks[8];
        for (int32_t m = 0; m < cnt; ++m) toks[m] = slotTokRow.GetValue(m);

        int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * (H / 2);
        auto ev_xsc = (xsc_par == 0) ? EVENT_ID2 : EVENT_ID3;
        auto& xscOut = (xsc_par == 0) ? xscOut0 : xscOut1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(ev_xsc);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(xBf16_0, xG[static_cast<int64_t>(toks[0]) * H], H);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t m = 0; m < cnt; ++m) {
            const bool is0 = ((m & 1) == 0);
            auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
            auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
            auto& xIn  = is0 ? xBf16_0 : xBf16_1;
            auto& xNxt = is0 ? xBf16_1 : xBf16_0;

            if (m + 1 < cnt) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                AscendC::DataCopy(xNxt, xG[static_cast<int64_t>(toks[m + 1]) * H], H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
            AscendC::Cast(xFp32, xIn, AscendC::RoundMode::CAST_NONE, H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Abs(absFp32, xFp32, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, absFp32, workFp32, H, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);

            float amax = maxBuf.GetValue(0);
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / qmax;
            float inv_sc = qmax / amax;
            xscOut.SetValue(m, sc);

            // Quantize to [-qmax, qmax], then bit-split (q - shift) = 16 * hi_s4 + lo_s4
            AscendC::Muls(xFp32, xFp32, inv_sc, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(xFp32, xFp32, qmax, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(xFp32, xFp32, -qmax, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(hiI32, xFp32, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, hiI32, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            if (scale_planes == 2) {
                AscendC::Adds(xFp32, xFp32, -shift, H);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Adds(absFp32, xFp32, 8.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(absFp32, absFp32, 0.0625f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(hiI32, absFp32, AscendC::RoundMode::CAST_FLOOR, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(workFp32, hiI32, AscendC::RoundMode::CAST_NONE, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalf, workFp32, AscendC::RoundMode::CAST_RINT, H);
            AscendC::Muls(absFp32, workFp32, -16.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(absFp32, xFp32, absFp32, H);
            AscendC::Cast(hiS4, qHalf, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(loHalf, absFp32, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(loS4, loHalf, AscendC::RoundMode::CAST_RINT, H);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::DataCopy(aZzG[dst_slot_base + static_cast<int64_t>(m) * 32], hiS4Bytes, sc_p);
            AscendC::DataCopy(aZzG[dst_slot_base + static_cast<int64_t>(m + 8) * 32], loS4Bytes, sc_p);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev_xsc);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev_xsc);
        AscendC::DataCopy(slotXscG[static_cast<int64_t>(slot) * 8], xscOut, 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(ev_xsc);
        xsc_par ^= 1;
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
#else
    (void)x_gm; (void)num_act_gm; (void)slot_cnt_gm; (void)slot_tok_gm;
    (void)slot_xsc_gm; (void)a13_zz_gm; (void)H; (void)max_slots; (void)scale_planes;
#endif
}

// ============================================================================
// Stage 3 (all AIV cores): Recombine 16*C_hi + C_lo -> Dequant (+bias) -> SwiGLU -> W4A8 bit-split a2_zz
// Supports I % 256 == 0, I <= 2560, scale_planes in {1, 2}, optional swiglu_limit > 0
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_aiv_moe_w4a8_swiglu_quant_zz(
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR c13_i32_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    int32_t I,
    int32_t max_slots,
    int32_t scale_planes,
    float swiglu_limit)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
    int32_t v_id  = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t v_num = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    auto numActUb = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    AscendC::GlobalTensor<int32_t> numActG, c13G, eidG, cntG;
    AscendC::GlobalTensor<float> w13ScG, xScG, a2ScG;
    AscendC::GlobalTensor<int8_t> a2ZzG;

    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    c13G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c13_i32_gm));
    w13ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w13_sc_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
    xScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));
    a2ZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a2_zz_gm));
    a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));

    AscendC::DataCopy(numActUb, numActG, 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t num_active = numActUb.GetValue(0);
    if (num_active <= 0 || v_id >= num_active) return;
    if (num_active > max_slots) num_active = max_slots;
    if (num_active > RAW_W4_MAX_SLOTS) num_active = RAW_W4_MAX_SLOTS;

    constexpr int32_t TILE_N = 256;
    const int32_t MB_CAP = (I > 1536) ? 2 : 4;
    const float qmax  = (scale_planes == 2) ? 127.0f : 119.0f;
    const float shift = (scale_planes == 2) ? 8.0f   : 0.0f;
    const bool do_clamp = (swiglu_limit > 0.0f);

    auto eidTiny   = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    auto cntTiny   = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    auto xScBuf    = raw_w4_ub_alloc<float>(ub, 8, off);
    auto gatherOff = raw_w4_ub_alloc<uint32_t>(ub, TILE_N, off);
    auto cTileG    = raw_w4_ub_alloc<int32_t>(ub, TILE_N * 16, off);
    auto cTileU    = raw_w4_ub_alloc<int32_t>(ub, TILE_N * 16, off);
    auto tmpLoG    = raw_w4_ub_alloc<int32_t>(ub, MB_CAP * TILE_N, off);
    auto tmpLoU    = raw_w4_ub_alloc<int32_t>(ub, MB_CAP * TILE_N, off);
    auto w13Sc     = raw_w4_ub_alloc<float>(ub, scale_planes * 2 * I, off);
    auto actBuf    = raw_w4_ub_alloc<int32_t>(ub, 2 * MB_CAP * I, off);
    auto rowF      = raw_w4_ub_alloc<float>(ub, I, off);
    auto qHalf     = raw_w4_ub_alloc<half>(ub, I, off);
    auto loHalf    = raw_w4_ub_alloc<half>(ub, I, off);
    auto hiS4Bytes = raw_w4_ub_alloc<int8_t>(ub, I / 2, off);
    auto loS4Bytes = raw_w4_ub_alloc<int8_t>(ub, I / 2, off);
    auto maxBuf    = raw_w4_ub_alloc<float>(ub, 8, off);
    auto scOutBuf  = raw_w4_ub_alloc<float>(ub, 8, off);
    auto hiS4 = hiS4Bytes.ReinterpretCast<AscendC::int4b_t>();
    auto loS4 = loS4Bytes.ReinterpretCast<AscendC::int4b_t>();

    for (int32_t j = 0; j < TILE_N; ++j) {
        gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    int32_t k_blocks = I / 64;
    AscendC::DataCopyParams sc_p;
    sc_p.blockCount = static_cast<uint16_t>(k_blocks);
    sc_p.blockLen = 1;
    sc_p.srcStride = 0;
    sc_p.dstStride = 15;

    AscendC::DataCopyExtParams cp1I32{1, 4u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};

    auto gF = cTileG.ReinterpretCast<float>();
    auto uF = cTileU.ReinterpretCast<float>();

    for (int32_t slot = v_id; slot < num_active; slot += v_num) {
        AscendC::DataCopyPad(eidTiny, eidG[slot], cp1I32, padI32);
        AscendC::DataCopyPad(cntTiny, cntG[slot], cp1I32, padI32);
        AscendC::DataCopy(xScBuf, xScG[static_cast<int64_t>(slot) * 8], 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);

        int32_t eid = eidTiny.GetValue(0);
        int32_t cnt = cntTiny.GetValue(0);
        if (cnt <= 0) continue;
        if (cnt > 8) cnt = 8;

        AscendC::DataCopy(w13Sc, w13ScG[static_cast<int64_t>(eid) * scale_planes * 2 * I], scale_planes * 2 * I);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        int64_t c_slot_base  = static_cast<int64_t>(slot) * (2 * I) * 16;
        int64_t a2_slot_base = static_cast<int64_t>(slot) * 16 * (I / 2);

        for (int32_t m0 = 0; m0 < cnt; m0 += MB_CAP) {
            int32_t mb = cnt - m0;
            if (mb > MB_CAP) mb = MB_CAP;

            for (int32_t i0 = 0; i0 < I; i0 += TILE_N) {
                AscendC::DataCopy(cTileG, c13G[c_slot_base + static_cast<int64_t>(i0) * 16], TILE_N * 16);
                AscendC::DataCopy(cTileU, c13G[c_slot_base + static_cast<int64_t>(I + i0) * 16], TILE_N * 16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                for (int32_t dm = 0; dm < mb; ++dm) {
                    int32_t m = m0 + dm;
                    auto gRow = actBuf[(2 * dm + 0) * I];
                    auto uRow = actBuf[(2 * dm + 1) * I];
                    AscendC::Gather(gRow[i0], cTileG, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                    AscendC::Gather(tmpLoG[dm * TILE_N], cTileG, gatherOff, static_cast<uint32_t>((m + 8) * 4), TILE_N);
                    AscendC::Gather(uRow[i0], cTileU, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                    AscendC::Gather(tmpLoU[dm * TILE_N], cTileU, gatherOff, static_cast<uint32_t>((m + 8) * 4), TILE_N);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t dm = 0; dm < mb; ++dm) {
                    auto gRow = actBuf[(2 * dm + 0) * I];
                    auto uRow = actBuf[(2 * dm + 1) * I];
                    AscendC::Muls(gRow[i0], gRow[i0], static_cast<int32_t>(16), TILE_N);
                    AscendC::Muls(uRow[i0], uRow[i0], static_cast<int32_t>(16), TILE_N);
                }
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t dm = 0; dm < mb; ++dm) {
                    auto gRow = actBuf[(2 * dm + 0) * I];
                    auto uRow = actBuf[(2 * dm + 1) * I];
                    AscendC::Add(gRow[i0], gRow[i0], tmpLoG[dm * TILE_N], TILE_N);
                    AscendC::Add(uRow[i0], uRow[i0], tmpLoU[dm * TILE_N], TILE_N);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t dm = 0; dm < mb; ++dm) {
                int32_t m = m0 + dm;
                float x_sc = xScBuf.GetValue(m);
                auto gRow = actBuf[(2 * dm + 0) * I];
                auto uRow = actBuf[(2 * dm + 1) * I];

                AscendC::Cast(gF, gRow, AscendC::RoundMode::CAST_NONE, I);
                AscendC::Cast(uF, uRow, AscendC::RoundMode::CAST_NONE, I);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(gF, gF, w13Sc[0], I);
                AscendC::Mul(uF, uF, w13Sc[I], I);
                AscendC::PipeBarrier<PIPE_V>();
                if (scale_planes == 2) {
                    AscendC::Add(gF, gF, w13Sc[2 * I], I);
                    AscendC::Add(uF, uF, w13Sc[3 * I], I);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Muls(gF, gF, x_sc, I);
                AscendC::Muls(uF, uF, x_sc, I);
                AscendC::PipeBarrier<PIPE_V>();

                if (do_clamp) {
                    AscendC::Mins(gF, gF, swiglu_limit, I);
                    AscendC::Mins(uF, uF, swiglu_limit, I);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Maxs(uF, uF, -swiglu_limit, I);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Muls(rowF, gF, -1.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(rowF, rowF, 80.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(rowF, rowF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(rowF, rowF, 1.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(rowF, rowF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gF, gF, rowF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gF, gF, uF, I);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Abs(rowF, gF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxBuf, rowF, uF, I, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float amax = maxBuf.GetValue(0);
                if (amax < 1.0e-8f) amax = 1.0e-8f;
                float sc = amax / qmax;
                float inv_sc = qmax / amax;
                scOutBuf.SetValue(m, sc);

                AscendC::Muls(gF, gF, inv_sc, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(gF, gF, qmax, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(gF, gF, -qmax, I);
                AscendC::PipeBarrier<PIPE_V>();
                auto hiI32 = gRow;
                AscendC::Cast(hiI32, gF, AscendC::RoundMode::CAST_RINT, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(gF, hiI32, AscendC::RoundMode::CAST_NONE, I);
                AscendC::PipeBarrier<PIPE_V>();
                if (scale_planes == 2) {
                    AscendC::Adds(gF, gF, -shift, I);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Adds(rowF, gF, 8.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(rowF, rowF, 0.0625f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(hiI32, rowF, AscendC::RoundMode::CAST_FLOOR, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(uF, hiI32, AscendC::RoundMode::CAST_NONE, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalf, uF, AscendC::RoundMode::CAST_RINT, I);
                AscendC::Muls(rowF, uF, -16.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(rowF, gF, rowF, I);
                AscendC::Cast(hiS4, qHalf, AscendC::RoundMode::CAST_RINT, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(loHalf, rowF, AscendC::RoundMode::CAST_RINT, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(loS4, loHalf, AscendC::RoundMode::CAST_RINT, I);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], hiS4Bytes, sc_p);
                AscendC::DataCopy(a2ZzG[a2_slot_base + static_cast<int64_t>(m + 8) * 32], loS4Bytes, sc_p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 8], scOutBuf, 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    }
#else
    (void)num_act_gm; (void)slot_eid_gm; (void)slot_cnt_gm; (void)slot_xsc_gm;
    (void)w13_sc_gm; (void)c13_i32_gm; (void)a2_zz_gm; (void)a2_sc_gm;
    (void)I; (void)max_slots; (void)scale_planes; (void)swiglu_limit;
#endif
}

// ============================================================================
// Stage 5 (all AIV cores): Direct c2_i32 (16*C_hi + C_lo) Dequant (+bias) + Weighted Sum + Shared Add
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_aiv_moe_w4a8_dequant_reduce_shared(
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR a2_sc_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR topk_w_gm,
    GM_ADDR w2_sc_gm,
    GM_ADDR c2_i32_gm,
    GM_ADDR shared_partial_gm,
    GM_ADDR shared_gate_gm,
    GM_ADDR out_gm,
    int32_t T,
    int32_t H,
    int32_t top_k,
    int32_t max_slots,
    int32_t scale_planes,
    int32_t has_shared)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
    constexpr int32_t TILE_H = 256;
    int32_t n_htiles = H / TILE_H;
    int32_t total_tasks = T * n_htiles;
    int32_t v_id  = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t v_num = static_cast<int32_t>(AscendC::GetBlockNum());
    if (T <= 0 || T > RAW_W4_MAX_T || max_slots <= 0 || max_slots > RAW_W4_MAX_SLOTS) return;

    int32_t base_t = total_tasks / v_num;
    int32_t rem_t  = total_tasks % v_num;
    int32_t task_beg = v_id * base_t + (v_id < rem_t ? v_id : rem_t);
    int32_t task_end = task_beg + base_t + (v_id < rem_t ? 1 : 0);
    if (task_beg >= task_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    auto numActUb    = raw_w4_ub_alloc<int32_t>(ub, 8, off);
    auto slotEidUb   = raw_w4_ub_alloc<int32_t>(ub, max_slots, off);
    auto tokMapRow   = raw_w4_ub_alloc<int32_t>(ub, RAW_W4_MAP_STRIDE, off);
    auto topkWRow    = raw_w4_ub_alloc<float>(ub, RAW_W4_MAX_TOPK, off);
    auto sgBf16      = raw_w4_ub_alloc<bfloat16_t>(ub, 16, off);
    auto sgFp32      = raw_w4_ub_alloc<float>(ub, 16, off);
    auto a2ScHits    = raw_w4_ub_alloc<float>(ub, RAW_W4_MAX_TOPK * 8, off);
    auto gatherOff   = raw_w4_ub_alloc<uint32_t>(ub, TILE_H, off);
    auto c2Tile0     = raw_w4_ub_alloc<int32_t>(ub, TILE_H * 16, off);
    auto c2Tile1     = raw_w4_ub_alloc<int32_t>(ub, TILE_H * 16, off);
    auto w2ScTile0   = raw_w4_ub_alloc<float>(ub, TILE_H, off);
    auto w2ScTile1   = raw_w4_ub_alloc<float>(ub, TILE_H, off);
    auto w2BiasTile0 = raw_w4_ub_alloc<float>(ub, TILE_H, off);
    auto w2BiasTile1 = raw_w4_ub_alloc<float>(ub, TILE_H, off);
    auto rowI32Hi    = raw_w4_ub_alloc<int32_t>(ub, TILE_H, off);
    auto rowI32Lo    = raw_w4_ub_alloc<int32_t>(ub, TILE_H, off);
    auto rowFp32     = raw_w4_ub_alloc<float>(ub, TILE_H, off);
    auto accFp32     = raw_w4_ub_alloc<float>(ub, TILE_H, off);
    auto shBf16_0    = raw_w4_ub_alloc<bfloat16_t>(ub, TILE_H, off);
    auto outBf16_0   = raw_w4_ub_alloc<bfloat16_t>(ub, TILE_H, off);
    auto outBf16_1   = raw_w4_ub_alloc<bfloat16_t>(ub, TILE_H, off);

    AscendC::GlobalTensor<int32_t> numActG, eidG, tokMapG, c2G;
    AscendC::GlobalTensor<float> a2ScG, topkWG, w2ScG;
    AscendC::GlobalTensor<bfloat16_t> shG, sgG, outG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));
    c2G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c2_i32_gm));
    a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));
    topkWG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(topk_w_gm));
    w2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w2_sc_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    const bool use_sh =
        (has_shared != 0 && shared_partial_gm != nullptr && shared_gate_gm != nullptr);
    if (use_sh) {
        shG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_partial_gm));
        sgG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(shared_gate_gm));
    }

    AscendC::DataCopy(numActUb, numActG, 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);

    auto gatherOffI32 = gatherOff.ReinterpretCast<int32_t>();
    for (int32_t j = 0; j < 64; ++j) gatherOffI32.SetValue(j, j * 64);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID6);
    for (int32_t off_g = 64; off_g < TILE_H; off_g += 64) {
        AscendC::Adds(gatherOffI32[off_g], gatherOffI32[0], off_g * 64, 64);
    }
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
    int32_t num_active = numActUb.GetValue(0);
    if (num_active > max_slots) num_active = max_slots;
    if (num_active > RAW_W4_MAX_SLOTS) num_active = RAW_W4_MAX_SLOTS;

    if (num_active > 0) {
        int32_t n_al = (num_active + 7) & ~7;
        AscendC::DataCopy(slotEidUb, eidG, n_al);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
    }

    AscendC::DataCopyExtParams cpW{1, static_cast<uint32_t>(top_k * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpSg{1, 2u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);

    int32_t out_par = 0;
    int32_t cur_t = -1;
    float   cur_sg = 0.0f;
    int32_t hit_slot[RAW_W4_MAX_TOPK];
    int32_t hit_m[RAW_W4_MAX_TOPK];
    int32_t hit_eid[RAW_W4_MAX_TOPK];
    float   hit_scale[RAW_W4_MAX_TOPK];
    int32_t n_hits = 0;

    for (int32_t task = task_beg; task < task_end; ++task) {
        int32_t t  = task / n_htiles;
        int32_t h0 = (task % n_htiles) * TILE_H;

        if (t != cur_t) {
            if (cur_t >= 0) {
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
            }
            if (num_active > 0) {
                AscendC::DataCopy(tokMapRow, tokMapG[static_cast<int64_t>(t) * RAW_W4_MAP_STRIDE], RAW_W4_MAP_STRIDE);
                AscendC::DataCopyPad(topkWRow, topkWG[static_cast<int64_t>(t) * top_k], cpW, padF32);
            }
            if (use_sh) {
                AscendC::DataCopyPad(sgBf16, sgG[t], cpSg, padBf16);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);
            if (use_sh) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
                AscendC::Cast(sgFp32, sgBf16, AscendC::RoundMode::CAST_NONE, 16);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
                cur_sg = sgFp32.GetValue(0);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);

            n_hits = 0;
            if (num_active > 0) {
                float hit_w[RAW_W4_MAX_TOPK];
                for (int32_t k = 0; k < top_k; ++k) {
                    int32_t packed = tokMapRow.GetValue(k);
                    if (packed < 0) continue;
                    int32_t slot = packed >> 4;
                    int32_t m = packed & 7;
                    hit_slot[n_hits] = slot;
                    hit_m[n_hits] = m;
                    hit_eid[n_hits] = slotEidUb.GetValue(slot);
                    hit_w[n_hits] = topkWRow.GetValue(k);
                    AscendC::DataCopy(a2ScHits[n_hits * 8], a2ScG[static_cast<int64_t>(slot) * 8], 8);
                    n_hits += 1;
                }
                if (n_hits > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID6);
                    for (int32_t j = 0; j < n_hits; ++j) {
                        hit_scale[j] = hit_w[j] * a2ScHits.GetValue(j * 8 + hit_m[j]);
                    }
                }
            }
            cur_t = t;
        }

        if (use_sh) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            AscendC::DataCopy(shBf16_0, shG[static_cast<int64_t>(t) * H + h0], TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        }
        if (n_hits > 0) {
            int64_t c2_off0 = (static_cast<int64_t>(hit_slot[0]) * H + h0) * 16;
            int64_t w2_base0 = static_cast<int64_t>(hit_eid[0]) * scale_planes * H;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(c2Tile0, c2G[c2_off0], TILE_H * 16);
            AscendC::DataCopy(w2ScTile0, w2ScG[w2_base0 + h0], TILE_H);
            if (scale_planes == 2) {
                AscendC::DataCopy(w2BiasTile0, w2ScG[w2_base0 + H + h0], TILE_H);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }

        if (use_sh) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            AscendC::Cast(accFp32, shBf16_0, AscendC::RoundMode::CAST_NONE, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(accFp32, accFp32, cur_sg, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Duplicate(accFp32, 0.0f, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (int32_t j = 0; j < n_hits; ++j) {
            const bool is0 = ((j & 1) == 0);
            auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
            auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
            auto& c2_c  = is0 ? c2Tile0 : c2Tile1;
            auto& w2_c  = is0 ? w2ScTile0 : w2ScTile1;
            auto& wb_c  = is0 ? w2BiasTile0 : w2BiasTile1;
            auto& c2_n  = is0 ? c2Tile1 : c2Tile0;
            auto& w2_n  = is0 ? w2ScTile1 : w2ScTile0;
            auto& wb_n  = is0 ? w2BiasTile1 : w2BiasTile0;

            if (j + 1 < n_hits) {
                int64_t c2_off_n = (static_cast<int64_t>(hit_slot[j + 1]) * H + h0) * 16;
                int64_t w2_base_n = static_cast<int64_t>(hit_eid[j + 1]) * scale_planes * H;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                AscendC::DataCopy(c2_n, c2G[c2_off_n], TILE_H * 16);
                AscendC::DataCopy(w2_n, w2ScG[w2_base_n + h0], TILE_H);
                if (scale_planes == 2) {
                    AscendC::DataCopy(wb_n, w2ScG[w2_base_n + H + h0], TILE_H);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
            AscendC::Gather(rowI32Hi, c2_c, gatherOff, static_cast<uint32_t>(hit_m[j] * 4), TILE_H);
            AscendC::Gather(rowI32Lo, c2_c, gatherOff, static_cast<uint32_t>((hit_m[j] + 8) * 4), TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(rowI32Hi, rowI32Hi, static_cast<int32_t>(16), TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(rowI32Hi, rowI32Hi, rowI32Lo, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(rowFp32, rowI32Hi, AscendC::RoundMode::CAST_NONE, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(rowFp32, rowFp32, w2_c, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            if (scale_planes == 2) {
                AscendC::Add(rowFp32, rowFp32, wb_c, TILE_H);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
            AscendC::Axpy(accFp32, rowFp32, hit_scale[j], TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
        }

        auto ev_o = (out_par == 0) ? EVENT_ID2 : EVENT_ID3;
        auto& out_b = (out_par == 0) ? outBf16_0 : outBf16_1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_o);
        AscendC::Cast(out_b, accFp32, AscendC::RoundMode::CAST_RINT, TILE_H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_o);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_o);
        AscendC::DataCopy(outG[static_cast<int64_t>(t) * H + h0], out_b, TILE_H);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_o);
        out_par ^= 1;
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
#else
    (void)num_act_gm; (void)slot_eid_gm; (void)a2_sc_gm; (void)tok_map_gm;
    (void)topk_w_gm; (void)w2_sc_gm; (void)c2_i32_gm; (void)shared_partial_gm;
    (void)shared_gate_gm; (void)out_gm; (void)T; (void)H; (void)top_k;
    (void)max_slots; (void)scale_planes; (void)has_shared;
#endif
}
