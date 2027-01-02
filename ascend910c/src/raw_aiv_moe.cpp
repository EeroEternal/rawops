// Pure AIV-only (KERNEL_TYPE_AIV_ONLY) Zero-SyncAll MoE Kernels for Ascend 910C (Ascend910_9392)
// Eliminates all 10-11 cross-core SyncAll barriers and MIX scheduling tax from W8A8 MoE:
//   1. raw_910c_aiv_moe_route_quant_zz        : Single-pass UB->stack hit filter (10x fewer Pass-2 iters,
//                                               zero int div) + fused per-slot INT8 quant & ZZ pack
//   2. raw_910c_aiv_moe_swiglu_quant_zz       : Single-pass 16-row UB dequant + unclamped SwiGLU + INT8 quant & ZZ pack
//   3. raw_910c_aiv_moe_dequant_reduce_shared : Adaptive TILE_H=256 (T<16) / TILE_H=512 (T>=16) direct c2_i32
//                                               dequant + weighted reduce + overlapped shared_partial * shared_gate

#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_MOE_MAX_T      = 128;
constexpr int32_t RAW_MOE_MAX_E_LOC  = 128;
constexpr int32_t RAW_MOE_MAX_TOPK   = 16;
constexpr int32_t RAW_MOE_MAX_SLOTS  = 256;
constexpr int32_t RAW_MOE_MAP_STRIDE = 16;
constexpr int32_t RAW_MOE_MAX_HITS   = 1024;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_moe_ub_alloc(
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

// ============================================================================
// Kernel 1 (AIV_ONLY, 0 SyncAll): Single-pass UB hit filter + fused INT8 quant & ZZ pack
// Supports: 1 <= T <= 128, 1 <= top_k <= 16, 1 <= E_loc <= 128, H % 32 == 0, H <= 4096
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_aiv_moe_route_quant_zz(
    GM_ADDR x_gm,
    GM_ADDR topk_ids_gm,
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR tok_map_gm,
    GM_ADDR a13_zz_gm,
    int32_t T,
    int32_t H,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t v_id = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t v_num = static_cast<int32_t>(AscendC::GetBlockNum());
    if (T <= 0 || T > RAW_MOE_MAX_T || E_loc <= 0 || E_loc > RAW_MOE_MAX_E_LOC ||
        top_k <= 0 || top_k > RAW_MOE_MAX_TOPK || T * top_k > RAW_MOE_MAX_HITS) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    // Phase A: Every AIV core loads topk_ids [T * top_k] once and filters local hits into stack
    uint32_t off = 0;
    int32_t n_ids = T * top_k;
    int32_t n_ids_al = (n_ids + 7) & ~7;
    auto idsUb = raw_moe_ub_alloc<int32_t>(ub, n_ids_al, off);

    AscendC::GlobalTensor<int32_t> idsG;
    idsG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(topk_ids_gm));
    AscendC::DataCopyExtParams cpIds{1, static_cast<uint32_t>(n_ids * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
    AscendC::DataCopyPad(idsUb, idsG, cpIds, padI32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    uint16_t e_cnt[RAW_MOE_MAX_E_LOC];
    int16_t e_slot_base[RAW_MOE_MAX_E_LOC];
    uint16_t e_cur[RAW_MOE_MAX_E_LOC];
    for (int32_t le = 0; le < E_loc; ++le) {
        e_cnt[le] = 0;
        e_slot_base[le] = -1;
        e_cur[le] = 0;
    }

    // Single UB read pass: keep ONLY local hits (~12.5% on EP=8!) in L1-cached stack arrays
    uint16_t hit_tk[RAW_MOE_MAX_HITS];
    uint8_t hit_le[RAW_MOE_MAX_HITS];
    int32_t n_hits = 0;
    const uint32_t u_eloc = static_cast<uint32_t>(E_loc);
    int32_t idx = 0;
    for (int32_t t = 0; t < T; ++t) {
        uint16_t t_hi = static_cast<uint16_t>(t << 4);
        for (int32_t k = 0; k < top_k; ++k, ++idx) {
            int32_t le = idsUb.GetValue(idx) - e_lo;
            if (static_cast<uint32_t>(le) < u_eloc) {
                e_cnt[le] = static_cast<uint16_t>(e_cnt[le] + 1);
                if (n_hits < RAW_MOE_MAX_HITS) {
                    hit_tk[n_hits] = static_cast<uint16_t>(t_hi | k);
                    hit_le[n_hits] = static_cast<uint8_t>(le);
                    n_hits += 1;
                }
            }
        }
    }

    int32_t cap_slots = max_slots;
    if (cap_slots > RAW_MOE_MAX_SLOTS) cap_slots = RAW_MOE_MAX_SLOTS;

    int32_t num_slots = 0;
    int32_t num_groups = 0;

    auto numActUb  = raw_moe_ub_alloc<int32_t>(ub, 8, off);
    auto slotEidUb = raw_moe_ub_alloc<int32_t>(ub, RAW_MOE_MAX_SLOTS, off);
    auto grpDescUb = raw_moe_ub_alloc<int32_t>(ub, RAW_MOE_MAX_SLOTS, off);
    auto slotCntUb = raw_moe_ub_alloc<int32_t>(ub, RAW_MOE_MAX_SLOTS, off);

    if (n_hits > 0) {
        for (int32_t le = 0; le < E_loc; ++le) {
            int32_t cnt = static_cast<int32_t>(e_cnt[le]);
            if (cnt <= 0) continue;
            int32_t n_sl = (cnt + 15) >> 4;
            if (num_slots + n_sl > cap_slots) {
                n_sl = cap_slots - num_slots;
            }
            if (n_sl <= 0) continue;
            e_slot_base[le] = static_cast<int16_t>(num_slots);
            if (v_id == 0) {
                for (int32_t s = 0; s < n_sl; ++s) {
                    int32_t rem_tok = cnt - s * 16;
                    if (rem_tok > 16) rem_tok = 16;
                    slotEidUb.SetValue(num_slots + s, le);
                    slotCntUb.SetValue(num_slots + s, rem_tok);
                }
                int32_t rem_sl = n_sl;
                int32_t sb = num_slots;
                while (rem_sl > 0 && num_groups < RAW_MOE_MAX_SLOTS) {
                    int32_t take = (rem_sl > 4) ? 4 : rem_sl;
                    grpDescUb.SetValue(num_groups, (le << 16) | (sb << 4) | take);
                    num_groups += 1;
                    sb += take;
                    rem_sl -= take;
                }
            }
            num_slots += n_sl;
        }
    }

    // Collect this core's assigned slots (division-free!).
    // When num_slots < v_num (all decode c1..c32), dedicate v_id==0 exclusively to metadata MTE3
    // writes and assign slot s -> core (s + 1) so worker cores NEVER stall behind v_id==0!
    constexpr int32_t MAX_MY_SLOTS = 8;
    int32_t n_my_slots = 0;
    int16_t my_slot_ids[MAX_MY_SLOTS];
    uint8_t my_slot_cnt[MAX_MY_SLOTS];
    int16_t my_slot_toks[MAX_MY_SLOTS][16];
    const bool dedicate_meta_core = (num_slots > 0 && num_slots < v_num);
    if (dedicate_meta_core) {
        if (v_id >= 1 && v_id <= num_slots) {
            my_slot_ids[0] = static_cast<int16_t>(v_id - 1);
            my_slot_cnt[0] = 0;
            n_my_slots = 1;
        }
    } else {
        for (int32_t slot = v_id; slot < num_slots && n_my_slots < MAX_MY_SLOTS; slot += v_num) {
            my_slot_ids[n_my_slots] = static_cast<int16_t>(slot);
            my_slot_cnt[n_my_slots] = 0;
            n_my_slots += 1;
        }
    }

    auto tokMapUb = raw_moe_ub_alloc<int32_t>(ub, T * RAW_MOE_MAP_STRIDE, off);
    if (v_id == 0) {
        AscendC::Duplicate(tokMapUb, static_cast<int32_t>(-1), T * RAW_MOE_MAP_STRIDE);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    }

    // Pass 2 ONLY iterates over the n_hits local entries (zero UB reads, zero integer division!)
    if (num_slots > 0 && (v_id == 0 || n_my_slots > 0)) {
        const bool single_wave = (n_my_slots <= 1);
        const int32_t my_s0 = (n_my_slots > 0) ? static_cast<int32_t>(my_slot_ids[0]) : -1;
        for (int32_t h = 0; h < n_hits; ++h) {
            int32_t le = static_cast<int32_t>(hit_le[h]);
            int32_t sb = static_cast<int32_t>(e_slot_base[le]);
            if (sb < 0) continue;
            int32_t pos = static_cast<int32_t>(e_cur[le]);
            int32_t slot = sb + (pos >> 4);
            if (slot >= cap_slots) continue;
            int32_t m = pos & 15;
            e_cur[le] = static_cast<uint16_t>(pos + 1);
            int32_t tk = static_cast<int32_t>(hit_tk[h]);
            if (v_id == 0) {
                tokMapUb.SetValue(tk, (slot << 4) | m);
            }
            if (single_wave) {
                if (slot == my_s0) {
                    my_slot_toks[0][m] = static_cast<int16_t>(tk >> 4);
                    if (m + 1 > static_cast<int32_t>(my_slot_cnt[0])) {
                        my_slot_cnt[0] = static_cast<uint8_t>(m + 1);
                    }
                }
            } else {
                for (int32_t li = 0; li < n_my_slots; ++li) {
                    if (slot == static_cast<int32_t>(my_slot_ids[li])) {
                        my_slot_toks[li][m] = static_cast<int16_t>(tk >> 4);
                        if (m + 1 > static_cast<int32_t>(my_slot_cnt[li])) {
                            my_slot_cnt[li] = static_cast<uint8_t>(m + 1);
                        }
                        break;
                    }
                }
            }
        }
    }

    if (v_id == 0) {
        numActUb.SetValue(0, num_slots);
        numActUb.SetValue(1, num_groups);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        AscendC::GlobalTensor<int32_t> numActG, slotEidG, slotCntG, tokMapG;
        numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
        slotEidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
        slotCntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
        tokMapG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tok_map_gm));

        AscendC::DataCopy(numActG, numActUb, 8);
        AscendC::DataCopy(tokMapG, tokMapUb, T * RAW_MOE_MAP_STRIDE);
        if (num_slots > 0) {
            int32_t n_al = (num_slots + 7) & ~7;
            int32_t g_al = (num_groups + 7) & ~7;
            AscendC::DataCopy(slotEidG, slotEidUb, n_al);
            AscendC::DataCopy(slotEidG[max_slots], grpDescUb, g_al);
            AscendC::DataCopy(slotCntG, slotCntUb, n_al);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }

    if (n_my_slots == 0) {
        return;
    }

    if (v_id == 0) {
        AscendC::PipeBarrier<PIPE_ALL>();
    } else {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }

    // Phase B: Reclaim entire UB for fused per-slot BF16 -> INT8 quant + ZZ pack (0 SyncAll!)
    uint32_t qoff = 0;
    auto xBf16_0  = raw_moe_ub_alloc<bfloat16_t>(ub, H, qoff);
    auto xBf16_1  = raw_moe_ub_alloc<bfloat16_t>(ub, H, qoff);
    auto xFp32    = raw_moe_ub_alloc<float>(ub, H, qoff);
    auto absFp32  = raw_moe_ub_alloc<float>(ub, H, qoff);
    auto workFp32 = raw_moe_ub_alloc<float>(ub, H, qoff);
    auto qHalf    = raw_moe_ub_alloc<half>(ub, H, qoff);
    auto maxBuf   = raw_moe_ub_alloc<float>(ub, 8, qoff);
    auto xscOut0  = raw_moe_ub_alloc<float>(ub, 16, qoff);
    auto xscOut1  = raw_moe_ub_alloc<float>(ub, 16, qoff);
    auto qRow0    = raw_moe_ub_alloc<int8_t>(ub, H, qoff);
    auto qRow1    = raw_moe_ub_alloc<int8_t>(ub, H, qoff);

    const bool can_zz_ub = (H <= 2560) && ((H & 255) == 0);
    auto zzSlot = can_zz_ub
        ? raw_moe_ub_alloc<int8_t>(ub, 16 * H, qoff)
        : raw_moe_ub_alloc<int8_t>(ub, 32, qoff);

    AscendC::GlobalTensor<bfloat16_t> xG;
    AscendC::GlobalTensor<int8_t> aZzG;
    AscendC::GlobalTensor<float> slotXscG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x_gm));
    aZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a13_zz_gm));
    slotXscG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));

    int32_t k_blocks = H / 32;
    AscendC::DataCopyParams sc_p;
    sc_p.blockCount = static_cast<uint16_t>(k_blocks);
    sc_p.blockLen = 1;
    sc_p.srcStride = 0;
    sc_p.dstStride = 15;

    const uint8_t rep_8blk = static_cast<uint8_t>(k_blocks / 8);
    auto zzU16 = zzSlot.ReinterpretCast<uint16_t>();

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);

    int32_t xsc_par = 0;
    for (int32_t si = 0; si < n_my_slots; ++si) {
        int32_t slot = static_cast<int32_t>(my_slot_ids[si]);
        int32_t cnt = static_cast<int32_t>(my_slot_cnt[si]);
        if (cnt <= 0) continue;

        int64_t dst_slot_base = static_cast<int64_t>(slot) * 16 * H;
        const bool use_burst = can_zz_ub && (cnt >= 4);

        auto ev_xsc = (xsc_par == 0) ? EVENT_ID2 : EVENT_ID3;
        auto& xscOut = (xsc_par == 0) ? xscOut0 : xscOut1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(ev_xsc);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::DataCopy(
            xBf16_0,
            xG[static_cast<int64_t>(my_slot_toks[si][0]) * H],
            H);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t m = 0; m < cnt; ++m) {
            const bool is0 = ((m & 1) == 0);
            auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
            auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
            auto& xIn = is0 ? xBf16_0 : xBf16_1;
            auto& xNxt = is0 ? xBf16_1 : xBf16_0;
            auto& qOut = is0 ? qRow0 : qRow1;

            if (m + 1 < cnt) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                AscendC::DataCopy(
                    xNxt,
                    xG[static_cast<int64_t>(my_slot_toks[si][m + 1]) * H],
                    H);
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
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            xscOut.SetValue(m, sc);

            AscendC::Muls(xFp32, xFp32, inv_sc, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(xFp32, xFp32, 127.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(xFp32, xFp32, -127.0f, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qHalf, xFp32, AscendC::RoundMode::CAST_RINT, H);
            AscendC::PipeBarrier<PIPE_V>();

            if (use_burst) {
                AscendC::Cast(qRow0, qHalf, AscendC::RoundMode::CAST_RINT, H);
                AscendC::PipeBarrier<PIPE_V>();
                auto qU16 = qRow0.ReinterpretCast<uint16_t>();
                AscendC::Copy(
                    zzU16[m * 16],
                    qU16,
                    uint64_t{128},
                    rep_8blk,
                    AscendC::CopyRepeatParams{16, 1, 128, 8});
                AscendC::PipeBarrier<PIPE_V>();
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_c);
                AscendC::Cast(qOut, qHalf, AscendC::RoundMode::CAST_RINT, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_c);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_c);
                AscendC::DataCopy(
                    aZzG[dst_slot_base + static_cast<int64_t>(m) * 32],
                    qOut,
                    sc_p);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_c);
            }
        }

        if (use_burst) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            AscendC::DataCopy(aZzG[dst_slot_base], zzSlot, 16 * H);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev_xsc);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev_xsc);
        AscendC::DataCopy(slotXscG[static_cast<int64_t>(slot) * 16], xscOut, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(ev_xsc);
        xsc_par ^= 1;
    }

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
}

// ============================================================================
// Kernel 3 (AIV_ONLY, 0 SyncAll): Single-pass Dequant + Unclamped SwiGLU + INT8 Quant & a2_zz
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_aiv_moe_swiglu_quant_zz(
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR slot_cnt_gm,
    GM_ADDR slot_xsc_gm,
    GM_ADDR w13_sc_gm,
    GM_ADDR c13_i32_gm,
    GM_ADDR a2_zz_gm,
    GM_ADDR a2_sc_gm,
    int32_t I)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    int32_t v_id = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t v_num = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    auto numActUb = raw_moe_ub_alloc<int32_t>(ub, 8, off);
    AscendC::GlobalTensor<int32_t> numActG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    AscendC::DataCopy(numActUb, numActG, 8);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t num_active = numActUb.GetValue(0);
    if (num_active <= 0 || v_id >= num_active) {
        return;
    }
    if (num_active > RAW_MOE_MAX_SLOTS) num_active = RAW_MOE_MAX_SLOTS;

    constexpr int32_t TILE_N = 128;
    const int32_t rows_per_pass = (I > 512) ? 8 : 16;
    int32_t n_al = (num_active + 7) & ~7;
    auto slotEidBuf = raw_moe_ub_alloc<int32_t>(ub, n_al, off);
    auto slotCntBuf = raw_moe_ub_alloc<int32_t>(ub, n_al, off);
    auto xScBuf     = raw_moe_ub_alloc<float>(ub, 16, off);
    auto gatherOff  = raw_moe_ub_alloc<uint32_t>(ub, TILE_N, off);
    auto cTileG0    = raw_moe_ub_alloc<int32_t>(ub, TILE_N * 16, off);
    auto cTileU0    = raw_moe_ub_alloc<int32_t>(ub, TILE_N * 16, off);
    auto cTileG1    = raw_moe_ub_alloc<int32_t>(ub, TILE_N * 16, off);
    auto cTileU1    = raw_moe_ub_alloc<int32_t>(ub, TILE_N * 16, off);
    auto w13Sc      = raw_moe_ub_alloc<float>(ub, 2 * I, off);
    auto actI32     = raw_moe_ub_alloc<int32_t>(ub, 2 * rows_per_pass * I, off);
    auto gF         = raw_moe_ub_alloc<float>(ub, I, off);
    auto uF         = raw_moe_ub_alloc<float>(ub, I, off);
    auto tF         = raw_moe_ub_alloc<float>(ub, I, off);
    auto qHalf      = raw_moe_ub_alloc<half>(ub, I, off);
    auto qI8        = raw_moe_ub_alloc<int8_t>(ub, I, off);
    auto maxBuf     = raw_moe_ub_alloc<float>(ub, 8, off);
    auto scOutBuf0  = raw_moe_ub_alloc<float>(ub, 16, off);
    auto scOutBuf1  = raw_moe_ub_alloc<float>(ub, 16, off);
    auto a2ZzSlot0  = raw_moe_ub_alloc<int8_t>(ub, 16 * I, off);
    auto a2ZzSlot1  = raw_moe_ub_alloc<int8_t>(ub, 16 * I, off);

    for (int32_t j = 0; j < TILE_N; ++j) {
        gatherOff.SetValue(j, static_cast<uint32_t>(j * 16 * 4));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID3);

    AscendC::GlobalTensor<int32_t> c13G, eidG, cntG;
    AscendC::GlobalTensor<float> w13ScG, xScG, a2ScG;
    AscendC::GlobalTensor<int8_t> a2ZzG;
    c13G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c13_i32_gm));
    w13ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w13_sc_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    cntG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_cnt_gm));
    xScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(slot_xsc_gm));
    a2ZzG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a2_zz_gm));
    a2ScG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2_sc_gm));

    AscendC::DataCopy(slotEidBuf, eidG, n_al);
    AscendC::DataCopy(slotCntBuf, cntG, n_al);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    int32_t k_blocks = I / 32;
    AscendC::DataCopyParams sc_p;
    sc_p.blockCount = static_cast<uint16_t>(k_blocks);
    sc_p.blockLen = 1;
    sc_p.srcStride = 0;
    sc_p.dstStride = 15;

    auto qI8U16 = qI8.ReinterpretCast<uint16_t>();
    auto a2ZzU16_0 = a2ZzSlot0.ReinterpretCast<uint16_t>();
    auto a2ZzU16_1 = a2ZzSlot1.ReinterpretCast<uint16_t>();
    const uint8_t rep_4blk = static_cast<uint8_t>(k_blocks / 4);
    const int32_t n_tiles_i = I / TILE_N;

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
    int32_t out_par = 0;

    for (int32_t slot = v_id; slot < num_active; slot += v_num) {
        int32_t eid = slotEidBuf.GetValue(slot);
        int32_t cnt = slotCntBuf.GetValue(slot);
        int64_t c_slot_base = static_cast<int64_t>(slot) * (2 * I) * 16;
        int64_t a2_slot_base = static_cast<int64_t>(slot) * 16 * I;

        AscendC::DataCopy(xScBuf, xScG[static_cast<int64_t>(slot) * 16], 16);
        AscendC::DataCopy(w13Sc, w13ScG[static_cast<int64_t>(eid) * 2 * I], 2 * I);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        auto ev_out = (out_par == 0) ? EVENT_ID4 : EVENT_ID5;
        auto& scOutBuf = (out_par == 0) ? scOutBuf0 : scOutBuf1;
        auto& a2ZzSlot = (out_par == 0) ? a2ZzSlot0 : a2ZzSlot1;
        auto& a2ZzU16 = (out_par == 0) ? a2ZzU16_0 : a2ZzU16_1;
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(ev_out);
        if (cnt >= 4) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_out);
        }

        bool waited_meta = false;
        for (int32_t m0 = 0; m0 < cnt; m0 += rows_per_pass) {
            int32_t cur_m = cnt - m0;
            if (cur_m > rows_per_pass) cur_m = rows_per_pass;

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::DataCopy(cTileG0, c13G[c_slot_base], TILE_N * 16);
            AscendC::DataCopy(cTileU0, c13G[c_slot_base + static_cast<int64_t>(I) * 16], TILE_N * 16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

            for (int32_t ti = 0; ti < n_tiles_i; ++ti) {
                int32_t i0 = ti * TILE_N;
                const bool is0 = ((ti & 1) == 0);
                auto ev_c = is0 ? EVENT_ID2 : EVENT_ID3;
                auto ev_n = is0 ? EVENT_ID3 : EVENT_ID2;
                auto& cG_cur = is0 ? cTileG0 : cTileG1;
                auto& cU_cur = is0 ? cTileU0 : cTileU1;
                auto& cG_nxt = is0 ? cTileG1 : cTileG0;
                auto& cU_nxt = is0 ? cTileU1 : cTileU0;

                if (ti + 1 < n_tiles_i) {
                    int32_t i_nxt = (ti + 1) * TILE_N;
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                    AscendC::DataCopy(
                        cG_nxt,
                        c13G[c_slot_base + static_cast<int64_t>(i_nxt) * 16],
                        TILE_N * 16);
                    AscendC::DataCopy(
                        cU_nxt,
                        c13G[c_slot_base + static_cast<int64_t>(I + i_nxt) * 16],
                        TILE_N * 16);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
                for (int32_t dm = 0; dm < cur_m; ++dm) {
                    int32_t m = m0 + dm;
                    auto gRow = actI32[(2 * dm) * I];
                    auto uRow = actI32[(2 * dm + 1) * I];
                    AscendC::Gather(
                        gRow[i0], cG_cur, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                    AscendC::Gather(
                        uRow[i0], cU_cur, gatherOff, static_cast<uint32_t>(m * 4), TILE_N);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
            }
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            if (!waited_meta) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                waited_meta = true;
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t dm = 0; dm < cur_m; ++dm) {
                int32_t m = m0 + dm;
                float x_sc = xScBuf.GetValue(m);
                auto gRow = actI32[(2 * dm) * I];
                auto uRow = actI32[(2 * dm + 1) * I];
                AscendC::Cast(gF, gRow, AscendC::RoundMode::CAST_NONE, I);
                AscendC::Cast(uF, uRow, AscendC::RoundMode::CAST_NONE, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gF, gF, w13Sc[0], I);
                AscendC::Mul(uF, uF, w13Sc[I], I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(gF, gF, x_sc, I);
                AscendC::Muls(uF, uF, x_sc, I);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Muls(tF, gF, -1.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(tF, tF, 80.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tF, tF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tF, tF, 1.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(tF, tF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gF, gF, tF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(gF, gF, uF, I);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Abs(tF, gF, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax<float>(maxBuf, tF, uF, I, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

                float amax = maxBuf.GetValue(0);
                if (amax < 1.0e-8f) amax = 1.0e-8f;
                float sc = amax / 127.0f;
                float inv_sc = 127.0f / amax;
                scOutBuf.SetValue(m, sc);

                AscendC::Muls(gF, gF, inv_sc, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(gF, gF, 127.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(gF, gF, -127.0f, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qHalf, gF, AscendC::RoundMode::CAST_RINT, I);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qI8, qHalf, AscendC::RoundMode::CAST_RINT, I);
                if (cnt >= 4) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Copy(
                        a2ZzU16[m * 16],
                        qI8U16,
                        uint64_t{64},
                        rep_4blk,
                        AscendC::CopyRepeatParams{16, 1, 64, 4});
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(
                        a2ZzG[a2_slot_base + static_cast<int64_t>(m) * 32], qI8, sc_p);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        if (cnt >= 4) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_out);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_out);
            AscendC::DataCopy(a2ZzG[a2_slot_base], a2ZzSlot, 16 * I);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_out);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev_out);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev_out);
        AscendC::DataCopy(a2ScG[static_cast<int64_t>(slot) * 16], scOutBuf, 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(ev_out);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        out_par ^= 1;
    }

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID4);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID5);
}

// ============================================================================
// Kernel 5 (AIV_ONLY, 0 SyncAll): Adaptive TILE_H (256 for T<16, 512 for T>=16)
// Direct c2_i32 Dequant + Weighted Sum + Shared Expert Add
// ============================================================================
template <int32_t TILE_H>
__aicore__ inline void run_raw_moe_dequant_reduce(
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
    int32_t has_shared)
{
    int32_t n_htiles = H / TILE_H;
    int32_t total_tasks = T * n_htiles;
    int32_t v_id = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t v_num = static_cast<int32_t>(AscendC::GetBlockNum());
    if (v_id >= total_tasks || T <= 0 || T > RAW_MOE_MAX_T) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);

    uint32_t off = 0;
    auto numActUb  = raw_moe_ub_alloc<int32_t>(ub, 8, off);
    auto tokMapAll = raw_moe_ub_alloc<int32_t>(ub, T * RAW_MOE_MAP_STRIDE, off);
    int32_t tw_al  = (T * top_k + 7) & ~7;
    auto topkWAll  = raw_moe_ub_alloc<float>(ub, tw_al, off);
    int32_t sg_al  = (T + 15) & ~15;
    auto sgBf16    = raw_moe_ub_alloc<bfloat16_t>(ub, sg_al, off);
    auto sgFp32    = raw_moe_ub_alloc<float>(ub, sg_al, off);
    auto slotEidUb = raw_moe_ub_alloc<int32_t>(ub, RAW_MOE_MAX_SLOTS, off);
    auto a2ScAll   = raw_moe_ub_alloc<float>(ub, RAW_MOE_MAX_SLOTS * 16, off);
    auto gatherOff = raw_moe_ub_alloc<uint32_t>(ub, TILE_H, off);
    auto c2Tile0   = raw_moe_ub_alloc<int32_t>(ub, TILE_H * 16, off);
    auto c2Tile1   = raw_moe_ub_alloc<int32_t>(ub, TILE_H * 16, off);
    auto w2ScTile0 = raw_moe_ub_alloc<float>(ub, TILE_H, off);
    auto w2ScTile1 = raw_moe_ub_alloc<float>(ub, TILE_H, off);
    auto rowI32    = raw_moe_ub_alloc<int32_t>(ub, TILE_H, off);
    auto rowFp32   = raw_moe_ub_alloc<float>(ub, TILE_H, off);
    auto accFp32   = raw_moe_ub_alloc<float>(ub, TILE_H, off);
    auto shBf16_0  = raw_moe_ub_alloc<bfloat16_t>(ub, TILE_H, off);
    auto shBf16_1  = raw_moe_ub_alloc<bfloat16_t>(ub, TILE_H, off);
    auto outBf16_0 = raw_moe_ub_alloc<bfloat16_t>(ub, TILE_H, off);
    auto outBf16_1 = raw_moe_ub_alloc<bfloat16_t>(ub, TILE_H, off);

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

    int32_t preload_slots = (T <= 1) ? 8 : ((T * 3 < 16) ? 16 : (T * 3));
    if (preload_slots > 64) preload_slots = 64;
    if (preload_slots > T * top_k) preload_slots = T * top_k;
    if (preload_slots > RAW_MOE_MAX_SLOTS) preload_slots = RAW_MOE_MAX_SLOTS;
    int32_t preload_n_al = (preload_slots + 7) & ~7;

    // Issue ALL metadata loads (including slotEidUb & a2ScAll) in a SINGLE MTE2 batch
    // (eliminates the second serial HBM latency round-trip on all 48 layers!).
    AscendC::DataCopy(numActUb, numActG, 8);
    AscendC::DataCopy(tokMapAll, tokMapG, T * RAW_MOE_MAP_STRIDE);
    AscendC::DataCopy(slotEidUb, eidG, preload_n_al);
    AscendC::DataCopy(a2ScAll, a2ScG, preload_slots * 16);
    AscendC::DataCopyExtParams cpW{1, static_cast<uint32_t>(T * top_k * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPad(topkWAll, topkWG, cpW, padF32);
    if (use_sh) {
        AscendC::DataCopyExtParams cpSg{1, static_cast<uint32_t>(T * 2), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
        AscendC::DataCopyPad(sgBf16, sgG, cpSg, padBf16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);

    // 8x fewer scalar UB stores for gatherOff: init first 64 entries on S-pipe,
    // then generate remaining chunks via V-pipe Adds (overlapped with MTE2 metadata loads!).
    auto gatherOffI32 = gatherOff.ReinterpretCast<int32_t>();
    constexpr int32_t G_SEED = (TILE_H < 64) ? TILE_H : 64;
    for (int32_t j = 0; j < G_SEED; ++j) {
        gatherOffI32.SetValue(j, j * 64);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID6);
    for (int32_t off_g = G_SEED; off_g < TILE_H; off_g += G_SEED) {
        AscendC::Adds(gatherOffI32[off_g], gatherOffI32[0], off_g * 64, G_SEED);
    }
    AscendC::PipeBarrier<PIPE_V>();

    if (use_sh) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::Cast(sgFp32, sgBf16, AscendC::RoundMode::CAST_NONE, sg_al);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID5);
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID5);

    int32_t num_active = numActUb.GetValue(0);
    if (num_active > RAW_MOE_MAX_SLOTS) num_active = RAW_MOE_MAX_SLOTS;
    if (num_active > preload_slots) {
        int32_t n_al = (num_active + 7) & ~7;
        AscendC::DataCopy(slotEidUb, eidG, n_al);
        AscendC::DataCopy(a2ScAll, a2ScG, num_active * 16);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID4);
    }

    // Fast double-buffered shared-only path when 0 local experts hit!
    if (num_active == 0) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        int32_t step = 0;
        if (use_sh) {
            int32_t t0 = v_id / n_htiles;
            int32_t h0_0 = (v_id % n_htiles) * TILE_H;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(shBf16_0, shG[static_cast<int64_t>(t0) * H + h0_0], TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            AscendC::Duplicate(accFp32, 0.0f, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outBf16_0, accFp32, AscendC::RoundMode::CAST_RINT, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        }
        for (int32_t task = v_id; task < total_tasks; task += v_num, ++step) {
            int32_t t = task / n_htiles;
            int32_t h0 = (task % n_htiles) * TILE_H;
            if (!use_sh) {
                AscendC::DataCopy(outG[static_cast<int64_t>(t) * H + h0], outBf16_0, TILE_H);
                continue;
            }
            const bool is0 = ((step & 1) == 0);
            auto ev_i = is0 ? EVENT_ID0 : EVENT_ID1;
            auto ev_in = is0 ? EVENT_ID1 : EVENT_ID0;
            auto ev_o = is0 ? EVENT_ID2 : EVENT_ID3;
            auto& sh_c = is0 ? shBf16_0 : shBf16_1;
            auto& sh_n = is0 ? shBf16_1 : shBf16_0;
            auto& out_b = is0 ? outBf16_0 : outBf16_1;
            if (task + v_num < total_tasks) {
                int32_t tn = (task + v_num) / n_htiles;
                int32_t hn = ((task + v_num) % n_htiles) * TILE_H;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_in);
                AscendC::DataCopy(sh_n, shG[static_cast<int64_t>(tn) * H + hn], TILE_H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_in);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_i);
            AscendC::Cast(accFp32, sh_c, AscendC::RoundMode::CAST_NONE, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_i);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(accFp32, accFp32, sgFp32.GetValue(t), TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_o);
            AscendC::Cast(out_b, accFp32, AscendC::RoundMode::CAST_RINT, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_o);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_o);
            AscendC::DataCopy(outG[static_cast<int64_t>(t) * H + h0], out_b, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_o);
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        return;
    }

    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
    int32_t out_par = 0;

    for (int32_t task = v_id; task < total_tasks; task += v_num) {
        int32_t t = task / n_htiles;
        int32_t h0 = (task % n_htiles) * TILE_H;

        int32_t hit_slot[RAW_MOE_MAX_TOPK];
        int32_t hit_m[RAW_MOE_MAX_TOPK];
        int32_t hit_eid[RAW_MOE_MAX_TOPK];
        float hit_scale[RAW_MOE_MAX_TOPK];
        int32_t n_hits = 0;

        int32_t tm_base = t * RAW_MOE_MAP_STRIDE;
        int32_t w_base = t * top_k;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t packed = tokMapAll.GetValue(tm_base + k);
            if (packed < 0) continue;
            int32_t slot = packed >> 4;
            int32_t m = packed & 15;
            hit_slot[n_hits] = slot;
            hit_m[n_hits] = m;
            hit_eid[n_hits] = slotEidUb.GetValue(slot);
            hit_scale[n_hits] = topkWAll.GetValue(w_base + k) * a2ScAll.GetValue(slot * 16 + m);
            n_hits += 1;
        }

        // Issue shared_partial and hit-0 loads back-to-back so MTE2 overlaps both!
        if (use_sh) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            AscendC::DataCopy(shBf16_0, shG[static_cast<int64_t>(t) * H + h0], TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        }
        if (n_hits > 0) {
            int64_t c2_off0 = (static_cast<int64_t>(hit_slot[0]) * H + h0) * 16;
            int64_t w2_off0 = static_cast<int64_t>(hit_eid[0]) * H + h0;
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(c2Tile0, c2G[c2_off0], TILE_H * 16);
            AscendC::DataCopy(w2ScTile0, w2ScG[w2_off0], TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        }

        if (use_sh) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
            AscendC::Cast(accFp32, shBf16_0, AscendC::RoundMode::CAST_NONE, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID4);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(accFp32, accFp32, sgFp32.GetValue(t), TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Duplicate(accFp32, 0.0f, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
        }

        for (int32_t j = 0; j < n_hits; ++j) {
            const bool is0 = ((j & 1) == 0);
            auto ev_c = is0 ? EVENT_ID0 : EVENT_ID1;
            auto ev_n = is0 ? EVENT_ID1 : EVENT_ID0;
            auto& c2_c = is0 ? c2Tile0 : c2Tile1;
            auto& w2_c = is0 ? w2ScTile0 : w2ScTile1;
            auto& c2_n = is0 ? c2Tile1 : c2Tile0;
            auto& w2_n = is0 ? w2ScTile1 : w2ScTile0;

            if (j + 1 < n_hits) {
                int64_t c2_off_n = (static_cast<int64_t>(hit_slot[j + 1]) * H + h0) * 16;
                int64_t w2_off_n = static_cast<int64_t>(hit_eid[j + 1]) * H + h0;
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_n);
                AscendC::DataCopy(c2_n, c2G[c2_off_n], TILE_H * 16);
                AscendC::DataCopy(w2_n, w2ScG[w2_off_n], TILE_H);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_n);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_c);
            AscendC::Gather(
                rowI32, c2_c, gatherOff, static_cast<uint32_t>(hit_m[j] * 4), TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(rowFp32, rowI32, AscendC::RoundMode::CAST_NONE, TILE_H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(rowFp32, rowFp32, w2_c, TILE_H);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_c);
            AscendC::PipeBarrier<PIPE_V>();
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
}

extern "C" __global__ __aicore__ void raw_910c_aiv_moe_dequant_reduce_shared(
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
    int32_t has_shared)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (T >= 8 && (H & 511) == 0) {
        run_raw_moe_dequant_reduce<512>(
            num_act_gm, slot_eid_gm, a2_sc_gm, tok_map_gm, topk_w_gm,
            w2_sc_gm, c2_i32_gm, shared_partial_gm, shared_gate_gm, out_gm,
            T, H, top_k, has_shared);
    } else {
        run_raw_moe_dequant_reduce<256>(
            num_act_gm, slot_eid_gm, a2_sc_gm, tok_map_gm, topk_w_gm,
            w2_sc_gm, c2_i32_gm, shared_partial_gm, shared_gate_gm, out_gm,
            T, H, top_k, has_shared);
    }
}
