// Pure AIV_ONLY Zero-SyncAll Multi-NPU P2P AllReduce + HC Combine + GroupedGemmaRMSNorm
// Works for both world_size > 1 (direct multi-channel HCCS/SIO P2P push/sync + overlapped
// double-buffered all-AIV reduce) and world_size == 1 (pure local HC combine + GroupedGemmaRMSNorm).

#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_P2P_HC_STREAMS      = 4;
constexpr int64_t RAW_P2P_FLAG_SLOT_BYTES = 2048;
constexpr int64_t RAW_P2P_DATA_BASE_OFF   = 8192;
constexpr int64_t RAW_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_p2p_ub_alloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    int32_t elems,
    uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(static_cast<uint32_t>(elems), off);
    uint32_t bytes = static_cast<uint32_t>(elems) * sizeof(T);
    off += (bytes + 31u) & ~31u;
    return t;
}

__aicore__ inline int64_t raw_p2p_load_i64_mte2(
    GM_ADDR addr,
    AscendC::LocalTensor<int64_t>& tmpUb)
{
    AscendC::GlobalTensor<int64_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(addr));
    AscendC::DataCopy(tmpUb, g, 4);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
    int64_t val = tmpUb.GetValue(0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID7);
    return val;
}

}  // namespace

// Phase 1 (world_size * ch AIV cores, ch in {1, 2, 4}, zero SyncAll):
// Multi-channel parallel P2P push local_in -> peer staging slot, per-channel signal & poll,
// and synchronized update of all world_size * 4 epoch slots (zero race across alternating ch!).
extern "C" __global__ __aicore__ void raw_910c_p2p_ar_push_sync(
    GM_ADDR local_in_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    int32_t T,
    int32_t H,
    int32_t rank,
    int32_t world_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (T <= 0 || H <= 0 || world_size <= 1) {
        return;
    }

    int32_t ch = 1;
    if (world_size <= 8) {
        if (nblocks >= world_size * 4) {
            ch = 4;
        } else if (nblocks >= world_size * 2) {
            ch = 2;
        }
    }
    const int32_t active_blocks = world_size * ch;
    if (bid >= active_blocks) {
        return;
    }

    const int32_t peer = (ch == 1) ? bid : (bid % world_size);
    const int32_t c_id = (ch == 1) ? 0 : (bid / world_size);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 176 * 1024);
    auto flagUb = ub.Get<int64_t>()[21504];  // dedicated 4 KB at [168 KB .. 172 KB)

    __gm__ int64_t* ep_base = reinterpret_cast<__gm__ int64_t*>(epoch_gm);
    __gm__ int64_t* my_ep_ptr = ep_base + static_cast<int64_t>(bid) * 16;
    int64_t next_ep = raw_p2p_load_i64_mte2(reinterpret_cast<GM_ADDR>(my_ep_ptr), flagUb) + 1;
    int32_t slot = static_cast<int32_t>(next_ep & 3);
    int64_t data_base = RAW_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * RAW_P2P_DATA_SLOT_BYTES;
    int64_t flag_base = static_cast<int64_t>(slot) * RAW_P2P_FLAG_SLOT_BYTES;
    int32_t num_elems = T * H;
    int64_t elem_bytes = static_cast<int64_t>(num_elems) * 2;

    int32_t slice_beg = 0;
    int32_t slice_len = num_elems;
    if (ch > 1) {
        int32_t total_blk = num_elems >> 4;
        int32_t blk_per = (total_blk + ch - 1) / ch;
        slice_beg = c_id * blk_per * 16;
        int32_t slice_end = (c_id + 1) * blk_per * 16;
        if (slice_end > num_elems) slice_end = num_elems;
        slice_len = (slice_beg < slice_end) ? (slice_end - slice_beg) : 0;
    }

    uint64_t peer_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[peer];
    uint64_t self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];

    if (peer != rank) {
        if (slice_len > 0) {
            auto buf0 = ub.Get<bfloat16_t>()[0];
            auto buf1 = ub.Get<bfloat16_t>()[40960];
            AscendC::GlobalTensor<bfloat16_t> inG, dstG;
            inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
            dstG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                peer_base + data_base + static_cast<int64_t>(rank) * elem_bytes));

            constexpr int32_t ONE_SHOT_MAX = 81920;
            if (slice_len <= ONE_SHOT_MAX) {
                AscendC::DataCopy(buf0, inG[slice_beg], slice_len);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                AscendC::DataCopy(dstG[slice_beg], buf0, slice_len);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                constexpr int32_t CHUNK = 40960;
                AscendC::DataCopy(buf0, inG[slice_beg], CHUNK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                int32_t cur_off = CHUNK, prev_off = 0, prev_n = CHUNK, pslot = 0;
                while (cur_off < slice_len) {
                    int32_t next_n = slice_len - cur_off;
                    if (next_n > CHUNK) next_n = CHUNK;
                    if (pslot == 0) {
                        AscendC::DataCopy(buf1, inG[slice_beg + cur_off], next_n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::DataCopy(dstG[slice_beg + prev_off], buf0, prev_n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    } else {
                        AscendC::DataCopy(buf0, inG[slice_beg + cur_off], next_n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                        AscendC::DataCopy(dstG[slice_beg + prev_off], buf1, prev_n);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    }
                    prev_off = cur_off; prev_n = next_n; cur_off += next_n; pslot ^= 1;
                }
                if (pslot == 0) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(dstG[slice_beg + prev_off], buf0, prev_n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
                    AscendC::DataCopy(dstG[slice_beg + prev_off], buf1, prev_n);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                }
            }
        }

        // Per-channel 64B cacheline-isolated flag slot (8 ranks * 4 ch * 64B = 2048 B)
        const int64_t peer_flag_off = (world_size <= 8)
            ? (static_cast<int64_t>(rank * 4 + c_id) * 64)
            : (static_cast<int64_t>(rank) * 128);
        const int64_t self_flag_off = (world_size <= 8)
            ? (static_cast<int64_t>(peer * 4 + c_id) * 64)
            : (static_cast<int64_t>(peer) * 128);

        AscendC::PipeBarrier<PIPE_MTE3>();
        flagUb.SetValue(0, next_ep);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::GlobalTensor<int64_t> peerFlagG;
        peerFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(
            peer_base + flag_base + peer_flag_off));
        AscendC::DataCopy(peerFlagG, flagUb, 4);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);

        GM_ADDR fq = reinterpret_cast<GM_ADDR>(self_base + flag_base + self_flag_off);
        while (true) {
            if (raw_p2p_load_i64_mte2(fq, flagUb) >= next_ep) break;
        }
    }

    // Keep all world_size*4 epoch slots (for world_size <= 8) strictly in lockstep with zero race
    AscendC::PipeBarrier<PIPE_MTE3>();
    flagUb.SetValue(0, next_ep);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
    const int32_t max_ep_slots = (world_size <= 8) ? (world_size * 4) : world_size;
    for (int32_t s = bid; s < max_ep_slots; s += active_blocks) {
        AscendC::GlobalTensor<int64_t> epG;
        epG.SetGlobalBuffer(ep_base + static_cast<int64_t>(s) * 16);
        AscendC::DataCopy(epG, flagUb, 4);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
}

// Phase 2 (all AIV cores, zero SyncAll): P2P multi-rank reduce + HC combine + GroupedGemmaRMSNorm.
// Overlaps first HC stream h/w prefetch with final peer reduction and double-buffers multi-stream
// HC combine + RMSNorm MTE2/MTE3 across b = b_beg..b_end-1 (0-ULP exact, H <= 4096).
extern "C" __global__ __aicore__ void raw_910c_p2p_ar_reduce_hc_rmsnorm(
    GM_ADDR local_in_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR hyper_gm,
    GM_ADDR inj_gm,
    GM_ADDR next_w_gm,
    GM_ADDR next_h_norm_gm,
    int32_t T,
    int32_t H,
    int32_t rank,
    int32_t world_size,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (T <= 0 || H <= 0 || world_size <= 0) {
        return;
    }

    const int32_t streams_per_task =
        (T * RAW_P2P_HC_STREAMS <= nblocks) ? 1 : ((T * 2 <= nblocks) ? 2 : 4);
    const int32_t groups_per_row = RAW_P2P_HC_STREAMS / streams_per_task;
    const int32_t total_tasks = T * groups_per_row;
    if (bid >= total_tasks) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 160 * 1024);
    auto flagUb = ub.Get<int64_t>()[19968];  // dedicated 4 KB at [156 KB .. 160 KB)

    const bool has_p2p = (world_size > 1 && peer_ptrs_gm != nullptr && epoch_gm != nullptr);
    int64_t data_base = 0;
    uint64_t self_base = 0;
    if (has_p2p) {
        int64_t cur_ep = raw_p2p_load_i64_mte2(epoch_gm, flagUb);
        int32_t slot = static_cast<int32_t>(cur_ep & 3);
        data_base = RAW_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * RAW_P2P_DATA_SLOT_BYTES;
        self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
    }
    const int32_t num_elems = T * H;
    const bool do_norm = (next_w_gm != nullptr && next_h_norm_gm != nullptr);

    // 2-slot ping-pong buffers for HC streams (for H=2560: 10*5KB + 4*10KB = 90 KB << 156 KB;
    // for H=4096: 10*8KB + 4*16KB = 144 KB << 156 KB!)
    uint32_t off = 0;
    auto inBf16_0 = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto inBf16_1 = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto hBf16_0  = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto wBf16_0  = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto hBf16_1  = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto wBf16_1  = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto outBf16_0 = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto outBf16_1 = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto nhBf16_0  = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto nhBf16_1  = raw_p2p_ub_alloc<bfloat16_t>(ub, H, off);
    auto tmpF     = raw_p2p_ub_alloc<float>(ub, H, off);
    auto accF     = raw_p2p_ub_alloc<float>(ub, H, off);
    auto hFp32    = raw_p2p_ub_alloc<float>(ub, H, off);
    auto wFp32    = raw_p2p_ub_alloc<float>(ub, H, off);
    auto injBf16  = raw_p2p_ub_alloc<bfloat16_t>(ub, 16, off);
    auto injFp32  = raw_p2p_ub_alloc<float>(ub, 16, off);
    auto red      = raw_p2p_ub_alloc<float>(ub, 128, off);

    AscendC::GlobalTensor<bfloat16_t> selfDataG, selfInG, hG, injG, wG, nhG;
    if (has_p2p) {
        selfDataG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(self_base + data_base));
    }
    selfInG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
    hG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_gm));
    injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_gm));
    if (do_norm) {
        wG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_w_gm));
        nhG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(next_h_norm_gm));
    }

    int32_t peers[16];
    int32_t n_peers = 0;
    if (has_p2p) {
        for (int32_t q = 0; q < world_size; ++q) {
            if (q != rank) peers[n_peers++] = q;
        }
    }

    AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> bf16Pad{false, 0, 0, 0};
    const int32_t n_rep = H / 64;
    const float inv_h = 1.0f / static_cast<float>(H);

    for (int32_t task = bid; task < total_tasks; task += nblocks) {
        int32_t r = task / groups_per_row;
        int32_t grp = task % groups_per_row;
        int32_t b_beg = grp * streams_per_task;
        int32_t b_end = b_beg + streams_per_task;
        int64_t row_off = static_cast<int64_t>(r) * H;

        // Overlap local_in + inj load, and prefetch first peer
        AscendC::DataCopy(inBf16_0, selfInG[row_off], H);
        AscendC::DataCopyPad(
            injBf16, injG[static_cast<int64_t>(r) * RAW_P2P_HC_STREAMS], injCp, bf16Pad);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (n_peers > 0) {
            AscendC::DataCopy(
                inBf16_1,
                selfDataG[static_cast<int64_t>(peers[0]) * num_elems + row_off],
                H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(injFp32, injBf16, AscendC::RoundMode::CAST_NONE, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::Cast(accF, inBf16_0, AscendC::RoundMode::CAST_NONE, H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

        bool prefetched_b0 = false;
        int64_t h0_off = (static_cast<int64_t>(r) * RAW_P2P_HC_STREAMS + b_beg) * H;

        for (int32_t pi = 0; pi < n_peers; ++pi) {
            const bool cur_is_1 = ((pi & 1) == 0);
            if (cur_is_1) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                if (pi + 1 < n_peers) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::DataCopy(
                        inBf16_0,
                        selfDataG[static_cast<int64_t>(peers[pi + 1]) * num_elems + row_off],
                        H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                } else {
                    // Overlap first HC stream's hG & wG load with final peer Cast/Add + BF16 round!
                    AscendC::DataCopy(hBf16_0, hG[h0_off], H);
                    if (do_norm) {
                        AscendC::DataCopy(wBf16_0, wG[static_cast<int64_t>(b_beg) * H], H);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    prefetched_b0 = true;
                }
                AscendC::Cast(tmpF, inBf16_1, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accF, accF, tmpF, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                if (pi + 1 < n_peers) {
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::DataCopy(
                        inBf16_1,
                        selfDataG[static_cast<int64_t>(peers[pi + 1]) * num_elems + row_off],
                        H);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                } else {
                    AscendC::DataCopy(hBf16_0, hG[h0_off], H);
                    if (do_norm) {
                        AscendC::DataCopy(wBf16_0, wG[static_cast<int64_t>(b_beg) * H], H);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    prefetched_b0 = true;
                }
                AscendC::Cast(tmpF, inBf16_0, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accF, accF, tmpF, H);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        }
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        if (n_peers > 0) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
        }

        if (!prefetched_b0) {
            AscendC::DataCopy(hBf16_0, hG[h0_off], H);
            if (do_norm) {
                AscendC::DataCopy(wBf16_0, wG[static_cast<int64_t>(b_beg) * H], H);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16_0, accF, AscendC::RoundMode::CAST_RINT, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(accF, outBf16_0, AscendC::RoundMode::CAST_NONE, H);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        bool mte3_busy[2] = {false, false};
        bool mte2_v_done[2] = {false, false};

        for (int32_t bi = 0; bi < streams_per_task; ++bi) {
            const int32_t b = b_beg + bi;
            const int32_t cur = bi & 1;
            const int32_t nxt = cur ^ 1;
            int64_t h_off = (static_cast<int64_t>(r) * RAW_P2P_HC_STREAMS + b) * H;
            float inj_val = injFp32.GetValue(b);

            // Prefetch next HC stream (b + 1) into nxt slot while computing cur!
            if (bi + 1 < streams_per_task) {
                if (mte2_v_done[nxt]) {
                    if (nxt == 0) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                    else          AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
                    mte2_v_done[nxt] = false;
                }
                int64_t h_nxt = (static_cast<int64_t>(r) * RAW_P2P_HC_STREAMS + (b + 1)) * H;
                auto& hN = (nxt == 0) ? hBf16_0 : hBf16_1;
                auto& wN = (nxt == 0) ? wBf16_0 : wBf16_1;
                AscendC::DataCopy(hN, hG[h_nxt], H);
                if (do_norm) {
                    AscendC::DataCopy(wN, wG[static_cast<int64_t>(b + 1) * H], H);
                }
                if (nxt == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                else          AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
            }

            if (cur == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            else          AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

            auto& hIn   = (cur == 0) ? hBf16_0   : hBf16_1;
            auto& wIn   = (cur == 0) ? wBf16_0   : wBf16_1;
            auto& outB  = (cur == 0) ? outBf16_0 : outBf16_1;
            auto& nhB   = (cur == 0) ? nhBf16_0  : nhBf16_1;

            AscendC::Cast(hFp32, hIn, AscendC::RoundMode::CAST_NONE, H);
            if (do_norm) {
                AscendC::Cast(wFp32, wIn, AscendC::RoundMode::CAST_NONE, H);
            }
            if (cur == 0) AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            else          AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            mte2_v_done[cur] = true;

            if (mte3_busy[cur]) {
                if (cur == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                else          AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
                mte3_busy[cur] = false;
            }

            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Axpy(hFp32, accF, inj_val, H);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(outB, hFp32, AscendC::RoundMode::CAST_RINT, H);
            if (cur == 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
            }
            AscendC::DataCopy(hG[h_off], outB, H);

            if (do_norm) {
                AscendC::Adds(wFp32, wFp32, 1.0f, H);
                AscendC::Cast(hFp32, outB, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpF, hFp32, hFp32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(red, tmpF, 64, n_rep, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                float sum_sq = 0.0f;
                for (int32_t i = 0; i < n_rep; ++i) sum_sq += red.GetValue(i);
                float rrms = 1.0f / sqrt(sum_sq * inv_h + eps);
                AscendC::Muls(hFp32, hFp32, rrms, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(hFp32, hFp32, wFp32, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(nhB, hFp32, AscendC::RoundMode::CAST_RINT, H);
                if (cur == 0) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID4);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID5);
                }
                AscendC::DataCopy(nhG[h_off], nhB, H);
            }
            if (cur == 0) AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            else          AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            mte3_busy[cur] = true;
        }

        for (int32_t s = 0; s < 2; ++s) {
            if (mte3_busy[s]) {
                if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
                else        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
            }
            if (mte2_v_done[s]) {
                if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                else        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            }
        }
    }
}
