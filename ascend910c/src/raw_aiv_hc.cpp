// Pure AIV-only (KERNEL_TYPE_AIV_ONLY) Split-K2 reduction & fused HyperConnection Down Activation
// Zero MIX overhead, zero CrossCore sync, zero SyncAll: pairs directly after pure AIC_ONLY Split-K2 Cube GEMM.

#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_HC_STREAMS = 4;

__aicore__ inline void raw_aiv_sigmoid(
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

__aicore__ inline void raw_aiv_silu(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    raw_aiv_sigmoid(tmp, src, tmp, count);
    AscendC::Mul(dst, src, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> raw_aiv_ub_alloc(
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

// Pure AIV-only: reduces 2-way Split-K FP32 partials [2, M, N] -> BF16 [M, N]
extern "C" __global__ __aicore__ void raw_910c_aiv_splitk2_reduce_bf16(
    GM_ADDR ws_fp32_gm,
    GM_ADDR out_bf16_gm,
    int32_t M,
    int32_t N)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= M) return;

    int32_t n_al = (N + 15) & ~15;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto p0 = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto p1 = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto outBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, n_al, off);

    AscendC::GlobalTensor<float> wsG;
    AscendC::GlobalTensor<bfloat16_t> outG;
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_fp32_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16_gm));

    int64_t split_stride = static_cast<int64_t>(M) * N;
    for (int32_t r = bid; r < M; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * N;
        AscendC::DataCopy(p0, wsG[row_off], N);
        AscendC::DataCopy(p1, wsG[split_stride + row_off], N);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Add(p0, p0, p1, N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, p0, AscendC::RoundMode::CAST_RINT, N);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[row_off], outBf16, N);

        if (r + nblocks < M) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// Pure AIV-only: reduces 2-way Split-K FP32 partials [2, M, N] + fused HC down activation:
//   low_out [M, hc_low] = bf16(silu(0.25 * bf16(p0 + p1)[:hc_low]))
//   inj_out [M, 4]      = bf16(2.0 * sigmoid(0.25 * bf16(p0 + p1)[hc_low:hc_low+4]))
extern "C" __global__ __aicore__ void raw_910c_aiv_splitk2_hc_down_act(
    GM_ADDR ws_fp32_gm,
    GM_ADDR low_out_gm,
    GM_ADDR inj_out_gm,
    int32_t M,
    int32_t N,
    int32_t hc_low)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= M) return;

    const bool has_inj = (inj_out_gm != nullptr && N >= hc_low + RAW_HC_STREAMS);
    int32_t n_al = (N + 15) & ~15;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 24 * 1024);
    uint32_t off = 0;
    auto p0 = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto p1 = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto sumBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, n_al, off);
    auto tmpFp32 = raw_aiv_ub_alloc<float>(ub, hc_low, off);
    auto lowBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, hc_low, off);
    auto injFp32 = raw_aiv_ub_alloc<float>(ub, 16, off);
    auto injTmp = raw_aiv_ub_alloc<float>(ub, 16, off);
    auto injBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, 16, off);

    AscendC::GlobalTensor<float> wsG;
    AscendC::GlobalTensor<bfloat16_t> lowG, injG;
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_fp32_gm));
    lowG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(low_out_gm));
    if (has_inj) {
        injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_out_gm));
    }
    AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};

    int64_t split_stride = static_cast<int64_t>(M) * N;
    for (int32_t r = bid; r < M; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * N;
        AscendC::DataCopy(p0, wsG[row_off], N);
        AscendC::DataCopy(p1, wsG[split_stride + row_off], N);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::Add(p0, p0, p1, N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sumBf16, p0, AscendC::RoundMode::CAST_RINT, N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(p0, sumBf16, AscendC::RoundMode::CAST_NONE, N);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(p1, p0, 0.25f, hc_low);
        AscendC::PipeBarrier<PIPE_V>();
        raw_aiv_silu(p1, p1, tmpFp32, hc_low);
        AscendC::Cast(lowBf16, p1, AscendC::RoundMode::CAST_RINT, hc_low);

        if (has_inj) {
            AscendC::Muls(injFp32, p0[hc_low], 0.25f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            raw_aiv_sigmoid(injFp32, injFp32, injTmp, 8);
            AscendC::Muls(injFp32, injFp32, 2.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(injBf16, injFp32, AscendC::RoundMode::CAST_RINT, 8);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(lowG[static_cast<int64_t>(r) * hc_low], lowBf16, hc_low);
        if (has_inj) {
            AscendC::DataCopyPad(injG[static_cast<int64_t>(r) * RAW_HC_STREAMS], injBf16, injCp);
        }
        if (r + nblocks < M) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}

// Pure AIV-only: reduces S-way (2 <= S <= 16) Split-K FP32 partials [S, M, N] with 2-slot
// double-buffered partial streaming + fused HC down activation:
//   low_out [M, hc_low] = bf16(silu(0.25 * bf16(sum_s p_s)[:hc_low]))
//   inj_out [M, 4]      = bf16(2.0 * sigmoid(0.25 * bf16(sum_s p_s)[hc_low:hc_low+4]))
extern "C" __global__ __aicore__ void raw_910c_aiv_splitk_hc_down_act(
    GM_ADDR ws_fp32_gm,
    GM_ADDR low_out_gm,
    GM_ADDR inj_out_gm,
    int32_t M,
    int32_t N,
    int32_t hc_low,
    int32_t n_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= M || n_splits <= 0) return;

    const bool has_inj = (inj_out_gm != nullptr && N >= hc_low + RAW_HC_STREAMS);
    int32_t n_al = (N + 15) & ~15;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto acc     = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto pBuf0   = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto pBuf1   = raw_aiv_ub_alloc<float>(ub, n_al, off);
    auto sumBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, n_al, off);
    auto tmpFp32 = raw_aiv_ub_alloc<float>(ub, hc_low, off);
    auto lowBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, hc_low, off);
    auto injFp32 = raw_aiv_ub_alloc<float>(ub, 16, off);
    auto injTmp  = raw_aiv_ub_alloc<float>(ub, 16, off);
    auto injBf16 = raw_aiv_ub_alloc<bfloat16_t>(ub, 16, off);

    AscendC::GlobalTensor<float> wsG;
    AscendC::GlobalTensor<bfloat16_t> lowG, injG;
    wsG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ws_fp32_gm));
    lowG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(low_out_gm));
    if (has_inj) {
        injG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(inj_out_gm));
    }
    AscendC::DataCopyExtParams injCp{1, 8u, 0, 0, 0};

    int64_t split_stride = static_cast<int64_t>(M) * N;
    for (int32_t r = bid; r < M; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * N;

        AscendC::DataCopy(acc, wsG[row_off], N);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        if (n_splits > 1) {
            AscendC::DataCopy(pBuf0, wsG[split_stride + row_off], N);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        for (int32_t sp = 1; sp < n_splits; ++sp) {
            int32_t slot = (sp - 1) & 1;
            int32_t nxt_slot = slot ^ 1;
            if (sp + 1 < n_splits) {
                if (sp >= 2) {
                    if (nxt_slot == 0) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    else               AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                }
                int64_t nxt_off = static_cast<int64_t>(sp + 1) * split_stride + row_off;
                if (nxt_slot == 0) {
                    AscendC::DataCopy(pBuf0, wsG[nxt_off], N);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                } else {
                    AscendC::DataCopy(pBuf1, wsG[nxt_off], N);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                }
            }
            if (slot == 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::Add(acc, acc, pBuf0, N);
                if (sp + 2 < n_splits) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
            } else {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::Add(acc, acc, pBuf1, N);
                if (sp + 2 < n_splits) {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Cast(sumBf16, acc, AscendC::RoundMode::CAST_RINT, N);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(acc, sumBf16, AscendC::RoundMode::CAST_NONE, N);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Muls(pBuf0, acc, 0.25f, hc_low);
        AscendC::PipeBarrier<PIPE_V>();
        raw_aiv_silu(pBuf0, pBuf0, tmpFp32, hc_low);
        AscendC::Cast(lowBf16, pBuf0, AscendC::RoundMode::CAST_RINT, hc_low);

        if (has_inj) {
            AscendC::Muls(injFp32, acc[hc_low], 0.25f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            raw_aiv_sigmoid(injFp32, injFp32, injTmp, 8);
            AscendC::Muls(injFp32, injFp32, 2.0f, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(injBf16, injFp32, AscendC::RoundMode::CAST_RINT, 8);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(lowG[static_cast<int64_t>(r) * hc_low], lowBf16, hc_low);
        if (has_inj) {
            AscendC::DataCopyPad(injG[static_cast<int64_t>(r) * RAW_HC_STREAMS], injBf16, injCp);
        }
        if (r + nblocks < M) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }
}
