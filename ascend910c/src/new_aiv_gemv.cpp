// NEW Ascend 910C Operator 1: 48-AIV Pure Vector Decode GEMV (KERNEL_TYPE_AIV_ONLY)
//
// Targets M = 1..8 decode where Cube GEMM wastes 910C's 24 AIC cores (only 16 tiles at TN=128)
// and pays 16x16 FRACTAL_NZ padding overhead.
//   - Launches ALL 48 AIV cores per die; each core owns a contiguous slice [n_begin, n_end) of N.
//   - Outer loop tiles K in K_CHUNK=2560 (2 iterations for K=5120): loads A[0..M-1, k0..k0+chunk]
//     ONCE into UB FP32, then reuses it across all ~43 weight rows B[n, k0..k0+chunk].
//   - Double-buffered TQue<VECIN, 2> overlaps MTE2 HBM reads of B with Vector Cast + Mul + ReduceSum.

#include "kernel_operator.h"

namespace {

constexpr int32_t AIV_MAX_M = 8;
constexpr int32_t AIV_K_CHUNK = 2560;  // 5 KB BF16 / 10 KB FP32; 5120 = 2 * 2560 (16-elem aligned)
constexpr int32_t AIV_MAX_LOCAL_N = 64;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> UbSlice(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    uint32_t count,
    uint32_t& byteOff)
{
    uint32_t bytes = ((count * static_cast<uint32_t>(sizeof(T)) + 31U) & ~31U);
    auto t = ub.Get<T>()[byteOff / static_cast<uint32_t>(sizeof(T))];
    byteOff += bytes;
    return t;
}

}  // namespace

extern "C" __global__ __aicore__ void new_910c_aiv_decode_gemv(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t M,
    int32_t N,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (M <= 0 || M > AIV_MAX_M || N <= 0 || K <= 0) return;

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    // Contiguous N partition across all 48 AIV cores
    int32_t base_rows = N / nblocks;
    int32_t extra = N % nblocks;
    int32_t n_begin = bid * base_rows + (bid < extra ? bid : extra);
    int32_t n_cnt = base_rows + (bid < extra ? 1 : 0);
    if (n_cnt <= 0 || n_cnt > AIV_MAX_LOCAL_N) return;

    AscendC::GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_gm));

    AscendC::TPipe pipe;
    // Double-buffered weight input queue: 2 slots x 2560 bf16 = 10 KB
    AscendC::TQue<AscendC::QuePosition::VECIN, 2> bInQ;
    pipe.InitBuffer(bInQ, 2, AIV_K_CHUNK * sizeof(bfloat16_t));

    // General UB scratch (~120 KB total, comfortably within 192 KB UB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    uint32_t off = 0;
    auto aBf = UbSlice<bfloat16_t>(ub, AIV_K_CHUNK, off);                    // 5 KB
    auto aF32 = UbSlice<float>(ub, AIV_MAX_M * AIV_K_CHUNK, off);            // 80 KB
    auto bF32 = UbSlice<float>(ub, AIV_K_CHUNK, off);                        // 10 KB
    auto prodF32 = UbSlice<float>(ub, AIV_K_CHUNK, off);                     // 10 KB
    auto workF32 = UbSlice<float>(ub, 256, off);                             // 1 KB
    auto redF32 = UbSlice<float>(ub, 8, off);                                // 32 B
    auto accF32 = UbSlice<float>(ub, AIV_MAX_M * AIV_MAX_LOCAL_N, off);      // 2 KB
    auto outBf = UbSlice<bfloat16_t>(ub, AIV_MAX_LOCAL_N, off);              // 128 B

    AscendC::Duplicate<float>(accF32, 0.0f, M * AIV_MAX_LOCAL_N);

    for (int32_t k0 = 0; k0 < K; k0 += AIV_K_CHUNK) {
        int32_t chunk = (K - k0 > AIV_K_CHUNK) ? AIV_K_CHUNK : (K - k0);
        int32_t chunk_pad = (chunk + 15) & ~15;

        // 1. Load A[0..M-1, k0..k0+chunk) once into UB FP32
        for (int32_t m = 0; m < M; ++m) {
            AscendC::DataCopy(aBf, aG[static_cast<int64_t>(m) * K + k0], static_cast<uint32_t>(chunk_pad));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(aF32[m * AIV_K_CHUNK], aBf, AscendC::RoundMode::CAST_NONE, chunk_pad);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        // 2. Stream B[n_begin..n_end, k0..k0+chunk) through double-buffered TQue
        // Prefetch first row
        {
            auto bLoc = bInQ.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(bLoc, bG[static_cast<int64_t>(n_begin) * K + k0], static_cast<uint32_t>(chunk_pad));
            bInQ.EnQue(bLoc);
        }

        for (int32_t i = 0; i < n_cnt; ++i) {
            // Prefetch next row while computing current row
            if (i + 1 < n_cnt) {
                auto bNext = bInQ.AllocTensor<bfloat16_t>();
                AscendC::DataCopy(
                    bNext,
                    bG[static_cast<int64_t>(n_begin + i + 1) * K + k0],
                    static_cast<uint32_t>(chunk_pad));
                bInQ.EnQue(bNext);
            }

            auto bCur = bInQ.DeQue<bfloat16_t>();
            AscendC::Cast(bF32, bCur, AscendC::RoundMode::CAST_NONE, chunk_pad);
            bInQ.FreeTensor(bCur);

            for (int32_t m = 0; m < M; ++m) {
                AscendC::Mul(prodF32, aF32[m * AIV_K_CHUNK], bF32, chunk);
                AscendC::ReduceSum<float>(redF32, prodF32, workF32, chunk);
                AscendC::PipeBarrier<PIPE_V>();
                float prev = accF32.GetValue(m * AIV_MAX_LOCAL_N + i);
                accF32.SetValue(m * AIV_MAX_LOCAL_N + i, prev + redF32.GetValue(0));
            }
        }
    }

    // 3. Cast accumulated outputs to BF16 and store contiguously to C[m, n_begin..n_end)
    int32_t n_pad = (n_cnt + 15) & ~15;
    for (int32_t m = 0; m < M; ++m) {
        AscendC::Cast(outBf, accF32[m * AIV_MAX_LOCAL_N], AscendC::RoundMode::CAST_RINT, n_pad);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if ((n_cnt & 15) == 0) {
            AscendC::DataCopy(cG[static_cast<int64_t>(m) * N + n_begin], outBf, static_cast<uint32_t>(n_cnt));
        } else {
            AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(n_cnt * 2), 0, 0, 0};
            AscendC::DataCopyPad(cG[static_cast<int64_t>(m) * N + n_begin], outBf, cp);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}
