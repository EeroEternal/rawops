// Pure AIV_ONLY utility kernels for Zero-PyTorch Native Qwen3.8-Flash-Next on Ascend 910C:
//   1. raw_910c_q4_bf16_nd_to_nz       : [N, K] BF16 ND -> FRACTAL_NZ (both trans_b=1 and trans_b=0)
//   2. raw_910c_q4_quant_pack_w8a8_nz  : [E, N, K] BF16 -> per-row symmetric INT8 zZ fractal + FP32 scale
//   3. raw_910c_q4_embed_hc_expand     : tokens_i64[T] -> embed_w[V, H] -> 4-stream hyper[T, 4*H]
//   4. raw_910c_q4_gather_rows_bf16    : gather rows by int64 indices (prefill sample_rows)
//   5. raw_910c_q4_device_tokens       : gather/scatter slot_last_tok for STEP_FLAG_DEVICE_TOKENS
//   6. raw_910c_q4_p2p_ar_reduce_bf16  : standalone multi-rank P2P BF16 sum (after raw_910c_p2p_ar_push_sync)
//   7. raw_910c_q4_bf16_top2_pack      : local BF16 [T, V_local] Top-2 (val1, val2, tok1, tok2)
//   8. raw_910c_q4_tp_top2_reduce      : multi-rank P2P Top-2 reduction -> global (tokens[T, 2], logprobs[T, 2])

#include "kernel_operator.h"

namespace {

constexpr int64_t Q4U_P2P_DATA_BASE_OFF   = 8192;
constexpr int64_t Q4U_P2P_DATA_SLOT_BYTES = 8 * 1024 * 1024;

template <typename T>
__aicore__ inline AscendC::LocalTensor<T> q4u_ub_alloc(
    AscendC::TBuf<AscendC::TPosition::VECCALC>& ub,
    int32_t elems,
    uint32_t& off)
{
    auto t = ub.GetWithOffset<T>(static_cast<uint32_t>(elems), off);
    uint32_t bytes = static_cast<uint32_t>(elems) * sizeof(T);
    off += (bytes + 31u) & ~31u;
    return t;
}

__aicore__ inline int64_t q4u_load_i64_mte2(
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

// ============================================================================
// 1. BF16 ND [N, K] -> FRACTAL_NZ
//    transpose_to_kn == 0: [K/16, N/16, 16(n0), 16(k0)]  (rawops trans_b=1, b_is_nz=1)
//    transpose_to_kn == 1: [N/16, K/16, 16(k0), 16(n0)]  (rawops trans_b=0, b_is_nz=1)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_bf16_nd_to_nz(
    GM_ADDR src_gm,
    GM_ADDR dst_gm,
    int32_t N,
    int32_t K,
    int32_t transpose_to_kn)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0) return;

    const int32_t n_blks = N >> 4;
    const int32_t k_blks = K >> 4;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 160 * 1024);

    constexpr int32_t BK_BLK = 16;  // 16 * 16 = 256 cols per tile
    constexpr int32_t BK_ELEM = BK_BLK * 16;
    uint32_t off = 0;
    auto rowTile = q4u_ub_alloc<uint16_t>(ub, 16 * BK_ELEM, off);  // 8 KB
    auto outTile = q4u_ub_alloc<uint16_t>(ub, 16 * BK_ELEM, off);  // 8 KB

    AscendC::GlobalTensor<uint16_t> srcG, dstG;
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(src_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(dst_gm));

    const int32_t k_tiles = (k_blks + BK_BLK - 1) / BK_BLK;
    const int32_t total_tasks = n_blks * k_tiles;
    if (bid >= total_tasks) return;

    for (int32_t task = bid; task < total_tasks; task += nblocks) {
        int32_t nb = task / k_tiles;
        int32_t kt = task % k_tiles;
        int32_t kb0 = kt * BK_BLK;
        int32_t cur_kb = k_blks - kb0;
        if (cur_kb > BK_BLK) cur_kb = BK_BLK;
        int32_t cur_k = cur_kb * 16;

        // Load 16 contiguous rows x cur_k elements into rowTile[r * cur_k + c]
        int64_t src_base = static_cast<int64_t>(nb * 16) * K + kb0 * 16;
        if (K == cur_k) {
            AscendC::DataCopy(rowTile, srcG[src_base], 16 * cur_k);
        } else {
            // Copy row-by-row when K stride exceeds uint16_t block units or arbitrary K
            for (int32_t r = 0; r < 16; ++r) {
                AscendC::DataCopy(rowTile[r * cur_k], srcG[src_base + static_cast<int64_t>(r) * K], cur_k);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        if (transpose_to_kn != 0) {
            // Output [N/16, K/16, 16(k0), 16(n0)]: contiguous cur_kb * 256 elements for fixed nb!
            for (int32_t kb = 0; kb < cur_kb; ++kb) {
                int32_t dst_blk = kb * 256;
                int32_t c_base = kb * 16;
                for (int32_t r = 0; r < 16; ++r) {
                    int32_t sr = r * cur_k + c_base;
                    for (int32_t c = 0; c < 16; ++c) {
                        outTile.SetValue(dst_blk + c * 16 + r, rowTile.GetValue(sr + c));
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            int64_t dst_off = (static_cast<int64_t>(nb) * k_blks + kb0) * 256;
            AscendC::DataCopy(dstG[dst_off], outTile, cur_kb * 256);
        } else {
            // Output [K/16, N/16, 16(n0), 16(k0)]: each kb goes to dst[(kb0+kb)*n_blks + nb]*256
            for (int32_t kb = 0; kb < cur_kb; ++kb) {
                int32_t dst_blk = kb * 256;
                int32_t c_base = kb * 16;
                for (int32_t r = 0; r < 16; ++r) {
                    int32_t sr = r * cur_k + c_base;
                    for (int32_t c = 0; c < 16; ++c) {
                        outTile.SetValue(dst_blk + r * 16 + c, rowTile.GetValue(sr + c));
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            for (int32_t kb = 0; kb < cur_kb; ++kb) {
                int64_t dst_off = (static_cast<int64_t>(kb0 + kb) * n_blks + nb) * 256;
                AscendC::DataCopy(dstG[dst_off], outTile[kb * 256], 256);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 2. Per-Row Symmetric INT8 Quant + Cube W8A8 zZ Fractal Pack on NPU
//    src_bf16: [E, N, K] BF16 (N % 256 == 0, K % 128 == 0, K <= 4096)
//    dst_nz_i8: [E, N/256, K/KT, 4(sub), 4(m1), KT/32(k1), 16(m0), 32(k0)] int8
//    dst_sc_f32: [E, N] FP32
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_quant_pack_w8a8_nz(
    GM_ADDR src_bf16_gm,
    GM_ADDR dst_nz_i8_gm,
    GM_ADDR dst_sc_f32_gm,
    int32_t E,
    int32_t N,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (E <= 0 || N <= 0 || K <= 0 || (N & 255) != 0 || (K & 127) != 0 || K > 4096) return;

    const int32_t KT = ((K & 255) == 0) ? 256 : 128;
    const int32_t k_tiles = K / KT;
    const int32_t k1_num = KT >> 5;  // 8 or 4
    const int32_t n256 = N >> 8;
    const int32_t n16 = N >> 4;
    const int32_t total_tasks = E * n16;
    if (bid >= total_tasks) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 160 * 1024);

    uint32_t off = 0;
    auto rowBf16 = q4u_ub_alloc<bfloat16_t>(ub, K, off);       // <= 8 KB
    auto rowF32  = q4u_ub_alloc<float>(ub, K, off);            // <= 16 KB
    auto absF32  = q4u_ub_alloc<float>(ub, K, off);            // <= 16 KB
    auto workF32 = q4u_ub_alloc<float>(ub, K, off);            // <= 16 KB
    auto rowI16  = q4u_ub_alloc<int16_t>(ub, K, off);          // <= 8 KB
    auto rowHalf = q4u_ub_alloc<half>(ub, K, off);             // <= 8 KB
    auto qI8     = q4u_ub_alloc<int8_t>(ub, 16 * K, off);      // <= 64 KB
    auto scUb    = q4u_ub_alloc<float>(ub, 16, off);           // 64 B
    auto maxUb   = q4u_ub_alloc<float>(ub, 8, off);            // 32 B

    AscendC::GlobalTensor<bfloat16_t> srcG;
    AscendC::GlobalTensor<int8_t> dstG;
    AscendC::GlobalTensor<float> scG;
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_bf16_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst_nz_i8_gm));
    scG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst_sc_f32_gm));

    AscendC::DataCopyParams cpPack;
    cpPack.blockCount = 16;
    cpPack.blockLen = 1;  // 32 bytes (32 int8)
    cpPack.srcStride = static_cast<uint16_t>((K >> 5) - 1);
    cpPack.dstStride = 0;

    for (int32_t task = bid; task < total_tasks; task += nblocks) {
        int32_t e = task / n16;
        int32_t nb16 = task % n16;
        int32_t n0 = nb16 * 16;

        // Quantize 16 rows into qI8[m0 * K + k] and scUb[m0]
        for (int32_t m0 = 0; m0 < 16; ++m0) {
            int64_t row_idx = static_cast<int64_t>(e) * N + (n0 + m0);
            AscendC::DataCopy(rowBf16, srcG[row_idx * K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(rowF32, rowBf16, AscendC::RoundMode::CAST_NONE, K);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Abs(absF32, rowF32, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxUb, absF32, workF32, K, false);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float amax = maxUb.GetValue(0);
            if (amax < 1.0e-8f) amax = 1.0e-8f;
            float sc = amax / 127.0f;
            float inv_sc = 127.0f / amax;
            scUb.SetValue(m0, sc);

            AscendC::Muls(rowF32, rowF32, inv_sc, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(rowF32, rowF32, 127.0f, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(rowF32, rowF32, -127.0f, K);
            AscendC::PipeBarrier<PIPE_V>();
            // Round to nearest integer then pack to int8 via half -> int8 (exact for integers in [-127, 127]!)
            AscendC::Cast(rowI16, rowF32, AscendC::RoundMode::CAST_RINT, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(rowHalf, rowI16, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8[m0 * K], rowHalf, AscendC::RoundMode::CAST_RINT, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        // Write 16 scales
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(scG[static_cast<int64_t>(e) * N + n0], scUb, 16);

        // Scatter 16x32 zZ blocks directly from UB qI8 -> GM dst_nz_i8
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

        int32_t nt256 = nb16 >> 4;
        int32_t sub   = (nb16 >> 2) & 3;
        int32_t m1    = nb16 & 3;
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            int64_t tile_base =
                ((((static_cast<int64_t>(e) * n256 + nt256) * k_tiles + kt) * 4 + sub) * 4 + m1) * k1_num;
            for (int32_t k1 = 0; k1 < k1_num; ++k1) {
                int32_t src_col = kt * KT + k1 * 32;
                int64_t dst_off = (tile_base + k1) * 512;
                AscendC::DataCopy(dstG[dst_off], qI8[src_col], cpPack);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 2b. Pre-quantized [E, N, K] INT8 -> zZ fractal [E, N/256, K/KT, 4, 4, KT/32, 16, 32]
//     (ModelSlim W8A8_DYNAMIC direct load — zero re-quantization loss, 2x smaller H2D)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_pack_i8_nz(
    GM_ADDR src_i8_gm,
    GM_ADDR dst_nz_i8_gm,
    int32_t E,
    int32_t N,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (E <= 0 || N <= 0 || K <= 0 || (N & 255) != 0 || (K & 127) != 0 || K > 4096) return;

    const int32_t KT = ((K & 255) == 0) ? 256 : 128;
    const int32_t k_tiles = K / KT;
    const int32_t k1_num = KT >> 5;
    const int32_t n256 = N >> 8;
    const int32_t n16 = N >> 4;
    const int32_t total_tasks = E * n16;
    if (bid >= total_tasks) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 96 * 1024);

    uint32_t off = 0;
    auto qI8 = q4u_ub_alloc<int8_t>(ub, 16 * K, off);  // <= 64 KB

    AscendC::GlobalTensor<int8_t> srcG, dstG;
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(src_i8_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(dst_nz_i8_gm));

    AscendC::DataCopyParams cpPack;
    cpPack.blockCount = 16;
    cpPack.blockLen = 1;  // 32 bytes (32 int8)
    cpPack.srcStride = static_cast<uint16_t>((K >> 5) - 1);
    cpPack.dstStride = 0;

    for (int32_t task = bid; task < total_tasks; task += nblocks) {
        int32_t e = task / n16;
        int32_t nb16 = task % n16;
        int32_t n0 = nb16 * 16;
        int64_t row_base = static_cast<int64_t>(e) * N + n0;

        AscendC::DataCopy(qI8, srcG[row_base * K], 16 * K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

        int32_t nt256 = nb16 >> 4;
        int32_t sub   = (nb16 >> 2) & 3;
        int32_t m1    = nb16 & 3;
        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            int64_t tile_base =
                ((((static_cast<int64_t>(e) * n256 + nt256) * k_tiles + kt) * 4 + sub) * 4 + m1) * k1_num;
            for (int32_t k1 = 0; k1 < k1_num; ++k1) {
                int32_t src_col = kt * KT + k1 * 32;
                int64_t dst_off = (tile_base + k1) * 512;
                AscendC::DataCopy(dstG[dst_off], qI8[src_col], cpPack);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 3. Embed Lookup + 4-Stream HC Expand: tokens_i64[T] -> hyper[T, 4, H] BF16
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_embed_hc_expand(
    GM_ADDR tokens_i64_gm,
    GM_ADDR embed_w_gm,
    GM_ADDR hyper_out_gm,
    int32_t T,
    int32_t H,
    int32_t vocab_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= T || T <= 0 || H <= 0 || (H & 15) != 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto tokUb = q4u_ub_alloc<int64_t>(ub, 4, off);
    auto vecUb = q4u_ub_alloc<bfloat16_t>(ub, H, off);

    AscendC::GlobalTensor<int64_t> tokG;
    AscendC::GlobalTensor<bfloat16_t> embG, hypG;
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tokens_i64_gm));
    embG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(embed_w_gm));
    hypG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(hyper_out_gm));

    AscendC::DataCopyExtParams cpTok{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> padI64{false, 0, 0, 0};

    for (int32_t t = bid; t < T; t += nblocks) {
        AscendC::DataCopyPad(tokUb, tokG[t], cpTok, padI64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int64_t tid = tokUb.GetValue(0);
        if (tid < 0 || tid >= vocab_size) tid = 0;
        AscendC::DataCopy(vecUb, embG[tid * H], H);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        int64_t dst_base = static_cast<int64_t>(t) * 4 * H;
        for (int32_t s = 0; s < 4; ++s) {
            AscendC::DataCopy(hypG[dst_base + static_cast<int64_t>(s) * H], vecUb, H);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 4. Gather Rows BF16: dst[i, :] = src[indices_i64[i], :]
//    Supports both 16-elem aligned D (DataCopy) and small/unaligned D (DataCopyPad, e.g. D=4 inj).
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_gather_rows_bf16(
    GM_ADDR src_gm,
    GM_ADDR indices_i64_gm,
    GM_ADDR dst_gm,
    int32_t num_out,
    int32_t D)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= num_out || num_out <= 0 || D <= 0 || D > 14336) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto idxUb = q4u_ub_alloc<int64_t>(ub, 4, off);
    int32_t d_pad = (D + 15) & ~15;
    auto vecUb = q4u_ub_alloc<bfloat16_t>(ub, d_pad, off);

    AscendC::GlobalTensor<int64_t> idxG;
    AscendC::GlobalTensor<bfloat16_t> srcG, dstG;
    idxG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices_i64_gm));
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(dst_gm));

    AscendC::DataCopyExtParams cpIdx{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> padI64{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpRow{1, static_cast<uint32_t>(D * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};
    const bool aligned = ((D & 15) == 0);

    for (int32_t i = bid; i < num_out; i += nblocks) {
        AscendC::DataCopyPad(idxUb, idxG[i], cpIdx, padI64);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int64_t row = idxUb.GetValue(0);
        if (row < 0) row = 0;
        if (aligned) {
            AscendC::DataCopy(vecUb, srcG[row * D], D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(dstG[static_cast<int64_t>(i) * D], vecUb, D);
        } else {
            AscendC::DataCopyPad(vecUb, srcG[row * D], cpRow, padBf16);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopyPad(dstG[static_cast<int64_t>(i) * D], vecUb, cpRow);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 4b. Gather Rows I32: dst[i] = src[indices_i64[i]] (single/multi-core AIV)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_gather_rows_i32(
    GM_ADDR src_i32_gm,
    GM_ADDR indices_i64_gm,
    GM_ADDR dst_i32_gm,
    int32_t num_out)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    if (bid != 0 || num_out <= 0 || num_out > 4096) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t off = 0;
    auto idxUb = q4u_ub_alloc<int64_t>(ub, 4096, off);
    auto outUb = q4u_ub_alloc<int32_t>(ub, 4096, off);
    auto tmpUb = q4u_ub_alloc<int32_t>(ub, 8, off);

    AscendC::GlobalTensor<int32_t> srcG, dstG;
    AscendC::GlobalTensor<int64_t> idxG;
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src_i32_gm));
    idxG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(indices_i64_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dst_i32_gm));

    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpIdx{1, static_cast<uint32_t>(num_out * 8), 0, 0, 0};
    AscendC::DataCopyExtParams cpOne{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(num_out * 4), 0, 0, 0};

    AscendC::DataCopyPad(idxUb, idxG[0], cpIdx, pad64);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    for (int32_t i = 0; i < num_out; ++i) {
        int64_t row = idxUb.GetValue(i);
        if (row < 0) row = 0;
        AscendC::DataCopyPad(tmpUb, srcG[row], cpOne, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        outUb.SetValue(i, tmpUb.GetValue(0));
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopyPad(dstG[0], outUb, cpOut);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

// ============================================================================
// 4c. Extract Top-1 Token IDs from Top-2 [num_seqs, 2] I32 -> dst_i32 [num_seqs]
//     and optional dst_i64 [num_seqs] (for MTP autoregressive draft steps inside ACLGraph)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_extract_top1_i32_i64(
    GM_ADDR top2_i32_gm,
    GM_ADDR dst_i32_gm,
    GM_ADDR dst_i64_gm,
    int32_t num_seqs)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    if (bid != 0 || num_seqs <= 0 || num_seqs > 1024) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto inUb  = q4u_ub_alloc<int32_t>(ub, 2048, off);
    auto o32Ub = q4u_ub_alloc<int32_t>(ub, 1024, off);
    auto o64Ub = q4u_ub_alloc<int64_t>(ub, 1024, off);

    AscendC::GlobalTensor<int32_t> inG, o32G;
    AscendC::GlobalTensor<int64_t> o64G;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(top2_i32_gm));
    if (dst_i32_gm != nullptr) o32G.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(dst_i32_gm));
    if (dst_i64_gm != nullptr) o64G.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(dst_i64_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpIn{1, static_cast<uint32_t>(num_seqs * 2 * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cp32{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cp64{1, static_cast<uint32_t>(num_seqs * 8), 0, 0, 0};

    AscendC::DataCopyPad(inUb, inG[0], cpIn, pad32);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    for (int32_t i = 0; i < num_seqs; ++i) {
        int32_t tok = inUb.GetValue(i * 2);
        o32Ub.SetValue(i, tok);
        o64Ub.SetValue(i, static_cast<int64_t>(tok));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    if (dst_i32_gm != nullptr) AscendC::DataCopyPad(o32G[0], o32Ub, cp32);
    if (dst_i64_gm != nullptr) AscendC::DataCopyPad(o64G[0], o64Ub, cp64);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

// ============================================================================
// 5. Device Token Gather/Scatter for STEP_FLAG_DEVICE_TOKENS (single AIV core)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_device_tokens(
    GM_ADDR slot_last_tok_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR tokens_i64_gm,
    GM_ADDR out_tokens_i32_gm,
    int32_t num_seqs,
    int32_t bucket,
    int32_t mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (AscendC::GetBlockIdx() != 0 || num_seqs <= 0) return;

    __gm__ int64_t* slt = reinterpret_cast<__gm__ int64_t*>(slot_last_tok_gm);
    const __gm__ int32_t* rs = reinterpret_cast<const __gm__ int32_t*>(req_slots_gm);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto rsUb  = q4u_ub_alloc<int32_t>(ub, 256, off);
    auto tokUb = q4u_ub_alloc<int64_t>(ub, 256, off);
    auto outUb = q4u_ub_alloc<int32_t>(ub, 512, off);
    auto one64 = q4u_ub_alloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<int32_t> rsG, outG;
    AscendC::GlobalTensor<int64_t> sltG, tokG;
    rsG.SetGlobalBuffer(const_cast<__gm__ int32_t*>(rs));
    sltG.SetGlobalBuffer(slt);
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tokens_i64_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_i32_gm));

    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpRs{1, static_cast<uint32_t>(num_seqs * 4), 0, 0, 0};
    AscendC::DataCopyPad(rsUb, rsG, cpRs, pad32);
    if (mode == 1) {
        AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(num_seqs * 8), 0, 0, 0};
        AscendC::DataCopyPad(outUb, outG, cpOut, pad32);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

    if (mode == 0) {
        // Gather slot_last_tok[rs[i]] -> tokens_i64[0..bucket-1]
        int32_t n_wr = (bucket > num_seqs) ? bucket : num_seqs;
        AscendC::DataCopyExtParams cp1{1, 8u, 0, 0, 0};
        for (int32_t i = 0; i < num_seqs; ++i) {
            int32_t s = rsUb.GetValue(i);
            AscendC::DataCopyPad(one64, sltG[s], cp1, pad64);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            tokUb.SetValue(i, one64.GetValue(0));
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }
        for (int32_t i = num_seqs; i < n_wr; ++i) {
            tokUb.SetValue(i, 0);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyExtParams cpWr{1, static_cast<uint32_t>(n_wr * 8), 0, 0, 0};
        AscendC::DataCopyPad(tokG, tokUb, cpWr);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    } else {
        // Scatter out_tokens_i32[i * 2] -> slot_last_tok[rs[i]]
        AscendC::DataCopyExtParams cp1{1, 8u, 0, 0, 0};
        for (int32_t i = 0; i < num_seqs; ++i) {
            int32_t s = rsUb.GetValue(i);
            int64_t tok = static_cast<int64_t>(outUb.GetValue(i * 2));
            one64.SetValue(0, tok);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::DataCopyPad(sltG[s], one64, cp1);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        }
    }
}

// ============================================================================
// 6. Standalone P2P AllReduce BF16 Phase 2 (after raw_910c_p2p_ar_push_sync)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_p2p_ar_reduce_bf16(
    GM_ADDR local_in_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR out_bf16_gm,
    int32_t T,
    int32_t H,
    int32_t rank,
    int32_t world_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= T || T <= 0 || H <= 0 || H > 4096 || (H & 15) != 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 64 * 1024);
    uint32_t off = 0;
    auto flagUb = q4u_ub_alloc<int64_t>(ub, 4, off);
    auto inBf16 = q4u_ub_alloc<bfloat16_t>(ub, H, off);
    auto outBf  = q4u_ub_alloc<bfloat16_t>(ub, H, off);
    auto tmpF   = q4u_ub_alloc<float>(ub, H, off);
    auto accF   = q4u_ub_alloc<float>(ub, H, off);

    const bool has_p2p = (world_size > 1 && peer_ptrs_gm != nullptr && epoch_gm != nullptr);
    int64_t data_base = 0;
    uint64_t self_base = 0;
    if (has_p2p) {
        int64_t cur_ep = q4u_load_i64_mte2(epoch_gm, flagUb);
        int32_t slot = static_cast<int32_t>(cur_ep & 3);
        data_base = Q4U_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * Q4U_P2P_DATA_SLOT_BYTES;
        self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
    }
    const int64_t elem_bytes = static_cast<int64_t>(T) * H * 2;

    AscendC::GlobalTensor<bfloat16_t> localG, outG;
    localG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_in_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_bf16_gm));

    for (int32_t r = bid; r < T; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * H;
        if (!has_p2p) {
            AscendC::DataCopy(inBf16, localG[row_off], H);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(outG[row_off], inBf16, H);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            continue;
        }
        // Strict canonical rank order 0..world_size-1 for bit-exact cross-rank parity
        for (int32_t q = 0; q < world_size; ++q) {
            if (q == rank) {
                AscendC::DataCopy(inBf16, localG[row_off], H);
            } else {
                AscendC::GlobalTensor<bfloat16_t> pG;
                pG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(
                    self_base + data_base + static_cast<int64_t>(q) * elem_bytes));
                AscendC::DataCopy(inBf16, pG[row_off], H);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if (q == 0) {
                AscendC::Cast(accF, inBf16, AscendC::RoundMode::CAST_NONE, H);
            } else {
                AscendC::Cast(tmpF, inBf16, AscendC::RoundMode::CAST_NONE, H);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accF, accF, tmpF, H);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::Cast(outBf, accF, AscendC::RoundMode::CAST_RINT, H);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[row_off], outBf, H);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 7. Local BF16 Top-2 Pack: logits[T, vocab_per_rank] -> pack[T, 8] int32 (32B aligned/row)
//    Layout per row: [0]=v1_bits, [1]=v2_bits, [2]=tok1_global, [3]=tok2_global, [4..7]=0
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_bf16_top2_pack(
    GM_ADDR logits_gm,
    GM_ADDR out_pack_gm,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t vocab_offset)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= num_rows || vocab_size < 16 || (vocab_size & 15) != 0) return;

    constexpr int32_t TILE = 2048;
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 32 * 1024);
    uint32_t off = 0;
    auto tileBf16 = q4u_ub_alloc<bfloat16_t>(ub, TILE, off);
    auto tileFp32 = q4u_ub_alloc<float>(ub, TILE, off);
    auto workBuf  = q4u_ub_alloc<float>(ub, TILE, off);
    auto maxBuf   = q4u_ub_alloc<float>(ub, 8, off);
    auto packBuf  = q4u_ub_alloc<int32_t>(ub, 8, off);

    AscendC::GlobalTensor<bfloat16_t> logG;
    AscendC::GlobalTensor<int32_t> outG;
    logG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_pack_gm));

    constexpr float NEG_INF = -3.4028234e38f;

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * vocab_size;
        float best1_v = NEG_INF;
        int32_t best1_i = 0;
        float best2_v = NEG_INF;
        int32_t best2_i = 1;

        for (int32_t c0 = 0; c0 < vocab_size; c0 += TILE) {
            int32_t cn = vocab_size - c0;
            if (cn > TILE) cn = TILE;
            AscendC::DataCopy(tileBf16, logG[row_off + c0], cn);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(tileFp32, tileBf16, AscendC::RoundMode::CAST_NONE, cn);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceMax<float>(maxBuf, tileFp32, workBuf, cn, true);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            float v1 = maxBuf.GetValue(0);
            float idx1_bits = maxBuf.GetValue(1);
            int32_t li1 = static_cast<int32_t>(*reinterpret_cast<uint32_t*>(&idx1_bits));
            if (li1 < 0 || li1 >= cn) li1 = 0;
            int32_t idx1 = c0 + li1;

            if (v1 > best1_v || (v1 == best1_v && idx1 < best1_i)) {
                best2_v = best1_v;
                best2_i = best1_i;
                best1_v = v1;
                best1_i = idx1;

                tileFp32.SetValue(li1, NEG_INF);
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                AscendC::ReduceMax<float>(maxBuf, tileFp32, workBuf, cn, true);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                float tv2 = maxBuf.GetValue(0);
                float tidx2_bits = maxBuf.GetValue(1);
                int32_t li2 = static_cast<int32_t>(*reinterpret_cast<uint32_t*>(&tidx2_bits));
                if (li2 < 0 || li2 >= cn) li2 = (li1 == 0) ? 1 : 0;
                int32_t idx2 = c0 + li2;
                if (tv2 > best2_v || (tv2 == best2_v && idx2 < best2_i)) {
                    best2_v = tv2;
                    best2_i = idx2;
                }
            } else if (v1 > best2_v || (v1 == best2_v && idx1 < best2_i)) {
                best2_v = v1;
                best2_i = idx1;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        int32_t v1_bits = *reinterpret_cast<int32_t*>(&best1_v);
        int32_t v2_bits = *reinterpret_cast<int32_t*>(&best2_v);
        packBuf.SetValue(0, v1_bits);
        packBuf.SetValue(1, v2_bits);
        packBuf.SetValue(2, best1_i + vocab_offset);
        packBuf.SetValue(3, best2_i + vocab_offset);
        packBuf.SetValue(4, 0);
        packBuf.SetValue(5, 0);
        packBuf.SetValue(6, 0);
        packBuf.SetValue(7, 0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(r) * 8], packBuf, 8);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 8. Global TP Top-2 Reduction (reads local_pack + peer staging slots after push_sync)
//    Outputs out_tokens[T, 2] int32 and out_logprobs[T, 2] uint32 (IEEE-754 float bits)
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_tp_top2_reduce(
    GM_ADDR local_pack_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR out_tokens_gm,
    GM_ADDR out_logprobs_gm,
    int32_t T,
    int32_t rank,
    int32_t world_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= T || T <= 0 || world_size <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 8 * 1024);
    uint32_t off = 0;
    auto flagUb = q4u_ub_alloc<int64_t>(ub, 4, off);
    auto inUb   = q4u_ub_alloc<int32_t>(ub, 8, off);
    auto tokUb  = q4u_ub_alloc<int32_t>(ub, 8, off);
    auto lpUb   = q4u_ub_alloc<int32_t>(ub, 8, off);

    const bool has_p2p = (world_size > 1 && peer_ptrs_gm != nullptr && epoch_gm != nullptr);
    int64_t data_base = 0;
    uint64_t self_base = 0;
    if (has_p2p) {
        int64_t cur_ep = q4u_load_i64_mte2(epoch_gm, flagUb);
        int32_t slot = static_cast<int32_t>(cur_ep & 3);
        data_base = Q4U_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * Q4U_P2P_DATA_SLOT_BYTES;
        self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
    }
    const int64_t rank_bytes = static_cast<int64_t>(T) * 32;  // 8 int32 = 32 bytes per row

    AscendC::GlobalTensor<int32_t> localG, tokG, lpG;
    localG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_pack_gm));
    tokG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_tokens_gm));
    lpG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_logprobs_gm));

    AscendC::DataCopyExtParams cp2{1, 8u, 0, 0, 0};
    constexpr float NEG_INF = -3.4028234e38f;

    for (int32_t r = bid; r < T; r += nblocks) {
        float best1_v = NEG_INF;
        int32_t best1_i = 0;
        float best2_v = NEG_INF;
        int32_t best2_i = 1;

        int32_t n_src = has_p2p ? world_size : 1;
        for (int32_t q = 0; q < n_src; ++q) {
            if (!has_p2p || q == rank) {
                AscendC::DataCopy(inUb, localG[static_cast<int64_t>(r) * 8], 8);
            } else {
                AscendC::GlobalTensor<int32_t> pG;
                pG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                    self_base + data_base + static_cast<int64_t>(q) * rank_bytes));
                AscendC::DataCopy(inUb, pG[static_cast<int64_t>(r) * 8], 8);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            int32_t b1 = inUb.GetValue(0);
            int32_t b2 = inUb.GetValue(1);
            int32_t i1 = inUb.GetValue(2);
            int32_t i2 = inUb.GetValue(3);
            float v1 = *reinterpret_cast<float*>(&b1);
            float v2 = *reinterpret_cast<float*>(&b2);

            // Insert (v1, i1)
            if (v1 > best1_v || (v1 == best1_v && i1 < best1_i)) {
                best2_v = best1_v; best2_i = best1_i;
                best1_v = v1;      best1_i = i1;
            } else if (v1 > best2_v || (v1 == best2_v && i1 < best2_i)) {
                best2_v = v1;      best2_i = i1;
            }
            // Insert (v2, i2)
            if (v2 > best1_v || (v2 == best1_v && i2 < best1_i)) {
                best2_v = best1_v; best2_i = best1_i;
                best1_v = v2;      best1_i = i2;
            } else if (v2 > best2_v || (v2 == best2_v && i2 < best2_i)) {
                best2_v = v2;      best2_i = i2;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        int32_t ob1 = *reinterpret_cast<int32_t*>(&best1_v);
        int32_t ob2 = *reinterpret_cast<int32_t*>(&best2_v);
        tokUb.SetValue(0, best1_i);
        tokUb.SetValue(1, best2_i);
        lpUb.SetValue(0, ob1);
        lpUb.SetValue(1, ob2);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopyPad(tokG[static_cast<int64_t>(r) * 2], tokUb, cp2);
        AscendC::DataCopyPad(lpG[static_cast<int64_t>(r) * 2], lpUb, cp2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 9. Zero-SyncAll Pure AIV_ONLY Dv-Split GDN Recurrence (saturates all 48 AIV cores!)
//    Pairs with qwen4_gdn_rmsnorm_gated for zero MIX FFTS+ tax and 8x AIV parallelism at c=1.
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_gdn_recurrence_splitv(
    GM_ADDR qkv_conv_gm,
    GM_ADDR qkvzba_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR y_raw_gm,
    GM_ADDR qsl_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    int32_t is_decode,
    int32_t v_splits)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (v_splits != 2 && v_splits != 4 && v_splits != 8) v_splits = 2;
    const int32_t total = num_seqs * n_v * v_splits;
    if (bid >= total || num_seqs <= 0 || n_v <= 0) return;

    constexpr int32_t GDN_D = 128;
    constexpr int32_t MAX_DV_SUB = 64;
    constexpr int32_t CHUNK_T = 32;
    const int32_t dv_sub = GDN_D / v_splits;
    const int32_t s_elems = dv_sub * GDN_D;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 128 * 1024);

    uint32_t off = 0;
    auto S           = q4u_ub_alloc<float>(ub, MAX_DV_SUB * GDN_D, off);
    auto prod        = q4u_ub_alloc<float>(ub, MAX_DV_SUB * GDN_D, off);
    auto brcFp32     = q4u_ub_alloc<float>(ub, MAX_DV_SUB * 8, off);
    auto qChunkFp32  = q4u_ub_alloc<float>(ub, CHUNK_T * GDN_D, off);
    auto kChunkFp32  = q4u_ub_alloc<float>(ub, CHUNK_T * GDN_D, off);
    auto vChunkBf16  = q4u_ub_alloc<bfloat16_t>(ub, CHUNK_T * MAX_DV_SUB, off);
    auto yChunkBf16  = q4u_ub_alloc<bfloat16_t>(ub, CHUNK_T * MAX_DV_SUB, off);
    auto kvFp32      = q4u_ub_alloc<float>(ub, MAX_DV_SUB, off);
    auto vFp32       = q4u_ub_alloc<float>(ub, MAX_DV_SUB, off);
    auto yFp32       = q4u_ub_alloc<float>(ub, MAX_DV_SUB, off);
    auto tmpFp32     = q4u_ub_alloc<float>(ub, MAX_DV_SUB, off);
    auto redQ        = q4u_ub_alloc<float>(ub, 2 * CHUNK_T, off);
    auto redK        = q4u_ub_alloc<float>(ub, 2 * CHUNK_T, off);
    auto aLogBuf     = q4u_ub_alloc<float>(ub, 64, off);
    auto dtBuf       = q4u_ub_alloc<float>(ub, 64, off);
    auto posChunk    = q4u_ub_alloc<int32_t>(ub, CHUNK_T, off);
    auto bVec        = q4u_ub_alloc<float>(ub, CHUNK_T, off);
    auto aVec        = q4u_ub_alloc<float>(ub, CHUNK_T, off);
    auto betaVec     = q4u_ub_alloc<float>(ub, CHUNK_T, off);
    auto decayVec    = q4u_ub_alloc<float>(ub, CHUNK_T, off);
    auto tmpVec      = q4u_ub_alloc<float>(ub, CHUNK_T, off);
    auto i32Buf      = q4u_ub_alloc<int32_t>(ub, 16, off);

    // Alias dead `prod` (32 KB) during chunk prep
    auto prodBf16    = prod.ReinterpretCast<bfloat16_t>();
    auto qChunkBf16  = prodBf16[0];
    auto kChunkBf16  = prodBf16[CHUNK_T * GDN_D];
    auto baChunkBf16 = prodBf16[2 * CHUNK_T * GDN_D];
    auto baChunkFp32 = prod[5 * 1024];

    AscendC::GlobalTensor<bfloat16_t> qkvG, qkvzbaG, yRawG;
    AscendC::GlobalTensor<float> ssmG, aLogG, dtG;
    AscendC::GlobalTensor<int32_t> qslG, slotG, posG;
    qkvG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_conv_gm));
    qkvzbaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    ssmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_states_gm));
    aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    yRawG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(y_raw_gm));
    qslG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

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
    for (int32_t h = 0; h < n_v; ++h) {
        neg_exp_a[h] = aLogBuf.GetValue(h);
        dt_b[h] = dtBuf.GetValue(h);
    }

    const int32_t v_per_k = n_v / n_k;
    const int32_t k_base_off = n_k * GDN_D;
    const int32_t v_base_off = 2 * n_k * GDN_D;
    const int32_t ba_col_off = conv_dim + n_v * GDN_D;
    const int32_t ba_elems = 2 * n_v;
    const int32_t ba_stride = (ba_elems + 15) & ~15;
    constexpr float Q_SCALE = 0.08838834764831845f;

    AscendC::BinaryRepeatParams repMatVecHalf{1, 1, 1, 8, 16, 0};
    AscendC::BrcbRepeatParams brcParams{1, 8};
    AscendC::BinaryRepeatParams repOuter{1, 1, 0, 16, 0, 1};

    float sp_raw[CHUNK_T], beta_arr[CHUNK_T], decay_arr[CHUNK_T];
    int32_t pos_arr[CHUNK_T];

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t head_task = task / v_splits;
        int32_t vs = task % v_splits;
        int32_t s = head_task / n_v;
        int32_t vh = head_task % n_v;
        int32_t kh = vh / v_per_k;
        int32_t dv0 = vs * dv_sub;

        int32_t q0 = s, q1 = s + 1;
        if (!is_decode) {
            AscendC::DataCopyPad(i32Buf, qslG[s], cp2i32, pad32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            q0 = i32Buf.GetValue(0);
            q1 = i32Buf.GetValue(1);
        }
        int32_t q_len = q1 - q0;
        if (q_len <= 0) continue;

        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);

        int64_t ssm_off =
            (static_cast<int64_t>(slot) * n_v + vh) * (GDN_D * GDN_D) +
            static_cast<int64_t>(dv0) * GDN_D;
        AscendC::DataCopy(S, ssmG[ssm_off], s_elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        for (int32_t rel0 = 0; rel0 < q_len; rel0 += CHUNK_T) {
            int32_t c_len = q_len - rel0;
            if (c_len > CHUNK_T) c_len = CHUNK_T;
            int32_t c_al = (c_len + 7) & ~7;
            int64_t t_base = static_cast<int64_t>(q0 + rel0);

            AscendC::Duplicate(baChunkBf16, static_cast<bfloat16_t>(0), c_len * ba_stride);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            AscendC::DataCopyExtParams cpPos{1, static_cast<uint32_t>(c_len * 4), 0, 0, 0};
            AscendC::DataCopyExtParams cpBaChunk{
                static_cast<uint16_t>(c_len),
                static_cast<uint32_t>(ba_elems * 2),
                static_cast<uint32_t>((proj_dim - ba_elems) * 2), 0, 0};
            AscendC::DataCopyParams cpQkv128{
                static_cast<uint16_t>(c_len),
                static_cast<uint16_t>(GDN_D / 16),
                static_cast<uint16_t>((conv_dim - GDN_D) / 16), 0};
            AscendC::DataCopyParams cpVSub{
                static_cast<uint16_t>(c_len),
                static_cast<uint16_t>(dv_sub / 16),
                static_cast<uint16_t>((conv_dim - dv_sub) / 16), 0};

            AscendC::DataCopyPad(posChunk, posG[t_base], cpPos, pad32);
            AscendC::DataCopyPad(baChunkBf16, qkvzbaG[t_base * proj_dim + ba_col_off], cpBaChunk, padBf16);
            AscendC::DataCopy(qChunkBf16, qkvG[t_base * conv_dim + kh * GDN_D], cpQkv128);
            AscendC::DataCopy(kChunkBf16, qkvG[t_base * conv_dim + k_base_off + kh * GDN_D], cpQkv128);
            AscendC::DataCopy(vChunkBf16, qkvG[t_base * conv_dim + v_base_off + vh * GDN_D + dv0], cpVSub);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(qChunkFp32, qChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * GDN_D);
            AscendC::Cast(kChunkFp32, kChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * GDN_D);
            AscendC::Cast(baChunkFp32, baChunkBf16, AscendC::RoundMode::CAST_NONE, c_len * ba_stride);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(prod[0], qChunkFp32, qChunkFp32, c_len * GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redQ, prod[0], 64, 2 * c_len, 1, 1, 8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(prod[0], kChunkFp32, kChunkFp32, c_len * GDN_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redK, prod[0], 64, 2 * c_len, 1, 1, 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            for (int32_t j = 0; j < c_len; ++j) {
                pos_arr[j] = posChunk.GetValue(j);
                float b_raw = baChunkFp32.GetValue(j * ba_stride + vh);
                float a_raw = baChunkFp32.GetValue(j * ba_stride + n_v + vh);
                float sp_in = a_raw + dt_b[vh];
                sp_raw[j] = sp_in;
                bVec.SetValue(j, -b_raw);
                aVec.SetValue(j, (sp_in > 20.0f) ? 20.0f : sp_in);
                float q_norm = Q_SCALE / sqrt(redQ.GetValue(2 * j) + redQ.GetValue(2 * j + 1) + 1.0e-6f);
                float k_norm = 1.0f / sqrt(redK.GetValue(2 * j) + redK.GetValue(2 * j + 1) + 1.0e-6f);
                AscendC::Muls(qChunkFp32[j * GDN_D], qChunkFp32[j * GDN_D], q_norm, GDN_D);
                AscendC::Muls(kChunkFp32[j * GDN_D], kChunkFp32[j * GDN_D], k_norm, GDN_D);
            }
            for (int32_t j = c_len; j < c_al; ++j) {
                bVec.SetValue(j, 0.0f);
                aVec.SetValue(j, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            AscendC::Exp(tmpVec, bVec, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpVec, tmpVec, 1.0f, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(betaVec, tmpVec, c_al);

            AscendC::Exp(tmpVec, aVec, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpVec, tmpVec, 1.0f, c_al);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(tmpVec, tmpVec, c_al);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            for (int32_t j = 0; j < c_len; ++j) {
                float sp = (sp_raw[j] > 20.0f) ? sp_raw[j] : tmpVec.GetValue(j);
                aVec.SetValue(j, neg_exp_a[vh] * sp);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(decayVec, aVec, c_al);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

            for (int32_t j = 0; j < c_len; ++j) {
                beta_arr[j] = betaVec.GetValue(j);
                decay_arr[j] = decayVec.GetValue(j);
            }
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t j = 0; j < c_len; ++j) {
                int32_t pos = pos_arr[j];
                float beta = beta_arr[j];
                float decay = decay_arr[j];
                auto qRow = qChunkFp32[j * GDN_D];
                auto kRow = kChunkFp32[j * GDN_D];

                if (pos == 0) {
                    AscendC::Duplicate(S, 0.0f, s_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(vFp32, vChunkBf16[j * dv_sub], AscendC::RoundMode::CAST_NONE, dv_sub);
                AscendC::Muls(S, S, decay, s_elems);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(prod, S[0], kRow[0], 64, dv_sub, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(prod, S[64], kRow[64], 64, dv_sub, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(kvFp32, prod, 64, dv_sub, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Sub(tmpFp32, vFp32, kvFp32, dv_sub);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpFp32, tmpFp32, beta, dv_sub);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Brcb(brcFp32, tmpFp32, dv_sub / 8, brcParams);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(S[0], kRow[0], brcFp32, 64, dv_sub, repOuter);
                AscendC::MulAddDst(S[64], kRow[64], brcFp32, 64, dv_sub, repOuter);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(prod, S[0], qRow[0], 64, dv_sub, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::MulAddDst(prod, S[64], qRow[64], 64, dv_sub, repMatVecHalf);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(yFp32, prod, 64, dv_sub, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(yChunkBf16[j * dv_sub], yFp32, AscendC::RoundMode::CAST_RINT, dv_sub);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::DataCopyParams cpYSub{
                static_cast<uint16_t>(c_len),
                static_cast<uint16_t>(dv_sub / 16),
                0,
                static_cast<uint16_t>((n_v * GDN_D - dv_sub) / 16)};
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(yRawG[(t_base * n_v + vh) * GDN_D + dv0], yChunkBf16, cpYSub);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(ssmG[ssm_off], S, s_elems);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// Helper: Sort 512 FP32 values descending with uint32 indices using Sort32 + 2x MrgSort
// ============================================================================
namespace {

__aicore__ inline void q4u_sort512_desc(
    AscendC::LocalTensor<float>& sortA,   // [1024] float (512 pairs) -> output
    AscendC::LocalTensor<float>& sortB,   // [1024] float scratch
    AscendC::LocalTensor<float>& valIn,   // [512] float
    AscendC::LocalTensor<uint32_t>& idxIn // [512] uint32
) {
    // 16 runs of 32
    AscendC::Sort32(sortA, valIn, idxIn, 16);
    AscendC::PipeBarrier<PIPE_V>();
    // Round 1: 4 groups of 4x32 -> 4 runs of 128 in sortB
    uint16_t l32[4] = {32, 32, 32, 32};
    for (int32_t g = 0; g < 4; ++g) {
        int32_t b = g * 256;  // 4 * 32 * 2 = 256 floats
        AscendC::MrgSortSrcList<float> s1(sortA[b], sortA[b + 64], sortA[b + 128], sortA[b + 192]);
        AscendC::MrgSort<float>(sortB[b], s1, AscendC::MrgSort4Info(l32, false, 0xFu, 1));
    }
    AscendC::PipeBarrier<PIPE_V>();
    // Round 2: 1 group of 4x128 -> 1 run of 512 in sortA
    uint16_t l128[4] = {128, 128, 128, 128};
    AscendC::MrgSortSrcList<float> s2(sortB[0], sortB[256], sortB[512], sortB[768]);
    AscendC::MrgSort<float>(sortA[0], s2, AscendC::MrgSort4Info(l128, false, 0xFu, 1));
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

// ============================================================================
// 10. Block-4 Sparse Indexer Top-K (scores_f32 [num_rows, max_blks] -> sparse_blks_i32 [num_rows, topk_blks])
//     Pure AIV_ONLY, handles arbitrary max_blks (e.g. 512..8192) and topk_blks <= 512.
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_topk512_i32(
    GM_ADDR scores_f32_gm,
    GM_ADDR sparse_blks_i32_gm,
    int32_t num_rows,
    int32_t max_blks,
    int32_t topk_blks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= num_rows || num_rows <= 0 || max_blks <= 0 || topk_blks <= 0 || topk_blks > 512) return;

    constexpr int32_t CHUNK = 512;
    constexpr float NEG_INF = -3.4028234e38f;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto valIn      = q4u_ub_alloc<float>(ub, CHUNK, off);          // 2 KB
    auto idxIn      = q4u_ub_alloc<uint32_t>(ub, CHUNK, off);       // 2 KB
    auto sortA      = q4u_ub_alloc<float>(ub, CHUNK * 2, off);      // 4 KB
    auto sortB      = q4u_ub_alloc<float>(ub, CHUNK * 2, off);      // 4 KB
    auto bestSorted = q4u_ub_alloc<float>(ub, CHUNK * 2, off);      // 4 KB
    auto merged     = q4u_ub_alloc<float>(ub, CHUNK * 4, off);      // 8 KB
    auto extVal     = q4u_ub_alloc<float>(ub, CHUNK, off);          // 2 KB
    auto extIdx     = q4u_ub_alloc<uint32_t>(ub, CHUNK, off);       // 2 KB

    AscendC::GlobalTensor<float> scG;
    AscendC::GlobalTensor<int32_t> outG;
    scG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scores_f32_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sparse_blks_i32_gm));

    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyExtParams cpOut{1, static_cast<uint32_t>(topk_blks * 4), 0, 0, 0};
    const bool aligned_out = ((topk_blks & 7) == 0);
    uint16_t l512[4] = {512, 512, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * max_blks;
        const bool row_aligned = ((row_off & 7) == 0);
        for (int32_t c0 = 0; c0 < max_blks; c0 += CHUNK) {
            int32_t cn = max_blks - c0;
            if (cn > CHUNK) cn = CHUNK;
            if (cn == CHUNK && row_aligned) {
                AscendC::DataCopy(valIn, scG[row_off + c0], CHUNK);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                for (int32_t j = 0; j < CHUNK; ++j) {
                    idxIn.SetValue(j, static_cast<uint32_t>(c0 + j));
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            } else {
                if (cn < CHUNK) {
                    AscendC::Duplicate(valIn, NEG_INF, CHUNK);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                }
                AscendC::DataCopyExtParams cpIn{1, static_cast<uint32_t>(cn * 4), 0, 0, 0};
                AscendC::DataCopyPad(valIn, scG[row_off + c0], cpIn, padF32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                for (int32_t j = 0; j < CHUNK; ++j) {
                    idxIn.SetValue(j, static_cast<uint32_t>(c0 + j));
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                if (cn < CHUNK) {
                    int32_t tail_end = (cn + 7) & ~7;
                    for (int32_t j = cn; j < tail_end; ++j) {
                        valIn.SetValue(j, NEG_INF);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            }

            q4u_sort512_desc(sortA, sortB, valIn, idxIn);

            if (c0 == 0) {
                AscendC::Adds(bestSorted, sortA, 0.0f, CHUNK * 2);
            } else {
                AscendC::MrgSortSrcList<float> sm(bestSorted[0], sortA[0], sortA[0], sortA[0]);
                AscendC::MrgSort<float>(merged[0], sm, AscendC::MrgSort4Info(l512, false, 0x3u, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(bestSorted, merged, 0.0f, CHUNK * 2);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        }

        AscendC::Extract(extVal, extIdx, bestSorted, 16);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        int64_t dst_off = static_cast<int64_t>(r) * topk_blks;
        if (aligned_out) {
            AscendC::DataCopy(outG[dst_off], extIdx.ReinterpretCast<int32_t>(), topk_blks);
        } else {
            AscendC::DataCopyPad(outG[dst_off], extIdx.ReinterpretCast<int32_t>(), cpOut);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
}

// ============================================================================
// 11. Local Top-128 Candidate + Full-Vocab Partition Prep (with optional sparse penalty & bitmask)
//     Outputs pack[T, 264] int32: [0..127]=val_f32_bits, [128..255]=global_id,
//                                 [256]=local_max_bits, [257]=local_sum_exp_bits, [258..263]=0
// ============================================================================
__aicore__ inline void q4u_load_sample_tile(
    AscendC::GlobalTensor<bfloat16_t>& logG,
    AscendC::GlobalTensor<uint32_t>& mBitsG,
    AscendC::LocalTensor<bfloat16_t>& tileBf16,
    AscendC::LocalTensor<float>& tileFp32,
    AscendC::LocalTensor<int32_t>& penColsUb,
    AscendC::LocalTensor<float>& penValsUb,
    AscendC::LocalTensor<uint32_t>& maskWords,
    AscendC::DataCopyPadExtParams<uint32_t>& padU32,
    int64_t row_off,
    int64_t mask_row_off,
    int32_t vocab_offset,
    int32_t mask_stride_words,
    int32_t n_pen,
    bool row_mask,
    int32_t c0,
    int32_t cn)
{
    constexpr int32_t CHUNK = 512;
    constexpr float NEG_INF = -3.4028234e38f;
    AscendC::DataCopy(tileBf16, logG[row_off + c0], cn);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(tileFp32, tileBf16, AscendC::RoundMode::CAST_NONE, cn);
    if (cn < CHUNK || n_pen > 0 || row_mask) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (int32_t j = cn; j < CHUNK; ++j) {
            tileFp32.SetValue(j, NEG_INF);
        }
        for (int32_t p = 0; p < n_pen; ++p) {
            int32_t col = penColsUb.GetValue(p);
            if (col >= c0 && col < c0 + cn) {
                int32_t lc = col - c0;
                tileFp32.SetValue(lc, tileFp32.GetValue(lc) - penValsUb.GetValue(p));
            }
        }
        if (row_mask) {
            int32_t g0 = vocab_offset + c0;
            int32_t w0 = g0 >> 5;
            int32_t w1 = (g0 + cn - 1) >> 5;
            int32_t nw = w1 - w0 + 1;
            if (w0 < mask_stride_words) {
                int32_t avail_w = mask_stride_words - w0;
                if (nw > avail_w) nw = avail_w;
                if (nw > 32) nw = 32;
                AscendC::DataCopyExtParams cpM{1, static_cast<uint32_t>(nw * 4), 0, 0, 0};
                AscendC::DataCopyPad(maskWords, mBitsG[mask_row_off + w0], cpM, padU32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                for (int32_t j = 0; j < cn; ++j) {
                    int32_t gid = g0 + j;
                    int32_t wi = (gid >> 5) - w0;
                    uint32_t word = (wi >= 0 && wi < nw) ? maskWords.GetValue(wi) : 0u;
                    if (((word >> (gid & 31)) & 1u) == 0u) {
                        tileFp32.SetValue(j, NEG_INF);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            } else {
                for (int32_t j = 0; j < cn; ++j) tileFp32.SetValue(j, NEG_INF);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    } else {
        AscendC::PipeBarrier<PIPE_V>();
    }
}

extern "C" __global__ __aicore__ void raw_910c_q4_local_sample_topk128(
    GM_ADDR logits_bf16_gm,
    GM_ADDR temps_f32_gm,
    GM_ADDR pen_cols_i32_gm,
    GM_ADDR pen_vals_f32_gm,
    GM_ADDR pen_cnt_i32_gm,
    GM_ADDR mask_flags_u8_gm,
    GM_ADDR mask_bits_u32_gm,
    GM_ADDR out_pack_i32_gm,
    int32_t T,
    int32_t vocab_per_rank,
    int32_t vocab_offset,
    int32_t max_pen,
    int32_t mask_stride_words,
    int32_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= T || T <= 0 || vocab_per_rank < 16 || (vocab_per_rank & 15) != 0) return;

    constexpr int32_t CHUNK = 512;
    constexpr int32_t TOPK = 128;
    constexpr int32_t PACK_WORDS = 264;
    constexpr float NEG_INF = -3.4028234e38f;

    const bool has_pen  = ((flags & 1) != 0) && pen_cols_i32_gm && pen_vals_f32_gm && pen_cnt_i32_gm && max_pen > 0;
    const bool has_mask = ((flags & 2) != 0) && mask_flags_u8_gm && mask_bits_u32_gm && mask_stride_words > 0;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 80 * 1024);
    uint32_t off = 0;
    auto tileBf16   = q4u_ub_alloc<bfloat16_t>(ub, CHUNK, off);     // 1 KB
    auto tileFp32   = q4u_ub_alloc<float>(ub, CHUNK, off);          // 2 KB
    auto workFp32   = q4u_ub_alloc<float>(ub, CHUNK, off);          // 2 KB
    auto idxIn      = q4u_ub_alloc<uint32_t>(ub, CHUNK, off);       // 2 KB
    auto sortA      = q4u_ub_alloc<float>(ub, CHUNK * 2, off);      // 4 KB
    auto sortB      = q4u_ub_alloc<float>(ub, CHUNK * 2, off);      // 4 KB
    auto bestSorted = q4u_ub_alloc<float>(ub, TOPK * 2, off);       // 1 KB
    auto merged     = q4u_ub_alloc<float>(ub, TOPK * 4, off);       // 2 KB
    auto extVal     = q4u_ub_alloc<float>(ub, TOPK, off);           // 512 B
    auto extIdx     = q4u_ub_alloc<uint32_t>(ub, TOPK, off);        // 512 B
    auto packOut    = q4u_ub_alloc<int32_t>(ub, PACK_WORDS, off);   // 1056 B
    auto redBuf     = q4u_ub_alloc<float>(ub, 16, off);             // 64 B
    auto scalarF    = q4u_ub_alloc<float>(ub, 8, off);              // 32 B
    auto scalarI    = q4u_ub_alloc<int32_t>(ub, 8, off);            // 32 B
    auto flagU8     = q4u_ub_alloc<uint8_t>(ub, 32, off);           // 32 B
    auto maskWords  = q4u_ub_alloc<uint32_t>(ub, 32, off);          // 128 B (16 words cover 512 tokens)
    constexpr int32_t MAX_UB_PEN = 2048;
    auto penColsUb  = q4u_ub_alloc<int32_t>(ub, MAX_UB_PEN, off);   // 8 KB
    auto penValsUb  = q4u_ub_alloc<float>(ub, MAX_UB_PEN, off);     // 8 KB

    AscendC::GlobalTensor<bfloat16_t> logG;
    AscendC::GlobalTensor<float> tempG, penVG;
    AscendC::GlobalTensor<int32_t> penCG, penNG, outG;
    AscendC::GlobalTensor<uint8_t> mFlagG;
    AscendC::GlobalTensor<uint32_t> mBitsG;
    logG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(logits_bf16_gm));
    tempG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(temps_f32_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_pack_i32_gm));
    if (has_pen) {
        penCG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pen_cols_i32_gm));
        penVG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pen_vals_f32_gm));
        penNG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pen_cnt_i32_gm));
    }
    if (has_mask) {
        mFlagG.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask_flags_u8_gm));
        mBitsG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(mask_bits_u32_gm));
    }

    AscendC::DataCopyExtParams cp1f{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1u8{1, 1u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint8_t> padU8{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint32_t> padU32{false, 0, 0, 0};
    uint16_t l128[4] = {128, 128, 0, 0};

    for (int32_t r = bid; r < T; r += nblocks) {
        // Load per-row temperature, penalty count, and mask flag
        AscendC::DataCopyPad(scalarF, tempG[r], cp1f, padF32);
        int32_t n_pen = 0;
        bool row_mask = false;
        if (has_pen) {
            AscendC::DataCopyPad(scalarI, penNG[r], cp1f, padI32);
        }
        if (has_mask) {
            AscendC::DataCopyPad(flagU8, mFlagG[r], cp1u8, padU8);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        float temp = scalarF.GetValue(0);
        if (has_pen) {
            n_pen = scalarI.GetValue(0);
            if (n_pen > max_pen) n_pen = max_pen;
            if (n_pen > MAX_UB_PEN) n_pen = MAX_UB_PEN;
            if (n_pen > 0) {
                AscendC::DataCopyExtParams cpP{1, static_cast<uint32_t>(n_pen * 4), 0, 0, 0};
                int64_t p_off = static_cast<int64_t>(r) * max_pen;
                AscendC::DataCopyPad(penColsUb, penCG[p_off], cpP, padI32);
                AscendC::DataCopyPad(penValsUb, penVG[p_off], cpP, padF32);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            }
        }
        if (has_mask) {
            row_mask = (flagU8.GetValue(0) != 0);
        }

        int64_t row_off = static_cast<int64_t>(r) * vocab_per_rank;
        int64_t mask_row_off = static_cast<int64_t>(r) * mask_stride_words;
        float local_max = NEG_INF;

        // Pass 1: Extract exact local Top-128 & local_max across all vocab_per_rank logits
        for (int32_t c0 = 0; c0 < vocab_per_rank; c0 += CHUNK) {
            int32_t cn = vocab_per_rank - c0;
            if (cn > CHUNK) cn = CHUNK;
            q4u_load_sample_tile(logG, mBitsG, tileBf16, tileFp32, penColsUb, penValsUb, maskWords, padU32,
                                 row_off, mask_row_off, vocab_offset, mask_stride_words, n_pen, row_mask, c0, cn);
            for (int32_t j = 0; j < CHUNK; ++j) {
                idxIn.SetValue(j, static_cast<uint32_t>(c0 + j));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

            q4u_sort512_desc(sortA, sortB, tileFp32, idxIn);

            if (c0 == 0) {
                AscendC::Adds(bestSorted, sortA, 0.0f, TOPK * 2);
            } else {
                AscendC::MrgSortSrcList<float> sm(bestSorted[0], sortA[0], sortA[0], sortA[0]);
                AscendC::MrgSort<float>(merged[0], sm, AscendC::MrgSort4Info(l128, false, 0x3u, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(bestSorted, merged, 0.0f, TOPK * 2);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        }

        AscendC::Extract(extVal, extIdx, bestSorted, 4);  // 4 * 32 = 128
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        local_max = extVal.GetValue(0);

        // Pass 2: Exact full-vocab local_sum_exp (only when temperature > 0 and local_max > NEG_INF/2)
        float local_sum_exp = 0.0f;
        if (temp > 0.0f && local_max > -1.0e30f) {
            float safe_temp = (temp < 1.0e-6f) ? 1.0e-6f : temp;
            float inv_temp = 1.0f / safe_temp;
            for (int32_t c0 = 0; c0 < vocab_per_rank; c0 += CHUNK) {
                int32_t cn = vocab_per_rank - c0;
                if (cn > CHUNK) cn = CHUNK;
                q4u_load_sample_tile(logG, mBitsG, tileBf16, tileFp32, penColsUb, penValsUb, maskWords, padU32,
                                     row_off, mask_row_off, vocab_offset, mask_stride_words, n_pen, row_mask, c0, cn);
                AscendC::Adds(tileFp32, tileFp32, -local_max, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tileFp32, tileFp32, inv_temp, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(tileFp32, tileFp32, -88.0f, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tileFp32, tileFp32, CHUNK);
                if (cn < CHUNK) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                    for (int32_t j = cn; j < CHUNK; ++j) tileFp32.SetValue(j, 0.0f);
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
                } else {
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::WholeReduceSum(redBuf, tileFp32, 64, 8, 1, 1, 8);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                for (int32_t g = 0; g < 8; ++g) {
                    local_sum_exp += redBuf.GetValue(g);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        // Pack 264 int32s: [0..127]=val_bits, [128..255]=global_id, [256]=max_bits, [257]=sum_bits
        for (int32_t j = 0; j < TOPK; ++j) {
            float v = extVal.GetValue(j);
            int32_t vb = *reinterpret_cast<int32_t*>(&v);
            int32_t gi = static_cast<int32_t>(extIdx.GetValue(j)) + vocab_offset;
            packOut.SetValue(j, vb);
            packOut.SetValue(TOPK + j, gi);
        }
        packOut.SetValue(256, *reinterpret_cast<int32_t*>(&local_max));
        packOut.SetValue(257, *reinterpret_cast<int32_t*>(&local_sum_exp));
        for (int32_t j = 258; j < PACK_WORDS; ++j) packOut.SetValue(j, 0);

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(r) * PACK_WORDS], packOut, PACK_WORDS);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
}

// ============================================================================
// 12. Gather P2P-exchanged sample candidate rows from all ranks into [T, world_size, 264] int32
// ============================================================================
extern "C" __global__ __aicore__ void raw_910c_q4_p2p_gather_sample_pack(
    GM_ADDR local_pack_gm,
    GM_ADDR peer_ptrs_gm,
    GM_ADDR epoch_gm,
    GM_ADDR gathered_out_gm,
    int32_t T,
    int32_t pack_words,
    int32_t rank,
    int32_t world_size)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t total = T * world_size;
    if (bid >= total || T <= 0 || world_size <= 0 || pack_words <= 0 || (pack_words & 7) != 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * 1024);
    uint32_t off = 0;
    auto flagUb = q4u_ub_alloc<int64_t>(ub, 4, off);
    auto buf    = q4u_ub_alloc<int32_t>(ub, pack_words, off);

    const bool has_p2p = (world_size > 1 && peer_ptrs_gm != nullptr && epoch_gm != nullptr);
    int64_t data_base = 0;
    uint64_t self_base = 0;
    if (has_p2p) {
        int64_t cur_ep = q4u_load_i64_mte2(epoch_gm, flagUb);
        int32_t slot = static_cast<int32_t>(cur_ep & 3);
        data_base = Q4U_P2P_DATA_BASE_OFF + static_cast<int64_t>(slot) * Q4U_P2P_DATA_SLOT_BYTES;
        self_base = reinterpret_cast<__gm__ uint64_t*>(peer_ptrs_gm)[rank];
    }
    const int64_t rank_bytes = static_cast<int64_t>(T) * pack_words * 4;

    AscendC::GlobalTensor<int32_t> localG, outG;
    localG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_pack_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(gathered_out_gm));

    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t r = task / world_size;
        int32_t q = task % world_size;
        if (!has_p2p || q == rank) {
            AscendC::DataCopy(buf, localG[static_cast<int64_t>(r) * pack_words], pack_words);
        } else {
            AscendC::GlobalTensor<int32_t> pG;
            pG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(
                self_base + data_base + static_cast<int64_t>(q) * rank_bytes));
            AscendC::DataCopy(buf, pG[static_cast<int64_t>(r) * pack_words], pack_words);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        AscendC::DataCopy(outG[static_cast<int64_t>(task) * pack_words], buf, pack_words);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}

// ============================================================================
// 13. Fused Pure AIV_ONLY GDN Decode (q_len == 1, Ring4 conv_states):
//     Fuses causal conv1d + SiLU + Ring4 conv_state writeback + Q/K L2 norm +
//     beta/decay + 128x128 FP32 delta recurrence + gated RMSNorm in 1 kernel!
//     - Eliminates 36 kernel launches + 36 gdn_conv_out_buf HBM round-trips
//     - Overlaps 64 KB S HBM load with conv1d + L2 norm + beta/decay + z-gate
//     - Overlaps 64 KB S HBM store with y = S @ q + gated RMSNorm
//     - 0-ULP bit-exact with unfused qwen4_gdn_conv1d + qwen4_gdn_delta_recurrence_gated_norm
// ============================================================================
namespace {

__aicore__ inline void q4u_vec_sigmoid(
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

__aicore__ inline void q4u_vec_silu(
    AscendC::LocalTensor<float>& dst,
    AscendC::LocalTensor<float>& src,
    AscendC::LocalTensor<float>& tmp,
    int32_t count)
{
    q4u_vec_sigmoid(tmp, src, tmp, count);
    AscendC::Mul(dst, src, tmp, count);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void q4u_conv1d_128_exact(
    AscendC::LocalTensor<float>& outF32,
    AscendC::LocalTensor<bfloat16_t>& stBf16,
    AscendC::LocalTensor<bfloat16_t>& xBf16,
    AscendC::LocalTensor<float>& wF32,
    AscendC::LocalTensor<float>& tmpF32,
    AscendC::LocalTensor<float>& tmp2F32,
    AscendC::LocalTensor<bfloat16_t>& roundBf16,
    int32_t pos)
{
    constexpr int32_t D = 128;
    if (pos >= 3) {
        AscendC::Cast(tmpF32, stBf16[0], AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(outF32, tmpF32, wF32[0], D);
    } else {
        AscendC::Duplicate(outF32, 0.0f, D);
    }
    AscendC::PipeBarrier<PIPE_V>();

    if (pos >= 2) {
        AscendC::Cast(tmpF32, stBf16[D], AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpF32, tmpF32, wF32[D], D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(outF32, outF32, tmpF32, D);
        AscendC::PipeBarrier<PIPE_V>();
    }

    if (pos >= 1) {
        AscendC::Cast(tmpF32, stBf16[2 * D], AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpF32, tmpF32, wF32[2 * D], D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(outF32, outF32, tmpF32, D);
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::Cast(tmpF32, xBf16, AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmpF32, tmpF32, wF32[3 * D], D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(outF32, outF32, tmpF32, D);
    AscendC::PipeBarrier<PIPE_V>();

    q4u_vec_silu(outF32, outF32, tmp2F32, D);
    // Match BF16 rounding point between separate conv1d and recurrence (0-ULP bit-exact!)
    AscendC::Cast(roundBf16, outF32, AscendC::RoundMode::CAST_RINT, D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(outF32, roundBf16, AscendC::RoundMode::CAST_NONE, D);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

extern "C" __global__ __aicore__ void raw_910c_q4_gdn_decode_fused(
    GM_ADDR qkvzba_gm,
    GM_ADDR conv_w_gm,
    GM_ADDR conv_states_gm,
    GM_ADDR ssm_states_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR out_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR positions_gm,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t D = 128;
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t total = num_seqs * n_v;
    if (bid >= total || num_seqs <= 0 || n_k <= 0 || n_v <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 148 * 1024);
    uint32_t off = 0;

    auto S        = q4u_ub_alloc<float>(ub, D * D, off);         // 64 KB
    auto prod     = q4u_ub_alloc<float>(ub, D * 64, off);        // 32 KB
    auto brcFp32  = q4u_ub_alloc<float>(ub, D * 8, off);         // 4 KB
    auto wQ_f32   = q4u_ub_alloc<float>(ub, 4 * D, off);         // 2 KB
    auto wK_f32   = q4u_ub_alloc<float>(ub, 4 * D, off);         // 2 KB
    auto wV_f32   = q4u_ub_alloc<float>(ub, 4 * D, off);         // 2 KB
    auto wTmpBf16 = q4u_ub_alloc<bfloat16_t>(ub, 12 * D, off);   // 3 KB
    auto stQ_bf16 = q4u_ub_alloc<bfloat16_t>(ub, 3 * D, off);    // 768 B
    auto stK_bf16 = q4u_ub_alloc<bfloat16_t>(ub, 3 * D, off);    // 768 B
    auto stV_bf16 = q4u_ub_alloc<bfloat16_t>(ub, 3 * D, off);    // 768 B
    auto xQ_bf16  = q4u_ub_alloc<bfloat16_t>(ub, D, off);        // 256 B
    auto xK_bf16  = q4u_ub_alloc<bfloat16_t>(ub, D, off);        // 256 B
    auto xV_bf16  = q4u_ub_alloc<bfloat16_t>(ub, D, off);        // 256 B
    auto zBf16    = q4u_ub_alloc<bfloat16_t>(ub, D, off);        // 256 B
    auto outBf16  = q4u_ub_alloc<bfloat16_t>(ub, D, off);        // 256 B
    auto baBf16   = q4u_ub_alloc<bfloat16_t>(ub, 128, off);      // 256 B
    auto baFp32   = q4u_ub_alloc<float>(ub, 128, off);           // 512 B
    auto qFp32    = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto kFp32    = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto vFp32    = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto zFp32    = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto yFp32    = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto kvFp32   = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto nwFp32   = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto tmpFp32  = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto tmp2Fp32 = q4u_ub_alloc<float>(ub, D, off);             // 512 B
    auto aLogBuf  = q4u_ub_alloc<float>(ub, 64, off);            // 256 B
    auto dtBuf    = q4u_ub_alloc<float>(ub, 64, off);            // 256 B
    auto red      = q4u_ub_alloc<float>(ub, 64, off);            // 256 B
    auto scVec    = q4u_ub_alloc<float>(ub, 16, off);            // 64 B
    auto scTmp    = q4u_ub_alloc<float>(ub, 16, off);            // 64 B
    auto i32Buf   = q4u_ub_alloc<int32_t>(ub, 16, off);          // 64 B

    AscendC::GlobalTensor<bfloat16_t> qkvzbaG, convWG, convStG, outG;
    AscendC::GlobalTensor<float> ssmG, aLogG, dtG, nwG;
    AscendC::GlobalTensor<int32_t> slotG, posG;
    qkvzbaG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkvzba_gm));
    convWG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_gm));
    convStG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_states_gm));
    ssmG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_states_gm));
    aLogG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    dtG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    nwG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_gm));
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));

    int32_t ba_elems = 2 * n_v;
    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cpNvF32{1, static_cast<uint32_t>(n_v * 4), 0, 0, 0};
    AscendC::DataCopyExtParams cp2NvBf16{1, static_cast<uint32_t>(ba_elems * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cp128Bf16{1, 256u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> padF32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<bfloat16_t> padBf16{false, 0, 0, 0};

    // Load per-layer constants once per core
    AscendC::Duplicate(aLogBuf, 0.0f, 64);
    AscendC::Duplicate(dtBuf, 0.0f, 64);
    AscendC::Duplicate(scVec, 0.0f, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::DataCopy(nwFp32, nwG, D);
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

    float neg_exp_a[64], dt_b[64];
    for (int32_t h = 0; h < n_v; ++h) {
        neg_exp_a[h] = aLogBuf.GetValue(h);
        dt_b[h] = dtBuf.GetValue(h);
    }

    const int32_t v_per_k = n_v / n_k;
    const int32_t k_base_off = n_k * D;
    const int32_t v_base_off = 2 * n_k * D;
    const int32_t ba_col_off = conv_dim + n_v * D;
    constexpr float Q_SCALE = 0.08838834764831845f;  // 128^-0.5

    AscendC::BinaryRepeatParams repMatVecHalf{1, 1, 1, 8, 16, 0};
    AscendC::BrcbRepeatParams brcParams{1, 8};
    AscendC::BinaryRepeatParams repOuter{1, 1, 0, 16, 0, 1};

    int32_t loaded_vh = -1;
    int32_t loaded_kh = -1;

    // Group by vh so conv_w stays cached in UB across multi-wave batches (B=16, 32)!
    for (int32_t task = bid; task < total; task += nblocks) {
        int32_t vh = task / num_seqs;
        int32_t s  = task % num_seqs;
        int32_t kh = vh / v_per_k;

        // 1. Load slot & pos
        AscendC::DataCopyPad(i32Buf, slotG[s], cp1i32, pad32);
        AscendC::DataCopyPad(i32Buf[8], posG[s], cp1i32, pad32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t slot = i32Buf.GetValue(0);
        int32_t pos  = i32Buf.GetValue(8);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);

        const int32_t q_col = kh * D;
        const int32_t k_col = k_base_off + kh * D;
        const int32_t v_col = v_base_off + vh * D;
        const int64_t p_row = static_cast<int64_t>(s) * proj_dim;
        const int64_t cst_slot_base = static_cast<int64_t>(slot) * 4 * conv_dim;
        const int64_t ssm_off = (static_cast<int64_t>(slot) * n_v + vh) * (D * D);

        // 2. Load conv_w (only on first task or when vh/kh changes)
        if (vh != loaded_vh) {
            if (kh != loaded_kh) {
                for (int32_t t = 0; t < 4; ++t) {
                    int64_t tw = static_cast<int64_t>(t) * conv_dim;
                    AscendC::DataCopy(wTmpBf16[t * D], convWG[tw + q_col], D);
                    AscendC::DataCopy(wTmpBf16[(4 + t) * D], convWG[tw + k_col], D);
                }
            }
            for (int32_t t = 0; t < 4; ++t) {
                int64_t tw = static_cast<int64_t>(t) * conv_dim;
                AscendC::DataCopy(wTmpBf16[(8 + t) * D], convWG[tw + v_col], D);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            if (kh != loaded_kh) {
                AscendC::Cast(wQ_f32, wTmpBf16[0], AscendC::RoundMode::CAST_NONE, 4 * D);
                AscendC::Cast(wK_f32, wTmpBf16[4 * D], AscendC::RoundMode::CAST_NONE, 4 * D);
                loaded_kh = kh;
            }
            AscendC::Cast(wV_f32, wTmpBf16[8 * D], AscendC::RoundMode::CAST_NONE, 4 * D);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            loaded_vh = vh;
        }

        // 3. Issue tiny MTE2 loads FIRST (xQ/xK/xV/z/ba + ring4 conv history taps),
        //    THEN immediately fire the 64 KB S load on MTE2 so conv1d/L2-norm/beta/decay/z-gate
        //    execute 100% OVERLAPPED with the 64 KB S DMA!
        AscendC::DataCopyPad(xQ_bf16, qkvzbaG[p_row + q_col], cp128Bf16, padBf16);
        AscendC::DataCopyPad(xK_bf16, qkvzbaG[p_row + k_col], cp128Bf16, padBf16);
        AscendC::DataCopyPad(xV_bf16, qkvzbaG[p_row + v_col], cp128Bf16, padBf16);
        AscendC::DataCopyPad(zBf16,   qkvzbaG[p_row + conv_dim + vh * D], cp128Bf16, padBf16);
        AscendC::DataCopyPad(baBf16,  qkvzbaG[p_row + ba_col_off], cp2NvBf16, padBf16);

        for (int32_t tap = 0; tap < 3; ++tap) {
            int32_t lag = 3 - tap;
            if (pos >= lag) {
                int64_t rbase = cst_slot_base + static_cast<int64_t>((pos - lag) & 3) * conv_dim;
                AscendC::DataCopy(stQ_bf16[tap * D], convStG[rbase + q_col], D);
                AscendC::DataCopy(stK_bf16[tap * D], convStG[rbase + k_col], D);
                AscendC::DataCopy(stV_bf16[tap * D], convStG[rbase + v_col], D);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID4);

        // Kick off 64 KB S load asynchronously (skip HBM load if pos == 0!)
        if (pos != 0) {
            AscendC::DataCopy(S, ssmG[ssm_off], D * D);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }

        // 4. Write new Ring4 conv_state slot (pos & 3) asynchronously on MTE3 (zero race: disjoint from pos-3..pos-1!)
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID4);
        {
            int64_t wbase = cst_slot_base + static_cast<int64_t>(pos & 3) * conv_dim;
            if ((vh % v_per_k) == 0) {
                AscendC::DataCopy(convStG[wbase + q_col], xQ_bf16, D);
                AscendC::DataCopy(convStG[wbase + k_col], xK_bf16, D);
            }
            AscendC::DataCopy(convStG[wbase + v_col], xV_bf16, D);
        }

        // 5. Compute causal conv1d + SiLU (0-ULP bit-exact) + Q/K L2 norm + beta/decay + z-gate
        //    while 64 KB S streams in on MTE2!
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        q4u_conv1d_128_exact(qFp32, stQ_bf16, xQ_bf16, wQ_f32, tmpFp32, tmp2Fp32, outBf16, pos);
        q4u_conv1d_128_exact(kFp32, stK_bf16, xK_bf16, wK_f32, tmpFp32, tmp2Fp32, outBf16, pos);
        q4u_conv1d_128_exact(vFp32, stV_bf16, xV_bf16, wV_f32, tmpFp32, tmp2Fp32, outBf16, pos);

        AscendC::Cast(zFp32, zBf16, AscendC::RoundMode::CAST_NONE, D);
        AscendC::Cast(baFp32, baBf16, AscendC::RoundMode::CAST_NONE, 128);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(tmpFp32, qFp32, qFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(red[0], tmpFp32, 64, 2, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpFp32, kFp32, kFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(red[8], tmpFp32, 64, 2, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float q_norm = Q_SCALE / sqrt(red.GetValue(0) + red.GetValue(1) + 1.0e-6f);
        float k_norm = 1.0f / sqrt(red.GetValue(8) + red.GetValue(9) + 1.0e-6f);
        float b_raw = baFp32.GetValue(vh);
        float a_raw = baFp32.GetValue(n_v + vh);
        float sp_in = a_raw + dt_b[vh];

        scVec.SetValue(0, -b_raw);
        scVec.SetValue(1, (sp_in > 20.0f) ? 20.0f : sp_in);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

        AscendC::Muls(qFp32, qFp32, q_norm, D);
        AscendC::Muls(kFp32, kFp32, k_norm, D);
        AscendC::Exp(scTmp, scVec, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(scTmp, scTmp, 1.0f, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(scVec, scTmp, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Ln(scTmp, scTmp, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

        // Precompute z-gate right here while scalar sync finishes & S arrives!
        if (gate_is_sigmoid) {
            q4u_vec_sigmoid(zFp32, zFp32, tmpFp32, D);
        } else {
            q4u_vec_silu(zFp32, zFp32, tmpFp32, D);
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        float beta = scVec.GetValue(0);
        float sp = (sp_in > 20.0f) ? sp_in : scTmp.GetValue(1);
        scVec.SetValue(0, neg_exp_a[vh] * sp);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
        AscendC::Exp(scVec, scVec, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        float decay = scVec.GetValue(0);

        // 6. Wait for 64 KB S (or zero-init on pos == 0), then run delta recurrence!
        if (pos == 0) {
            AscendC::Duplicate(S[0], 0.0f, 8192);
            AscendC::Duplicate(S[8192], 0.0f, 8192);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }

        AscendC::Muls(S[0], S[0], decay, 8192);
        AscendC::Muls(S[8192], S[8192], decay, 8192);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(prod, S[0], kFp32[0], 64, D, repMatVecHalf);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::MulAddDst(prod, S[64], kFp32[64], 64, D, repMatVecHalf);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(kvFp32, prod, 64, D, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Sub(tmpFp32, vFp32, kvFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(tmpFp32, tmpFp32, beta, D);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Brcb(brcFp32, tmpFp32, D / 8, brcParams);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::MulAddDst(S[0], kFp32[0], brcFp32, 64, D, repOuter);
        AscendC::MulAddDst(S[64], kFp32[64], brcFp32, 64, D, repOuter);
        AscendC::PipeBarrier<PIPE_V>();

        // 7. Fire 64 KB S writeback to HBM IMMEDIATELY on MTE3, overlapped with y = S @ q + gated RMSNorm!
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::DataCopy(ssmG[ssm_off], S, D * D);

        AscendC::Mul(prod, S[0], qFp32[0], 64, D, repMatVecHalf);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::MulAddDst(prod, S[64], qFp32[64], 64, D, repMatVecHalf);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(yFp32, prod, 64, D, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpFp32, yFp32, yFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum(red, tmpFp32, 64, 2, 1, 1, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float inv_rms = 1.0f / sqrt((red.GetValue(0) + red.GetValue(1)) * (1.0f / 128.0f) + eps);

        AscendC::Muls(yFp32, yFp32, inv_rms, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yFp32, outBf16, AscendC::RoundMode::CAST_NONE, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(yFp32, yFp32, nwFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(yFp32, yFp32, zFp32, D);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(outBf16, yFp32, AscendC::RoundMode::CAST_RINT, D);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
        AscendC::DataCopy(outG[(static_cast<int64_t>(s) * n_v + vh) * D], outBf16, D);

        // Drain MTE3 & V before next task reuses UB buffers
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID5);
    }
}

// ============================================================================
// 14. Fused Pure AIV_ONLY QSA Decode Prologue (q_len == 1, num_rows == num_seqs):
//     1 single burst load of qkv_idx[r] + Q/K/idx_q GemmaRMSNorm + NeoX RoPE(64)
//     + KV scatter + fused Block-4 idx_k tail/compress in ONE kernel!
//     Eliminates 12 AIV launches + 12x12 serial tiny-DMA stalls per decode step (0-ULP!).
// ============================================================================
namespace {

__aicore__ inline void q4u_gemma_rmsnorm(
    AscendC::LocalTensor<float>& x,
    AscendC::LocalTensor<float>& w_plus1,
    AscendC::LocalTensor<float>& tmp,
    AscendC::LocalTensor<float>& red,
    int32_t dim,
    float eps)
{
    int32_t n_rep = dim / 64;
    AscendC::Mul(tmp, x, x, dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WholeReduceSum(red, tmp, 64, n_rep, 1, 1, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID6);
    float sum_sq = 0.0f;
    for (int32_t i = 0; i < n_rep; ++i) sum_sq += red.GetValue(i);
    float rrms = 1.0f / sqrt(sum_sq / static_cast<float>(dim) + eps);
    AscendC::Muls(x, x, rrms, dim);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(x, x, w_plus1, dim);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ inline void q4u_neox_rope64_inplace(
    AscendC::LocalTensor<float>& x,
    AscendC::LocalTensor<float>& cs64,
    AscendC::LocalTensor<float>& t0,
    AscendC::LocalTensor<float>& t1,
    AscendC::LocalTensor<float>& t2,
    AscendC::LocalTensor<float>& t3)
{
    AscendC::Mul(t0, x[0],  cs64[0],  32);
    AscendC::Mul(t1, x[32], cs64[32], 32);
    AscendC::Mul(t2, x[32], cs64[0],  32);
    AscendC::Mul(t3, x[0],  cs64[32], 32);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(x[0],  t0, t1, 32);
    AscendC::Add(x[32], t2, t3, 32);
    AscendC::PipeBarrier<PIPE_V>();
}

}  // namespace

extern "C" __global__ __aicore__ void raw_910c_q4_qsa_prologue_decode_fused(
    GM_ADDR qkv_idx_gm,
    GM_ADDR q_norm_w_gm,
    GM_ADDR k_norm_w_gm,
    GM_ADDR idx_q_norm_w_gm,
    GM_ADDR idx_k_norm_w_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR slot_mapping_gm,
    GM_ADDR req_slots_gm,
    GM_ADDR q_out_gm,
    GM_ADDR gate_out_gm,
    GM_ADDR idx_q_out_gm,
    GM_ADDR k_cache_gm,
    GM_ADDR v_cache_gm,
    GM_ADDR idx_k_tails_gm,
    GM_ADDR idx_k_comp_cache_gm,
    int32_t num_rows,
    int32_t n_q,
    int32_t n_kv,
    int64_t kv_head_stride,
    int32_t qkv_idx_dim,
    float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr int32_t QSA_D = 256;
    constexpr int32_t IDX_D = 128;
    constexpr int32_t MAX_NQ = 4;
    constexpr int32_t MAX_NKV = 2;
    constexpr int32_t MAX_DIM = 3072;

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());
    if (bid >= num_rows || n_q <= 0 || n_q > MAX_NQ || n_kv <= 0 || n_kv > MAX_NKV ||
        qkv_idx_dim <= 0 || qkv_idx_dim > MAX_DIM || (qkv_idx_dim & 15) != 0) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 48 * 1024);
    uint32_t off = 0;
    auto inRow    = q4u_ub_alloc<bfloat16_t>(ub, MAX_DIM, off);         // 6 KB
    auto qOut     = q4u_ub_alloc<bfloat16_t>(ub, MAX_NQ * QSA_D, off);  // 2 KB
    auto gOut     = q4u_ub_alloc<bfloat16_t>(ub, MAX_NQ * QSA_D, off);  // 2 KB
    auto kOut     = q4u_ub_alloc<bfloat16_t>(ub, MAX_NKV * QSA_D, off); // 1 KB
    auto iqOut    = q4u_ub_alloc<bfloat16_t>(ub, 4 * IDX_D, off);       // 1 KB
    auto ikOut    = q4u_ub_alloc<bfloat16_t>(ub, IDX_D, off);           // 256 B
    auto tailBf16 = q4u_ub_alloc<bfloat16_t>(ub, 3 * IDX_D, off);       // 768 B
    auto qwFp32   = q4u_ub_alloc<float>(ub, QSA_D, off);                // 1 KB
    auto kwFp32   = q4u_ub_alloc<float>(ub, QSA_D, off);                // 1 KB
    auto iqwFp32  = q4u_ub_alloc<float>(ub, IDX_D, off);                // 512 B
    auto ikwFp32  = q4u_ub_alloc<float>(ub, IDX_D, off);                // 512 B
    auto xFp32    = q4u_ub_alloc<float>(ub, QSA_D, off);                // 1 KB
    auto tmpFp32  = q4u_ub_alloc<float>(ub, QSA_D, off);                // 1 KB
    auto csFp32   = q4u_ub_alloc<float>(ub, 64, off);                   // 256 B
    auto csBlk    = q4u_ub_alloc<float>(ub, 64, off);                   // 256 B
    auto rt0      = q4u_ub_alloc<float>(ub, 32, off);
    auto rt1      = q4u_ub_alloc<float>(ub, 32, off);
    auto rt2      = q4u_ub_alloc<float>(ub, 32, off);
    auto rt3      = q4u_ub_alloc<float>(ub, 32, off);
    auto red      = q4u_ub_alloc<float>(ub, 16, off);
    auto i32Buf   = q4u_ub_alloc<int32_t>(ub, 16, off);
    auto i64Buf   = q4u_ub_alloc<int64_t>(ub, 4, off);

    AscendC::GlobalTensor<bfloat16_t> inG, qwG, kwG, iqwG, ikwG, qOutG, gOutG, iqOutG, kcG, vcG, tailG, compG;
    AscendC::GlobalTensor<float> csG;
    AscendC::GlobalTensor<int32_t> posG, reqG;
    AscendC::GlobalTensor<int64_t> slotG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(qkv_idx_gm));
    qwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_norm_w_gm));
    kwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_norm_w_gm));
    iqwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_norm_w_gm));
    ikwG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_norm_w_gm));
    csG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(cos_sin_gm));
    posG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    slotG.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    reqG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(req_slots_gm));
    qOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_gm));
    gOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_out_gm));
    iqOutG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_out_gm));
    kcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_cache_gm));
    vcG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_cache_gm));
    tailG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_tails_gm));
    compG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_comp_cache_gm));

    // One-time load of all 4 RMSNorm weights via idle inRow
    AscendC::DataCopy(inRow[0], qwG, QSA_D);
    AscendC::DataCopy(inRow[QSA_D], kwG, QSA_D);
    AscendC::DataCopy(inRow[2 * QSA_D], iqwG, IDX_D);
    AscendC::DataCopy(inRow[2 * QSA_D + IDX_D], ikwG, IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(qwFp32,  inRow[0], QSA_D ? AscendC::RoundMode::CAST_NONE : AscendC::RoundMode::CAST_NONE, QSA_D);
    AscendC::Cast(kwFp32,  inRow[QSA_D], AscendC::RoundMode::CAST_NONE, QSA_D);
    AscendC::Cast(iqwFp32, inRow[2 * QSA_D], AscendC::RoundMode::CAST_NONE, IDX_D);
    AscendC::Cast(ikwFp32, inRow[2 * QSA_D + IDX_D], AscendC::RoundMode::CAST_NONE, IDX_D);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(qwFp32,  qwFp32,  1.0f, QSA_D);
    AscendC::Adds(kwFp32,  kwFp32,  1.0f, QSA_D);
    AscendC::Adds(iqwFp32, iqwFp32, 1.0f, IDX_D);
    AscendC::Adds(ikwFp32, ikwFp32, 1.0f, IDX_D);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::PipeBarrier<PIPE_V>();

    const int32_t k_col  = n_q * 512;
    const int32_t v_col  = k_col + n_kv * QSA_D;
    const int32_t iq_col = v_col + n_kv * QSA_D;
    const int32_t ik_col = iq_col + 4 * IDX_D;

    AscendC::DataCopyExtParams cp1i32{1, 4u, 0, 0, 0};
    AscendC::DataCopyExtParams cp1i64{1, 8u, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int32_t> pad32{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<int64_t> pad64{false, 0, 0, 0};

    for (int32_t r = bid; r < num_rows; r += nblocks) {
        int64_t row_off = static_cast<int64_t>(r) * qkv_idx_dim;
        // Single burst row load + metadata loads in parallel!
        AscendC::DataCopyPad(i32Buf, posG[r], cp1i32, pad32);
        AscendC::DataCopyPad(i32Buf[8], reqG[r], cp1i32, pad32);
        AscendC::DataCopyPad(i64Buf, slotG[r], cp1i64, pad64);
        AscendC::DataCopy(inRow, inG[row_off], qkv_idx_dim);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        int32_t raw_pos  = i32Buf.GetValue(0);
        int32_t req_slot = i32Buf.GetValue(8);
        int64_t kv_slot  = i64Buf.GetValue(0);
        int32_t rope_pos = (raw_pos < 0) ? 0 : raw_pos;

        // Issue cos/sin load (and idx_k tail + blk cos/sin ONLY when completing a Block-4!)
        AscendC::DataCopy(csFp32, csG[static_cast<int64_t>(rope_pos) * 64], 64);
        const bool do_idx_k_comp = (kv_slot >= 0) && ((raw_pos & 3) == 3);
        const bool do_idx_k_tail = (kv_slot >= 0) && ((raw_pos & 3) < 3);
        int64_t tail_off = static_cast<int64_t>(req_slot) * 3 * IDX_D;
        if (do_idx_k_comp) {
            int32_t blk_start = raw_pos - 3;
            if (blk_start < 0) blk_start = 0;
            AscendC::DataCopy(tailBf16, tailG[tail_off], 3 * IDX_D);
            AscendC::DataCopy(csBlk, csG[static_cast<int64_t>(blk_start) * 64], 64);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // Wait for inRow + csFp32
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // 1. Q heads: norm + BF16 round + RoPE -> qOut; pack Gate -> gOut
        for (int32_t h = 0; h < n_q; ++h) {
            AscendC::Cast(xFp32, inRow[h * 512], AscendC::RoundMode::CAST_NONE, QSA_D);
            AscendC::DataCopy(gOut[h * QSA_D], inRow[h * 512 + QSA_D], QSA_D);
            AscendC::PipeBarrier<PIPE_V>();
            q4u_gemma_rmsnorm(xFp32, qwFp32, tmpFp32, red, QSA_D, eps);
            AscendC::Cast(qOut[h * QSA_D], xFp32, AscendC::RoundMode::CAST_RINT, QSA_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, qOut[h * QSA_D], AscendC::RoundMode::CAST_NONE, QSA_D);
            AscendC::PipeBarrier<PIPE_V>();
            q4u_neox_rope64_inplace(xFp32, csFp32, rt0, rt1, rt2, rt3);
            AscendC::Cast(qOut[h * QSA_D], xFp32, AscendC::RoundMode::CAST_RINT, QSA_D);
        }

        // 2. K heads: norm + BF16 round + RoPE -> kOut
        if (kv_slot >= 0) {
            for (int32_t kh = 0; kh < n_kv; ++kh) {
                AscendC::Cast(xFp32, inRow[k_col + kh * QSA_D], AscendC::RoundMode::CAST_NONE, QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
                q4u_gemma_rmsnorm(xFp32, kwFp32, tmpFp32, red, QSA_D, eps);
                AscendC::Cast(kOut[kh * QSA_D], xFp32, AscendC::RoundMode::CAST_RINT, QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(xFp32, kOut[kh * QSA_D], AscendC::RoundMode::CAST_NONE, QSA_D);
                AscendC::PipeBarrier<PIPE_V>();
                q4u_neox_rope64_inplace(xFp32, csFp32, rt0, rt1, rt2, rt3);
                AscendC::Cast(kOut[kh * QSA_D], xFp32, AscendC::RoundMode::CAST_RINT, QSA_D);
            }
        }

        // 3. Indexer Q (4 heads x 128)
        for (int32_t h = 0; h < 4; ++h) {
            AscendC::Cast(xFp32, inRow[iq_col + h * IDX_D], AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            q4u_gemma_rmsnorm(xFp32, iqwFp32, tmpFp32, red, IDX_D, eps);
            AscendC::Cast(iqOut[h * IDX_D], xFp32, AscendC::RoundMode::CAST_RINT, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, iqOut[h * IDX_D], AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            q4u_neox_rope64_inplace(xFp32, csFp32, rt0, rt1, rt2, rt3);
            AscendC::Cast(iqOut[h * IDX_D], xFp32, AscendC::RoundMode::CAST_RINT, IDX_D);
        }

        // 4. Fused Block-4 idx_k compress (only when pos & 3 == 3!)
        if (do_idx_k_comp) {
            AscendC::Cast(xFp32,   tailBf16[0 * IDX_D], AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::Cast(tmpFp32, tailBf16[1 * IDX_D], AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(xFp32, xFp32, tmpFp32, IDX_D);
            AscendC::Cast(tmpFp32, tailBf16[2 * IDX_D], AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(xFp32, xFp32, tmpFp32, IDX_D);
            AscendC::Cast(tmpFp32, inRow[ik_col], AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(xFp32, xFp32, tmpFp32, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(xFp32, xFp32, 0.25f, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(ikOut, xFp32, AscendC::RoundMode::CAST_RINT, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, ikOut, AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            q4u_gemma_rmsnorm(xFp32, ikwFp32, tmpFp32, red, IDX_D, eps);
            AscendC::Cast(ikOut, xFp32, AscendC::RoundMode::CAST_RINT, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(xFp32, ikOut, AscendC::RoundMode::CAST_NONE, IDX_D);
            AscendC::PipeBarrier<PIPE_V>();
            q4u_neox_rope64_inplace(xFp32, csBlk, rt0, rt1, rt2, rt3);
            AscendC::Cast(ikOut, xFp32, AscendC::RoundMode::CAST_RINT, IDX_D);
        }

        // Single batched MTE3 write wave for all outputs!
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        int64_t q_dst = static_cast<int64_t>(r) * n_q * QSA_D;
        AscendC::DataCopy(qOutG[q_dst], qOut, n_q * QSA_D);
        AscendC::DataCopy(gOutG[q_dst], gOut, n_q * QSA_D);
        AscendC::DataCopy(iqOutG[static_cast<int64_t>(r) * 4 * IDX_D], iqOut, 4 * IDX_D);
        if (kv_slot >= 0) {
            for (int32_t kh = 0; kh < n_kv; ++kh) {
                int64_t kv_off = static_cast<int64_t>(kh) * kv_head_stride + kv_slot * QSA_D;
                AscendC::DataCopy(kcG[kv_off], kOut[kh * QSA_D], QSA_D);
                AscendC::DataCopy(vcG[kv_off], inRow[v_col + kh * QSA_D], QSA_D);
            }
            if (do_idx_k_tail) {
                int32_t rem = raw_pos & 3;
                AscendC::DataCopy(tailG[tail_off + static_cast<int64_t>(rem) * IDX_D], inRow[ik_col], IDX_D);
            } else if (do_idx_k_comp) {
                int64_t phys_page = kv_slot >> 4;
                int32_t blk_in_page = (raw_pos >> 2) & 3;
                AscendC::DataCopy(compG[(phys_page * 4 + blk_in_page) * IDX_D], ikOut, IDX_D);
            }
        }

        if (r + nblocks < num_rows) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }
    }
}
