// Pure AIC-only (KERNEL_TYPE_AIC_ONLY) Adaptive NT=128/256 W4A8 Bit-Split Cube Grouped GEMM
// for Huawei Ascend 910C (24 AIC) & 910B4 (20 AIC).
//
// Zero SyncAll, zero MIX overhead, reads ModelSlim/XEngine pack_cube_w4a8_nz INT4 fractal weights:
//   w_nz layout: [E_loc, N/256, K/256, 16(M0=16), 4(K0=64), 16, 32] int8 (2 signed int4 per byte)
//   x_zz layout: [max_slots, K/64, 16, 32] int8 (rows 0..7 = hi_s4 nibbles, rows 8..15 = lo_s4 nibbles)
//   c_gm layout: [max_slots, N, 16] int32 (rows 0..7 = W*hi, rows 8..15 = W*lo)
//
// Optimizations:
//   - Adaptive NT=128 (8 N-tiles/1024 for Qwen3.8 c=1 full AIC saturation!) vs
//     NT=256 (160 KB sequential GM->L1 bursts for medium/large batch & DeepSeek-V4.1!)
//   - 2-deep 128 KB L0C (outQCO1) overlapping Fixpipe with Mmad
//   - Stride-8 + tail DCCI cacheline invalidation (safe for all 32B/64B-aligned max_slots)

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"

#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)

namespace {

constexpr int32_t RAW_W4_MAX_GROUPS = 1024;
constexpr int32_t RAW_W4_MAX_SUB    = 4;
constexpr int32_t RAW_W4_MAX_K      = 5120;

template <int32_t NT>
__aicore__ inline int64_t calc_w4_addr(
    int32_t eid, int32_t nt, int32_t kt, int32_t n_tiles_256, int32_t k_tiles)
{
    constexpr int32_t KT = 256;
    constexpr int32_t W_TILE_256_BYTES = (256 * KT) / 2;  // 32 KB
    constexpr int32_t W_TILE_BYTES     = (NT * KT) / 2;   // 32 KB or 16 KB
    if constexpr (NT == 256) {
        return (static_cast<int64_t>(eid) * n_tiles_256 + nt) * k_tiles * W_TILE_256_BYTES
               + static_cast<int64_t>(kt) * W_TILE_256_BYTES;
    } else {
        int32_t nt256 = nt >> 1;
        int64_t half_off = static_cast<int64_t>(nt & 1) * W_TILE_BYTES;
        return (static_cast<int64_t>(eid) * n_tiles_256 + nt256) * k_tiles * W_TILE_256_BYTES
               + static_cast<int64_t>(kt) * W_TILE_256_BYTES + half_off;
    }
}

template <int32_t NT>
__aicore__ inline void raw_cube_moe_w4a8_gmm_impl(
    int32_t bid,
    int32_t nblocks,
    int32_t num_groups,
    GM_ADDR slot_eid_gm,
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR c_gm,
    int32_t N,
    int32_t K,
    int32_t max_slots,
    AscendC::TQue<AscendC::QuePosition::A1, 2>& inQA1,
    AscendC::TQue<AscendC::QuePosition::B1, 1>& inQB1,
    AscendC::TQue<AscendC::QuePosition::A2, 2>& inQA2,
    AscendC::TQue<AscendC::QuePosition::B2, 2>& inQB2,
    AscendC::TQue<AscendC::QuePosition::CO1, 2>& outQCO1)
{
    constexpr int32_t MT = 16;
    constexpr int32_t KT = 256;
    constexpr int32_t W_TILE_256_BYTES = (256 * KT) / 2;  // 32 KB
    constexpr int32_t W_TILE_BYTES     = (NT * KT) / 2;   // 32 KB (NT=256) or 16 KB (NT=128)
    constexpr int32_t X_TILE_BYTES     = (KT * MT) / 2;   // 2 KB
    constexpr int32_t C_TILE           = NT * MT;         // 4096 or 2048 int32
    constexpr int32_t K_PER_L1         = (NT == 256) ? 5 : 1;

    int32_t n_tiles_256 = N / 256;
    int32_t n_tiles     = N / NT;
    int32_t k_tiles     = K / KT;
    int32_t n_chunks    = (k_tiles + K_PER_L1 - 1) / K_PER_L1;
    int32_t total_tasks = num_groups * n_tiles;

    int32_t base_tasks = total_tasks / nblocks;
    int32_t rem_tasks  = total_tasks % nblocks;
    int32_t t_beg = bid * base_tasks + (bid < rem_tasks ? bid : rem_tasks);
    int32_t t_end = t_beg + base_tasks + (bid < rem_tasks ? 1 : 0);
    if (t_beg >= t_end) return;

    AscendC::GlobalTensor<int32_t> eidG, cG;
    AscendC::GlobalTensor<int8_t> xG, wG;
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c_gm));

    // Invalidate every 64B cacheline covering [max_slots + g_min, max_slots + g_max]
    int32_t g_min = t_beg / n_tiles;
    int32_t g_max = (t_end - 1) / n_tiles;
    for (int32_t g = g_min; g <= g_max; g += 8) {
        AscendC::DataCacheCleanAndInvalid<
            int32_t,
            AscendC::CacheLine::SINGLE_CACHE_LINE,
            AscendC::DcciDst::CACHELINE_OUT>(eidG[max_slots + g]);
    }
    AscendC::DataCacheCleanAndInvalid<
        int32_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(eidG[max_slots + g_max]);

    // 4-bit fractal: M0=16, K0=64 (512 B per fractal)
    AscendC::LoadData2DParams ldpW;
    ldpW.repeatTimes = (NT / 16) * (KT / 64);  // 64 (NT=256) or 32 (NT=128)
    ldpW.srcStride = 1;
    ldpW.dstGap = 0;
    ldpW.ifTranspose = false;

    AscendC::LoadData2DParams ldpX;
    ldpX.repeatTimes = KT / 64;                // 4
    ldpX.srcStride = 1;
    ldpX.dstGap = 0;
    ldpX.ifTranspose = false;

    // Prefetch first W chunk of t_beg
    {
        int32_t g0 = t_beg / n_tiles;
        int32_t nt0 = t_beg % n_tiles;
        int32_t eid0 = eidG.GetValue(max_slots + g0) >> 16;
        int32_t cnt0 = (k_tiles < K_PER_L1) ? k_tiles : K_PER_L1;
        auto w1W = inQA1.AllocTensor<int8_t>();
        AscendC::DataCopy(w1W, wG[calc_w4_addr<NT>(eid0, nt0, 0, n_tiles_256, k_tiles)], cnt0 * W_TILE_BYTES);
        inQA1.EnQue(w1W);
    }

    int32_t last_g = -1;
    int32_t cur_eid = 0;
    int32_t slot0 = 0;
    int32_t n_sub = 0;
    int32_t x_slot_bytes = (MT * K) / 2;
    AscendC::LocalTensor<int8_t> x1LocBytes;

    for (int32_t task = t_beg; task < t_end; ++task) {
        int32_t g = task / n_tiles;
        int32_t nt = task % n_tiles;

        if (g != last_g) {
            if (last_g >= 0) {
                inQB1.FreeTensor(x1LocBytes);
            }
            int32_t desc = eidG.GetValue(max_slots + g);
            cur_eid = desc >> 16;
            slot0   = (desc >> 4) & 0xFFF;
            n_sub   = desc & 0xF;
            if (n_sub > RAW_W4_MAX_SUB) n_sub = RAW_W4_MAX_SUB;

            auto x1W = inQB1.AllocTensor<int8_t>();
            AscendC::DataCopy(
                x1W,
                xG[static_cast<int64_t>(slot0) * x_slot_bytes],
                n_sub * x_slot_bytes);
            inQB1.EnQue(x1W);
            x1LocBytes = inQB1.DeQue<int8_t>();
            last_g = g;
        }

        auto c1Loc = outQCO1.AllocTensor<int32_t>();

        for (int32_t ch = 0; ch < n_chunks; ++ch) {
            int32_t kt0 = ch * K_PER_L1;
            int32_t cnt = k_tiles - kt0;
            if (cnt > K_PER_L1) cnt = K_PER_L1;

            if (ch + 1 < n_chunks) {
                int32_t kt_next = (ch + 1) * K_PER_L1;
                int32_t cnt_next = k_tiles - kt_next;
                if (cnt_next > K_PER_L1) cnt_next = K_PER_L1;
                auto w1Next = inQA1.AllocTensor<int8_t>();
                AscendC::DataCopy(
                    w1Next,
                    wG[calc_w4_addr<NT>(cur_eid, nt, kt_next, n_tiles_256, k_tiles)],
                    cnt_next * W_TILE_BYTES);
                inQA1.EnQue(w1Next);
            } else if (task + 1 < t_end) {
                int32_t g_n = (task + 1) / n_tiles;
                int32_t nt_n = (task + 1) % n_tiles;
                int32_t eid_n = eidG.GetValue(max_slots + g_n) >> 16;
                int32_t cnt_n = (k_tiles < K_PER_L1) ? k_tiles : K_PER_L1;
                auto w1Next = inQA1.AllocTensor<int8_t>();
                AscendC::DataCopy(
                    w1Next,
                    wG[calc_w4_addr<NT>(eid_n, nt_n, 0, n_tiles_256, k_tiles)],
                    cnt_n * W_TILE_BYTES);
                inQA1.EnQue(w1Next);
            }

            auto w1Bytes = inQA1.DeQue<int8_t>();
            for (int32_t j = 0; j < cnt; ++j) {
                int32_t kt = kt0 + j;
                auto w2Bytes = inQA2.AllocTensor<int8_t>();
                AscendC::LoadData(
                    w2Bytes.ReinterpretCast<AscendC::int4b_t>(),
                    w1Bytes[j * W_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                    ldpW);
                inQA2.EnQue(w2Bytes);

                auto x2Bytes = inQB2.AllocTensor<int8_t>();
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::LoadData(
                        x2Bytes[s * X_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                        x1LocBytes[s * x_slot_bytes + kt * X_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                        ldpX);
                }
                inQB2.EnQue(x2Bytes);

                auto w2C = inQA2.DeQue<int8_t>();
                auto x2C = inQB2.DeQue<int8_t>();

                AscendC::MmadParams mp;
                mp.m = NT;
                mp.n = MT;
                mp.k = KT;
                mp.cmatrixInitVal = (kt == 0);
                mp.cmatrixSource = false;

                auto w2S4 = w2C.ReinterpretCast<AscendC::int4b_t>();
                for (int32_t s = 0; s < n_sub; ++s) {
                    AscendC::Mmad(
                        c1Loc[s * C_TILE],
                        w2S4,
                        x2C[s * X_TILE_BYTES].ReinterpretCast<AscendC::int4b_t>(),
                        mp);
                }

                inQA2.FreeTensor(w2C);
                inQB2.FreeTensor(x2C);
            }
            inQA1.FreeTensor(w1Bytes);
        }

        outQCO1.EnQue(c1Loc);
        auto c1Out = outQCO1.DeQue<int32_t>();

        AscendC::FixpipeParamsV220 fp;
        fp.nSize = MT;
        fp.mSize = NT;
        fp.srcStride = NT;
        fp.dstStride = MT;
        fp.ndNum = 1;
        fp.srcNdStride = 0;
        fp.dstNdStride = 0;
        for (int32_t s = 0; s < n_sub; ++s) {
            AscendC::Fixpipe(
                cG[(static_cast<int64_t>(slot0 + s) * N + nt * NT) * MT],
                c1Out[s * C_TILE],
                fp);
        }
        outQCO1.FreeTensor(c1Out);
    }

    if (last_g >= 0) {
        inQB1.FreeTensor(x1LocBytes);
    }
}

}  // namespace

#endif  // !__DAV_C310__ && !XENGINE_ASCEND_950

extern "C" __global__ __aicore__ void raw_910c_cube_moe_w4a8_gmm_k256(
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR c_gm,
    int32_t N,
    int32_t K,
    int32_t max_slots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#if !defined(__DAV_C310__) && !defined(XENGINE_ASCEND_950)
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::GlobalTensor<int32_t> numActG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    AscendC::DataCacheCleanAndInvalid<
        int32_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(numActG);
    int32_t num_groups = numActG.GetValue(1);
    if (num_groups <= 0) return;
    if (num_groups > max_slots) num_groups = max_slots;
    if (num_groups > RAW_W4_MAX_GROUPS) num_groups = RAW_W4_MAX_GROUPS;

    constexpr int32_t MT = 16;
    constexpr int32_t KT = 256;
    constexpr int32_t W_TILE_256 = (256 * KT) / 2;   // 32 KB
    constexpr int32_t X_TILE_B   = (KT * MT) / 2;    // 2 KB
    constexpr int32_t C_TILE_256 = 256 * MT;         // 4096 int32 = 16 KB

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::A1, 2> inQA1;
    AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
    AscendC::TQue<AscendC::QuePosition::A2, 2> inQA2;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

    pipe.InitBuffer(inQA1, 2, 5 * W_TILE_256);                          // 320 KB L1
    pipe.InitBuffer(inQB1, 1, RAW_W4_MAX_SUB * (MT * RAW_W4_MAX_K) / 2); // 160 KB L1 (total 480 KB <= 512 KB)
    pipe.InitBuffer(inQA2, 2, W_TILE_256);                              // 64 KB L0A
    pipe.InitBuffer(inQB2, 2, RAW_W4_MAX_SUB * X_TILE_B);               // 16 KB L0B
    pipe.InitBuffer(outQCO1, 2, RAW_W4_MAX_SUB * C_TILE_256 * sizeof(int32_t));  // 128 KB L0C

    int32_t tasks_256 = num_groups * (N / 256);
    if (tasks_256 >= 2 * nblocks) {
        raw_cube_moe_w4a8_gmm_impl<256>(
            bid, nblocks, num_groups, slot_eid_gm, x_gm, w_gm, c_gm,
            N, K, max_slots, inQA1, inQB1, inQA2, inQB2, outQCO1);
    } else {
        raw_cube_moe_w4a8_gmm_impl<128>(
            bid, nblocks, num_groups, slot_eid_gm, x_gm, w_gm, c_gm,
            N, K, max_slots, inQA1, inQB1, inQA2, inQB2, outQCO1);
    }
#else
    (void)num_act_gm; (void)slot_eid_gm; (void)x_gm; (void)w_gm; (void)c_gm;
    (void)N; (void)K; (void)max_slots;
#endif
}
