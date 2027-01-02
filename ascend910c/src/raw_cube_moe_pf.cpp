// Pure AIC-only (KERNEL_TYPE_AIC_ONLY) Large-T Prefill W8A8 Grouped GEMM
// for Huawei Ascend 910C (24 AIC) & 910B4 (20 AIC).
//
// Zero SyncAll, zero MIX overhead, reads the identical pack_cube_w8a8_nz weight layout:
//   - NT = 128 (2x NT_SUB = 64), MAX_SUB = 8 (up to 128 tokens per expert weight load for K <= 2560!)
//   - 2-deep 128 KB L0C (outQCO1) overlapping Fixpipe with Mmad
//   - 2-deep 64 KB L0B (inQB2) + 4-stage ping-pong 64 KB L0A (wL0A)
//   - Supports up to 2048 active groups with zero large stack array (on-demand cacheline-invalidated grp_desc)

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"

namespace {

constexpr int32_t RAW_CUBE_MOE_PF_MAX_GROUPS = 2048;

template <int32_t KT, int32_t MAX_SUB, int32_t MAX_K>
__aicore__ inline void raw_cube_moe_pf_gmm_entry(
    GM_ADDR num_act_gm,
    GM_ADDR slot_eid_gm,
    GM_ADDR x_gm,
    GM_ADDR w_gm,
    GM_ADDR c_gm,
    int32_t N,
    int32_t K,
    int32_t max_slots)
{
    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    AscendC::GlobalTensor<int32_t> numActG, eidG;
    numActG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(num_act_gm));
    eidG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot_eid_gm));
    AscendC::DataCacheCleanAndInvalid<
        int32_t,
        AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(numActG);
    int32_t num_groups = numActG.GetValue(1);
    if (num_groups <= 0) return;
    if (num_groups > max_slots) num_groups = max_slots;
    if (num_groups > RAW_CUBE_MOE_PF_MAX_GROUPS) num_groups = RAW_CUBE_MOE_PF_MAX_GROUPS;

    constexpr int32_t NT = 128;
    constexpr int32_t NT_SUB = 64;
    constexpr int32_t MT = 16;
    constexpr int32_t W_SUB = NT_SUB * KT;
    constexpr int32_t W_TILE_256 = 4 * W_SUB;
    constexpr int32_t X_TILE = KT * MT;
    constexpr int32_t C_TILE = NT * MT;

    int32_t n_tiles_256 = N / 256;
    int32_t n_tiles = N / NT;
    int32_t k_tiles = K / KT;
    int32_t total_tasks = num_groups * n_tiles;

    int32_t base_tasks = total_tasks / nblocks;
    int32_t rem_tasks = total_tasks % nblocks;
    int32_t t_beg = bid * base_tasks + (bid < rem_tasks ? bid : rem_tasks);
    int32_t t_end = t_beg + base_tasks + (bid < rem_tasks ? 1 : 0);
    if (t_beg >= t_end) return;

    // Invalidate every 64B cacheline covering [max_slots + g_min, max_slots + g_max]
    // (stride 8 int32 = 32B + explicit tail handles both 32B- and 64B-aligned max_slots)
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

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::B1, 1> inQB1;
    AscendC::TBuf<AscendC::TPosition::A2> wL0ABuf;
    AscendC::TQue<AscendC::QuePosition::B2, 2> inQB2;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> outQCO1;

    pipe.InitBuffer(inQB1, 1, MAX_SUB * MT * MAX_K);
    pipe.InitBuffer(wL0ABuf, 4 * W_SUB);
    pipe.InitBuffer(inQB2, 2, MAX_SUB * X_TILE);
    pipe.InitBuffer(outQCO1, 2, MAX_SUB * C_TILE * sizeof(int32_t));
    auto wL0A = wL0ABuf.Get<int8_t>();

    AscendC::GlobalTensor<int8_t> xG, wG;
    AscendC::GlobalTensor<int32_t> cG;
    xG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x_gm));
    wG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(w_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(c_gm));

    AscendC::LoadData2DParams ldpW;
    ldpW.repeatTimes = (NT_SUB / 16) * (KT / 32);
    ldpW.srcStride = 1;
    ldpW.dstGap = 0;
    ldpW.ifTranspose = false;

    AscendC::LoadData2DParams ldpX;
    ldpX.repeatTimes = KT / 32;
    ldpX.srcStride = 1;
    ldpX.dstGap = 0;
    ldpX.ifTranspose = false;

    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
    AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);

    int32_t last_g = -1;
    int32_t cur_eid = 0;
    int32_t slot0 = 0;
    int32_t n_sub = 0;
    AscendC::LocalTensor<int8_t> x1Loc;

    for (int32_t task = t_beg; task < t_end; ++task) {
        int32_t g = task / n_tiles;
        int32_t nt = task % n_tiles;

        if (g != last_g) {
            if (last_g >= 0) {
                inQB1.FreeTensor(x1Loc);
            }
            int32_t desc = eidG.GetValue(max_slots + g);
            cur_eid = desc >> 16;
            slot0 = (desc >> 4) & 0xFFF;
            n_sub = desc & 0xF;
            if (n_sub > MAX_SUB) n_sub = MAX_SUB;

            auto x1W = inQB1.AllocTensor<int8_t>();
            AscendC::DataCopy(
                x1W,
                xG[static_cast<int64_t>(slot0) * MT * K],
                n_sub * MT * K);
            inQB1.EnQue(x1W);
            x1Loc = inQB1.DeQue<int8_t>();
            last_g = g;
        }

        int32_t nt256 = nt >> 1;
        int64_t half_off = static_cast<int64_t>(nt & 1) * (2 * W_SUB);
        int64_t w_nt_base =
            (static_cast<int64_t>(cur_eid) * n_tiles_256 + nt256) * k_tiles * W_TILE_256
            + half_off;
        auto c1Loc = outQCO1.AllocTensor<int32_t>();

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
        AscendC::LoadData(wL0A[0 * W_SUB], wG[w_nt_base + 0 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
        AscendC::LoadData(wL0A[1 * W_SUB], wG[w_nt_base + 1 * W_SUB], ldpW);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID1);

        if (k_tiles > 1) {
            int64_t w_off1 = w_nt_base + W_TILE_256;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
            AscendC::LoadData(wL0A[2 * W_SUB], wG[w_off1 + 0 * W_SUB], ldpW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID2);

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
            AscendC::LoadData(wL0A[3 * W_SUB], wG[w_off1 + 1 * W_SUB], ldpW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(EVENT_ID3);
        }

        for (int32_t kt = 0; kt < k_tiles; ++kt) {
            auto x2Loc = inQB2.AllocTensor<int8_t>();
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::LoadData(
                    x2Loc[s * X_TILE],
                    x1Loc[s * MT * K + kt * X_TILE],
                    ldpX);
            }
            inQB2.EnQue(x2Loc);
            auto x2C = inQB2.DeQue<int8_t>();

            AscendC::MmadParams mp;
            mp.m = NT_SUB;
            mp.n = MT;
            mp.k = KT;
            mp.cmatrixInitVal = (kt == 0);
            mp.cmatrixSource = false;

            const bool even_kt = ((kt & 1) == 0);
            auto ev0 = even_kt ? EVENT_ID0 : EVENT_ID2;
            auto ev1 = even_kt ? EVENT_ID1 : EVENT_ID3;
            int32_t s0 = even_kt ? 0 : 2;
            int32_t s1 = even_kt ? 1 : 3;

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(ev0);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 0 * NT_SUB * MT],
                    wL0A[s0 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(ev0);
            if (kt + 2 < k_tiles) {
                int64_t w_nxt = w_nt_base + static_cast<int64_t>(kt + 2) * W_TILE_256;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(ev0);
                AscendC::LoadData(wL0A[s0 * W_SUB], wG[w_nxt + 0 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(ev0);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(ev1);
            for (int32_t s = 0; s < n_sub; ++s) {
                AscendC::Mmad(
                    c1Loc[s * C_TILE + 1 * NT_SUB * MT],
                    wL0A[s1 * W_SUB],
                    x2C[s * X_TILE],
                    mp);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(ev1);
            if (kt + 2 < k_tiles) {
                int64_t w_nxt = w_nt_base + static_cast<int64_t>(kt + 2) * W_TILE_256;
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(ev1);
                AscendC::LoadData(wL0A[s1 * W_SUB], wG[w_nxt + 1 * W_SUB], ldpW);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(ev1);
            }

            inQB2.FreeTensor(x2C);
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
        inQB1.FreeTensor(x1Loc);
    }

    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(EVENT_ID3);
}

}  // namespace

extern "C" __global__ __aicore__ void raw_910c_cube_moe_w8a8_gmm_pf_k256_s8(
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
    raw_cube_moe_pf_gmm_entry<256, 8, 2560>(num_act_gm, slot_eid_gm, x_gm, w_gm, c_gm, N, K, max_slots);
}

extern "C" __global__ __aicore__ void raw_910c_cube_moe_w8a8_gmm_pf_k128_s8(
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
    raw_cube_moe_pf_gmm_entry<128, 8, 2560>(num_act_gm, slot_eid_gm, x_gm, w_gm, c_gm, N, K, max_slots);
}

extern "C" __global__ __aicore__ void raw_910c_cube_moe_w8a8_gmm_pf_k256_s4(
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
    raw_cube_moe_pf_gmm_entry<256, 4, 4096>(num_act_gm, slot_eid_gm, x_gm, w_gm, c_gm, N, K, max_slots);
}

extern "C" __global__ __aicore__ void raw_910c_cube_moe_w8a8_gmm_pf_k128_s4(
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
    raw_cube_moe_pf_gmm_entry<128, 4, 4096>(num_act_gm, slot_eid_gm, x_gm, w_gm, c_gm, N, K, max_slots);
}
