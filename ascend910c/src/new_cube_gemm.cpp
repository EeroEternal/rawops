// NEW Ascend 910C Tuned Pure-AIC Cube BF16 GEMM Operators (KERNEL_TYPE_AIC_ONLY)
//
// Compared against XEngine baseline (128x128x64 row-major) and CANN official aclnnMm:
//   1. new_910c_cube_decode_96x128:
//        Wave-matched TN=96 (ceil(2048/96)=22 tiles in 1 wave -> 22/24 AICs active at M=1..48,
//        vs only 16/24 AICs in baseline!), baseK=128, no bias.
//   2. new_910c_cube_128x128_k128_swz:
//        TM=128, TN=128, baseK=128 + L2 Swizzle + hoisted SetOrgShape.
//   3. new_910c_cube_128x256_b256_swz:
//        TM=128, TN=256, baseM=128, baseN=256, baseK=64 (full 128KB L0C!) + L2 Swizzle + no bias.
//   4. new_910c_cube_256x256_k128_swz:
//        TM=256, TN=256, baseM=128, baseN=128, baseK=128 (2x2 L1 multi-tile per IterateAll ->
//        4x fewer mm.End() pipeline flushes!) + L2 Swizzle + no bias.

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace {

__aicore__ inline void swizzle_tile(
    int32_t tid,
    int32_t m_tiles,
    int32_t n_tiles,
    int32_t group_m,
    int32_t& mt,
    int32_t& nt)
{
    int32_t group_size = group_m * n_tiles;
    int32_t group_id = tid / group_size;
    int32_t first_m = group_id * group_m;
    int32_t gm = m_tiles - first_m;
    if (gm > group_m) gm = group_m;
    int32_t in_group = tid % group_size;
    mt = first_m + (in_group % gm);
    nt = in_group / gm;
}

template <int32_t TM, int32_t TN, int32_t BASE_M, int32_t BASE_N, int32_t BASE_K, int32_t GROUP_M, uint32_t PRELOAD = 0>
__aicore__ inline void run_tuned_cube_gemm(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t M,
    int32_t N,
    int32_t K)
{
    using MatA = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using MatB = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using MatC = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;

    static constexpr MatmulShapeParams mmShape{TM, TN, 32768, BASE_M, BASE_N, BASE_K};
    static constexpr MatmulFuncParams mmFunc{
        false, false, false, false, PRELOAD, IterateOrder::ORDER_M, ScheduleType::INNER_PRODUCT};
    static constexpr MatmulBiasParams mmBias{false};
    static constexpr auto mmCfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(mmShape, mmFunc, mmBias);
    static constexpr auto mmTiling = AscendC::GetMatmulApiTiling<MatA, MatB, MatC, MatC>(mmCfg);

    AscendC::TPipe pipe;
    AscendC::Matmul<MatA, MatB, MatC, MatC, mmTiling> mm;
    REGIST_MATMUL_OBJ(&pipe, static_cast<GM_ADDR>(nullptr), mm, static_cast<TCubeTiling*>(nullptr));

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    int32_t m_tiles = (M + TM - 1) / TM;
    int32_t n_tiles = (N + TN - 1) / TN;
    int32_t total_tasks = m_tiles * n_tiles;
    if (bid >= total_tasks) return;

    AscendC::GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_gm));

    mm.SetOrgShape(M, N, K);

    for (int32_t tid = bid; tid < total_tasks; tid += nblocks) {
        int32_t mt = 0, nt = 0;
        swizzle_tile(tid, m_tiles, n_tiles, GROUP_M, mt, nt);

        int32_t m0 = mt * TM;
        int32_t n0 = nt * TN;
        int32_t cur_m = (M - m0 > TM) ? TM : (M - m0);
        int32_t cur_n = (N - n0 > TN) ? TN : (N - n0);

        mm.SetTail(cur_m, cur_n, K);
        mm.SetTensorA(aG[static_cast<int64_t>(m0) * K], false);
        mm.SetTensorB(bG[static_cast<int64_t>(n0) * K], true);
        mm.IterateAll(cG[static_cast<int64_t>(m0) * N + n0]);
        mm.End();
    }
}

}  // namespace

// Op 1: Decode Wave-Matched TM=64, TN=96, baseK=128 (22/24 AICs in 1 wave at N=2048!)
extern "C" __global__ __aicore__ void new_910c_cube_decode_96(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_tuned_cube_gemm<64, 96, 64, 96, 128, 4, 0>(a_gm, b_gm, c_gm, M, N, K);
}

// Op 2: 128x128x128 + L2 Swizzle
extern "C" __global__ __aicore__ void new_910c_cube_128x128_k128_swz(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_tuned_cube_gemm<128, 128, 128, 128, 128, 4, 0>(a_gm, b_gm, c_gm, M, N, K);
}

// Op 3: Prefill 128x256 with full 128KB L0C (baseM=128, baseN=256, baseK=64) + L2 Swizzle
extern "C" __global__ __aicore__ void new_910c_cube_128x256_l0c(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_tuned_cube_gemm<128, 256, 128, 256, 64, 4, 0>(a_gm, b_gm, c_gm, M, N, K);
}

// Op 4: Prefill 256x256 (2x2 L1 multi-tile per IterateAll, baseM=128, baseN=128, baseK=128) + L2 Swizzle
extern "C" __global__ __aicore__ void new_910c_cube_256x256_k128(
    GM_ADDR a_gm, GM_ADDR b_gm, GM_ADDR c_gm, int32_t M, int32_t N, int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;
    run_tuned_cube_gemm<256, 256, 128, 128, 128, 4, 0>(a_gm, b_gm, c_gm, M, N, K);
}
