// Baseline: Verbatim XEngine 910C BF16 Dense GEMM (dsv41_cube_bf16_gemm)
// Fixed TM=128, TN=128, baseK=64, plain row-major scheduling.
// Kept in its own translation unit for fair 1:1 comparison on Ascend 910C (Ascend910_9392).

#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

namespace {

constexpr int32_t BASE_TM = 128;
constexpr int32_t BASE_TN = 128;

}  // namespace

extern "C" __global__ __aicore__ void xengine_baseline_bf16_gemm(
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR c_gm,
    int32_t M,
    int32_t N,
    int32_t K)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if (M <= 0 || N <= 0 || K <= 0) return;

    using MatA = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;
    using MatB = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
    using MatC = AscendC::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, bfloat16_t>;

    static constexpr MatmulShapeParams mmShape{BASE_TM, BASE_TN, 32768, 128, 128, 64};
    static constexpr auto mmCfg = GetMMConfig<MatmulConfigMode::CONFIG_MDL>(mmShape);
    static constexpr auto mmTiling = AscendC::GetMatmulApiTiling<MatA, MatB, MatC, MatC>(mmCfg);

    AscendC::TPipe pipe;
    AscendC::Matmul<MatA, MatB, MatC, MatC, mmTiling> mm;
    REGIST_MATMUL_OBJ(&pipe, static_cast<GM_ADDR>(nullptr), mm, static_cast<TCubeTiling*>(nullptr));

    int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t nblocks = static_cast<int32_t>(AscendC::GetBlockNum());

    int32_t m_tiles = (M + BASE_TM - 1) / BASE_TM;
    int32_t n_tiles = (N + BASE_TN - 1) / BASE_TN;
    int32_t total_tasks = m_tiles * n_tiles;
    if (bid >= total_tasks) return;

    AscendC::GlobalTensor<bfloat16_t> aG, bG, cG;
    aG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
    bG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
    cG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(c_gm));

    for (int32_t tid = bid; tid < total_tasks; tid += nblocks) {
        int32_t mt = tid / n_tiles;
        int32_t nt = tid % n_tiles;
        int32_t m0 = mt * BASE_TM;
        int32_t n0 = nt * BASE_TN;
        int32_t cur_m = (M - m0 > BASE_TM) ? BASE_TM : (M - m0);
        int32_t cur_n = (N - n0 > BASE_TN) ? BASE_TN : (N - n0);

        mm.SetOrgShape(M, N, K);
        mm.SetTail(cur_m, cur_n, K);
        mm.SetTensorA(aG[static_cast<int64_t>(m0) * K], false);
        mm.SetTensorB(bG[static_cast<int64_t>(n0) * K], true);
        mm.IterateAll(cG[static_cast<int64_t>(m0) * N + n0]);
        mm.End();
    }
}
