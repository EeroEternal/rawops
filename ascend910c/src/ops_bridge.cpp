// Thin C-ABI launchers for our 910C Ascend C kernels + CANN aclnnMm reference.
// Zero PyTorch, zero torch_npu, zero Python.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "acl/acl.h"
#include "aclnnop/aclnn_mm.h"

#include "aclrtlaunch_xengine_baseline_bf16_gemm.h"
#include "aclrtlaunch_new_910c_cube_decode_96.h"
#include "aclrtlaunch_new_910c_cube_128x128_k128_swz.h"
#include "aclrtlaunch_new_910c_cube_128x256_l0c.h"
#include "aclrtlaunch_new_910c_cube_256x256_k128.h"
#include "aclrtlaunch_raw_910c_cube_16x96_k512.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256.h"
#include "aclrtlaunch_raw_910c_cube_256x128_k256.h"

extern "C" {

void launch_xengine_baseline(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 127) / 128) * ((N + 127) / 128);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(xengine_baseline_bf16_gemm)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_new_cube_decode_96(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 63) / 64) * ((N + 95) / 96);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(new_910c_cube_decode_96)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_new_cube_128x128_k128(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 127) / 128) * ((N + 127) / 128);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(new_910c_cube_128x128_k128_swz)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_new_cube_128x256_l0c(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 127) / 128) * ((N + 255) / 256);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(new_910c_cube_128x256_l0c)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_new_cube_256x256_k128(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 255) / 256) * ((N + 255) / 256);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(new_910c_cube_256x256_k128)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_raw_cube_decode(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    if (M <= 16) {
        int32_t tasks = ((M + 15) / 16) * ((N + 95) / 96);
        uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512)(
            block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
    } else {
        int32_t tasks = ((M + 47) / 48) * ((N + 95) / 96);
        uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512)(
            block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
    }
}

void launch_raw_cube_128x128(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 127) / 128) * ((N + 127) / 128);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_raw_cube_128x256(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 127) / 128) * ((N + 255) / 256);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

void launch_raw_cube_256x128(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K, int32_t max_aic, void* stream)
{
    int32_t tasks = ((M + 255) / 256) * ((N + 127) / 128);
    uint32_t block_dim = static_cast<uint32_t>(tasks < max_aic ? tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(raw_910c_cube_256x128_k256)(
        block_dim, reinterpret_cast<aclrtStream>(stream), a, b, c, M, N, K);
}

int launch_aclnn_mm(
    void* a, void* b, void* c, int32_t M, int32_t N, int32_t K,
    void* ws, uint64_t ws_cap, void* stream)
{
    int64_t a_shape[2] = {M, K};
    int64_t a_stride[2] = {K, 1};
    int64_t b_shape[2] = {K, N};
    int64_t b_stride[2] = {1, K};
    int64_t b_storage[2] = {N, K};
    int64_t c_shape[2] = {M, N};
    int64_t c_stride[2] = {N, 1};

    aclTensor* tA = aclCreateTensor(a_shape, 2, ACL_BF16, a_stride, 0, ACL_FORMAT_ND, a_shape, 2, a);
    aclTensor* tB = aclCreateTensor(b_shape, 2, ACL_BF16, b_stride, 0, ACL_FORMAT_ND, b_storage, 2, b);
    aclTensor* tC = aclCreateTensor(c_shape, 2, ACL_BF16, c_stride, 0, ACL_FORMAT_ND, c_shape, 2, c);

    uint64_t ws_need = 0;
    aclOpExecutor* exec = nullptr;
    aclnnStatus st = aclnnMmGetWorkspaceSize(tA, tB, tC, 1, &ws_need, &exec);
    if (st == 0 && ws_need <= ws_cap) {
        st = aclnnMm(ws_need > 0 ? ws : nullptr, ws_need, exec, reinterpret_cast<aclrtStream>(stream));
    } else if (st == 0) {
        st = -2;
    }

    aclDestroyTensor(tC);
    aclDestroyTensor(tB);
    aclDestroyTensor(tA);
    return static_cast<int>(st);
}

}  // extern "C"
