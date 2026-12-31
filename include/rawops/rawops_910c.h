// Public C-ABI header for rawops (Huawei Ascend 910C backend)
// Zero PyTorch, zero torch_npu, zero aclnn, zero C++ STL ABI coupling.

#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAWOPS_910C_ABI_VERSION 2

int32_t rawops_910c_abi_version(void);

// Auto-dispatched RAW 4-stage ping-pong BF16 GEMM on Ascend 910C (Ascend910_9392).
// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T (trans_b!=0) or A[M, K] @ B[K, N] (trans_b==0).
// Weight B is in standard row-major ND format.
int32_t rawops_910c_bf16_gemm(
    const void* a,
    const void* b,
    void* c,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t out_f32,
    int32_t max_aic,
    void* stream);

// Extended version with b_is_nz flag:
//   b_is_nz == 0: B is standard ND format
//   b_is_nz != 0: B is Ascend FRACTAL_NZ (format=29) -> direct GM NZ -> L1 NZ DataCopy (zero ND2NZ!)
int32_t rawops_910c_bf16_gemm_ex(
    const void* a,
    const void* b,
    void* c,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t b_is_nz,
    int32_t out_f32,
    int32_t max_aic,
    void* stream);

#ifdef __cplusplus
}
#endif
