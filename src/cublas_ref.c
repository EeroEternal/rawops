// Thin C-ABI reference wrapper for cuBLAS / cuBLASLt BF16 GEMM.
// Needed for FTLC -fdlopen because cublasGemmEx (19 args) and cublasLtMatmul (16 args)
// exceed FTLC's 15-integer-argument limit for dlopen calls.
// Our own CUDA kernels are launched directly by FTLC via libcuda.so.1 cuLaunchKernel (11 args).

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    cublasHandle_t cublas;
    cublasLtHandle_t cublas_lt;
    void* workspace;
    size_t workspace_bytes;
} RefCtx;

void* ref_create(void* cu_stream) {
    RefCtx* ctx = (RefCtx*)calloc(1, sizeof(RefCtx));
    if (!ctx) return NULL;
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) { free(ctx); return NULL; }
    if (cublasLtCreate(&ctx->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(ctx->cublas);
        free(ctx);
        return NULL;
    }
    if (cu_stream) cublasSetStream(ctx->cublas, (cudaStream_t)cu_stream);
    ctx->workspace_bytes = 32ULL * 1024 * 1024;  // 32 MiB workspace for Blackwell cuBLASLt
    if (cudaMalloc(&ctx->workspace, ctx->workspace_bytes) != cudaSuccess) {
        ctx->workspace = NULL;
        ctx->workspace_bytes = 0;
    }
    return ctx;
}

void ref_destroy(void* p) {
    if (!p) return;
    RefCtx* ctx = (RefCtx*)p;
    if (ctx->workspace) cudaFree(ctx->workspace);
    cublasLtDestroy(ctx->cublas_lt);
    cublasDestroy(ctx->cublas);
    free(ctx);
}

// Row-major C[M, N] = A[M, K] @ B[N, K]^T  <=>  Col-major C^T[N, M] = B_row @ A_row^T
int ref_cublas_bf16(void* p, uint64_t dA, uint64_t dB, uint64_t dC, int M, int N, int K) {
    RefCtx* ctx = (RefCtx*)p;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        ctx->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        (const void*)dB, CUDA_R_16BF, K,
        (const void*)dA, CUDA_R_16BF, K,
        &beta,
        (void*)dC, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (int)st;
}

typedef struct {
    cublasLtMatmulDesc_t op_desc;
    cublasLtMatrixLayout_t layout_b;
    cublasLtMatrixLayout_t layout_a;
    cublasLtMatrixLayout_t layout_c;
    cublasLtMatmulAlgo_t algo;
    int has_algo;
} LtPlan;

void* ref_lt_plan_create(void* p, int M, int N, int K) {
    RefCtx* ctx = (RefCtx*)p;
    LtPlan* plan = (LtPlan*)calloc(1, sizeof(LtPlan));
    if (!plan) return NULL;

    cublasOperation_t trans_t = CUBLAS_OP_T;
    cublasOperation_t trans_n = CUBLAS_OP_N;
    cublasLtMatmulDescCreate(&plan->op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_t, sizeof(trans_t));
    cublasLtMatmulDescSetAttribute(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_n, sizeof(trans_n));

    // Col-major B_col[K, N] (transposed -> [N, K]), A_col[K, M], C_col[N, M]
    cublasLtMatrixLayoutCreate(&plan->layout_b, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&plan->layout_a, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&plan->layout_c, CUDA_R_16BF, N, M, N);

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &ctx->workspace_bytes, sizeof(ctx->workspace_bytes)
    );

    cublasLtMatmulHeuristicResult_t res[1];
    int returned = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        ctx->cublas_lt, plan->op_desc, plan->layout_b, plan->layout_a,
        plan->layout_c, plan->layout_c, pref, 1, res, &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);
    if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
        plan->algo = res[0].algo;
        plan->has_algo = 1;
    }
    return plan;
}

int ref_lt_run(void* p, void* plan_p, uint64_t dA, uint64_t dB, uint64_t dC, void* stream) {
    RefCtx* ctx = (RefCtx*)p;
    LtPlan* plan = (LtPlan*)plan_p;
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        ctx->cublas_lt, plan->op_desc,
        &alpha,
        (const void*)dB, plan->layout_b,
        (const void*)dA, plan->layout_a,
        &beta,
        (const void*)dC, plan->layout_c,
        (void*)dC, plan->layout_c,
        plan->has_algo ? &plan->algo : NULL,
        ctx->workspace, ctx->workspace_bytes,
        (cudaStream_t)stream
    );
    return (int)st;
}

void ref_lt_plan_destroy(void* plan_p) {
    if (!plan_p) return;
    LtPlan* plan = (LtPlan*)plan_p;
    cublasLtMatrixLayoutDestroy(plan->layout_c);
    cublasLtMatrixLayoutDestroy(plan->layout_a);
    cublasLtMatrixLayoutDestroy(plan->layout_b);
    cublasLtMatmulDescDestroy(plan->op_desc);
    free(plan);
}
