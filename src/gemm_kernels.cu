// Pure CUDA C++ BF16 GEMM/GEMV operators (zero PyTorch, zero Triton, zero CUTLASS)
// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T with FP32 accumulation.
//
// Three progressive levels:
//   L1: gemm_l1_tiled          - textbook 32x32 shared-memory tiling (no Tensor Core)
//   L2: gemm_l2_decode_gemv_*  - FlashInfer bf16_gemv-inspired vectorized Decode kernel
//   L3: gemm_l3_mma_*          - PTX mma.sync.m16n8k16 + ldmatrix + cp.async pipeline + XOR swizzle

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ============================================================================
// Level 1: Textbook Shared-Memory Tiled BF16 GEMM (no Tensor Cores)
// ============================================================================
extern "C" __global__ void gemm_l1_tiled(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    constexpr int TILE = 32;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];  // +1 avoids bank conflicts

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        int ak = k0 + threadIdx.x;
        int bk = k0 + threadIdx.y;
        int bn = blockIdx.x * TILE + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? __bfloat162float(A[(int64_t)row * K + ak]) : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bn < N && bk < K) ? __bfloat162float(B[(int64_t)bn * K + bk]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[(int64_t)row * N + col] = __float2bfloat16(acc);
    }
}

// ============================================================================
// Level 2: FlashInfer bf16_gemv-inspired Decode Kernel (Small M, Memory-Bound)
//
// Each block computes 1 output column n with 4 warps (128 threads) cooperating along K:
//   - grid.x = N (2048 blocks -> 12 blocks/SM = 48 warps/SM on RTX 5090, 100% occupancy!)
//   - Each thread streams 128-bit uint4 (8 bf16) chunks of B[n, k] ONCE and reuses across M tokens.
//   - Warp shuffle reduction followed by tiny 4-warp shared-memory reduction.
// ============================================================================
template <int M_STATIC>
__device__ __forceinline__ void decode_gemv_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    constexpr int WARPS = 4;
    constexpr int THREADS = WARPS * 32;  // 128 threads per row of B
    int n = blockIdx.x;
    if (n >= N) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int k_vec = K >> 3;  // number of uint4 (8 bf16) chunks along K (5120/8 = 640 -> 5 iters/thread!)
    const uint4* __restrict__ b_row = reinterpret_cast<const uint4*>(B + (int64_t)n * K);
    const uint4* __restrict__ a_base = reinterpret_cast<const uint4*>(A);

    if constexpr (M_STATIC > 0) {
        __shared__ float smem_red[WARPS][M_STATIC];
        float acc[M_STATIC];
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

        for (int kv = tid; kv < k_vec; kv += THREADS) {
            uint4 bv = __ldg(b_row + kv);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
            float2 bf0 = __bfloat1622float2(b2[0]);
            float2 bf1 = __bfloat1622float2(b2[1]);
            float2 bf2 = __bfloat1622float2(b2[2]);
            float2 bf3 = __bfloat1622float2(b2[3]);

            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                uint4 av = __ldg(a_base + (int64_t)m * k_vec + kv);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
                float2 af0 = __bfloat1622float2(a2[0]);
                float2 af1 = __bfloat1622float2(a2[1]);
                float2 af2 = __bfloat1622float2(a2[2]);
                float2 af3 = __bfloat1622float2(a2[3]);
                acc[m] = fmaf(af0.x, bf0.x, acc[m]);
                acc[m] = fmaf(af0.y, bf0.y, acc[m]);
                acc[m] = fmaf(af1.x, bf1.x, acc[m]);
                acc[m] = fmaf(af1.y, bf1.y, acc[m]);
                acc[m] = fmaf(af2.x, bf2.x, acc[m]);
                acc[m] = fmaf(af2.y, bf2.y, acc[m]);
                acc[m] = fmaf(af3.x, bf3.x, acc[m]);
                acc[m] = fmaf(af3.y, bf3.y, acc[m]);
            }
        }

        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            float v = acc[m];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_xor_sync(0xffffffff, v, offset);
            }
            if (lane == 0) smem_red[warp_id][m] = v;
        }
        __syncthreads();

        if (tid < M_STATIC) {
            float sum = smem_red[0][tid] + smem_red[1][tid] + smem_red[2][tid] + smem_red[3][tid];
            C[(int64_t)tid * N + n] = __float2bfloat16(sum);
        }
    } else {
        __shared__ float smem_red[WARPS];
        for (int m = 0; m < M; ++m) {
            float acc = 0.0f;
            const uint4* __restrict__ a_row = a_base + (int64_t)m * k_vec;
            for (int kv = tid; kv < k_vec; kv += THREADS) {
                uint4 bv = __ldg(b_row + kv);
                uint4 av = __ldg(a_row + kv);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&av);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 bf = __bfloat1622float2(b2[i]);
                    float2 af = __bfloat1622float2(a2[i]);
                    acc = fmaf(af.x, bf.x, acc);
                    acc = fmaf(af.y, bf.y, acc);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc += __shfl_xor_sync(0xffffffff, acc, offset);
            }
            if (lane == 0) smem_red[warp_id] = acc;
            __syncthreads();
            if (tid == 0) {
                C[(int64_t)m * N + n] = __float2bfloat16(smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3]);
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void gemm_l2_decode_gemv_m1(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { decode_gemv_impl<1>(A, B, C, M, N, K); }

extern "C" __global__ void gemm_l2_decode_gemv_m6(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { decode_gemv_impl<6>(A, B, C, M, N, K); }

extern "C" __global__ void gemm_l2_decode_gemv_m16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { decode_gemv_impl<16>(A, B, C, M, N, K); }

extern "C" __global__ void gemm_l2_decode_gemv_generic(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { decode_gemv_impl<0>(A, B, C, M, N, K); }

// ============================================================================
// Level 3: Pure CUDA C++ + PTX Tensor Core GEMM
//   - mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - ldmatrix.sync.aligned.m8n8.x4.shared.b16 (loads 16x16 A or 16x16 B at once)
//   - cp.async.cg.shared.global multi-stage async pipeline
//   - XOR swizzled shared memory (BK=64 = 8 x 16B chunks -> zero bank conflicts)
//   - L2 CTA swizzling for better B-matrix cache reuse
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t dst = smem_u32addr(smem_dst);
    if (pred) {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(dst), "l"(gmem_src)
        );
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async_cg_16_unchecked(void* smem_dst, const void* gmem_src) {
    uint32_t dst = smem_u32addr(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(dst), "l"(gmem_src) : "memory"
    );
}

__device__ __forceinline__ void cp_async_cg_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    uint32_t dst = smem_u32addr(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    uint32_t addr = smem_u32addr(bar);
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void cp_async_mbarrier_arrive_noinc(uint64_t* bar) {
    uint32_t addr = smem_u32addr(bar);
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ uint64_t mbarrier_arrive(uint64_t* bar) {
    uint32_t addr = smem_u32addr(bar);
    uint64_t state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(state) : "r"(addr) : "memory");
    return state;
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t parity) {
    uint32_t addr = smem_u32addr(bar);
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n"
        "@!P1 bra LAB_WAIT_%=;\n"
        "}\n"
        :: "r"(addr), "r"(parity) : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// XOR swizzle for a row of BK=64 bf16 (8 chunks of 8 bf16 = 16 bytes each)
__device__ __forceinline__ int swizzle_col(int row, int col8) {
    return (col8 ^ (row & 7)) << 3;
}

template <int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES>
__device__ __forceinline__ void mma_gemm_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    static_assert(BK == 64, "XOR swizzle assumes BK == 64");
    constexpr int NUM_WARPS = WARPS_M * WARPS_N;
    constexpr int NUM_THREADS = NUM_WARPS * 32;
    constexpr int WM = BM / WARPS_M;  // rows per warp
    constexpr int WN = BN / WARPS_N;  // cols per warp
    constexpr int M_TILES = WM / 16;  // 16-row MMA tiles per warp
    constexpr int N_TILES = WN / 16;  // 16-col pairs of 8-col MMA tiles per warp
    constexpr int K_STEPS = BK / 16;  // 4 steps of k=16 per BK=64

    extern __shared__ __nv_bfloat16 smem[];
    constexpr int STAGE_A_ELEMS = BM * BK;
    constexpr int STAGE_B_ELEMS = BN * BK;
    __nv_bfloat16* smem_A = smem;
    __nv_bfloat16* smem_B = smem + STAGES * STAGE_A_ELEMS;

    // L2 swizzle: group 8 CTA rows together when traversing N
    constexpr int GROUP_M = 8;
    int num_bid_m = gridDim.y;
    int num_bid_n = gridDim.x;
    int linear_id = blockIdx.y * num_bid_n + blockIdx.x;
    int group_size = GROUP_M * num_bid_n;
    int group_id = linear_id / group_size;
    int first_bid_m = group_id * GROUP_M;
    int group_m = min(num_bid_m - first_bid_m, GROUP_M);
    int bid_m = first_bid_m + (linear_id % group_m);
    int bid_n = (linear_id % group_size) / group_m;

    int block_m = bid_m * BM;
    int block_n = bid_n * BN;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id / WARPS_N;
    int warp_n = warp_id % WARPS_N;

    float acc[M_TILES][N_TILES * 2][4];
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < N_TILES * 2; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    // Each 16-byte copy covers 8 bf16 -> 8 threads cover one row of BK=64
    constexpr int CHUNKS_PER_ROW = BK / 8;  // 8
    constexpr int ROWS_PER_STEP = NUM_THREADS / CHUNKS_PER_ROW;
    int load_row_base = tid / CHUNKS_PER_ROW;
    int load_col8 = tid % CHUNKS_PER_ROW;

    auto issue_stage = [&](int stage, int k0) {
        __nv_bfloat16* sA = smem_A + stage * STAGE_A_ELEMS;
        __nv_bfloat16* sB = smem_B + stage * STAGE_B_ELEMS;

        #pragma unroll
        for (int r = load_row_base; r < BM; r += ROWS_PER_STEP) {
            int gm = block_m + r;
            int gk = k0 + load_col8 * 8;
            bool ok = (gm < M) && (gk < K);
            cp_async_cg_16(sA + r * BK + swizzle_col(r, load_col8), A + (int64_t)gm * K + gk, ok);
        }
        #pragma unroll
        for (int r = load_row_base; r < BN; r += ROWS_PER_STEP) {
            int gn = block_n + r;
            int gk = k0 + load_col8 * 8;
            bool ok = (gn < N) && (gk < K);
            cp_async_cg_16(sB + r * BK + swizzle_col(r, load_col8), B + (int64_t)gn * K + gk, ok);
        }
        cp_async_commit();
    };

    int num_k_tiles = (K > 0) ? ((K - 1) / BK + 1) : 0;

    // Prologue: fill STAGES - 1 stages
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            issue_stage(s, s * BK);
        } else {
            cp_async_commit();
        }
    }

    // Main K loop
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < num_k_tiles) {
            issue_stage(next_kt % STAGES, next_kt * BK);
        } else {
            cp_async_commit();
        }

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;
        const __nv_bfloat16* sA = smem_A + cur_stage * STAGE_A_ELEMS;
        const __nv_bfloat16* sB = smem_B + cur_stage * STAGE_B_ELEMS;

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            uint32_t fragA[M_TILES][4];
            uint32_t fragB[N_TILES][4];

            int a_row_in_tile = lane & 15;
            int a_col8 = ks * 2 + (lane >> 4);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int r = warp_m * WM + mi * 16 + a_row_in_tile;
                uint32_t addr = smem_u32addr(sA + r * BK + swizzle_col(r, a_col8));
                ldmatrix_x4(fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3], addr);
            }

            int b_row_in_tile = ((lane >> 4) * 8) + (lane & 7);
            int b_col8 = ks * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int r = warp_n * WN + ni * 16 + b_row_in_tile;
                uint32_t addr = smem_u32addr(sB + r * BK + swizzle_col(r, b_col8));
                ldmatrix_x4(fragB[ni][0], fragB[ni][1], fragB[ni][2], fragB[ni][3], addr);
            }

            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    mma_m16n8k16_bf16(
                        acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                        fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                        fragB[ni][0], fragB[ni][1],
                        acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3]
                    );
                    mma_m16n8k16_bf16(
                        acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                        fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                        fragB[ni][2], fragB[ni][3],
                        acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3]
                    );
                }
            }
        }
        __syncthreads();
    }

    // Drain any remaining async copies
    cp_async_wait<0>();

    // Epilogue: store FP32 accumulators as packed bf16x2 directly to global C
    int group_id_lane = lane >> 2;
    int tid_in_group = lane & 3;

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int r0 = block_m + warp_m * WM + mi * 16 + group_id_lane;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < N_TILES * 2; ++nj) {
            int c0 = block_n + warp_n * WN + nj * 8 + tid_in_group * 2;
            if (r0 < M && c0 + 1 < N) {
                __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
                *reinterpret_cast<__nv_bfloat162*>(C + (int64_t)r0 * N + c0) = v0;
            }
            if (r1 < M && c0 + 1 < N) {
                __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
                *reinterpret_cast<__nv_bfloat162*>(C + (int64_t)r1 * N + c0) = v1;
            }
        }
    }
}

// Config A: 64x64x64, 4 warps (128 threads), 3 stages -> 48 KB SMEM (high occupancy, great for medium M)
extern "C" __global__ __launch_bounds__(128, 2) void gemm_l3_mma_64x64(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) {
    mma_gemm_impl<64, 64, 64, 2, 2, 3>(A, B, C, M, N, K);
}

// Config A2: 32x64x64, 4 warps (128 threads), 3 stages -> 36 KB SMEM (2 CTAs/SM, doubles M-grid for M~128..256)
extern "C" __global__ __launch_bounds__(128, 2) void gemm_l3_mma_32x64(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) {
    mma_gemm_impl<32, 64, 64, 2, 2, 3>(A, B, C, M, N, K);
}

// Config A3: 64x32x64, 4 warps (128 threads), 3 stages -> 36 KB SMEM (2 CTAs/SM, half B traffic vs 32x64 at M~128..256)
extern "C" __global__ __launch_bounds__(128, 2) void gemm_l3_mma_64x32(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) {
    mma_gemm_impl<64, 32, 64, 2, 2, 3>(A, B, C, M, N, K);
}

// Config B: 128x128x64, 8 warps (256 threads), 3 stages -> 96 KB SMEM (high arithmetic intensity for large M)
extern "C" __global__ __launch_bounds__(256, 1) void gemm_l3_mma_128x128(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) {
    mma_gemm_impl<128, 128, 64, 4, 2, 3>(A, B, C, M, N, K);
}

// ============================================================================
// Level 3-SplitK-64x64: Medium-M Split-K Tensor Core MMA (M=33..256)
//   - Tile: BM=64, BN=64, BK=64, 2x2 warps (128 threads), 3 stages (48 KB SMEM -> 2 CTAs/SM)
//   - Covers M=48 in 1 M-tile (reads weight B only 1x instead of 3x vs 16x64) and M=192 in 3 M-tiles
//     with split_k=2..3 to saturate all 156/170 SMs on RTX 6000D / RTX 5090.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void gemm_l3_mma_splitk_64x64(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 64, BN = 64, BK = 64, STAGES = 3;
    constexpr int WARPS_M = 2, WARPS_N = 2;
    constexpr int NUM_THREADS = 128;
    constexpr int WM = BM / WARPS_M;  // 32
    constexpr int WN = BN / WARPS_N;  // 32
    constexpr int M_TILES = WM / 16;  // 2
    constexpr int N_TILES = WN / 16;  // 2
    constexpr int STAGE_A_ELEMS = BM * BK;
    constexpr int STAGE_B_ELEMS = BN * BK;

    extern __shared__ __nv_bfloat16 smem_sk64[];
    __nv_bfloat16* smem_A = smem_sk64;
    __nv_bfloat16* smem_B = smem_sk64 + STAGES * STAGE_A_ELEMS;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int sk = blockIdx.z;

    int total_k_tiles = (K > 0) ? ((K - 1) / BK + 1) : 0;
    int tiles_per_split = (total_k_tiles > 0) ? ((total_k_tiles - 1) / split_k + 1) : 0;
    int kt_begin = sk * tiles_per_split;
    int kt_end = min(total_k_tiles, kt_begin + tiles_per_split);
    int my_tiles = max(0, kt_end - kt_begin);

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_m = warp_id / WARPS_N;
    int warp_n = warp_id % WARPS_N;

    float acc[M_TILES][N_TILES * 2][4];
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < N_TILES * 2; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    constexpr int CHUNKS_PER_ROW = BK / 8;  // 8
    constexpr int ROWS_PER_STEP = NUM_THREADS / CHUNKS_PER_ROW;  // 16
    int load_row_base = tid / CHUNKS_PER_ROW;
    int load_col8 = tid % CHUNKS_PER_ROW;

    auto issue_stage = [&](int stage, int kt_global) {
        int k0 = kt_global * BK;
        __nv_bfloat16* sA = smem_A + stage * STAGE_A_ELEMS;
        __nv_bfloat16* sB = smem_B + stage * STAGE_B_ELEMS;
        int gk = k0 + load_col8 * 8;
        #pragma unroll
        for (int r = load_row_base; r < BM; r += ROWS_PER_STEP) {
            int gm = block_m + r;
            cp_async_cg_16(sA + r * BK + swizzle_col(r, load_col8),
                           A + (int64_t)gm * K + gk, (gm < M) && (gk < K));
        }
        #pragma unroll
        for (int r = load_row_base; r < BN; r += ROWS_PER_STEP) {
            int gn = block_n + r;
            cp_async_cg_16(sB + r * BK + swizzle_col(r, load_col8),
                           B + (int64_t)gn * K + gk, (gn < N) && (gk < K));
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < my_tiles) issue_stage(s, kt_begin + s);
        else cp_async_commit();
    }

    for (int kt = 0; kt < my_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < my_tiles) issue_stage(next_kt % STAGES, kt_begin + next_kt);
        else cp_async_commit();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;
        const __nv_bfloat16* sA = smem_A + cur_stage * STAGE_A_ELEMS;
        const __nv_bfloat16* sB = smem_B + cur_stage * STAGE_B_ELEMS;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t fragA[M_TILES][4];
            uint32_t fragB[N_TILES][4];
            int a_row_in_tile = lane & 15;
            int a_col8 = ks * 2 + (lane >> 4);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int r = warp_m * WM + mi * 16 + a_row_in_tile;
                ldmatrix_x4(fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                            smem_u32addr(sA + r * BK + swizzle_col(r, a_col8)));
            }
            int b_row_in_tile = ((lane >> 4) * 8) + (lane & 7);
            int b_col8 = ks * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int r = warp_n * WN + ni * 16 + b_row_in_tile;
                ldmatrix_x4(fragB[ni][0], fragB[ni][1], fragB[ni][2], fragB[ni][3],
                            smem_u32addr(sB + r * BK + swizzle_col(r, b_col8)));
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    mma_m16n8k16_bf16(
                        acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                        fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                        fragB[ni][0], fragB[ni][1],
                        acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3]);
                    mma_m16n8k16_bf16(
                        acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                        fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                        fragB[ni][2], fragB[ni][3],
                        acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3]);
                }
            }
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    float* out = partial + (int64_t)sk * M * N;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int r0 = block_m + warp_m * WM + mi * 16 + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nj = 0; nj < N_TILES * 2; ++nj) {
            int c0 = block_n + warp_n * WN + nj * 8 + tid_in_group * 2;
            if (r0 < M && c0 + 1 < N) {
                *reinterpret_cast<float2*>(out + (int64_t)r0 * N + c0) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
            }
            if (r1 < M && c0 + 1 < N) {
                *reinterpret_cast<float2*>(out + (int64_t)r1 * N + c0) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
            }
        }
    }
}

// ============================================================================
// Level 3-WarpSplitK: Hand-Written PTX Single-Launch Decode GEMM (M <= 32)
//   - Inspired by FlashInfer dense_bf16_gemm_warp_splitk (zero CUTLASS/CuTe/PyTorch).
//   - Warp specialization inside each CTA:
//       * Warps 0..1              : Weight B[N, K] cp.async loaders (L2::evict_first on kt>=1;
//                                   prologue tile 0 uses plain cp.async before CTA barrier to
//                                   avoid ptxas 13.0+ hinted LDGSTS mis-encoding).
//       * Warps 2..(2+A_WARPS-1)  : Activation A[M, K] cp.async loaders (kept resident in L2).
//       * Warps (2+A_WARPS)..+3   : 4 compute warps splitting BK into 4 K-slices (m16n8k16
//                                   with MMA-A = weight BN and MMA-B = activation BM so BM=8
//                                   has zero wasted M-padding!), reducing via +2-padded SMEM
//                                   mailbox with bar.sync 1, 128 — ZERO dPartial, ZERO 2nd launch!
// ============================================================================
__device__ __forceinline__ constexpr size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

template <int BN, int BM, int BK, int STAGES, int A_LOAD_WARPS>
__device__ __forceinline__ void warp_splitk_gemm_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    static_assert(BN == 16 || BN == 32, "BN must be 16 or 32");
    static_assert(BM == 8 || BM == 16 || BM == 32, "BM must be 8, 16, or 32");
    static_assert(BK == 128 || BK == 256, "BK must be 128 or 256");
    static_assert(STAGES >= 2, "STAGES must be >= 2");
    static_assert(A_LOAD_WARPS == 1 || A_LOAD_WARPS == 2, "A_LOAD_WARPS must be 1 or 2");

    constexpr int W_LOAD_WARPS = 2;
    constexpr int W_LOAD_THREADS = W_LOAD_WARPS * 32;
    constexpr int A_LOAD_THREADS = A_LOAD_WARPS * 32;
    constexpr int COMPUTE_WARP_BASE = W_LOAD_WARPS + A_LOAD_WARPS;
    constexpr int COMPUTE_WARPS = 4;
    constexpr int LOAD_THREADS = COMPUTE_WARP_BASE * 32;

    constexpr int W_STAGE_ELEMS = BN * BK;
    constexpr int A_STAGE_ELEMS = BM * BK;
    constexpr int GROUP_ROWS = 32 / BM;  // 4 (BM=8), 2 (BM=16), 1 (BM=32)
    constexpr int PARTIAL_STRIDE = ((BN * BM) / 32) * 34;

    constexpr size_t OFF_SW = 0;
    constexpr size_t OFF_SA = align_up_sz(static_cast<size_t>(STAGES) * W_STAGE_ELEMS * 2, 1024);
    constexpr size_t OFF_PART = align_up_sz(OFF_SA + static_cast<size_t>(STAGES) * A_STAGE_ELEMS * 2, 16);
    constexpr size_t OFF_BAR_FULL = align_up_sz(OFF_PART + static_cast<size_t>(COMPUTE_WARPS) * PARTIAL_STRIDE * 4, 8);
    constexpr size_t OFF_BAR_EMPTY = align_up_sz(OFF_BAR_FULL + static_cast<size_t>(STAGES) * 8, 8);

    extern __shared__ uint8_t smem_ws_raw[];
    __nv_bfloat16* sW = reinterpret_cast<__nv_bfloat16*>(smem_ws_raw + OFF_SW);
    __nv_bfloat16* sAct = reinterpret_cast<__nv_bfloat16*>(smem_ws_raw + OFF_SA);
    float* partials = reinterpret_cast<float*>(smem_ws_raw + OFF_PART);
    uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_ws_raw + OFF_BAR_FULL);
    uint64_t* bar_empty = reinterpret_cast<uint64_t*>(smem_ws_raw + OFF_BAR_EMPTY);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int block_n = blockIdx.x * BN;
    const int block_m = blockIdx.y * BM;
    const int k_tiles = K / BK;
    const bool reuse_stages = (k_tiles > STAGES);

    auto issue_w_tile = [&](int kt, int stage, bool use_evict, uint64_t policy) {
        constexpr int COPY_COUNT = (BN * BK) / (8 * W_LOAD_THREADS);
        __nv_bfloat16* dst_stage = sW + stage * W_STAGE_ELEMS;
        const int k_off = kt * BK;
        #pragma unroll
        for (int ci = 0; ci < COPY_COUNT; ++ci) {
            int linear = tid * 8 + ci * (W_LOAD_THREADS * 8);
            int row = linear / BK;
            int col = linear % BK;
            int swiz = col ^ ((row & 7) << 3);
            const __nv_bfloat16* gptr = B + (int64_t)(block_n + row) * K + (k_off + col);
            __nv_bfloat16* sptr = dst_stage + row * BK + swiz;
            if (use_evict) {
                cp_async_cg_16_evict_first(sptr, gptr, policy);
            } else {
                cp_async_cg_16_unchecked(sptr, gptr);
            }
        }
    };

    // Prologue tile 0 of weights before mbarrier init & CTA barrier (plain cp.async, no cache_hint)
    if (warp_id < W_LOAD_WARPS && k_tiles > 0) {
        issue_w_tile(0, 0, false, 0ULL);
    }
    if (warp_id == COMPUTE_WARP_BASE && lane < STAGES) {
        mbarrier_init(&bar_full[lane], LOAD_THREADS);
        if (reuse_stages) {
            mbarrier_init(&bar_empty[lane], COMPUTE_WARPS * 32);
        }
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();

    if (warp_id < W_LOAD_WARPS) {
        uint64_t policy = l2_policy_evict_first();
        uint32_t empty_phase = 1;
        if (k_tiles > 0) {
            cp_async_mbarrier_arrive_noinc(&bar_full[0]);
        }
        for (int kt = 1; kt < k_tiles; ++kt) {
            int stage = kt % STAGES;
            if (reuse_stages) {
                mbarrier_wait_parity(&bar_empty[stage], empty_phase);
            }
            issue_w_tile(kt, stage, true, policy);
            cp_async_mbarrier_arrive_noinc(&bar_full[stage]);
            if (stage == STAGES - 1) empty_phase ^= 1;
        }
        cp_async_wait_all();
    } else if (warp_id < COMPUTE_WARP_BASE) {
        constexpr int COPY_COUNT = (BM * BK) / (8 * A_LOAD_THREADS);
        const int local_tid = tid - W_LOAD_THREADS;
        uint32_t empty_phase = 1;
        for (int kt = 0; kt < k_tiles; ++kt) {
            int stage = kt % STAGES;
            if (reuse_stages) {
                mbarrier_wait_parity(&bar_empty[stage], empty_phase);
            }
            __nv_bfloat16* dst_stage = sAct + stage * A_STAGE_ELEMS;
            const int k_off = kt * BK;
            #pragma unroll
            for (int ci = 0; ci < COPY_COUNT; ++ci) {
                int linear = local_tid * 8 + ci * (A_LOAD_THREADS * 8);
                int row = linear / BK;
                int col = linear % BK;
                int gm = block_m + row;
                if (gm < M) {
                    int swiz = col ^ ((row & 7) << 3);
                    cp_async_cg_16_unchecked(
                        dst_stage + row * BK + swiz,
                        A + (int64_t)gm * K + (k_off + col));
                }
            }
            cp_async_mbarrier_arrive_noinc(&bar_full[stage]);
            if (stage == STAGES - 1) empty_phase ^= 1;
        }
        cp_async_wait_all();
    } else {
        const int cw = warp_id - COMPUTE_WARP_BASE;  // 0..3
        constexpr int M_ITERS = BN / 16;             // 1 or 2 (weight rows)
        constexpr int N_ITERS = BM / 8;              // 1, 2, or 4 (token rows)
        constexpr int K_PHASES = (BK / COMPUTE_WARPS) / 16;  // 2 (BK=128) or 4 (BK=256)
        constexpr int B_PAIRS = K_PHASES / 2;        // 1 or 2

        float acc[M_ITERS][N_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        const int k_base = cw * (BK / COMPUTE_WARPS);
        // Precompute lane-invariant SMEM element offsets within a stage
        int w_off[M_ITERS][K_PHASES];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int row = mi * 16 + (lane & 15);
            int swiz_mask = (row & 7) << 3;
            #pragma unroll
            for (int ph = 0; ph < K_PHASES; ++ph) {
                int col = k_base + ph * 16 + ((lane >> 4) << 3);
                w_off[mi][ph] = row * BK + (col ^ swiz_mask);
            }
        }
        int a_off[N_ITERS][B_PAIRS];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
            int row = ni * 8 + (lane & 7);
            int swiz_mask = (row & 7) << 3;
            #pragma unroll
            for (int pr = 0; pr < B_PAIRS; ++pr) {
                int col = k_base + pr * 32 + ((lane >> 3) << 3);
                a_off[ni][pr] = row * BK + (col ^ swiz_mask);
            }
        }

        uint32_t full_phase = 0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            int stage = kt % STAGES;
            mbarrier_wait_parity(&bar_full[stage], full_phase);
            const __nv_bfloat16* sW_st = sW + stage * W_STAGE_ELEMS;
            const __nv_bfloat16* sA_st = sAct + stage * A_STAGE_ELEMS;

            uint32_t w_reg[M_ITERS][K_PHASES][4];
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                #pragma unroll
                for (int ph = 0; ph < K_PHASES; ++ph) {
                    ldmatrix_x4(w_reg[mi][ph][0], w_reg[mi][ph][1], w_reg[mi][ph][2], w_reg[mi][ph][3],
                                smem_u32addr(sW_st + w_off[mi][ph]));
                }
            }
            uint32_t a_reg[N_ITERS][B_PAIRS][4];
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
                #pragma unroll
                for (int pr = 0; pr < B_PAIRS; ++pr) {
                    ldmatrix_x4(a_reg[ni][pr][0], a_reg[ni][pr][1], a_reg[ni][pr][2], a_reg[ni][pr][3],
                                smem_u32addr(sA_st + a_off[ni][pr]));
                }
            }

            #pragma unroll
            for (int ph = 0; ph < K_PHASES; ++ph) {
                const int pr = ph >> 1;
                const int boff = (ph & 1) << 1;
                #pragma unroll
                for (int ni = 0; ni < N_ITERS; ++ni) {
                    #pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        mma_m16n8k16_bf16(
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                            w_reg[mi][ph][0], w_reg[mi][ph][1], w_reg[mi][ph][2], w_reg[mi][ph][3],
                            a_reg[ni][pr][boff], a_reg[ni][pr][boff + 1],
                            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
            }
            if (reuse_stages) {
                mbarrier_arrive(&bar_empty[stage]);
            }
            if (stage == STAGES - 1) full_phase ^= 1;
        }

        auto partial_off = [](int feat, int tok) -> int {
            return (feat % GROUP_ROWS) * BM + (feat / GROUP_ROWS) * 34 + tok;
        };

        float* my_part = partials + cw * PARTIAL_STRIDE;
        const int f_base = lane >> 2;
        const int t_base = (lane & 3) * 2;
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int f0 = mi * 16 + f_base;
            int f1 = f0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
                int t0 = ni * 8 + t_base;
                my_part[partial_off(f0, t0)]     = acc[mi][ni][0];
                my_part[partial_off(f0, t0 + 1)] = acc[mi][ni][1];
                my_part[partial_off(f1, t0)]     = acc[mi][ni][2];
                my_part[partial_off(f1, t0 + 1)] = acc[mi][ni][3];
            }
        }

        // Synchronize only the 4 compute warps (128 threads) on named barrier 1
        asm volatile("bar.sync 1, 128;\n" ::: "memory");

        if (cw == 0) {
            constexpr int VALS_PER_LANE = (BN * BM) / 32;
            #pragma unroll
            for (int v = 0; v < VALS_PER_LANE; ++v) {
                int linear = v * 32 + lane;
                int feat = linear % BN;
                int tok = linear / BN;
                int gm = block_m + tok;
                int gn = block_n + feat;
                if (gm < M && gn < N) {
                    int poff = partial_off(feat, tok);
                    float sum = partials[0 * PARTIAL_STRIDE + poff]
                              + partials[1 * PARTIAL_STRIDE + poff]
                              + partials[2 * PARTIAL_STRIDE + poff]
                              + partials[3 * PARTIAL_STRIDE + poff];
                    C[(int64_t)gm * N + gn] = __float2bfloat16(sum);
                }
            }
        }
    }
}

// Warp Split-K tactics tuned for SM120 (99 KB opt-in SMEM/CTA):
//   - n16_m8_k256_s6  : ~74 KB SMEM (1 CTA/SM), 224 threads, M<=8,  K%256==0
//   - n16_m8_k128_s5  : ~32 KB SMEM (2 CTA/SM), 224 threads, M<=8,  K%128==0 (high N or short K)
//   - n16_m16_k256_s5 : ~84 KB SMEM (1 CTA/SM), 256 threads, M<=16, K%256==0
//   - n16_m16_k128_s4 : ~37 KB SMEM (2 CTA/SM), 256 threads, M<=16, K%128==0
//   - n16_m32_k128_s5 : ~69 KB SMEM (1 CTA/SM), 256 threads, M<=32, K%128==0
//   - n32_m8_k256_s4  : ~85 KB SMEM (1 CTA/SM), 224 threads, M<=8,  N>=4096, K%256==0
extern "C" __global__ __launch_bounds__(224, 1) void gemm_l3_warp_splitk_n16_m8_k256_s6(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { warp_splitk_gemm_impl<16, 8, 256, 6, 1>(A, B, C, M, N, K); }

extern "C" __global__ __launch_bounds__(224, 2) void gemm_l3_warp_splitk_n16_m8_k128_s5(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { warp_splitk_gemm_impl<16, 8, 128, 5, 1>(A, B, C, M, N, K); }

extern "C" __global__ __launch_bounds__(256, 1) void gemm_l3_warp_splitk_n16_m16_k256_s5(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { warp_splitk_gemm_impl<16, 16, 256, 5, 2>(A, B, C, M, N, K); }

extern "C" __global__ __launch_bounds__(256, 2) void gemm_l3_warp_splitk_n16_m16_k128_s4(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { warp_splitk_gemm_impl<16, 16, 128, 4, 2>(A, B, C, M, N, K); }

extern "C" __global__ __launch_bounds__(256, 1) void gemm_l3_warp_splitk_n16_m32_k128_s5(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { warp_splitk_gemm_impl<16, 32, 128, 5, 2>(A, B, C, M, N, K); }

extern "C" __global__ __launch_bounds__(224, 1) void gemm_l3_warp_splitk_n32_m8_k256_s4(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { warp_splitk_gemm_impl<32, 8, 256, 4, 1>(A, B, C, M, N, K); }

// ============================================================================
// Level 3-SplitK: FlashInfer-style Small/Medium-M Split-K Tensor Core MMA
//   - Tile: BM=16, BN=64, BK=64, 1x4 warps (128 threads), 3 stages (30 KB SMEM -> 3 blocks/SM)
//   - Splits K across gridDim.z CTAs so all 170 SMs on RTX 5090 stay saturated at M=6..192!
//   - Deterministic FP32 partial workspace + tiny vectorized reduction epilogue (zero atomics).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 3) void gemm_l3_mma_splitk_16x64(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ partial,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 16, BN = 64, BK = 64, STAGES = 3;
    constexpr int NUM_THREADS = 128;
    constexpr int STAGE_A_ELEMS = BM * BK;
    constexpr int STAGE_B_ELEMS = BN * BK;

    extern __shared__ __nv_bfloat16 smem_sk[];
    __nv_bfloat16* smem_A = smem_sk;
    __nv_bfloat16* smem_B = smem_sk + STAGES * STAGE_A_ELEMS;

    int block_m = blockIdx.y * BM;
    int block_n = blockIdx.x * BN;
    int sk = blockIdx.z;

    int total_k_tiles = (K > 0) ? ((K - 1) / BK + 1) : 0;
    int tiles_per_split = (total_k_tiles > 0) ? ((total_k_tiles - 1) / split_k + 1) : 0;
    int kt_begin = sk * tiles_per_split;
    int kt_end = min(total_k_tiles, kt_begin + tiles_per_split);
    int my_tiles = max(0, kt_end - kt_begin);

    int tid = threadIdx.x;
    int warp_n = tid >> 5;  // 0..3 (each warp handles 16 cols of N)
    int lane = tid & 31;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    constexpr int CHUNKS_PER_ROW = BK / 8;  // 8
    constexpr int ROWS_PER_STEP = NUM_THREADS / CHUNKS_PER_ROW;  // 16
    int load_row_base = tid / CHUNKS_PER_ROW;  // 0..15
    int load_col8 = tid % CHUNKS_PER_ROW;      // 0..7

    auto issue_stage = [&](int stage, int kt_global) {
        int k0 = kt_global * BK;
        __nv_bfloat16* sA = smem_A + stage * STAGE_A_ELEMS;
        __nv_bfloat16* sB = smem_B + stage * STAGE_B_ELEMS;

        int gm = block_m + load_row_base;
        int gk = k0 + load_col8 * 8;
        cp_async_cg_16(sA + load_row_base * BK + swizzle_col(load_row_base, load_col8),
                       A + (int64_t)gm * K + gk, (gm < M) && (gk < K));

        #pragma unroll
        for (int r = load_row_base; r < BN; r += ROWS_PER_STEP) {
            int gn = block_n + r;
            cp_async_cg_16(sB + r * BK + swizzle_col(r, load_col8),
                           B + (int64_t)gn * K + gk, (gn < N) && (gk < K));
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < my_tiles) issue_stage(s, kt_begin + s);
        else cp_async_commit();
    }

    for (int kt = 0; kt < my_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < my_tiles) issue_stage(next_kt % STAGES, kt_begin + next_kt);
        else cp_async_commit();

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;
        const __nv_bfloat16* sA = smem_A + cur_stage * STAGE_A_ELEMS;
        const __nv_bfloat16* sB = smem_B + cur_stage * STAGE_B_ELEMS;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            int ar = lane & 15;
            int ac = ks * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, smem_u32addr(sA + ar * BK + swizzle_col(ar, ac)));

            int br = warp_n * 16 + ((lane >> 4) * 8) + (lane & 7);
            int bc = ks * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b0, b1, b2, b3, smem_u32addr(sB + br * BK + swizzle_col(br, bc)));

            mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                              a0, a1, a2, a3, b0, b1,
                              acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                              a0, a1, a2, a3, b2, b3,
                              acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        }
        __syncthreads();
    }
    cp_async_wait<0>();

    float* out = partial + (int64_t)sk * M * N;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int r0 = block_m + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        int c0 = block_n + warp_n * 16 + nj * 8 + tid_in_group * 2;
        if (r0 < M && c0 + 1 < N) {
            *reinterpret_cast<float2*>(out + (int64_t)r0 * N + c0) = make_float2(acc[nj][0], acc[nj][1]);
        }
        if (r1 < M && c0 + 1 < N) {
            *reinterpret_cast<float2*>(out + (int64_t)r1 * N + c0) = make_float2(acc[nj][2], acc[nj][3]);
        }
    }
}

extern "C" __global__ void splitk_reduce_bf16(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ C,
    int elems, int split_k
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx >= elems) return;
    // Fast aligned float2 path requires even `elems` so `(int64_t)sk * elems + idx` is 8B-aligned.
    if ((elems & 1) == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            float2 v = *reinterpret_cast<const float2*>(partial + (int64_t)sk * elems + idx);
            s0 += v.x;
            s1 += v.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(C + idx) = __floats2bfloat162_rn(s0, s1);
    } else {
        float s0 = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            s0 += partial[(int64_t)sk * elems + idx];
        }
        C[idx] = __float2bfloat16(s0);
        if (idx + 1 < elems) {
            float s1 = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) {
                s1 += partial[(int64_t)sk * elems + idx + 1];
            }
            C[idx + 1] = __float2bfloat16(s1);
        }
    }
}

#include "mxfp8_kernels.cuh"
