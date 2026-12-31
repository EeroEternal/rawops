// Pure CUDA C++ BF16 GEMM/GEMV operators (zero PyTorch, zero Triton, zero CUTLASS)
// Computes row-major C[M, N] = A[M, K] @ B[N, K]^T with FP32 accumulation.
//
// Three progressive levels:
//   L1: gemm_l1_tiled          - textbook 32x32 shared-memory tiling (no Tensor Core)
//   L2: gemm_l2_decode_gemv_*  - FlashInfer bf16_gemv-inspired vectorized Decode kernel
//   L3: gemm_l3_mma_*          - PTX mma.sync.m16n8k16 + ldmatrix + cp.async pipeline + XOR swizzle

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

    int num_k_tiles = (K + BK - 1) / BK;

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

// Config B: 128x128x64, 8 warps (256 threads), 3 stages -> 96 KB SMEM (high arithmetic intensity for large M)
extern "C" __global__ __launch_bounds__(256, 1) void gemm_l3_mma_128x128(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) {
    mma_gemm_impl<128, 128, 64, 4, 2, 3>(A, B, C, M, N, K);
}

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

    int total_k_tiles = (K + BK - 1) / BK;
    int tiles_per_split = (total_k_tiles + split_k - 1) / split_k;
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
    if (idx + 1 >= elems) return;
    float s0 = 0.0f, s1 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 v = *reinterpret_cast<const float2*>(partial + (int64_t)sk * elems + idx);
        s0 += v.x;
        s1 += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(C + idx) = __floats2bfloat162_rn(s0, s1);
}
