// Blackwell SM120a TMA BF16 Prefill & Native OCP MXFP8 (mxf8f6f4 UE8M0) Kernels.
// Included by src/gemm_kernels.cu (compiled with nvcc -O3 -arch=sm_120a --cubin).
// Zero PyTorch, zero Python, zero Triton, zero CUTLASS.

#pragma once

// ============================================================================
// Blackwell TMA + mbarrier PTX helpers
// ============================================================================
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    uint32_t addr = smem_u32addr(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, int c0, int c1, uint64_t* bar
) {
    uint32_t dst = smem_u32addr(smem_dst);
    uint32_t baddr = smem_u32addr(bar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(baddr) : "memory");
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_satfinite(float lo, float hi) {
    uint16_t packed;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n"
                 : "=h"(packed) : "f"(hi), "f"(lo));
    return packed;
}

template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void mma_m16n8k32_mxfp8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X"
        ".f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%16, %17}, %15, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb),
          "n"(BID_A), "n"(TID_A), "n"(BID_B), "n"(TID_B)
    );
}

// ============================================================================
// 1. TMA Warp-Specialized Persistent Prefill BF16 GEMM (128x128x64, 3 stages)
//    - 9 warps (288 threads): Warp 8 = TMA producer, Warps 0..7 = 4x2 MMA consumers
//    - Zero __syncthreads() in K-loop, double-buffered ldmatrix/MMA register pipeline,
//      early bar_empty release right after ks=3 ldmatrix, persistent tile loop with L2 swizzle.
//    - SMEM: 3 * (128*64 + 128*64) * 2 + 48 = 98,352 B <= 99 KB opt-in cap.
// ============================================================================
extern "C" __global__ __launch_bounds__(288, 1) void gemm_l3_tma_bf16_128x128(
    const __grid_constant__ CUtensorMap tmap_a,
    const __grid_constant__ CUtensorMap tmap_b,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 128, BK = 64, STAGES = 3;
    constexpr int WARPS_M = 4, WARPS_N = 2;
    constexpr int WM = BM / WARPS_M;  // 32
    constexpr int WN = BN / WARPS_N;  // 64
    constexpr int M_TILES = WM / 16;  // 2
    constexpr int N_TILES = WN / 16;  // 4
    constexpr int STAGE_A_ELEMS = BM * BK;
    constexpr int STAGE_B_ELEMS = BN * BK;
    constexpr uint32_t TX_BYTES = (STAGE_A_ELEMS + STAGE_B_ELEMS) * 2;  // 32768 B

    constexpr size_t OFF_SA = 0;
    constexpr size_t OFF_SB = static_cast<size_t>(STAGES) * STAGE_A_ELEMS * 2;
    constexpr size_t OFF_BAR_FULL = OFF_SB + static_cast<size_t>(STAGES) * STAGE_B_ELEMS * 2;
    constexpr size_t OFF_BAR_EMPTY = OFF_BAR_FULL + static_cast<size_t>(STAGES) * 8;

    extern __shared__ uint8_t smem_tma_bf16[];
    __nv_bfloat16* smem_A = reinterpret_cast<__nv_bfloat16*>(smem_tma_bf16 + OFF_SA);
    __nv_bfloat16* smem_B = reinterpret_cast<__nv_bfloat16*>(smem_tma_bf16 + OFF_SB);
    uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_tma_bf16 + OFF_BAR_FULL);
    uint64_t* bar_empty = reinterpret_cast<uint64_t*>(smem_tma_bf16 + OFF_BAR_EMPTY);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (warp_id == 8 && lane < STAGES) {
        mbarrier_init(&bar_full[lane], 1);
        mbarrier_init(&bar_empty[lane], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();

    const int num_bid_m = (M + BM - 1) / BM;
    const int num_bid_n = (N + BN - 1) / BN;
    const int total_tiles = num_bid_m * num_bid_n;
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;
    const int num_k_tiles = (K + BK - 1) / BK;
    constexpr int GROUP_M = 8;

    auto decode_tile = [&](int linear_id, int& bm_out, int& bn_out) {
        int group_size = GROUP_M * num_bid_n;
        int group_id = linear_id / group_size;
        int first_bid_m = group_id * GROUP_M;
        int group_m = min(num_bid_m - first_bid_m, GROUP_M);
        int bid_m = first_bid_m + (linear_id % group_m);
        int bid_n = (linear_id % group_size) / group_m;
        bm_out = bid_m * BM;
        bn_out = bid_n * BN;
    };

    if (warp_id == 8) {
        if (lane == 0) {
            int block_m, block_n;
            decode_tile(static_cast<int>(blockIdx.x), block_m, block_n);
            int stage = 0;
            uint32_t empty_phase = 1;
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                mbarrier_wait_parity(&bar_empty[stage], empty_phase);
                int k0 = kt * BK;
                mbarrier_arrive_expect_tx(&bar_full[stage], TX_BYTES);
                tma_load_2d(smem_A + stage * STAGE_A_ELEMS, &tmap_a, k0, block_m, &bar_full[stage]);
                tma_load_2d(smem_B + stage * STAGE_B_ELEMS, &tmap_b, k0, block_n, &bar_full[stage]);
                stage++;
                if (stage == STAGES) {
                    stage = 0;
                    empty_phase ^= 1;
                }
            }
        }
        return;
    }

    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    // Precompute lane-invariant SMEM offsets for all 4 ks steps
    int a_off[4][M_TILES];
    int b_off[4][N_TILES];
    const int a_row_in_tile = lane & 15;
    const int b_row_in_tile = ((lane >> 4) * 8) + (lane & 7);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int a_col8 = ks * 2 + (lane >> 4);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r = warp_m * WM + mi * 16 + a_row_in_tile;
            a_off[ks][mi] = r * BK + swizzle_col(r, a_col8);
        }
        int b_col8 = ks * 2 + ((lane >> 3) & 1);
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r = warp_n * WN + ni * 16 + b_row_in_tile;
            b_off[ks][ni] = r * BK + swizzle_col(r, b_col8);
        }
    }

    int stage = 0;
    uint32_t full_phase = 0;
    const int group_id_lane = lane >> 2;
    const int tid_in_group = lane & 3;

    {
        int block_m, block_n;
        decode_tile(static_cast<int>(blockIdx.x), block_m, block_n);

        float acc[M_TILES][N_TILES * 2][4];
        #pragma unroll
        for (int i = 0; i < M_TILES; ++i)
            #pragma unroll
            for (int j = 0; j < N_TILES * 2; ++j)
                acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            mbarrier_wait_parity(&bar_full[stage], full_phase);
            const __nv_bfloat16* sA = smem_A + stage * STAGE_A_ELEMS;
            const __nv_bfloat16* sB = smem_B + stage * STAGE_B_ELEMS;

            uint32_t fragA[2][M_TILES][4];
            uint32_t fragB[2][N_TILES][4];

            auto load_ks = [&](int ks, int buf) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    ldmatrix_x4(fragA[buf][mi][0], fragA[buf][mi][1], fragA[buf][mi][2], fragA[buf][mi][3],
                                smem_u32addr(sA + a_off[ks][mi]));
                }
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    ldmatrix_x4(fragB[buf][ni][0], fragB[buf][ni][1], fragB[buf][ni][2], fragB[buf][ni][3],
                                smem_u32addr(sB + b_off[ks][ni]));
                }
            };

            auto run_mma = [&](int buf) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        mma_m16n8k16_bf16(
                            acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                            fragA[buf][mi][0], fragA[buf][mi][1], fragA[buf][mi][2], fragA[buf][mi][3],
                            fragB[buf][ni][0], fragB[buf][ni][1],
                            acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3]);
                        mma_m16n8k16_bf16(
                            acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                            fragA[buf][mi][0], fragA[buf][mi][1], fragA[buf][mi][2], fragA[buf][mi][3],
                            fragB[buf][ni][2], fragB[buf][ni][3],
                            acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3]);
                    }
                }
            };

            load_ks(0, 0);
            load_ks(1, 1);
            run_mma(0);
            load_ks(2, 0);
            run_mma(1);
            load_ks(3, 1);
            // Release SMEM stage early so TMA producer overlaps next K-tile with ks=2 & ks=3 MMAs
            mbarrier_arrive(&bar_empty[stage]);
            run_mma(0);
            run_mma(1);

            stage++;
            if (stage == STAGES) {
                stage = 0;
                full_phase ^= 1;
            }
        }

        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r0 = block_m + warp_m * WM + mi * 16 + group_id_lane;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nj = 0; nj < N_TILES * 2; ++nj) {
                int c0 = block_n + warp_n * WN + nj * 8 + tid_in_group * 2;
                if (r0 < M && c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(C + (int64_t)r0 * N + c0) =
                        __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
                }
                if (r1 < M && c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(C + (int64_t)r1 * N + c0) =
                        __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
                }
            }
        }
    }
}

// ============================================================================
// 2. Vectorized OCP MXFP8 (E4M3FN + block-32 UE8M0) Quantizer from BF16
//    - 4 threads per 32-element block (each thread loads 16B uint4 = 8 BF16, stores 8B uint2 = 8 FP8).
//    - 32 blocks per 128-thread CTA; requires K % 32 == 0 and 16B-aligned src / 8B-aligned dst_fp8.
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void quantize_bf16_to_mxfp8_ue8m0(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sf,
    int rows, int K
) {
    const int k_blocks = K >> 5;
    const int64_t total_blocks = static_cast<int64_t>(rows) * k_blocks;
    const int blk_in_cta = threadIdx.x >> 2;   // 0..31
    const int sub_lane = threadIdx.x & 3;      // 0..3 (8 elems each)
    const int64_t blk_global = static_cast<int64_t>(blockIdx.x) * 32 + blk_in_cta;
    if (blk_global >= total_blocks) return;

    const int64_t elem_off = blk_global * 32 + sub_lane * 8;
    uint4 v4 = *reinterpret_cast<const uint4*>(src + elem_off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]);
    float2 f3 = __bfloat1622float2(b2[3]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint32_t ue8m0;
    float inv_scale;
    if (amax == 0.0f) {
        ue8m0 = 127u;
        inv_scale = 1.0f;
    } else {
        float ratio = amax * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(ratio);
        uint32_t exp = (bits >> 23) & 0xFFu;
        if ((bits & 0x007FFFFFu) != 0u) exp += 1u;
        if (exp < 1u) exp = 1u;
        if (exp > 253u) exp = 253u;
        ue8m0 = exp;
        inv_scale = __uint_as_float((254u - exp) << 23);
    }

    uint16_t p0 = f32x2_to_e4m3x2_satfinite(f0.x * inv_scale, f0.y * inv_scale);
    uint16_t p1 = f32x2_to_e4m3x2_satfinite(f1.x * inv_scale, f1.y * inv_scale);
    uint16_t p2 = f32x2_to_e4m3x2_satfinite(f2.x * inv_scale, f2.y * inv_scale);
    uint16_t p3 = f32x2_to_e4m3x2_satfinite(f3.x * inv_scale, f3.y * inv_scale);
    uint2 out2 = make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
    *reinterpret_cast<uint2*>(dst_fp8 + elem_off) = out2;
    if (sub_lane == 0) {
        dst_sf[blk_global] = static_cast<uint8_t>(ue8m0);
    }
}

// ============================================================================
// 3. MXFP8 Single-Launch Warp Split-K Decode GEMM (M <= 32, BK = 256 FP8)
//    - Half the weight bytes of BF16, 2x K per MMA (m16n8k32.mxf8f6f4), zero dPartial!
//    - Scales SFA[M, K/32], SFB[N, K/32] loaded via L2-cached __ldg (2 bytes per k=64 slice).
// ============================================================================
template <int BN, int BM, int BK, int STAGES, int A_LOAD_WARPS>
__device__ __forceinline__ void mxfp8_warp_splitk_impl(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFB,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    static_assert(BN == 16 || BN == 32, "BN must be 16 or 32");
    static_assert(BM == 8 || BM == 16 || BM == 32, "BM must be 8, 16, or 32");
    static_assert(BK == 256, "BK must be 256 FP8 elements (256 bytes/row)");
    static_assert(STAGES >= 2, "STAGES must be >= 2");
    static_assert(A_LOAD_WARPS == 1 || A_LOAD_WARPS == 2, "A_LOAD_WARPS must be 1 or 2");

    constexpr int W_LOAD_WARPS = 2;
    constexpr int W_LOAD_THREADS = W_LOAD_WARPS * 32;
    constexpr int A_LOAD_THREADS = A_LOAD_WARPS * 32;
    constexpr int COMPUTE_WARP_BASE = W_LOAD_WARPS + A_LOAD_WARPS;
    constexpr int COMPUTE_WARPS = 4;
    constexpr int LOAD_THREADS = COMPUTE_WARP_BASE * 32;

    constexpr int W_STAGE_BYTES = BN * BK;
    constexpr int A_STAGE_BYTES = BM * BK;
    constexpr int GROUP_ROWS = 32 / BM;
    constexpr int PARTIAL_STRIDE = ((BN * BM) / 32) * 34;

    constexpr size_t OFF_SW = 0;
    constexpr size_t OFF_SA = align_up_sz(static_cast<size_t>(STAGES) * W_STAGE_BYTES, 1024);
    constexpr size_t OFF_PART = align_up_sz(OFF_SA + static_cast<size_t>(STAGES) * A_STAGE_BYTES, 16);
    constexpr size_t OFF_BAR_FULL = align_up_sz(OFF_PART + static_cast<size_t>(COMPUTE_WARPS) * PARTIAL_STRIDE * 4, 8);
    constexpr size_t OFF_BAR_EMPTY = align_up_sz(OFF_BAR_FULL + static_cast<size_t>(STAGES) * 8, 8);

    extern __shared__ uint8_t smem_mx_wsk[];
    uint8_t* sW = smem_mx_wsk + OFF_SW;
    uint8_t* sAct = smem_mx_wsk + OFF_SA;
    float* partials = reinterpret_cast<float*>(smem_mx_wsk + OFF_PART);
    uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_mx_wsk + OFF_BAR_FULL);
    uint64_t* bar_empty = reinterpret_cast<uint64_t*>(smem_mx_wsk + OFF_BAR_EMPTY);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int block_n = blockIdx.x * BN;
    const int block_m = blockIdx.y * BM;
    const int k_tiles = K / BK;
    const int k_sf_stride = K >> 5;  // K / 32
    const bool reuse_stages = (k_tiles > STAGES);

    auto issue_w_tile = [&](int kt, int stage, bool use_evict, uint64_t policy) {
        constexpr int COPY_COUNT = (BN * BK) / (16 * W_LOAD_THREADS);
        uint8_t* dst_stage = sW + stage * W_STAGE_BYTES;
        const int k_off = kt * BK;
        #pragma unroll
        for (int ci = 0; ci < COPY_COUNT; ++ci) {
            int linear = tid * 16 + ci * (W_LOAD_THREADS * 16);
            int row = linear / BK;
            int col = linear % BK;
            int swiz = col ^ ((row & 7) << 4);
            const uint8_t* gptr = B + (int64_t)(block_n + row) * K + (k_off + col);
            uint8_t* sptr = dst_stage + row * BK + swiz;
            if (use_evict) {
                cp_async_cg_16_evict_first(sptr, gptr, policy);
            } else {
                cp_async_cg_16_unchecked(sptr, gptr);
            }
        }
    };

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
        constexpr int COPY_COUNT = (BM * BK) / (16 * A_LOAD_THREADS);
        const int local_tid = tid - W_LOAD_THREADS;
        uint32_t empty_phase = 1;
        for (int kt = 0; kt < k_tiles; ++kt) {
            int stage = kt % STAGES;
            if (reuse_stages) {
                mbarrier_wait_parity(&bar_empty[stage], empty_phase);
            }
            uint8_t* dst_stage = sAct + stage * A_STAGE_BYTES;
            const int k_off = kt * BK;
            #pragma unroll
            for (int ci = 0; ci < COPY_COUNT; ++ci) {
                int linear = local_tid * 16 + ci * (A_LOAD_THREADS * 16);
                int row = linear / BK;
                int col = linear % BK;
                int gm = block_m + row;
                if (gm < M) {
                    int swiz = col ^ ((row & 7) << 4);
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
        // Each compute warp handles 64 FP8 K-elements = 2 x k32 MMA phases
        const int k_base = cw * 64;
        const int sf_k_base = cw * 2;  // 2 scale bytes per warp per BK=256 tile

        float acc[M_ITERS][N_ITERS][4];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni)
                acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

        int w_off[M_ITERS][2];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int row = mi * 16 + (lane & 15);
            int swiz_mask = (row & 7) << 4;
            #pragma unroll
            for (int ph = 0; ph < 2; ++ph) {
                int col = k_base + ph * 32 + ((lane >> 4) << 4);
                w_off[mi][ph] = row * BK + (col ^ swiz_mask);
            }
        }
        int a_off[N_ITERS];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
            int row = ni * 8 + (lane & 7);
            int swiz_mask = (row & 7) << 4;
            int col = k_base + ((lane >> 3) << 4);
            a_off[ni] = row * BK + (col ^ swiz_mask);
        }

        // Empirical SM120a scale-factor lane mapping:
        //   MMA-A (weight, tid=0): sfa_row = (lane >> 2) + (lane & 1) * 8 (used on (lane & 2) == 0)
        //   MMA-B (act,    tid=0): sfb_row = (lane >> 2)                  (used on (lane & 3) == 0)
        const int sfw_local_row = (lane >> 2) + ((lane & 1) << 3);
        const int sfa_local_row = (lane >> 2);
        const uint8_t* sfb_row_ptrs[M_ITERS];
        #pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            int gn = block_n + mi * 16 + sfw_local_row;
            sfb_row_ptrs[mi] = SFB + (int64_t)gn * k_sf_stride + sf_k_base;
        }
        const uint8_t* sfa_row_ptrs[N_ITERS];
        bool sfa_row_valid[N_ITERS];
        #pragma unroll
        for (int ni = 0; ni < N_ITERS; ++ni) {
            int gm = block_m + ni * 8 + sfa_local_row;
            sfa_row_valid[ni] = (gm < M);
            sfa_row_ptrs[ni] = SFA + (int64_t)(sfa_row_valid[ni] ? gm : 0) * k_sf_stride + sf_k_base;
        }

        uint32_t full_phase = 0;
        for (int kt = 0; kt < k_tiles; ++kt) {
            int stage = kt % STAGES;
            const int sf_kt_off = kt * 8;

            // Issue scale loads (2 bytes per row) overlapped with mbarrier wait
            uint32_t sfw_reg[M_ITERS];
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sfb_row_ptrs[mi] + sf_kt_off));
                sfw_reg[mi] = static_cast<uint32_t>(s2);
            }
            uint32_t sfa_reg[N_ITERS];
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
                if (sfa_row_valid[ni]) {
                    uint16_t s2 = __ldg(reinterpret_cast<const uint16_t*>(sfa_row_ptrs[ni] + sf_kt_off));
                    sfa_reg[ni] = static_cast<uint32_t>(s2);
                } else {
                    sfa_reg[ni] = 0x7f7fu;
                }
            }

            mbarrier_wait_parity(&bar_full[stage], full_phase);
            const uint8_t* sW_st = sW + stage * W_STAGE_BYTES;
            const uint8_t* sA_st = sAct + stage * A_STAGE_BYTES;

            uint32_t w_reg[M_ITERS][2][4];
            #pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                ldmatrix_x4(w_reg[mi][0][0], w_reg[mi][0][1], w_reg[mi][0][2], w_reg[mi][0][3],
                            smem_u32addr(sW_st + w_off[mi][0]));
                ldmatrix_x4(w_reg[mi][1][0], w_reg[mi][1][1], w_reg[mi][1][2], w_reg[mi][1][3],
                            smem_u32addr(sW_st + w_off[mi][1]));
            }
            uint32_t a_reg[N_ITERS][4];
            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
                ldmatrix_x4(a_reg[ni][0], a_reg[ni][1], a_reg[ni][2], a_reg[ni][3],
                            smem_u32addr(sA_st + a_off[ni]));
            }
            if (reuse_stages) {
                mbarrier_arrive(&bar_empty[stage]);
            }

            #pragma unroll
            for (int ni = 0; ni < N_ITERS; ++ni) {
                #pragma unroll
                for (int mi = 0; mi < M_ITERS; ++mi) {
                    mma_m16n8k32_mxfp8<0, 0, 0, 0>(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        w_reg[mi][0][0], w_reg[mi][0][1], w_reg[mi][0][2], w_reg[mi][0][3],
                        a_reg[ni][0], a_reg[ni][1],
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        sfw_reg[mi], sfa_reg[ni]);
                    mma_m16n8k32_mxfp8<1, 0, 1, 0>(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        w_reg[mi][1][0], w_reg[mi][1][1], w_reg[mi][1][2], w_reg[mi][1][3],
                        a_reg[ni][2], a_reg[ni][3],
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        sfw_reg[mi], sfa_reg[ni]);
                }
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

extern "C" __global__ __launch_bounds__(224, 2) void mxfp8_wsk_n16_m8_k256_s6(
    const uint8_t* A, const uint8_t* SFA, const uint8_t* B, const uint8_t* SFB,
    __nv_bfloat16* C, int M, int N, int K
) { mxfp8_warp_splitk_impl<16, 8, 256, 6, 1>(A, SFA, B, SFB, C, M, N, K); }

extern "C" __global__ __launch_bounds__(256, 1) void mxfp8_wsk_n16_m16_k256_s6(
    const uint8_t* A, const uint8_t* SFA, const uint8_t* B, const uint8_t* SFB,
    __nv_bfloat16* C, int M, int N, int K
) { mxfp8_warp_splitk_impl<16, 16, 256, 6, 2>(A, SFA, B, SFB, C, M, N, K); }

extern "C" __global__ __launch_bounds__(256, 1) void mxfp8_wsk_n16_m32_k256_s5(
    const uint8_t* A, const uint8_t* SFA, const uint8_t* B, const uint8_t* SFB,
    __nv_bfloat16* C, int M, int N, int K
) { mxfp8_warp_splitk_impl<16, 32, 256, 5, 2>(A, SFA, B, SFB, C, M, N, K); }

extern "C" __global__ __launch_bounds__(224, 1) void mxfp8_wsk_n32_m8_k256_s5(
    const uint8_t* A, const uint8_t* SFA, const uint8_t* B, const uint8_t* SFB,
    __nv_bfloat16* C, int M, int N, int K
) { mxfp8_warp_splitk_impl<32, 8, 256, 5, 1>(A, SFA, B, SFB, C, M, N, K); }

// ============================================================================
// 4. MXFP8 Medium-M Split-K Tensor Core MMA (64x64x128, 4 warps, 3 stages = 48 KB SMEM)
//    - Saturates all 156/170 SMs at M = 17..256 (2 CTAs/SM), reuses splitk_reduce_bf16.
// ============================================================================
__device__ __forceinline__ int swizzle_col_fp8(int row, int col16) {
    return (col16 ^ (row & 7)) << 4;
}

extern "C" __global__ __launch_bounds__(128, 2) void mxfp8_mma_splitk_64x64_k128(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ SFA,
    const uint8_t* __restrict__ B,
    const uint8_t* __restrict__ SFB,
    float* __restrict__ partial,
    int M, int N, int K, int split_k
) {
    constexpr int BM = 64, BN = 64, BK = 128, STAGES = 3;
    constexpr int WARPS_M = 2, WARPS_N = 2;
    constexpr int NUM_THREADS = 128;
    constexpr int WM = BM / WARPS_M;  // 32
    constexpr int WN = BN / WARPS_N;  // 32
    constexpr int M_TILES = WM / 16;  // 2
    constexpr int N_TILES = WN / 16;  // 2
    constexpr int STAGE_A_BYTES = BM * BK;  // 8192
    constexpr int STAGE_B_BYTES = BN * BK;  // 8192

    extern __shared__ uint8_t smem_mx_sk64[];
    uint8_t* smem_A = smem_mx_sk64;
    uint8_t* smem_B = smem_mx_sk64 + STAGES * STAGE_A_BYTES;

    const int block_m = blockIdx.y * BM;
    const int block_n = blockIdx.x * BN;
    const int sk = blockIdx.z;
    const int k_sf_stride = K >> 5;

    const int total_k_tiles = (K > 0) ? ((K - 1) / BK + 1) : 0;
    const int tiles_per_split = (total_k_tiles > 0) ? ((total_k_tiles - 1) / split_k + 1) : 0;
    const int kt_begin = sk * tiles_per_split;
    const int kt_end = min(total_k_tiles, kt_begin + tiles_per_split);
    const int my_tiles = max(0, kt_end - kt_begin);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    float acc[M_TILES][N_TILES * 2][4];
    #pragma unroll
    for (int i = 0; i < M_TILES; ++i)
        #pragma unroll
        for (int j = 0; j < N_TILES * 2; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    constexpr int CHUNKS_PER_ROW = BK / 16;  // 8
    constexpr int ROWS_PER_STEP = NUM_THREADS / CHUNKS_PER_ROW;  // 16
    const int load_row_base = tid / CHUNKS_PER_ROW;
    const int load_col16 = tid % CHUNKS_PER_ROW;

    auto issue_stage = [&](int stage, int kt_global) {
        int k0 = kt_global * BK;
        uint8_t* sA = smem_A + stage * STAGE_A_BYTES;
        uint8_t* sB = smem_B + stage * STAGE_B_BYTES;
        int gk = k0 + load_col16 * 16;
        #pragma unroll
        for (int r = load_row_base; r < BM; r += ROWS_PER_STEP) {
            int gm = block_m + r;
            cp_async_cg_16(sA + r * BK + swizzle_col_fp8(r, load_col16),
                           A + (int64_t)gm * K + gk, (gm < M) && (gk < K));
        }
        #pragma unroll
        for (int r = load_row_base; r < BN; r += ROWS_PER_STEP) {
            int gn = block_n + r;
            cp_async_cg_16(sB + r * BK + swizzle_col_fp8(r, load_col16),
                           B + (int64_t)gn * K + gk, (gn < N) && (gk < K));
        }
        cp_async_commit();
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < my_tiles) issue_stage(s, kt_begin + s);
        else cp_async_commit();
    }

    // Scale row pointers per lane:
    //   sfa (MMA-A, tid=0): row = (lane >> 2) + (lane & 1) * 8
    //   sfb (MMA-B, tid=0 for even nj, tid=1 for odd nj): row = (lane >> 2) + (lane & 1) * 8
    const int sf_row_in_16 = (lane >> 2) + ((lane & 1) << 3);
    const uint8_t* sfa_ptrs[M_TILES];
    bool sfa_valid[M_TILES];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int gm = block_m + warp_m * WM + mi * 16 + sf_row_in_16;
        sfa_valid[mi] = (gm < M);
        sfa_ptrs[mi] = SFA + (int64_t)(sfa_valid[mi] ? gm : 0) * k_sf_stride;
    }
    const uint8_t* sfb_ptrs[N_TILES];
    bool sfb_valid[N_TILES];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int gn = block_n + warp_n * WN + ni * 16 + sf_row_in_16;
        sfb_valid[ni] = (gn < N);
        sfb_ptrs[ni] = SFB + (int64_t)(sfb_valid[ni] ? gn : 0) * k_sf_stride;
    }

    for (int kt = 0; kt < my_tiles; ++kt) {
        int next_kt = kt + (STAGES - 1);
        if (next_kt < my_tiles) issue_stage(next_kt % STAGES, kt_begin + next_kt);
        else cp_async_commit();

        int sf_off = (kt_begin + kt) * 4;
        uint32_t sfa_reg[M_TILES];
        uint32_t sfb_reg[N_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            sfa_reg[mi] = sfa_valid[mi]
                ? __ldg(reinterpret_cast<const uint32_t*>(sfa_ptrs[mi] + sf_off))
                : 0x7f7f7f7fu;
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            sfb_reg[ni] = sfb_valid[ni]
                ? __ldg(reinterpret_cast<const uint32_t*>(sfb_ptrs[ni] + sf_off))
                : 0x7f7f7f7fu;
        }

        cp_async_wait<STAGES - 1>();
        __syncthreads();

        int cur_stage = kt % STAGES;
        const uint8_t* sA = smem_A + cur_stage * STAGE_A_BYTES;
        const uint8_t* sB = smem_B + cur_stage * STAGE_B_BYTES;

        auto do_ks = [&]<int KS>() {
            uint32_t fragA[M_TILES][4];
            uint32_t fragB[N_TILES][4];
            int a_row_in_tile = lane & 15;
            int a_col16 = KS * 2 + (lane >> 4);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int r = warp_m * WM + mi * 16 + a_row_in_tile;
                ldmatrix_x4(fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                            smem_u32addr(sA + r * BK + swizzle_col_fp8(r, a_col16)));
            }
            int b_row_in_tile = ((lane >> 4) * 8) + (lane & 7);
            int b_col16 = KS * 2 + ((lane >> 3) & 1);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int r = warp_n * WN + ni * 16 + b_row_in_tile;
                ldmatrix_x4(fragB[ni][0], fragB[ni][1], fragB[ni][2], fragB[ni][3],
                            smem_u32addr(sB + r * BK + swizzle_col_fp8(r, b_col16)));
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    mma_m16n8k32_mxfp8<KS, 0, KS, 0>(
                        acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                        fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                        fragB[ni][0], fragB[ni][1],
                        acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                        sfa_reg[mi], sfb_reg[ni]);
                    mma_m16n8k32_mxfp8<KS, 0, KS, 1>(
                        acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                        fragA[mi][0], fragA[mi][1], fragA[mi][2], fragA[mi][3],
                        fragB[ni][2], fragB[ni][3],
                        acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                        sfa_reg[mi], sfb_reg[ni]);
                }
            }
        };
        do_ks.template operator()<0>();
        do_ks.template operator()<1>();
        do_ks.template operator()<2>();
        do_ks.template operator()<3>();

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
// 5. MXFP8 TMA Warp-Specialized Persistent Prefill GEMM (128x128x128, 3 stages)
//    - 9 warps (288 threads): Warp 8 = TMA producer (UINT8 SWIZZLE_128B, 32 KB/stage),
//      Warps 0..7 = 4x2 MXFP8 MMA consumers with double-buffered ldmatrix/MMA + early bar_empty.
//    - SMEM: 3 * (128*128 + 128*128) + 48 = 98,352 B <= 99 KB opt-in cap.
// ============================================================================
extern "C" __global__ __launch_bounds__(288, 1) void mxfp8_tma_128x128_k128(
    const __grid_constant__ CUtensorMap tmap_a,
    const uint8_t* __restrict__ SFA,
    const __grid_constant__ CUtensorMap tmap_b,
    const uint8_t* __restrict__ SFB,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 128, BK = 128, STAGES = 3;
    constexpr int WARPS_M = 4, WARPS_N = 2;
    constexpr int WM = BM / WARPS_M;  // 32
    constexpr int WN = BN / WARPS_N;  // 64
    constexpr int M_TILES = WM / 16;  // 2
    constexpr int N_TILES = WN / 16;  // 4
    constexpr int STAGE_A_BYTES = BM * BK;  // 16384
    constexpr int STAGE_B_BYTES = BN * BK;  // 16384
    constexpr uint32_t TX_BYTES = STAGE_A_BYTES + STAGE_B_BYTES;  // 32768 B

    constexpr size_t OFF_SA = 0;
    constexpr size_t OFF_SB = static_cast<size_t>(STAGES) * STAGE_A_BYTES;
    constexpr size_t OFF_BAR_FULL = OFF_SB + static_cast<size_t>(STAGES) * STAGE_B_BYTES;
    constexpr size_t OFF_BAR_EMPTY = OFF_BAR_FULL + static_cast<size_t>(STAGES) * 8;

    extern __shared__ uint8_t smem_tma_mx[];
    uint8_t* smem_A = smem_tma_mx + OFF_SA;
    uint8_t* smem_B = smem_tma_mx + OFF_SB;
    uint64_t* bar_full = reinterpret_cast<uint64_t*>(smem_tma_mx + OFF_BAR_FULL);
    uint64_t* bar_empty = reinterpret_cast<uint64_t*>(smem_tma_mx + OFF_BAR_EMPTY);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (warp_id == 8 && lane < STAGES) {
        mbarrier_init(&bar_full[lane], 1);
        mbarrier_init(&bar_empty[lane], 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();

    const int num_bid_m = (M + BM - 1) / BM;
    const int num_bid_n = (N + BN - 1) / BN;
    const int total_tiles = num_bid_m * num_bid_n;
    if (static_cast<int>(blockIdx.x) >= total_tiles) return;
    const int num_k_tiles = (K + BK - 1) / BK;
    const int k_sf_stride = K >> 5;
    constexpr int GROUP_M = 8;

    auto decode_tile = [&](int linear_id, int& bm_out, int& bn_out) {
        int group_size = GROUP_M * num_bid_n;
        int group_id = linear_id / group_size;
        int first_bid_m = group_id * GROUP_M;
        int group_m = min(num_bid_m - first_bid_m, GROUP_M);
        int bid_m = first_bid_m + (linear_id % group_m);
        int bid_n = (linear_id % group_size) / group_m;
        bm_out = bid_m * BM;
        bn_out = bid_n * BN;
    };

    if (warp_id == 8) {
        if (lane == 0) {
            int block_m, block_n;
            decode_tile(static_cast<int>(blockIdx.x), block_m, block_n);
            int stage = 0;
            uint32_t empty_phase = 1;
            for (int kt = 0; kt < num_k_tiles; ++kt) {
                mbarrier_wait_parity(&bar_empty[stage], empty_phase);
                int k0 = kt * BK;
                mbarrier_arrive_expect_tx(&bar_full[stage], TX_BYTES);
                tma_load_2d(smem_A + stage * STAGE_A_BYTES, &tmap_a, k0, block_m, &bar_full[stage]);
                tma_load_2d(smem_B + stage * STAGE_B_BYTES, &tmap_b, k0, block_n, &bar_full[stage]);
                stage++;
                if (stage == STAGES) {
                    stage = 0;
                    empty_phase ^= 1;
                }
            }
        }
        return;
    }

    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    int a_off[4][M_TILES];
    int b_off[4][N_TILES];
    const int a_row_in_tile = lane & 15;
    const int b_row_in_tile = ((lane >> 4) * 8) + (lane & 7);
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int a_col16 = ks * 2 + (lane >> 4);
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r = warp_m * WM + mi * 16 + a_row_in_tile;
            a_off[ks][mi] = r * BK + swizzle_col_fp8(r, a_col16);
        }
        int b_col16 = ks * 2 + ((lane >> 3) & 1);
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int r = warp_n * WN + ni * 16 + b_row_in_tile;
            b_off[ks][ni] = r * BK + swizzle_col_fp8(r, b_col16);
        }
    }

    int stage = 0;
    uint32_t full_phase = 0;
    const int group_id_lane = lane >> 2;
    const int tid_in_group = lane & 3;
    const int sf_row_in_16 = group_id_lane + ((lane & 1) << 3);

    {
        int block_m, block_n;
        decode_tile(static_cast<int>(blockIdx.x), block_m, block_n);

        const uint8_t* sfa_ptrs[M_TILES];
        bool sfa_valid[M_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int gm = block_m + warp_m * WM + mi * 16 + sf_row_in_16;
            sfa_valid[mi] = (gm < M);
            sfa_ptrs[mi] = SFA + (int64_t)(sfa_valid[mi] ? gm : 0) * k_sf_stride;
        }
        const uint8_t* sfb_ptrs[N_TILES];
        bool sfb_valid[N_TILES];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            int gn = block_n + warp_n * WN + ni * 16 + sf_row_in_16;
            sfb_valid[ni] = (gn < N);
            sfb_ptrs[ni] = SFB + (int64_t)(sfb_valid[ni] ? gn : 0) * k_sf_stride;
        }

        float acc[M_TILES][N_TILES * 2][4];
        #pragma unroll
        for (int i = 0; i < M_TILES; ++i)
            #pragma unroll
            for (int j = 0; j < N_TILES * 2; ++j)
                acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

        for (int kt = 0; kt < num_k_tiles; ++kt) {
            const int sf_off = kt * 4;
            uint32_t sfa_reg[M_TILES];
            uint32_t sfb_reg[N_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                sfa_reg[mi] = sfa_valid[mi]
                    ? __ldg(reinterpret_cast<const uint32_t*>(sfa_ptrs[mi] + sf_off))
                    : 0x7f7f7f7fu;
            }
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                sfb_reg[ni] = sfb_valid[ni]
                    ? __ldg(reinterpret_cast<const uint32_t*>(sfb_ptrs[ni] + sf_off))
                    : 0x7f7f7f7fu;
            }

            mbarrier_wait_parity(&bar_full[stage], full_phase);
            const uint8_t* sA = smem_A + stage * STAGE_A_BYTES;
            const uint8_t* sB = smem_B + stage * STAGE_B_BYTES;

            uint32_t fragA[2][M_TILES][4];
            uint32_t fragB[2][N_TILES][4];

            auto load_ks = [&](int ks, int buf) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    ldmatrix_x4(fragA[buf][mi][0], fragA[buf][mi][1], fragA[buf][mi][2], fragA[buf][mi][3],
                                smem_u32addr(sA + a_off[ks][mi]));
                }
                #pragma unroll
                for (int ni = 0; ni < N_TILES; ++ni) {
                    ldmatrix_x4(fragB[buf][ni][0], fragB[buf][ni][1], fragB[buf][ni][2], fragB[buf][ni][3],
                                smem_u32addr(sB + b_off[ks][ni]));
                }
            };

            auto run_mma = [&]<int KS>(int buf) {
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < N_TILES; ++ni) {
                        mma_m16n8k32_mxfp8<KS, 0, KS, 0>(
                            acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                            fragA[buf][mi][0], fragA[buf][mi][1], fragA[buf][mi][2], fragA[buf][mi][3],
                            fragB[buf][ni][0], fragB[buf][ni][1],
                            acc[mi][ni * 2][0], acc[mi][ni * 2][1], acc[mi][ni * 2][2], acc[mi][ni * 2][3],
                            sfa_reg[mi], sfb_reg[ni]);
                        mma_m16n8k32_mxfp8<KS, 0, KS, 1>(
                            acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                            fragA[buf][mi][0], fragA[buf][mi][1], fragA[buf][mi][2], fragA[buf][mi][3],
                            fragB[buf][ni][2], fragB[buf][ni][3],
                            acc[mi][ni * 2 + 1][0], acc[mi][ni * 2 + 1][1], acc[mi][ni * 2 + 1][2], acc[mi][ni * 2 + 1][3],
                            sfa_reg[mi], sfb_reg[ni]);
                    }
                }
            };

            load_ks(0, 0);
            load_ks(1, 1);
            run_mma.template operator()<0>(0);
            load_ks(2, 0);
            run_mma.template operator()<1>(1);
            load_ks(3, 1);
            mbarrier_arrive(&bar_empty[stage]);
            run_mma.template operator()<2>(0);
            run_mma.template operator()<3>(1);

            stage++;
            if (stage == STAGES) {
                stage = 0;
                full_phase ^= 1;
            }
        }

        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            int r0 = block_m + warp_m * WM + mi * 16 + group_id_lane;
            int r1 = r0 + 8;
            #pragma unroll
            for (int nj = 0; nj < N_TILES * 2; ++nj) {
                int c0 = block_n + warp_n * WN + nj * 8 + tid_in_group * 2;
                if (r0 < M && c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(C + (int64_t)r0 * N + c0) =
                        __floats2bfloat162_rn(acc[mi][nj][0], acc[mi][nj][1]);
                }
                if (r1 < M && c0 + 1 < N) {
                    *reinterpret_cast<__nv_bfloat162*>(C + (int64_t)r1 * N + c0) =
                        __floats2bfloat162_rn(acc[mi][nj][2], acc[mi][nj][3]);
                }
            }
        }
    }
}
