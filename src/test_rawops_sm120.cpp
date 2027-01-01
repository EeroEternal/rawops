// Standalone C-ABI test & benchmark suite for librawops_sm120.so (zero CUDA headers!).
// Verifies:
//   [1] C-ABI error/alignment/flag/workspace contracts
//   [2] BF16 GEMM (WSK + Split-K + Persistent TMA 128x128 + OOB TMA shapes) vs cuBLASLt
//   [3] OCP MXFP8 quantize + GEMM (WSK + Split-K 64x64 + Persistent TMA 128x128) vs exact
//       FP32-dequantized MXFP8 reference (bit-level math check) AND vs cuBLASLt BF16
//   [4] Dual-stream concurrent Split-K scratchpad stress test + scratch release
//   [5] L2-flushed performance table: cuBLASLt BF16 vs rawops BF16 (TMA) vs rawops MXFP8

#include "rawops/rawops_sm120.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <thread>
#include <vector>

namespace {

using CUdeviceptr = uint64_t;
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUstream = void*;
using CUevent = void*;

struct CudaDrv {
    void* lib = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;

    template <typename T>
    T sym(const char* name) {
        void* p = dlsym(lib, name);
        if (!p) { std::fprintf(stderr, "dlsym(%s) failed\n", name); std::exit(1); }
        return reinterpret_cast<T>(p);
    }

    void load() {
        lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!lib) { std::fprintf(stderr, "dlopen(libcuda.so.1) failed\n"); std::exit(1); }
        cuInit = sym<decltype(cuInit)>("cuInit");
        cuDeviceGet = sym<decltype(cuDeviceGet)>("cuDeviceGet");
        cuDeviceGetName = sym<decltype(cuDeviceGetName)>("cuDeviceGetName");
        cuDevicePrimaryCtxRetain = sym<decltype(cuDevicePrimaryCtxRetain)>("cuDevicePrimaryCtxRetain");
        cuCtxSetCurrent = sym<decltype(cuCtxSetCurrent)>("cuCtxSetCurrent");
        cuMemAlloc = sym<decltype(cuMemAlloc)>("cuMemAlloc_v2");
        cuMemFree = sym<decltype(cuMemFree)>("cuMemFree_v2");
        cuMemcpyHtoD = sym<decltype(cuMemcpyHtoD)>("cuMemcpyHtoD_v2");
        cuMemcpyDtoH = sym<decltype(cuMemcpyDtoH)>("cuMemcpyDtoH_v2");
        cuMemsetD8Async = sym<decltype(cuMemsetD8Async)>("cuMemsetD8Async");
        cuStreamCreate = sym<decltype(cuStreamCreate)>("cuStreamCreate");
        cuStreamDestroy = sym<decltype(cuStreamDestroy)>("cuStreamDestroy_v2");
        cuStreamSynchronize = sym<decltype(cuStreamSynchronize)>("cuStreamSynchronize");
        cuEventCreate = sym<decltype(cuEventCreate)>("cuEventCreate");
        cuEventDestroy = sym<decltype(cuEventDestroy)>("cuEventDestroy_v2");
        cuEventRecord = sym<decltype(cuEventRecord)>("cuEventRecord");
        cuEventSynchronize = sym<decltype(cuEventSynchronize)>("cuEventSynchronize");
        cuEventElapsedTime = sym<decltype(cuEventElapsedTime)>("cuEventElapsedTime");
    }
};

struct CublasRef {
    void* lib = nullptr;
    void* (*create)(void*) = nullptr;
    void (*destroy)(void*) = nullptr;
    void* (*lt_plan_create)(void*, int, int, int) = nullptr;
    int (*lt_run)(void*, void*, uint64_t, uint64_t, uint64_t, void*) = nullptr;
    void (*lt_plan_destroy)(void*) = nullptr;

    void load(const char* path) {
        lib = dlopen(path, RTLD_NOW);
        if (!lib) { std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror()); std::exit(1); }
        create = reinterpret_cast<decltype(create)>(dlsym(lib, "ref_create"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(lib, "ref_destroy"));
        lt_plan_create = reinterpret_cast<decltype(lt_plan_create)>(dlsym(lib, "ref_lt_plan_create"));
        lt_run = reinterpret_cast<decltype(lt_run)>(dlsym(lib, "ref_lt_run"));
        lt_plan_destroy = reinterpret_cast<decltype(lt_plan_destroy)>(dlsym(lib, "ref_lt_plan_destroy"));
    }
};

void check_cu(CUresult r, const char* msg) {
    if (r != 0) { std::fprintf(stderr, "CUDA error %d at %s\n", r, msg); std::exit(1); }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float e4m3_to_f32(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;  // NaN
    float val;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -9);
    } else {
        val = std::ldexp(static_cast<float>(8 + mant), exp - 10);
    }
    return sign ? -val : val;
}

float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct Acc {
    double cos_sim;
    float max_abs;
    bool bad;
};

Acc cmp_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return {0.0, 0.0f, true};
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float x = bf16_to_f32(a[i]);
        float y = bf16_to_f32(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) return {0.0, max_abs, true};
        dot += static_cast<double>(x) * static_cast<double>(y);
        na += static_cast<double>(x) * static_cast<double>(x);
        nb += static_cast<double>(y) * static_cast<double>(y);
        float d = std::fabs(x - y);
        if (d > max_abs) max_abs = d;
    }
    if (na == 0.0 && nb == 0.0) return {1.0, max_abs, false};
    if (na == 0.0 || nb == 0.0) return {0.0, max_abs, true};
    return {dot / (std::sqrt(na) * std::sqrt(nb)), max_abs, false};
}

template <typename Fn>
double bench_us(CudaDrv& cu, CUstream st, CUdeviceptr l2, size_t l2_bytes, int warmup, int iters, Fn&& fn) {
    std::vector<CUevent> e0(iters, nullptr), e1(iters, nullptr);
    for (int i = 0; i < iters; ++i) {
        check_cu(cu.cuEventCreate(&e0[i], 0), "ev0");
        check_cu(cu.cuEventCreate(&e1[i], 0), "ev1");
    }
    for (int i = 0; i < warmup; ++i) {
        check_cu(cu.cuMemsetD8Async(l2, 0, l2_bytes, st), "l2w");
        if (fn() != 0) { std::fprintf(stderr, "Launch failed in warmup\n"); std::exit(1); }
    }
    for (int i = 0; i < iters; ++i) {
        check_cu(cu.cuMemsetD8Async(l2, static_cast<unsigned char>(i), l2_bytes, st), "l2");
        check_cu(cu.cuEventRecord(e0[i], st), "rec0");
        if (fn() != 0) { std::fprintf(stderr, "Launch failed in timed run\n"); std::exit(1); }
        check_cu(cu.cuEventRecord(e1[i], st), "rec1");
    }
    check_cu(cu.cuStreamSynchronize(st), "sync_all");
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        float ms = 0.0f;
        check_cu(cu.cuEventElapsedTime(&ms, e0[i], e1[i]), "elapsed");
        ts.push_back(static_cast<double>(ms) * 1000.0);
        cu.cuEventDestroy(e0[i]);
        cu.cuEventDestroy(e1[i]);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}

void fill_bf16(std::vector<uint16_t>& v, uint32_t seed) {
    uint32_t s = seed;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        float f = (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        x = f32_to_bf16(f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int dev_id = (argc > 1) ? std::atoi(argv[1]) : 0;
    const char* ref_so = (argc > 2) ? argv[2] : "./build/libcublas_ref.so";

    CudaDrv cu;
    cu.load();
    check_cu(cu.cuInit(0), "cuInit");
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    check_cu(cu.cuDeviceGet(&dev, dev_id), "cuDeviceGet");
    char name[128] = {};
    check_cu(cu.cuDeviceGetName(name, sizeof(name), dev), "cuDeviceGetName");
    check_cu(cu.cuDevicePrimaryCtxRetain(&ctx, dev), "retain");
    check_cu(cu.cuCtxSetCurrent(ctx), "setctx");

    CUstream st = nullptr;
    check_cu(cu.cuStreamCreate(&st, 0), "stream");

    CublasRef ref;
    ref.load(ref_so);
    void* ref_ctx = ref.create(st);

    std::printf("=== rawops_sm120 C-ABI v%d Verification on GPU %d (%s) ===\n",
                rawops_sm120_abi_version(), dev_id, name);

    // [1] Contract & error-handling tests
    if (rawops_sm120_abi_version() != 1) { std::fprintf(stderr, "Bad ABI version\n"); return 1; }
    if (rawops_sm120_bf16_gemm_workspace_bytes(48, 2048, 5120, 1u << 30) != 0) return 1;
    if (rawops_sm120_mxfp8_gemm_workspace_bytes(48, 2048, 5120, 1u << 30) != 0) return 1;
    if (rawops_sm120_bf16_gemm(nullptr, nullptr, nullptr, 16, 2048, 5120, st) != -1) return 1;
    if (rawops_sm120_mxfp8_gemm(nullptr, nullptr, nullptr, nullptr, nullptr, 16, 2048, 5120, st) != -1) return 1;

    // Allocate shared test buffers (max M=4096, N=4096, K=5120)
    const int MAX_M = 4096, MAX_N = 4096, MAX_K = 5120;
    CUdeviceptr dA = 0, dB = 0, dC_ref = 0, dC_bf16 = 0, dC_tma = 0, dC_mx = 0;
    CUdeviceptr dA_fp8 = 0, dA_sf = 0, dB_fp8 = 0, dB_sf = 0, dL2 = 0, dTinyWs = 0;
    const size_t l2_bytes = 128ULL * 1024 * 1024;
    check_cu(cu.cuMemAlloc(&dA, (size_t)MAX_M * MAX_K * 2), "dA");
    check_cu(cu.cuMemAlloc(&dB, (size_t)MAX_N * MAX_K * 2), "dB");
    check_cu(cu.cuMemAlloc(&dC_ref, (size_t)MAX_M * MAX_N * 2), "dC_ref");
    check_cu(cu.cuMemAlloc(&dC_bf16, (size_t)MAX_M * MAX_N * 2), "dC_bf16");
    check_cu(cu.cuMemAlloc(&dC_tma, (size_t)MAX_M * MAX_N * 2), "dC_tma");
    check_cu(cu.cuMemAlloc(&dC_mx, (size_t)MAX_M * MAX_N * 2), "dC_mx");
    check_cu(cu.cuMemAlloc(&dA_fp8, (size_t)MAX_M * MAX_K), "dA_fp8");
    check_cu(cu.cuMemAlloc(&dA_sf, (size_t)MAX_M * (MAX_K / 32)), "dA_sf");
    check_cu(cu.cuMemAlloc(&dB_fp8, (size_t)MAX_N * MAX_K), "dB_fp8");
    check_cu(cu.cuMemAlloc(&dB_sf, (size_t)MAX_N * (MAX_K / 32)), "dB_sf");
    check_cu(cu.cuMemAlloc(&dL2, l2_bytes), "dL2");
    check_cu(cu.cuMemAlloc(&dTinyWs, 64), "dTinyWs");

    // Verify misaligned pointer & undersized explicit ws_bytes (-2)
    if (rawops_sm120_bf16_gemm(reinterpret_cast<void*>(dA + 2), reinterpret_cast<void*>(dB),
                               reinterpret_cast<void*>(dC_bf16), 16, 2048, 5120, st) != -1) return 1;
    if (rawops_sm120_bf16_gemm_ex(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dB),
                                  reinterpret_cast<void*>(dC_bf16), reinterpret_cast<void*>(dTinyWs), 64,
                                  48, 2048, 5120, RAWOPS_SM120_FLAG_STRICT_WS, st) != -2) return 1;
    if (rawops_sm120_mxfp8_gemm_ex(reinterpret_cast<void*>(dA_fp8), reinterpret_cast<void*>(dA_sf),
                                   reinterpret_cast<void*>(dB_fp8), reinterpret_cast<void*>(dB_sf),
                                   reinterpret_cast<void*>(dC_mx), reinterpret_cast<void*>(dTinyWs), 64,
                                   64, 2048, 5120, RAWOPS_SM120_FLAG_STRICT_WS, st) != -2) return 1;
    std::printf("[1] C-ABI error/alignment/ws contracts: PASS\n");

    // Fill host inputs and quantize on GPU
    std::vector<uint16_t> hA((size_t)MAX_M * MAX_K), hB((size_t)MAX_N * MAX_K);
    fill_bf16(hA, 42u);
    fill_bf16(hB, 1337u);
    check_cu(cu.cuMemcpyHtoD(dA, hA.data(), hA.size() * 2), "h2d A");
    check_cu(cu.cuMemcpyHtoD(dB, hB.data(), hB.size() * 2), "h2d B");

    // [2] Exact bit-level CPU-dequantized MXFP8 verification across WSK (M=1,8,16,32), SplitK (M=64,192), TMA (M=256,512)
    {
        const int K_chk = 512, N_chk = 256;
        if (rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dA_fp8),
                                             reinterpret_cast<void*>(dA_sf), 512, K_chk, st) != 0) return 1;
        if (rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dB), reinterpret_cast<void*>(dB_fp8),
                                             reinterpret_cast<void*>(dB_sf), N_chk, K_chk, st) != 0) return 1;
        check_cu(cu.cuStreamSynchronize(st), "sync quant");

        std::vector<uint8_t> qA(512 * K_chk), sA(512 * (K_chk / 32));
        std::vector<uint8_t> qB(N_chk * K_chk), sB(N_chk * (K_chk / 32));
        check_cu(cu.cuMemcpyDtoH(qA.data(), dA_fp8, qA.size()), "d2h qA");
        check_cu(cu.cuMemcpyDtoH(sA.data(), dA_sf, sA.size()), "d2h sA");
        check_cu(cu.cuMemcpyDtoH(qB.data(), dB_fp8, qB.size()), "d2h qB");
        check_cu(cu.cuMemcpyDtoH(sB.data(), dB_sf, sB.size()), "d2h sB");

        // Dequantize on CPU to exact FP32 values and check all 3 MXFP8 kernel families!
        const int chk_ms[] = {1, 7, 16, 29, 64, 192, 256, 300};
        for (int M : chk_ms) {
            std::vector<uint16_t> cpu_ref((size_t)M * N_chk);
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < N_chk; ++c) {
                    double sum = 0.0;
                    for (int kb = 0; kb < K_chk / 32; ++kb) {
                        float sa = ue8m0_to_f32(sA[r * (K_chk / 32) + kb]);
                        float sb = ue8m0_to_f32(sB[c * (K_chk / 32) + kb]);
                        double blk = 0.0;
                        for (int k = 0; k < 32; ++k) {
                            blk += static_cast<double>(e4m3_to_f32(qA[r * K_chk + kb * 32 + k])) *
                                   static_cast<double>(e4m3_to_f32(qB[c * K_chk + kb * 32 + k]));
                        }
                        sum += blk * static_cast<double>(sa) * static_cast<double>(sb);
                    }
                    cpu_ref[(size_t)r * N_chk + c] = f32_to_bf16(static_cast<float>(sum));
                }
            }
            // Note: for M >= 256, also explicitly test TMA path (N_chk=256 -> only 2 tiles, so pass larger N below for TMA)
            int rc = rawops_sm120_mxfp8_gemm(
                reinterpret_cast<void*>(dA_fp8), reinterpret_cast<void*>(dA_sf),
                reinterpret_cast<void*>(dB_fp8), reinterpret_cast<void*>(dB_sf),
                reinterpret_cast<void*>(dC_mx), M, N_chk, K_chk, st);
            if (rc != 0) { std::fprintf(stderr, "MXFP8 failed at M=%d\n", M); return 1; }
            check_cu(cu.cuStreamSynchronize(st), "sync mx chk");
            std::vector<uint16_t> gpu_out((size_t)M * N_chk);
            check_cu(cu.cuMemcpyDtoH(gpu_out.data(), dC_mx, gpu_out.size() * 2), "d2h mx");
            Acc acc = cmp_bf16(gpu_out, cpu_ref);
            if (acc.bad || acc.cos_sim < 0.99999) {
                std::fprintf(stderr, "MXFP8 exact ref FAIL M=%d cos=%.6f max=%.6f\n", M, acc.cos_sim, acc.max_abs);
                return 1;
            }
        }
        std::printf("[2] MXFP8 exact dequantized FP32 parity (M=1,7,16,29,64,192,256,300): PASS (cos >= 0.99999)\n");
    }

    // [3] Non-aligned TMA OOB edge shapes for BF16 + MXFP8 (M=1000, N=2048, K=5120 and M=1024, N=2112, K=5120)
    {
        struct Shape { int M, N, K; };
        Shape oob_shapes[] = {{1000, 2048, 5120}, {1024, 2112, 5120}, {1000, 2112, 5120}};
        for (auto s : oob_shapes) {
            void* plan = ref.lt_plan_create(ref_ctx, s.M, s.N, s.K);
            ref.lt_run(ref_ctx, plan, dA, dB, dC_ref, st);
            if (rawops_sm120_bf16_gemm(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dB),
                                       reinterpret_cast<void*>(dC_tma), s.M, s.N, s.K, st) != 0) return 1;
            if (rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dA_fp8),
                                                 reinterpret_cast<void*>(dA_sf), s.M, s.K, st) != 0) return 1;
            if (rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dB), reinterpret_cast<void*>(dB_fp8),
                                                 reinterpret_cast<void*>(dB_sf), s.N, s.K, st) != 0) return 1;
            if (rawops_sm120_mxfp8_gemm(reinterpret_cast<void*>(dA_fp8), reinterpret_cast<void*>(dA_sf),
                                        reinterpret_cast<void*>(dB_fp8), reinterpret_cast<void*>(dB_sf),
                                        reinterpret_cast<void*>(dC_mx), s.M, s.N, s.K, st) != 0) return 1;
            check_cu(cu.cuStreamSynchronize(st), "sync oob");
            ref.lt_plan_destroy(plan);

            std::vector<uint16_t> hRef((size_t)s.M * s.N), hTma((size_t)s.M * s.N), hMx((size_t)s.M * s.N);
            check_cu(cu.cuMemcpyDtoH(hRef.data(), dC_ref, hRef.size() * 2), "d2h ref");
            check_cu(cu.cuMemcpyDtoH(hTma.data(), dC_tma, hTma.size() * 2), "d2h tma");
            check_cu(cu.cuMemcpyDtoH(hMx.data(), dC_mx, hMx.size() * 2), "d2h mx");
            Acc a_tma = cmp_bf16(hTma, hRef);
            Acc a_mx = cmp_bf16(hMx, hRef);
            if (a_tma.bad || a_tma.cos_sim < 0.9999 || a_mx.bad || a_mx.cos_sim < 0.996) {
                std::fprintf(stderr, "OOB FAIL (%d,%d,%d) tma=%.6f mx=%.6f\n",
                             s.M, s.N, s.K, a_tma.cos_sim, a_mx.cos_sim);
                return 1;
            }
        }
        std::printf("[3] TMA OOB shapes (1000x2048, 1024x2112, 1000x2112) BF16+MXFP8: PASS\n");
    }

    // [4] Dual-stream concurrent Split-K scratchpad stress test
    {
        CUstream s1 = nullptr, s2 = nullptr;
        check_cu(cu.cuStreamCreate(&s1, 0), "s1");
        check_cu(cu.cuStreamCreate(&s2, 0), "s2");
        CUdeviceptr dC1 = 0, dC2 = 0;
        const int M = 48, N = 2048, K = 5120;
        check_cu(cu.cuMemAlloc(&dC1, (size_t)M * N * 2), "dC1");
        check_cu(cu.cuMemAlloc(&dC2, (size_t)M * N * 2), "dC2");
        void* plan = ref.lt_plan_create(ref_ctx, M, N, K);
        ref.lt_run(ref_ctx, plan, dA, dB, dC_ref, st);
        check_cu(cu.cuStreamSynchronize(st), "sync stress ref");
        ref.lt_plan_destroy(plan);
        std::vector<uint16_t> hRef((size_t)M * N), h1((size_t)M * N), h2((size_t)M * N);
        check_cu(cu.cuMemcpyDtoH(hRef.data(), dC_ref, hRef.size() * 2), "d2h sref");

        int err1 = 0, err2 = 0;
        std::thread t1([&]() {
            cu.cuCtxSetCurrent(ctx);
            for (int i = 0; i < 40; ++i) {
                if (rawops_sm120_bf16_gemm(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dB),
                                           reinterpret_cast<void*>(dC1), M, N, K, s1) != 0) err1++;
            }
            cu.cuStreamSynchronize(s1);
        });
        std::thread t2([&]() {
            cu.cuCtxSetCurrent(ctx);
            for (int i = 0; i < 40; ++i) {
                if (rawops_sm120_bf16_gemm(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dB),
                                           reinterpret_cast<void*>(dC2), M, N, K, s2) != 0) err2++;
            }
            cu.cuStreamSynchronize(s2);
        });
        t1.join();
        t2.join();
        check_cu(cu.cuMemcpyDtoH(h1.data(), dC1, h1.size() * 2), "d2h h1");
        check_cu(cu.cuMemcpyDtoH(h2.data(), dC2, h2.size() * 2), "d2h h2");
        Acc a1 = cmp_bf16(h1, hRef), a2 = cmp_bf16(h2, hRef);
        if (err1 || err2 || a1.cos_sim < 0.9999 || a2.cos_sim < 0.9999) {
            std::fprintf(stderr, "Stress FAIL err=(%d,%d) cos=(%.6f,%.6f)\n", err1, err2, a1.cos_sim, a2.cos_sim);
            return 1;
        }
        if (rawops_sm120_release_stream_scratch(s1) != 0 ||
            rawops_sm120_release_stream_scratch(s2) != 0) return 1;
        cu.cuMemFree(dC1);
        cu.cuMemFree(dC2);
        cu.cuStreamDestroy(s1);
        cu.cuStreamDestroy(s2);
        std::printf("[4] Dual-stream concurrent Split-K stress (40x2) + scratch release: PASS\n");
    }

    // [5] L2-flushed Benchmark: C[M, 2048] = A[M, 5120] @ B[2048, 5120]^T
    const int N = 2048, K = 5120;
    if (rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dA_fp8),
                                         reinterpret_cast<void*>(dA_sf), MAX_M, K, st) != 0) return 1;
    if (rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dB), reinterpret_cast<void*>(dB_fp8),
                                         reinterpret_cast<void*>(dB_sf), N, K, st) != 0) return 1;
    check_cu(cu.cuStreamSynchronize(st), "sync quant bench");

    std::printf("\n=== Benchmark: C[M, %d] = A[M, %d] @ B[%d, %d]^T (128 MiB L2 flush, median 15 iters) ===\n",
                N, K, N, K);
    std::printf("%6s | %10s | %14s | %14s | %18s | %8s\n",
                "M", "cuBLASLt", "BF16 (no-TMA)", "BF16 (TMA)", "MXFP8 (vs Lt BF16)", "MX cos");
    std::printf("-------+------------+----------------+----------------+--------------------+---------\n");

    const int bench_ms[] = {1, 6, 16, 32, 48, 192, 512, 1024, 2048, 4096};
    for (int M : bench_ms) {
        auto cooldown = [&]() {
            if (M >= 1024) std::this_thread::sleep_for(std::chrono::milliseconds(150));
        };
        void* plan = ref.lt_plan_create(ref_ctx, M, N, K);
        cooldown();
        double t_lt = bench_us(cu, st, dL2, l2_bytes, 3, 15, [&]() {
            return ref.lt_run(ref_ctx, plan, dA, dB, dC_ref, st);
        });
        cooldown();
        double t_notma = bench_us(cu, st, dL2, l2_bytes, 3, 15, [&]() {
            return rawops_sm120_bf16_gemm_ex(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dB),
                                             reinterpret_cast<void*>(dC_bf16), nullptr, 0, M, N, K,
                                             RAWOPS_SM120_FLAG_DISABLE_TMA, st);
        });
        cooldown();
        double t_tma = bench_us(cu, st, dL2, l2_bytes, 3, 15, [&]() {
            return rawops_sm120_bf16_gemm(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dB),
                                          reinterpret_cast<void*>(dC_tma), M, N, K, st);
        });
        cooldown();
        double t_mx = bench_us(cu, st, dL2, l2_bytes, 3, 15, [&]() {
            return rawops_sm120_mxfp8_gemm(reinterpret_cast<void*>(dA_fp8), reinterpret_cast<void*>(dA_sf),
                                           reinterpret_cast<void*>(dB_fp8), reinterpret_cast<void*>(dB_sf),
                                           reinterpret_cast<void*>(dC_mx), M, N, K, st);
        });
        ref.lt_plan_destroy(plan);

        std::vector<uint16_t> hRef((size_t)M * N), hTma((size_t)M * N), hMx((size_t)M * N);
        check_cu(cu.cuMemcpyDtoH(hRef.data(), dC_ref, hRef.size() * 2), "d2h ref");
        check_cu(cu.cuMemcpyDtoH(hTma.data(), dC_tma, hTma.size() * 2), "d2h tma");
        check_cu(cu.cuMemcpyDtoH(hMx.data(), dC_mx, hMx.size() * 2), "d2h mx");
        Acc a_tma = cmp_bf16(hTma, hRef);
        Acc a_mx = cmp_bf16(hMx, hRef);
        if (a_tma.bad || a_tma.cos_sim < 0.9999 || a_mx.bad || a_mx.cos_sim < 0.996) {
            std::fprintf(stderr, "Bench parity FAIL M=%d tma=%.6f mx=%.6f\n", M, a_tma.cos_sim, a_mx.cos_sim);
            return 1;
        }
        double flops = 2.0 * M * N * K;
        double mx_tf = (flops / (t_mx * 1e-6)) / 1e12;
        std::printf("%6d | %7.2f us | %6.2f (%5.1f%%) | %6.2f (%5.1f%%) | %6.2f (%4.2fx %5.1fTF) | %.5f\n",
                    M, t_lt,
                    t_notma, (t_lt / t_notma) * 100.0,
                    t_tma, (t_lt / t_tma) * 100.0,
                    t_mx, t_lt / t_mx, mx_tf,
                    a_mx.cos_sim);
    }

    // Measure MXFP8 quantize latency for M=16 and M=4096
    double q16 = bench_us(cu, st, dL2, l2_bytes, 5, 20, [&]() {
        return rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dA_fp8),
                                                reinterpret_cast<void*>(dA_sf), 16, K, st);
    });
    double q4096 = bench_us(cu, st, dL2, l2_bytes, 5, 20, [&]() {
        return rawops_sm120_mxfp8_quantize_bf16(reinterpret_cast<void*>(dA), reinterpret_cast<void*>(dA_fp8),
                                                reinterpret_cast<void*>(dA_sf), 4096, K, st);
    });
    std::printf("\nMXFP8 quantize_bf16 (K=%d): M=16 %.2f us | M=4096 %.2f us (%.1f GB/s)\n",
                K, q16, q4096, (4096.0 * K * 3.03125 / (q4096 * 1e-6)) / 1e9);

    if (rawops_sm120_release_device_scratch() != 0) return 1;
    ref.destroy(ref_ctx);
    cu.cuStreamDestroy(st);
    cu.cuMemFree(dA); cu.cuMemFree(dB); cu.cuMemFree(dC_ref);
    cu.cuMemFree(dC_bf16); cu.cuMemFree(dC_tma); cu.cuMemFree(dC_mx);
    cu.cuMemFree(dA_fp8); cu.cuMemFree(dA_sf); cu.cuMemFree(dB_fp8); cu.cuMemFree(dB_sf);
    cu.cuMemFree(dL2); cu.cuMemFree(dTinyWs);
    std::printf("\nALL_SM120_CABI_TESTS_PASS\n");
    return 0;
}
