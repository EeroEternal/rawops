// Pure C++23 Host Driver for FTLC (-fdlopen) — ZERO PyTorch, ZERO Python, ZERO CUDA headers!
// Dynamically loads libcuda.so.1 via dlopen/dlsym, loads our AOT kernels.cubin,
// verifies L1/L2/L3 BF16 GEMM kernels against cuBLASLt, and benchmarks latency / TFLOPS / GB/s.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

#include "sm120_dispatch.hpp"

namespace {

using CUdeviceptr = uint64_t;
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;

constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;

struct CudaDriver {
    void* lib = nullptr;
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;

    template <typename T>
    T sym(const char* name) {
        void* p = dlsym(lib, name);
        if (!p) {
            std::fprintf(stderr, "dlsym(%s) failed: %s\n", name, dlerror());
            std::exit(1);
        }
        return reinterpret_cast<T>(p);
    }

    void load() {
        lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!lib) {
            std::fprintf(stderr, "dlopen(libcuda.so.1) failed: %s\n", dlerror());
            std::exit(1);
        }
        cuInit = sym<decltype(cuInit)>("cuInit");
        cuDeviceGet = sym<decltype(cuDeviceGet)>("cuDeviceGet");
        cuDeviceGetName = sym<decltype(cuDeviceGetName)>("cuDeviceGetName");
        cuDeviceGetAttribute = sym<decltype(cuDeviceGetAttribute)>("cuDeviceGetAttribute");
        cuDevicePrimaryCtxRetain = sym<decltype(cuDevicePrimaryCtxRetain)>("cuDevicePrimaryCtxRetain");
        cuCtxSetCurrent = sym<decltype(cuCtxSetCurrent)>("cuCtxSetCurrent");
        cuMemAlloc = sym<decltype(cuMemAlloc)>("cuMemAlloc_v2");
        cuMemFree = sym<decltype(cuMemFree)>("cuMemFree_v2");
        cuMemcpyHtoD = sym<decltype(cuMemcpyHtoD)>("cuMemcpyHtoD_v2");
        cuMemcpyDtoH = sym<decltype(cuMemcpyDtoH)>("cuMemcpyDtoH_v2");
        cuMemsetD8Async = sym<decltype(cuMemsetD8Async)>("cuMemsetD8Async");
        cuModuleLoadData = sym<decltype(cuModuleLoadData)>("cuModuleLoadData");
        cuModuleGetFunction = sym<decltype(cuModuleGetFunction)>("cuModuleGetFunction");
        cuFuncSetAttribute = sym<decltype(cuFuncSetAttribute)>("cuFuncSetAttribute");
        cuLaunchKernel = sym<decltype(cuLaunchKernel)>("cuLaunchKernel");
        cuStreamCreate = sym<decltype(cuStreamCreate)>("cuStreamCreate");
        cuStreamSynchronize = sym<decltype(cuStreamSynchronize)>("cuStreamSynchronize");
        cuEventCreate = sym<decltype(cuEventCreate)>("cuEventCreate");
        cuEventDestroy = sym<decltype(cuEventDestroy)>("cuEventDestroy");
        cuEventRecord = sym<decltype(cuEventRecord)>("cuEventRecord");
        cuEventSynchronize = sym<decltype(cuEventSynchronize)>("cuEventSynchronize");
        cuEventElapsedTime = sym<decltype(cuEventElapsedTime)>("cuEventElapsedTime");
    }
};

struct CublasRef {
    void* lib = nullptr;
    void* (*create)(void*) = nullptr;
    void (*destroy)(void*) = nullptr;
    int (*gemm_bf16)(void*, uint64_t, uint64_t, uint64_t, int, int, int) = nullptr;
    void* (*lt_plan_create)(void*, int, int, int) = nullptr;
    int (*lt_run)(void*, void*, uint64_t, uint64_t, uint64_t, void*) = nullptr;
    void (*lt_plan_destroy)(void*) = nullptr;

    void load(const char* path) {
        lib = dlopen(path, RTLD_NOW);
        if (!lib) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
            std::exit(1);
        }
        create = reinterpret_cast<decltype(create)>(dlsym(lib, "ref_create"));
        destroy = reinterpret_cast<decltype(destroy)>(dlsym(lib, "ref_destroy"));
        gemm_bf16 = reinterpret_cast<decltype(gemm_bf16)>(dlsym(lib, "ref_cublas_bf16"));
        lt_plan_create = reinterpret_cast<decltype(lt_plan_create)>(dlsym(lib, "ref_lt_plan_create"));
        lt_run = reinterpret_cast<decltype(lt_run)>(dlsym(lib, "ref_lt_run"));
        lt_plan_destroy = reinterpret_cast<decltype(lt_plan_destroy)>(dlsym(lib, "ref_lt_plan_destroy"));
    }
};

void cu_check(CUresult r, const char* what) {
    if (r != 0) {
        std::fprintf(stderr, "CUDA Driver error %d at %s\n", r, what);
        std::exit(1);
    }
}

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1;
    u += 0x7fff + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<uint8_t> read_binary(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "Cannot open %s\n", path);
        std::exit(1);
    }
    auto sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    return buf;
}

struct Accuracy {
    double cos_sim;
    float max_abs;
    bool has_nonfinite;
    uint8_t _pad[3] = {};
};

Accuracy compare_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return {0.0, 0.0f, true};
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    bool has_nonfinite = false;
    for (size_t i = 0; i < a.size(); ++i) {
        float x = bf16_to_f32(a[i]);
        float y = bf16_to_f32(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            has_nonfinite = true;
            continue;
        }
        dot += static_cast<double>(x) * static_cast<double>(y);
        na += static_cast<double>(x) * static_cast<double>(x);
        nb += static_cast<double>(y) * static_cast<double>(y);
        float d = std::fabs(x - y);
        if (d > max_abs) max_abs = d;
    }
    if (has_nonfinite) {
        return {0.0, max_abs, true};
    }
    if (na == 0.0 && nb == 0.0) {
        return {1.0, max_abs, false};
    }
    if (na == 0.0 || nb == 0.0) {
        // One-sided zero norm (e.g., all-zero output vs non-zero ref) must fail!
        return {0.0, max_abs, false};
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    double cos_sim = (std::isfinite(denom) && denom > 0.0) ? (dot / denom) : 0.0;
    if (!std::isfinite(cos_sim)) {
        return {0.0, max_abs, true};
    }
    return {cos_sim, max_abs, false};
}

inline bool accuracy_ok(const Accuracy& acc, double min_cos = 0.9999) {
    return !acc.has_nonfinite && std::isfinite(acc.cos_sim) && acc.cos_sim >= min_cos;
}

// Measure median GPU kernel latency (us) with L2 cache flush before each timed run
template <typename LaunchFn>
double bench_us(
    const CudaDriver& cu, CUstream stream, CUdeviceptr l2_buf, size_t l2_bytes,
    int warmup, int iters, LaunchFn&& launch
) {
    CUevent ev_start = nullptr, ev_end = nullptr;
    cu_check(cu.cuEventCreate(&ev_start, 0), "cuEventCreate start");
    cu_check(cu.cuEventCreate(&ev_end, 0), "cuEventCreate end");

    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    cu_check(cu.cuStreamSynchronize(stream), "warmup sync");

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (l2_bytes > 0) {
            cu_check(cu.cuMemsetD8Async(l2_buf, static_cast<unsigned char>(i & 255), l2_bytes, stream), "l2 flush");
        }
        cu_check(cu.cuEventRecord(ev_start, stream), "event start");
        launch();
        cu_check(cu.cuEventRecord(ev_end, stream), "event end");
        cu_check(cu.cuEventSynchronize(ev_end), "event sync");
        float ms = 0.0f;
        cu_check(cu.cuEventElapsedTime(&ms, ev_start, ev_end), "elapsed");
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    cu.cuEventDestroy(ev_start);
    cu.cuEventDestroy(ev_end);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void print_row(const char* name, int M, int N, int K, double us, Accuracy acc, double ref_us) {
    double flops = 2.0 * M * N * K;
    double bytes = 2.0 * (static_cast<double>(M) * K + static_cast<double>(N) * K + static_cast<double>(M) * N);
    double tflops = flops / (us * 1e-6) / 1e12;
    double gbps = bytes / (us * 1e-6) / 1e9;
    double ratio = ref_us > 0.0 ? (ref_us / us) * 100.0 : 100.0;
    std::printf(
        "  %-22s | %8.2f us | %7.2f TFLOPS | %7.1f GB/s | %6.1f%% of Lt | cos=%.6f max=%.4f\n",
        name, us, tflops, gbps, ratio, acc.cos_sim, acc.max_abs
    );
}

}  // namespace

int main(int argc, char** argv) {
    int dev_id = (argc > 1) ? std::atoi(argv[1]) : 0;
    const char* cubin_path = (argc > 2) ? argv[2] : "build/kernels.cubin";
    const char* ref_so_path = (argc > 3) ? argv[3] : "./build/libcublas_ref.so";

    CudaDriver cu;
    cu.load();
    cu_check(cu.cuInit(0), "cuInit");

    CUdevice dev = 0;
    cu_check(cu.cuDeviceGet(&dev, dev_id), "cuDeviceGet");
    char name[128] = {};
    cu_check(cu.cuDeviceGetName(name, sizeof(name), dev), "cuDeviceGetName");
    int sm_count = 156;
    cu_check(cu.cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev), "cuDeviceGetAttribute(SM)");

    CUcontext ctx = nullptr;
    cu_check(cu.cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    cu_check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");

    CUstream stream = nullptr;
    cu_check(cu.cuStreamCreate(&stream, 0), "cuStreamCreate");

    auto cubin = read_binary(cubin_path);
    CUmodule mod = nullptr;
    cu_check(cu.cuModuleLoadData(&mod, cubin.data()), "cuModuleLoadData");

    CUfunction fn_l1 = nullptr;
    CUfunction fn_l2_m1 = nullptr, fn_l2_m6 = nullptr, fn_l2_m16 = nullptr, fn_l2_gen = nullptr;
    CUfunction fn_l3_64 = nullptr, fn_l3_32x64 = nullptr, fn_l3_64x32 = nullptr, fn_l3_128 = nullptr;
    CUfunction fn_l3_sk = nullptr, fn_l3_sk64 = nullptr, fn_sk_reduce = nullptr;
    CUfunction fn_wsk_16_8_256 = nullptr, fn_wsk_16_8_128 = nullptr;
    CUfunction fn_wsk_16_16_256 = nullptr, fn_wsk_16_16_128 = nullptr;
    CUfunction fn_wsk_16_32_128 = nullptr, fn_wsk_32_8_256 = nullptr;

    cu_check(cu.cuModuleGetFunction(&fn_l1, mod, "gemm_l1_tiled"), "get l1");
    cu_check(cu.cuModuleGetFunction(&fn_l2_m1, mod, "gemm_l2_decode_gemv_m1"), "get l2_m1");
    cu_check(cu.cuModuleGetFunction(&fn_l2_m6, mod, "gemm_l2_decode_gemv_m6"), "get l2_m6");
    cu_check(cu.cuModuleGetFunction(&fn_l2_m16, mod, "gemm_l2_decode_gemv_m16"), "get l2_m16");
    cu_check(cu.cuModuleGetFunction(&fn_l2_gen, mod, "gemm_l2_decode_gemv_generic"), "get l2_gen");
    cu_check(cu.cuModuleGetFunction(&fn_l3_64, mod, "gemm_l3_mma_64x64"), "get l3_64");
    cu_check(cu.cuModuleGetFunction(&fn_l3_32x64, mod, "gemm_l3_mma_32x64"), "get l3_32x64");
    cu_check(cu.cuModuleGetFunction(&fn_l3_64x32, mod, "gemm_l3_mma_64x32"), "get l3_64x32");
    cu_check(cu.cuModuleGetFunction(&fn_l3_128, mod, "gemm_l3_mma_128x128"), "get l3_128");
    cu_check(cu.cuModuleGetFunction(&fn_l3_sk, mod, "gemm_l3_mma_splitk_16x64"), "get l3_sk");
    cu_check(cu.cuModuleGetFunction(&fn_l3_sk64, mod, "gemm_l3_mma_splitk_64x64"), "get l3_sk64");
    cu_check(cu.cuModuleGetFunction(&fn_sk_reduce, mod, "splitk_reduce_bf16"), "get sk_reduce");
    cu_check(cu.cuModuleGetFunction(&fn_wsk_16_8_256, mod, "gemm_l3_warp_splitk_n16_m8_k256_s6"), "get wsk_16_8_256");
    cu_check(cu.cuModuleGetFunction(&fn_wsk_16_8_128, mod, "gemm_l3_warp_splitk_n16_m8_k128_s5"), "get wsk_16_8_128");
    cu_check(cu.cuModuleGetFunction(&fn_wsk_16_16_256, mod, "gemm_l3_warp_splitk_n16_m16_k256_s5"), "get wsk_16_16_256");
    cu_check(cu.cuModuleGetFunction(&fn_wsk_16_16_128, mod, "gemm_l3_warp_splitk_n16_m16_k128_s4"), "get wsk_16_16_128");
    cu_check(cu.cuModuleGetFunction(&fn_wsk_16_32_128, mod, "gemm_l3_warp_splitk_n16_m32_k128_s5"), "get wsk_16_32_128");
    cu_check(cu.cuModuleGetFunction(&fn_wsk_32_8_256, mod, "gemm_l3_warp_splitk_n32_m8_k256_s4"), "get wsk_32_8_256");

    // Enable >48KB dynamic shared memory for L3 & Warp Split-K kernels (SM120 supports up to 99 KB)
    constexpr unsigned int smem_l3_64 = 3 * (64 * 64 + 64 * 64) * 2;     // 48 KB
    constexpr unsigned int smem_l3_32x64 = 3 * (32 * 64 + 64 * 64) * 2;  // 36 KB
    constexpr unsigned int smem_l3_64x32 = 3 * (64 * 64 + 32 * 64) * 2;  // 36 KB
    constexpr unsigned int smem_l3_128 = 3 * (128 * 64 + 128 * 64) * 2;  // 96 KB
    constexpr unsigned int smem_l3_sk = 3 * (16 * 64 + 64 * 64) * 2;     // 30 KB
    constexpr unsigned int smem_wsk_16_8_256 = rawops::sm120::warp_splitk_smem_bytes(16, 8, 256, 6);
    constexpr unsigned int smem_wsk_16_8_128 = rawops::sm120::warp_splitk_smem_bytes(16, 8, 128, 5);
    constexpr unsigned int smem_wsk_16_16_256 = rawops::sm120::warp_splitk_smem_bytes(16, 16, 256, 5);
    constexpr unsigned int smem_wsk_16_16_128 = rawops::sm120::warp_splitk_smem_bytes(16, 16, 128, 4);
    constexpr unsigned int smem_wsk_16_32_128 = rawops::sm120::warp_splitk_smem_bytes(16, 32, 128, 5);
    constexpr unsigned int smem_wsk_32_8_256 = rawops::sm120::warp_splitk_smem_bytes(32, 8, 256, 4);

    cu_check(cu.cuFuncSetAttribute(fn_l3_64, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_l3_64), "smem 64");
    cu_check(cu.cuFuncSetAttribute(fn_l3_32x64, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_l3_32x64), "smem 32x64");
    cu_check(cu.cuFuncSetAttribute(fn_l3_64x32, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_l3_64x32), "smem 64x32");
    cu_check(cu.cuFuncSetAttribute(fn_l3_128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_l3_128), "smem 128");
    cu_check(cu.cuFuncSetAttribute(fn_l3_sk, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_l3_sk), "smem sk");
    cu_check(cu.cuFuncSetAttribute(fn_l3_sk64, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_l3_64), "smem sk64");
    cu_check(cu.cuFuncSetAttribute(fn_wsk_16_8_256, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_wsk_16_8_256), "smem wsk_16_8_256");
    cu_check(cu.cuFuncSetAttribute(fn_wsk_16_8_128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_wsk_16_8_128), "smem wsk_16_8_128");
    cu_check(cu.cuFuncSetAttribute(fn_wsk_16_16_256, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_wsk_16_16_256), "smem wsk_16_16_256");
    cu_check(cu.cuFuncSetAttribute(fn_wsk_16_16_128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_wsk_16_16_128), "smem wsk_16_16_128");
    cu_check(cu.cuFuncSetAttribute(fn_wsk_16_32_128, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_wsk_16_32_128), "smem wsk_16_32_128");
    cu_check(cu.cuFuncSetAttribute(fn_wsk_32_8_256, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_wsk_32_8_256), "smem wsk_32_8_256");

    CublasRef ref;
    ref.load(ref_so_path);
    void* ref_ctx = ref.create(stream);

    constexpr int N = 2048;
    constexpr int K = 5120;
    constexpr int MAX_M = 4096;

    std::printf("====================================================================================================\n");
    std::printf("FTLC -fdlopen Pure C++23 GEMM Benchmark (Zero PyTorch / Zero Python / Zero Triton)\n");
    std::printf("GPU %d: %s (%d SMs) | Shape: C[M, %d] = A[M, %d] @ B[%d, %d]^T (BF16 in/out, FP32 acc)\n",
                dev_id, name, sm_count, N, K, N, K);
    std::printf("L2 Cache Flush: 128 MiB before every timed iteration (cold-weight realistic LLM latency)\n");
    std::printf("====================================================================================================\n");

    // Deterministic host inputs in [-0.5, 0.5] scaled by 1/sqrt(K) so dot products stay O(1)
    std::vector<uint16_t> hA(static_cast<size_t>(MAX_M) * K);
    std::vector<uint16_t> hB(static_cast<size_t>(N) * K);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint32_t v = static_cast<uint32_t>(rng >> 40);
        return (static_cast<float>(v) / 16777216.0f - 0.5f) * 0.2f;
    };
    for (auto& x : hA) x = f32_to_bf16(next_f());
    for (auto& x : hB) x = f32_to_bf16(next_f());

    CUdeviceptr dA = 0, dB = 0, dC = 0, dRef = 0, dL2 = 0, dPartial = 0;
    constexpr size_t l2_bytes = 128ULL * 1024 * 1024;
    cu_check(cu.cuMemAlloc(&dA, hA.size() * 2), "alloc dA");
    cu_check(cu.cuMemAlloc(&dB, hB.size() * 2), "alloc dB");
    cu_check(cu.cuMemAlloc(&dC, static_cast<size_t>(MAX_M) * N * 2), "alloc dC");
    cu_check(cu.cuMemAlloc(&dRef, static_cast<size_t>(MAX_M) * N * 2), "alloc dRef");
    cu_check(cu.cuMemAlloc(&dL2, l2_bytes), "alloc dL2");
    cu_check(cu.cuMemAlloc(&dPartial, 16ULL * 192 * N * sizeof(float)), "alloc dPartial");

    cu_check(cu.cuMemcpyHtoD(dA, hA.data(), hA.size() * 2), "HtoD A");
    cu_check(cu.cuMemcpyHtoD(dB, hB.data(), hB.size() * 2), "HtoD B");

    // Map DispatchPlan::KernelId -> CUfunction
    auto get_fn = [&](rawops::sm120::KernelId id) -> CUfunction {
        using rawops::sm120::KernelId;
        switch (id) {
            case KernelId::L2_GEMV_M1:          return fn_l2_m1;
            case KernelId::WSK_N16_M8_K256_S6:  return fn_wsk_16_8_256;
            case KernelId::WSK_N16_M8_K128_S5:  return fn_wsk_16_8_128;
            case KernelId::WSK_N16_M16_K256_S5: return fn_wsk_16_16_256;
            case KernelId::WSK_N16_M16_K128_S4: return fn_wsk_16_16_128;
            case KernelId::WSK_N16_M32_K128_S5: return fn_wsk_16_32_128;
            case KernelId::WSK_N32_M8_K256_S4:  return fn_wsk_32_8_256;
            case KernelId::L3_SPLITK_16x64:     return fn_l3_sk;
            case KernelId::L3_SPLITK_64x64:     return fn_l3_sk64;
            case KernelId::L3_MMA_64x32:        return fn_l3_64x32;
            case KernelId::L3_MMA_32x64:        return fn_l3_32x64;
            case KernelId::L3_MMA_64x64:        return fn_l3_64;
            case KernelId::L3_MMA_128x128:      return fn_l3_128;
            case KernelId::L3_TMA_128x128:      return fn_l3_128;
        }
        return fn_l3_64;
    };

    const int Ms[] = {1, 6, 8, 16, 32, 48, 192, 1024, 4096};
    for (int M : Ms) {
        std::printf("\n--- M = %d, N = %d, K = %d ---\n", M, N, K);
        int n_val = N, k_val = K, m_val = M;
        size_t c_elems = static_cast<size_t>(M) * N;
        std::vector<uint16_t> hRef(c_elems), hOut(c_elems);

        // 0. Reference: cuBLASLt
        void* lt_plan = ref.lt_plan_create(ref_ctx, M, N, K);
        auto launch_lt = [&]() {
            if (ref.lt_run(ref_ctx, lt_plan, dA, dB, dRef, stream) != 0) {
                std::fprintf(stderr, "cublasLtMatmul failed!\n");
                std::exit(1);
            }
        };
        launch_lt();
        cu_check(cu.cuStreamSynchronize(stream), "sync ref");
        cu_check(cu.cuMemcpyDtoH(hRef.data(), dRef, c_elems * 2), "DtoH ref");

        int iters = (M <= 192) ? 40 : 20;
        double lt_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_lt);
        print_row("cuBLASLt (BF16 ref)", M, N, K, lt_us, {1.0, 0.0f, false}, lt_us);

        // Also test cuBLAS GemmEx
        auto launch_cublas = [&]() {
            if (ref.gemm_bf16(ref_ctx, dA, dB, dC, M, N, K) != 0) {
                std::fprintf(stderr, "cublasGemmEx failed!\n");
                std::exit(1);
            }
        };
        launch_cublas();
        cu_check(cu.cuStreamSynchronize(stream), "sync cublas");
        cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH cublas");
        double cublas_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_cublas);
        print_row("cuBLAS GemmEx", M, N, K, cublas_us, compare_bf16(hOut, hRef), lt_us);

        void* params[] = {&dA, &dB, &dC, &m_val, &n_val, &k_val};

        // 1. L1: Textbook Tiled (skip M=4096 to keep runtime fast, or run with fewer iters)
        if (M <= 1024) {
            auto launch_l1 = [&]() {
                unsigned int gx = (N + 31) / 32;
                unsigned int gy = (M + 31) / 32;
                cu_check(cu.cuLaunchKernel(fn_l1, gx, gy, 1, 32, 32, 1, 0, stream, params, nullptr), "l1");
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch_l1();
            cu_check(cu.cuStreamSynchronize(stream), "sync l1");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l1");
            double l1_us = bench_us(cu, stream, dL2, l2_bytes, 3, (M <= 192 ? 15 : 5), launch_l1);
            print_row("L1 Tiled (no TC)", M, N, K, l1_us, compare_bf16(hOut, hRef), lt_us);
        }

        // 2. L2: FlashInfer-inspired Decode GEMV (for small M <= 16, 4 warps/row, 2048 blocks)
        if (M <= 16) {
            CUfunction fn_l2 = (M == 1) ? fn_l2_m1 : (M == 6) ? fn_l2_m6 : (M == 16) ? fn_l2_m16 : fn_l2_gen;
            auto launch_l2 = [&]() {
                cu_check(cu.cuLaunchKernel(fn_l2, N, 1, 1, 128, 1, 1, 0, stream, params, nullptr), "l2");
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch_l2();
            cu_check(cu.cuStreamSynchronize(stream), "sync l2");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l2");
            double l2_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_l2);
            print_row("L2 Decode GEMV (4W)", M, N, K, l2_us, compare_bf16(hOut, hRef), lt_us);
        }

        // 2a. L3-WarpSplitK (Single-Launch PTX, M <= 32, ZERO dPartial, ZERO 2nd launch!)
        if (M <= 8) {
            auto run_wsk = [&](const char* label, CUfunction fn, unsigned int gx, unsigned int bx, unsigned int sm) {
                auto launch = [&]() {
                    cu_check(cu.cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, sm, stream, params, nullptr), label);
                };
                cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
                launch();
                cu_check(cu.cuStreamSynchronize(stream), "sync wsk");
                cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH wsk");
                double us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch);
                print_row(label, M, N, K, us, compare_bf16(hOut, hRef), lt_us);
            };
            run_wsk("WSK 16x8 k256 s6", fn_wsk_16_8_256, N / 16, 224, smem_wsk_16_8_256);
            run_wsk("WSK 16x8 k128 s5", fn_wsk_16_8_128, N / 16, 224, smem_wsk_16_8_128);
            run_wsk("WSK 32x8 k256 s4", fn_wsk_32_8_256, N / 32, 224, smem_wsk_32_8_256);
        } else if (M <= 16) {
            auto run_wsk = [&](const char* label, CUfunction fn, unsigned int gx, unsigned int bx, unsigned int sm) {
                auto launch = [&]() {
                    cu_check(cu.cuLaunchKernel(fn, gx, 1, 1, bx, 1, 1, sm, stream, params, nullptr), label);
                };
                cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
                launch();
                cu_check(cu.cuStreamSynchronize(stream), "sync wsk");
                cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH wsk");
                double us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch);
                print_row(label, M, N, K, us, compare_bf16(hOut, hRef), lt_us);
            };
            run_wsk("WSK 16x16 k256 s5", fn_wsk_16_16_256, N / 16, 256, smem_wsk_16_16_256);
            run_wsk("WSK 16x16 k128 s4", fn_wsk_16_16_128, N / 16, 256, smem_wsk_16_16_128);
        } else if (M <= 32) {
            auto launch = [&]() {
                cu_check(cu.cuLaunchKernel(fn_wsk_16_32_128, N / 16, 1, 1, 256, 1, 1, smem_wsk_16_32_128, stream, params, nullptr), "wsk 16x32");
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch();
            cu_check(cu.cuStreamSynchronize(stream), "sync wsk 16x32");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH wsk 16x32");
            double us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch);
            print_row("WSK 16x32 k128 s5", M, N, K, us, compare_bf16(hOut, hRef), lt_us);
        }

        // 2b. L3-SplitK: FlashInfer-style Small/Medium-M Split-K Tensor Core MMA (16x64)
        if (M <= 192) {
            int split_k = (M <= 16) ? 16 : (M <= 48) ? 8 : 2;
            int elems = M * N;
            void* sk_params[] = {&dA, &dB, &dPartial, &m_val, &n_val, &k_val, &split_k};
            void* red_params[] = {&dPartial, &dC, &elems, &split_k};
            auto launch_sk = [&]() {
                unsigned int gx = (N + 63) / 64;
                unsigned int gy = (M + 15) / 16;
                cu_check(cu.cuLaunchKernel(fn_l3_sk, gx, gy, split_k, 128, 1, 1, smem_l3_sk, stream, sk_params, nullptr), "l3_sk");
                unsigned int red_blocks = (elems / 2 + 255) / 256;
                cu_check(cu.cuLaunchKernel(fn_sk_reduce, red_blocks, 1, 1, 256, 1, 1, 0, stream, red_params, nullptr), "sk_red");
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch_sk();
            cu_check(cu.cuStreamSynchronize(stream), "sync l3_sk");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l3_sk");
            double sk_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_sk);
            print_row("L3 MMA 16x64 SplitK", M, N, K, sk_us, compare_bf16(hOut, hRef), lt_us);
        }

        // 2c. Medium-M candidates: 64x64 Split-K, 32x64 direct, 64x32 direct (for M in [32, 192])
        if (M >= 32 && M <= 192) {
            int sk_list_48[] = {4, 5};
            int sk_list_192[] = {2, 3};
            int* sk_arr = (M <= 64) ? sk_list_48 : sk_list_192;
            for (int si = 0; si < 2; ++si) {
                int split_k = sk_arr[si];
                int elems = M * N;
                void* sk_params[] = {&dA, &dB, &dPartial, &m_val, &n_val, &k_val, &split_k};
                void* red_params[] = {&dPartial, &dC, &elems, &split_k};
                auto launch_sk64 = [&]() {
                    unsigned int gx = (N + 63) / 64;
                    unsigned int gy = (M + 63) / 64;
                    cu_check(cu.cuLaunchKernel(fn_l3_sk64, gx, gy, split_k, 128, 1, 1, smem_l3_64, stream, sk_params, nullptr), "l3_sk64");
                    unsigned int red_blocks = (elems / 2 + 255) / 256;
                    cu_check(cu.cuLaunchKernel(fn_sk_reduce, red_blocks, 1, 1, 256, 1, 1, 0, stream, red_params, nullptr), "sk64_red");
                };
                cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
                launch_sk64();
                cu_check(cu.cuStreamSynchronize(stream), "sync l3_sk64");
                cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l3_sk64");
                double us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_sk64);
                char label[32];
                std::snprintf(label, sizeof(label), "L3 64x64 SplitK=%d", split_k);
                print_row(label, M, N, K, us, compare_bf16(hOut, hRef), lt_us);
            }
            {
                auto launch_32x64 = [&]() {
                    unsigned int gx = (N + 63) / 64;
                    unsigned int gy = (M + 31) / 32;
                    cu_check(cu.cuLaunchKernel(fn_l3_32x64, gx, gy, 1, 128, 1, 1, smem_l3_32x64, stream, params, nullptr), "l3_32x64");
                };
                cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
                launch_32x64();
                cu_check(cu.cuStreamSynchronize(stream), "sync l3_32x64");
                cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l3_32x64");
                double us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_32x64);
                print_row("L3 MMA 32x64 (PTX)", M, N, K, us, compare_bf16(hOut, hRef), lt_us);
            }
            {
                auto launch_64x32 = [&]() {
                    unsigned int gx = (N + 31) / 32;
                    unsigned int gy = (M + 63) / 64;
                    cu_check(cu.cuLaunchKernel(fn_l3_64x32, gx, gy, 1, 128, 1, 1, smem_l3_64x32, stream, params, nullptr), "l3_64x32");
                };
                cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
                launch_64x32();
                cu_check(cu.cuStreamSynchronize(stream), "sync l3_64x32");
                cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l3_64x32");
                double us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_64x32);
                print_row("L3 MMA 64x32 (PTX)", M, N, K, us, compare_bf16(hOut, hRef), lt_us);
            }
        }

        // 3a. L3a: Hand-written PTX mma.sync 64x64x64 (3 stages, 48KB SMEM)
        {
            auto launch_l3_64 = [&]() {
                unsigned int gx = (N + 63) / 64;
                unsigned int gy = (M + 63) / 64;
                cu_check(cu.cuLaunchKernel(fn_l3_64, gx, gy, 1, 128, 1, 1, smem_l3_64, stream, params, nullptr), "l3_64");
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch_l3_64();
            cu_check(cu.cuStreamSynchronize(stream), "sync l3_64");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l3_64");
            double l3_64_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_l3_64);
            print_row("L3 MMA 64x64 (PTX)", M, N, K, l3_64_us, compare_bf16(hOut, hRef), lt_us);
        }

        // 3b. L3b: Hand-written PTX mma.sync 128x128x64 (3 stages, 96KB SMEM)
        {
            auto launch_l3_128 = [&]() {
                unsigned int gx = (N + 127) / 128;
                unsigned int gy = (M + 127) / 128;
                cu_check(cu.cuLaunchKernel(fn_l3_128, gx, gy, 1, 256, 1, 1, smem_l3_128, stream, params, nullptr), "l3_128");
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch_l3_128();
            cu_check(cu.cuStreamSynchronize(stream), "sync l3_128");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH l3_128");
            double l3_128_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_l3_128);
            print_row("L3 MMA 128x128 (PTX)", M, N, K, l3_128_us, compare_bf16(hOut, hRef), lt_us);
        }

        // 4. Static C++ Dispatch (auto-selected plan from sm120_dispatch.hpp)
        {
            auto plan = rawops::sm120::select_sm120_plan(M, N, K, sm_count);
            if (!plan.valid) {
                std::fprintf(stderr, "FAIL: select_sm120_plan returned invalid for M=%d N=%d K=%d\n", M, N, K);
                return 1;
            }
            CUfunction fn_auto = get_fn(plan.kernel);
            int sk_auto = plan.split_k;
            int elems_auto = M * N;
            void* sk_params_auto[] = {&dA, &dB, &dPartial, &m_val, &n_val, &k_val, &sk_auto};
            void* red_params_auto[] = {&dPartial, &dC, &elems_auto, &sk_auto};
            auto launch_auto = [&]() {
                if (plan.needs_reduce) {
                    cu_check(cu.cuLaunchKernel(fn_auto, plan.gx, plan.gy, plan.gz,
                                               plan.block_x, 1, 1, plan.smem_bytes, stream, sk_params_auto, nullptr), "auto_sk");
                    unsigned int red_blocks = ((elems_auto + 1) / 2 + 255) / 256;
                    cu_check(cu.cuLaunchKernel(fn_sk_reduce, red_blocks, 1, 1, 256, 1, 1, 0, stream, red_params_auto, nullptr), "auto_red");
                } else {
                    cu_check(cu.cuLaunchKernel(fn_auto, plan.gx, plan.gy, plan.gz,
                                               plan.block_x, 1, 1, plan.smem_bytes, stream, params, nullptr), "auto");
                }
            };
            cu_check(cu.cuMemsetD8Async(dC, 0, c_elems * 2, stream), "zero C");
            launch_auto();
            cu_check(cu.cuStreamSynchronize(stream), "sync auto");
            cu_check(cu.cuMemcpyDtoH(hOut.data(), dC, c_elems * 2), "DtoH auto");
            double auto_us = bench_us(cu, stream, dL2, l2_bytes, 5, iters, launch_auto);
            char label[32];
            if (plan.needs_reduce) {
                std::snprintf(label, sizeof(label), "*AUTO %s sk=%d", plan.name, plan.split_k);
            } else {
                std::snprintf(label, sizeof(label), "*AUTO %s", plan.name);
            }
            auto acc_auto = compare_bf16(hOut, hRef);
            print_row(label, M, N, K, auto_us, acc_auto, lt_us);
            if (!accuracy_ok(acc_auto)) {
                std::fprintf(stderr, "FAIL: auto dispatch accuracy drop cos=%.6f nonfinite=%d!\n",
                             acc_auto.cos_sim, acc_auto.has_nonfinite ? 1 : 0);
                return 1;
            }
        }

        ref.lt_plan_destroy(lt_plan);
    }

    // Static tactic validator & multi-shape generalization check
    {
        std::printf("\n====================================================================================================\n");
        std::printf("SM120 Tactic Validator, Negative Contracts & Multi-Shape Static Dispatch Verification\n");
        std::printf("====================================================================================================\n");
        // Verify ptxas 13.0+ guard, div-by-zero safety, instantiated-tactic check, & preconditions
        bool ok_val = true;
        ok_val &= !rawops::sm120::validate_warp_splitk(0, 8, 256, 6, 8, 2048, 5120);   // bn == 0 safe
        ok_val &= !rawops::sm120::validate_warp_splitk(16, 8, 0, 6, 8, 2048, 5120);    // bk == 0 safe
        ok_val &= !rawops::sm120::validate_warp_splitk(32, 16, 256, 3, 8, 2048, 5120); // uninstantiated tactic rejected
        ok_val &= !rawops::sm120::validate_warp_splitk(16, 8, 256, 6, 8, 2048, 512);   // K/BK == 2 rejected
        ok_val &=  rawops::sm120::validate_warp_splitk(16, 8, 128, 5, 8, 2048, 512);   // BK=128 k_tiles=4 ok
        ok_val &= !rawops::sm120::validate_warp_splitk(16, 8, 256, 6, 8, 2040, 5120);  // N%16 != 0 rejected
        ok_val &= !rawops::sm120::validate_warp_splitk(32, 8, 256, 8, 8, 2048, 5120);  // >99KB SMEM rejected
        // Verify select_sm120_plan negative contracts (odd N, K%8!=0, bad sm_count, M*N overflow)
        ok_val &= !rawops::sm120::select_sm120_plan(3, 65, 5120, sm_count).valid;
        ok_val &= !rawops::sm120::select_sm120_plan(32, 2048, 513, sm_count).valid;
        ok_val &= !rawops::sm120::select_sm120_plan(16, 2048, 5120, 0).valid;
        ok_val &= !rawops::sm120::select_sm120_plan(16, 2048, 5120, -4).valid;
        ok_val &= !rawops::sm120::select_sm120_plan(100000, 100000, 5120, sm_count).valid;
        ok_val &= !rawops::sm120::select_sm120_plan(1, 2, 2147483640, sm_count).valid; // K > INT_MAX - 64 rejected
        // Verify compare_bf16 rejects all-zero vs non-zero and NaN
        {
            std::vector<uint16_t> z(4, 0);
            std::vector<uint16_t> nz(4, f32_to_bf16(1.0f));
            std::vector<uint16_t> nan_v(4, 0x7FC0u);
            ok_val &= !accuracy_ok(compare_bf16(z, nz));
            ok_val &= !accuracy_ok(compare_bf16(nz, z));
            ok_val &= !accuracy_ok(compare_bf16(nan_v, nz));
            ok_val &= !accuracy_ok(compare_bf16(nz, nan_v));
            ok_val &=  accuracy_ok(compare_bf16(z, z));
        }
        if (!ok_val) {
            std::fprintf(stderr, "FAIL: tactic validator / negative contract assertions failed!\n");
            return 1;
        }
        std::printf("  PASS: validator, div-by-zero, instantiated-tactic, negative-shape & NaN/zero-norm guards\n");

        struct ExtraShape { int M, N, K; };
        const ExtraShape extra[] = {
            {8,   2048, 512},   // exercises k_tiles==2 fallback from k256 -> k128
            {8,   2048, 520},   // exercises K%8==0 but K%128!=0 fallback -> L3 SplitK 16x64
            {16,  2048, 1032},  // exercises K%8==0 but K%128!=0 fallback -> L3 SplitK 16x64
            {48,  2048, 520},   // exercises medium-M non-128-aligned K fallback -> L3 MMA 64x64
            {6,   4096, 5120},  // wide N -> WSK 32x8 k256 s4
            {16,  4096, 5120},  // M=16 wide N -> WSK 16x16 k256 s5
            {48,  4096, 5120},  // medium M wide N -> 64x64 SplitK
            {192, 4096, 5120},  // M=192 wide N
            {8,   2048, 4096},  // K=4096 decode
            {192, 2048, 4096},  // K=4096 M=192
        };
        for (const auto& s : extra) {
            std::vector<uint16_t> eA(static_cast<size_t>(s.M) * s.K);
            std::vector<uint16_t> eB(static_cast<size_t>(s.N) * s.K);
            for (auto& x : eA) x = f32_to_bf16(next_f());
            for (auto& x : eB) x = f32_to_bf16(next_f());
            size_t ce = static_cast<size_t>(s.M) * s.N;
            std::vector<uint16_t> eRef(ce), eOut(ce);
            CUdeviceptr edA = 0, edB = 0, edC = 0, edRef = 0, edPart = 0;
            cu_check(cu.cuMemAlloc(&edA, eA.size() * 2), "eA");
            cu_check(cu.cuMemAlloc(&edB, eB.size() * 2), "eB");
            cu_check(cu.cuMemAlloc(&edC, ce * 2), "eC");
            cu_check(cu.cuMemAlloc(&edRef, ce * 2), "eRef");
            cu_check(cu.cuMemcpyHtoD(edA, eA.data(), eA.size() * 2), "HtoD eA");
            cu_check(cu.cuMemcpyHtoD(edB, eB.data(), eB.size() * 2), "HtoD eB");

            void* lp = ref.lt_plan_create(ref_ctx, s.M, s.N, s.K);
            auto run_lt = [&]() {
                if (ref.lt_run(ref_ctx, lp, edA, edB, edRef, stream) != 0) std::exit(1);
            };
            run_lt();
            cu_check(cu.cuStreamSynchronize(stream), "sync eLt");
            cu_check(cu.cuMemcpyDtoH(eRef.data(), edRef, ce * 2), "DtoH eRef");
            double e_lt_us = bench_us(cu, stream, dL2, l2_bytes, 5, 30, run_lt);

            auto plan = rawops::sm120::select_sm120_plan(s.M, s.N, s.K, sm_count);
            if (!plan.valid) { std::fprintf(stderr, "FAIL: invalid plan\n"); return 1; }
            if (plan.needs_reduce) {
                cu_check(cu.cuMemAlloc(&edPart, static_cast<size_t>(plan.split_k) * ce * sizeof(float)), "ePart");
            }
            CUfunction fn = get_fn(plan.kernel);
            int mv = s.M, nv = s.N, kv = s.K, skv = plan.split_k, elv = static_cast<int>(ce);
            void* p_dir[] = {&edA, &edB, &edC, &mv, &nv, &kv};
            void* p_sk[] = {&edA, &edB, &edPart, &mv, &nv, &kv, &skv};
            void* p_red[] = {&edPart, &edC, &elv, &skv};
            auto run_auto = [&]() {
                if (plan.needs_reduce) {
                    cu_check(cu.cuLaunchKernel(fn, plan.gx, plan.gy, plan.gz,
                                               plan.block_x, 1, 1, plan.smem_bytes, stream, p_sk, nullptr), "e_sk");
                    unsigned int rb = ((elv + 1) / 2 + 255) / 256;
                    cu_check(cu.cuLaunchKernel(fn_sk_reduce, rb, 1, 1, 256, 1, 1, 0, stream, p_red, nullptr), "e_red");
                } else {
                    cu_check(cu.cuLaunchKernel(fn, plan.gx, plan.gy, plan.gz,
                                               plan.block_x, 1, 1, plan.smem_bytes, stream, p_dir, nullptr), "e_dir");
                }
            };
            cu_check(cu.cuMemsetD8Async(edC, 0, ce * 2, stream), "zero eC");
            run_auto();
            cu_check(cu.cuStreamSynchronize(stream), "sync eAuto");
            cu_check(cu.cuMemcpyDtoH(eOut.data(), edC, ce * 2), "DtoH eAuto");
            double e_auto_us = bench_us(cu, stream, dL2, l2_bytes, 5, 30, run_auto);
            auto acc = compare_bf16(eOut, eRef);
            std::printf("  (%3d,%4d,%4d) %-18s sk=%d | Auto=%6.2fus vs Lt=%6.2fus (%5.1f%%) | cos=%.6f max=%.4f\n",
                        s.M, s.N, s.K, plan.name, plan.split_k, e_auto_us, e_lt_us,
                        (e_lt_us / e_auto_us) * 100.0, acc.cos_sim, acc.max_abs);
            if (!accuracy_ok(acc)) {
                std::fprintf(stderr, "FAIL: extra shape accuracy drop cos=%.6f nonfinite=%d!\n",
                             acc.cos_sim, acc.has_nonfinite ? 1 : 0);
                return 1;
            }
            ref.lt_plan_destroy(lp);
            if (edPart) cu.cuMemFree(edPart);
            cu.cuMemFree(edRef); cu.cuMemFree(edC); cu.cuMemFree(edB); cu.cuMemFree(edA);
        }
    }

    // Measure pure CPU launch overhead (1000 async kernel launches)
    {
        int m_val = 6, n_val = N, k_val = K;
        void* params[] = {&dA, &dB, &dC, &m_val, &n_val, &k_val};
        cu_check(cu.cuStreamSynchronize(stream), "sync pre-overhead");
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) {
            cu.cuLaunchKernel(fn_l2_m6, N, 1, 1, 128, 1, 1, 0, stream, params, nullptr);
        }
        auto t1 = std::chrono::steady_clock::now();
        cu_check(cu.cuStreamSynchronize(stream), "sync post-overhead");
        double us_per_launch = std::chrono::duration<double, std::micro>(t1 - t0).count() / 1000.0;
        std::printf("\nHost CPU launch overhead (FTLC -fdlopen -> cuLaunchKernel): %.2f us/launch\n", us_per_launch);
    }

    ref.destroy(ref_ctx);
    cu.cuMemFree(dPartial);
    cu.cuMemFree(dL2);
    cu.cuMemFree(dRef);
    cu.cuMemFree(dC);
    cu.cuMemFree(dB);
    cu.cuMemFree(dA);
    return 0;
}
