// Pure C++23 Host Benchmark for Huawei Ascend 910C (Ascend910_9392)
// ZERO PyTorch, ZERO torch_npu, ZERO Python, ZERO CANN headers!
// Dynamically loads libascendcl.so and libftlc_910c_gemm.so via dlopen/dlsym.
// Compares:
//   1. XEngine Baseline 910C BF16 GEMM (dsv41_cube_bf16_gemm: 128x128x64 row-major)
//   2. Huawei CANN official aclnnMm (libopapi.so)
//   3. NEW 910C Operators:
//        - new_910c_aiv_decode_gemv        (48-AIV double-buffered Vector GEMV)
//        - new_910c_cube_smallm            (24-AIC 64x64x128 + L2 Swizzle)
//        - new_910c_cube_128x128_k128_swz  (24-AIC 128x128x128 + L2 Swizzle)
//        - new_910c_cube_128x256_k128_swz  (24-AIC 128x256x128 + L2 Swizzle)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace {

constexpr int32_t ACL_MEM_MALLOC_HUGE_FIRST = 0;
constexpr int32_t ACL_MEMCPY_HOST_TO_DEVICE = 1;
constexpr int32_t ACL_MEMCPY_DEVICE_TO_HOST = 2;
constexpr int32_t ACL_DEV_ATTR_CUBE_CORE_NUM = 102;
constexpr int32_t ACL_DEV_ATTR_VECTOR_CORE_NUM = 201;

struct AclRuntime {
    void* lib = nullptr;
    int32_t (*aclInit)(const char*) = nullptr;
    int32_t (*aclFinalize)() = nullptr;
    int32_t (*aclrtSetDevice)(int32_t) = nullptr;
    const char* (*aclrtGetSocName)() = nullptr;
    int32_t (*aclrtGetDeviceInfo)(uint32_t, int32_t, int64_t*) = nullptr;
    int32_t (*aclrtMalloc)(void**, size_t, int32_t) = nullptr;
    int32_t (*aclrtFree)(void*) = nullptr;
    int32_t (*aclrtMemcpy)(void*, size_t, const void*, size_t, int32_t) = nullptr;
    int32_t (*aclrtMemsetAsync)(void*, size_t, int32_t, size_t, void*) = nullptr;
    int32_t (*aclrtCreateStream)(void**) = nullptr;
    int32_t (*aclrtDestroyStream)(void*) = nullptr;
    int32_t (*aclrtSynchronizeStream)(void*) = nullptr;
    int32_t (*aclrtCreateEvent)(void**) = nullptr;
    int32_t (*aclrtDestroyEvent)(void*) = nullptr;
    int32_t (*aclrtRecordEvent)(void*, void*) = nullptr;
    int32_t (*aclrtSynchronizeEvent)(void*) = nullptr;
    int32_t (*aclrtEventElapsedTime)(float*, void*, void*) = nullptr;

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
        lib = dlopen("libascendcl.so", RTLD_NOW | RTLD_GLOBAL);
        if (!lib) {
            std::fprintf(stderr, "dlopen(libascendcl.so) failed: %s\n", dlerror());
            std::exit(1);
        }
        aclInit = sym<decltype(aclInit)>("aclInit");
        aclFinalize = sym<decltype(aclFinalize)>("aclFinalize");
        aclrtSetDevice = sym<decltype(aclrtSetDevice)>("aclrtSetDevice");
        aclrtGetSocName = sym<decltype(aclrtGetSocName)>("aclrtGetSocName");
        aclrtGetDeviceInfo = reinterpret_cast<decltype(aclrtGetDeviceInfo)>(dlsym(lib, "aclrtGetDeviceInfo"));
        aclrtMalloc = sym<decltype(aclrtMalloc)>("aclrtMalloc");
        aclrtFree = sym<decltype(aclrtFree)>("aclrtFree");
        aclrtMemcpy = sym<decltype(aclrtMemcpy)>("aclrtMemcpy");
        aclrtMemsetAsync = sym<decltype(aclrtMemsetAsync)>("aclrtMemsetAsync");
        aclrtCreateStream = sym<decltype(aclrtCreateStream)>("aclrtCreateStream");
        aclrtDestroyStream = sym<decltype(aclrtDestroyStream)>("aclrtDestroyStream");
        aclrtSynchronizeStream = sym<decltype(aclrtSynchronizeStream)>("aclrtSynchronizeStream");
        aclrtCreateEvent = sym<decltype(aclrtCreateEvent)>("aclrtCreateEvent");
        aclrtDestroyEvent = sym<decltype(aclrtDestroyEvent)>("aclrtDestroyEvent");
        aclrtRecordEvent = sym<decltype(aclrtRecordEvent)>("aclrtRecordEvent");
        aclrtSynchronizeEvent = sym<decltype(aclrtSynchronizeEvent)>("aclrtSynchronizeEvent");
        aclrtEventElapsedTime = sym<decltype(aclrtEventElapsedTime)>("aclrtEventElapsedTime");
    }
};

struct OpsLib {
    void* lib = nullptr;
    void (*xengine_baseline)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*new_decode_96)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*new_cube_128x128)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*new_cube_128x256_l0c)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*new_cube_256x256)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*raw_64x96)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*raw_128x128)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*raw_128x256)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    void (*raw_256x128)(void*, void*, void*, int32_t, int32_t, int32_t, int32_t, void*) = nullptr;
    int (*aclnn_mm)(void*, void*, void*, int32_t, int32_t, int32_t, void*, uint64_t, void*) = nullptr;

    template <typename T>
    T sym(const char* name) {
        void* p = dlsym(lib, name);
        if (!p) {
            std::fprintf(stderr, "dlsym(%s) failed: %s\n", name, dlerror());
            std::exit(1);
        }
        return reinterpret_cast<T>(p);
    }

    void load(const char* path) {
        lib = dlopen(path, RTLD_NOW);
        if (!lib) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
            std::exit(1);
        }
        xengine_baseline = sym<decltype(xengine_baseline)>("launch_xengine_baseline");
        new_decode_96 = sym<decltype(new_decode_96)>("launch_new_cube_decode_96");
        new_cube_128x128 = sym<decltype(new_cube_128x128)>("launch_new_cube_128x128_k128");
        new_cube_128x256_l0c = sym<decltype(new_cube_128x256_l0c)>("launch_new_cube_128x256_l0c");
        new_cube_256x256 = sym<decltype(new_cube_256x256)>("launch_new_cube_256x256_k128");
        raw_64x96 = sym<decltype(raw_64x96)>("launch_raw_cube_decode");
        raw_128x128 = sym<decltype(raw_128x128)>("launch_raw_cube_128x128");
        raw_128x256 = sym<decltype(raw_128x256)>("launch_raw_cube_128x256");
        raw_256x128 = sym<decltype(raw_256x128)>("launch_raw_cube_256x128");
        aclnn_mm = sym<decltype(aclnn_mm)>("launch_aclnn_mm");
    }
};

void acl_check(int32_t st, const char* what) {
    if (st != 0) {
        std::fprintf(stderr, "ACL error %d at %s\n", st, what);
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

struct Accuracy {
    double cos_sim;
    float max_abs;
};

Accuracy compare_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float x = bf16_to_f32(a[i]);
        float y = bf16_to_f32(b[i]);
        dot += static_cast<double>(x) * static_cast<double>(y);
        na += static_cast<double>(x) * static_cast<double>(x);
        nb += static_cast<double>(y) * static_cast<double>(y);
        float d = std::fabs(x - y);
        if (d > max_abs) max_abs = d;
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    return {denom > 0.0 ? dot / denom : 1.0, max_abs};
}

template <typename LaunchFn>
double bench_us(
    const AclRuntime& acl, void* stream, void* l2_buf, size_t l2_bytes,
    int warmup, int iters, LaunchFn&& launch
) {
    void* ev_start = nullptr;
    void* ev_end = nullptr;
    acl_check(acl.aclrtCreateEvent(&ev_start), "CreateEvent start");
    acl_check(acl.aclrtCreateEvent(&ev_end), "CreateEvent end");

    for (int i = 0; i < warmup; ++i) launch();
    acl_check(acl.aclrtSynchronizeStream(stream), "warmup sync");

    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (l2_bytes > 0) {
            acl_check(acl.aclrtMemsetAsync(l2_buf, l2_bytes, i & 255, l2_bytes, stream), "l2 flush");
        }
        acl_check(acl.aclrtRecordEvent(ev_start, stream), "record start");
        launch();
        acl_check(acl.aclrtRecordEvent(ev_end, stream), "record end");
        acl_check(acl.aclrtSynchronizeEvent(ev_end), "sync end");
        float ms = 0.0f;
        acl_check(acl.aclrtEventElapsedTime(&ms, ev_start, ev_end), "elapsed");
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }

    acl.aclrtDestroyEvent(ev_start);
    acl.aclrtDestroyEvent(ev_end);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void print_row(const char* name, int M, int N, int K, double us, Accuracy acc, double base_us) {
    double flops = 2.0 * M * N * K;
    double bytes = 2.0 * (static_cast<double>(M) * K + static_cast<double>(N) * K + static_cast<double>(M) * N);
    double tflops = flops / (us * 1e-6) / 1e12;
    double gbps = bytes / (us * 1e-6) / 1e9;
    double speedup = base_us > 0.0 ? (base_us / us) : 1.0;
    std::printf(
        "  %-28s | %8.2f us | %7.2f TFLOPS | %7.1f GB/s | %5.2fx vs XEng | cos=%.6f max=%.4f\n",
        name, us, tflops, gbps, speedup, acc.cos_sim, acc.max_abs
    );
}

}  // namespace

int main(int argc, char** argv) {
    int dev_id = (argc > 1) ? std::atoi(argv[1]) : 0;
    const char* ops_so = (argc > 2) ? argv[2] : "./build/libftlc_910c_gemm.so";

    AclRuntime acl;
    acl.load();
    acl_check(acl.aclInit(nullptr), "aclInit");
    acl_check(acl.aclrtSetDevice(dev_id), "aclrtSetDevice");

    const char* soc = acl.aclrtGetSocName();
    int64_t num_aic = 24, num_aiv = 48;
    if (acl.aclrtGetDeviceInfo) {
        int64_t v = 0;
        if (acl.aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_CUBE_CORE_NUM, &v) == 0 && v > 0) num_aic = v;
        if (acl.aclrtGetDeviceInfo(dev_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, &v) == 0 && v > 0) num_aiv = v;
    }

    void* stream = nullptr;
    acl_check(acl.aclrtCreateStream(&stream), "aclrtCreateStream");

    OpsLib ops;
    ops.load(ops_so);

    constexpr int N = 2048;
    constexpr int K = 5120;
    constexpr int MAX_M = 4096;

    std::printf("==============================================================================================================\n");
    std::printf("Ascend 910C Pure C++23 BF16 GEMM Benchmark (Zero PyTorch / Zero torch_npu / Zero Python)\n");
    std::printf("Device %d: %s (AIC=%lld, AIV=%lld) | Shape: C[M, %d] = A[M, %d] @ B[%d, %d]^T\n",
                dev_id, soc ? soc : "unknown", (long long)num_aic, (long long)num_aiv, N, K, N, K);
    std::printf("L2 Cache Flush: 128 MiB before every timed iteration\n");
    std::printf("==============================================================================================================\n");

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

    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dRef = nullptr, *dL2 = nullptr, *dWs = nullptr;
    constexpr size_t l2_bytes = 128ULL * 1024 * 1024;
    constexpr size_t ws_bytes = 128ULL * 1024 * 1024;
    acl_check(acl.aclrtMalloc(&dA, hA.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc A");
    acl_check(acl.aclrtMalloc(&dB, hB.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc B");
    acl_check(acl.aclrtMalloc(&dC, static_cast<size_t>(MAX_M) * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc C");
    acl_check(acl.aclrtMalloc(&dRef, static_cast<size_t>(MAX_M) * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc Ref");
    acl_check(acl.aclrtMalloc(&dL2, l2_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc L2");
    acl_check(acl.aclrtMalloc(&dWs, ws_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc Ws");

    acl_check(acl.aclrtMemcpy(dA, hA.size() * 2, hA.data(), hA.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "HtoD A");
    acl_check(acl.aclrtMemcpy(dB, hB.size() * 2, hB.data(), hB.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "HtoD B");

    const int Ms[] = {1, 6, 16, 48, 192, 1024, 4096};
    for (int M : Ms) {
        std::printf("\n--- M = %d, N = %d, K = %d ---\n", M, N, K);
        size_t c_elems = static_cast<size_t>(M) * N;
        std::vector<uint16_t> hRef(c_elems), hOut(c_elems);
        int iters = (M <= 192) ? 30 : 15;

        // 0. Reference: XEngine Baseline 910C BF16 GEMM (128x128x64)
        auto launch_base = [&]() {
            ops.xengine_baseline(dA, dB, dRef, M, N, K, static_cast<int32_t>(num_aic), stream);
        };
        acl_check(acl.aclrtMemsetAsync(dRef, c_elems * 2, 0, c_elems * 2, stream), "zero ref");
        launch_base();
        acl_check(acl.aclrtSynchronizeStream(stream), "sync base");
        acl_check(acl.aclrtMemcpy(hRef.data(), c_elems * 2, dRef, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH ref");
        double base_us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_base);
        print_row("XEngine 910C (128x128x64)", M, N, K, base_us, {1.0, 0.0f}, base_us);

        // 1. Vendor Reference: CANN aclnnMm
        {
            int st = 0;
            auto launch_aclnn = [&]() {
                st = ops.aclnn_mm(dA, dB, dC, M, N, K, dWs, ws_bytes, stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero aclnn");
            launch_aclnn();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync aclnn");
            if (st == 0) {
                acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH aclnn");
                double aclnn_us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_aclnn);
                print_row("CANN aclnnMm (official)", M, N, K, aclnn_us, compare_bf16(hOut, hRef), base_us);
            } else {
                std::printf("  %-28s | skipped (aclnn status=%d)\n", "CANN aclnnMm (official)", st);
            }
        }

        // 2. NEW Op 1: Decode Wave-Matched 64x96x128 (22/24 AICs in 1 wave at N=2048!)
        if (M <= 192) {
            auto launch_d96 = [&]() {
                ops.new_decode_96(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero d96");
            launch_d96();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync d96");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH d96");
            double d96_us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_d96);
            print_row("NEW Cube 64x96x128 (22/24)", M, N, K, d96_us, compare_bf16(hOut, hRef), base_us);
        }

        // 3. NEW Op 2: 128x128x128 + L2 Swizzle
        {
            auto launch_128 = [&]() {
                ops.new_cube_128x128(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero 128");
            launch_128();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync 128");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH 128");
            double c128_us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_128);
            print_row("NEW Cube 128x128x128 Swz", M, N, K, c128_us, compare_bf16(hOut, hRef), base_us);
        }

        // 4. NEW Op 3: 128x256 full-L0C (base 128x256x64) + L2 Swizzle
        if (M >= 48) {
            auto launch_l0c = [&]() {
                ops.new_cube_128x256_l0c(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero l0c");
            launch_l0c();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync l0c");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH l0c");
            double l0c_us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_l0c);
            print_row("NEW Cube 128x256 L0C Swz", M, N, K, l0c_us, compare_bf16(hOut, hRef), base_us);
        }

        // 5. NEW Op 4: 256x256 (2x2 L1 multi-tile, base 128x128x128) + L2 Swizzle
        if (M >= 192) {
            auto launch_256 = [&]() {
                ops.new_cube_256x256(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero 256");
            launch_256();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync 256");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH 256");
            double c256_us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_256);
            print_row("NEW Cube 256x256x128 Swz", M, N, K, c256_us, compare_bf16(hOut, hRef), base_us);
        }

        // 6. RAW 4-stage Ping-Pong: 64x96 (M <= 192)
        if (M <= 192) {
            auto launch_r = [&]() {
                ops.raw_64x96(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero r64x96");
            launch_r();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync r64x96");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH r64x96");
            double us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_r);
            print_row("RAW 16/48x96 PingPong K512", M, N, K, us, compare_bf16(hOut, hRef), base_us);
        }

        // 7. RAW 4-stage Ping-Pong: 128x128 (2-deep L0C!)
        {
            auto launch_r = [&]() {
                ops.raw_128x128(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero r128");
            launch_r();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync r128");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH r128");
            double us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_r);
            print_row("RAW 128x128 PingPong (2L0C)", M, N, K, us, compare_bf16(hOut, hRef), base_us);
        }

        // 8. RAW 4-stage Ping-Pong: 128x256 (128KB L0C)
        if (M >= 48) {
            auto launch_r = [&]() {
                ops.raw_128x256(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero r128x256");
            launch_r();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync r128x256");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH r128x256");
            double us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_r);
            print_row("RAW 128x256 PingPong (K256)", M, N, K, us, compare_bf16(hOut, hRef), base_us);
        }

        // 9. RAW 4-stage Ping-Pong: 256x128 (128KB L0C)
        if (M >= 192) {
            auto launch_r = [&]() {
                ops.raw_256x128(dA, dB, dC, M, N, K, static_cast<int32_t>(num_aic), stream);
            };
            acl_check(acl.aclrtMemsetAsync(dC, c_elems * 2, 0, c_elems * 2, stream), "zero r256x128");
            launch_r();
            acl_check(acl.aclrtSynchronizeStream(stream), "sync r256x128");
            acl_check(acl.aclrtMemcpy(hOut.data(), c_elems * 2, dC, c_elems * 2, ACL_MEMCPY_DEVICE_TO_HOST), "DtoH r256x128");
            double us = bench_us(acl, stream, dL2, l2_bytes, 5, iters, launch_r);
            print_row("RAW 256x128 PingPong (K256)", M, N, K, us, compare_bf16(hOut, hRef), base_us);
        }
    }

    acl.aclrtFree(dWs);
    acl.aclrtFree(dL2);
    acl.aclrtFree(dRef);
    acl.aclrtFree(dC);
    acl.aclrtFree(dB);
    acl.aclrtFree(dA);
    acl.aclrtDestroyStream(stream);
    acl.aclFinalize();
    return 0;
}
