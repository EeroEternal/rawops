// Pure C-ABI implementation for rawops_sm120 (NVIDIA Blackwell SM120 / sm_120a).
// Zero PyTorch, zero Python, zero Triton, zero CUTLASS, zero CUDA headers required!
// Loads libcuda.so.1 dynamically via dlopen/dlsym, caches per-CUcontext modules and
// per-(device, context, stream) Split-K scratchpads with submission-lease thread safety.

#include "rawops/rawops_sm120.h"
#include "sm120_dispatch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

// Embedded sm_120a cubin generated at build time (build/kernels_cubin_embed.c).
extern "C" {
extern const unsigned char rawops_sm120_cubin_data[];
extern const size_t rawops_sm120_cubin_size;
}

namespace {

using CUdeviceptr = uint64_t;
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;

constexpr int CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;

// Matches CUDA Driver API CUtensorMap ABI (128 bytes, 64-byte aligned).
struct alignas(64) RawopsTensorMap {
    uint64_t opaque[16];
};

// CUDA Driver API tensor map enums (stable Driver ABI since CUDA 12.0).
constexpr int CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0;
constexpr int CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9;
constexpr int CU_TENSOR_MAP_INTERLEAVE_NONE = 0;
constexpr int CU_TENSOR_MAP_SWIZZLE_128B = 3;
constexpr int CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2;
constexpr int CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0;

constexpr size_t RAWOPS_SM120_SCRATCH_MIN_BYTES = 4ULL * 1024 * 1024;
constexpr size_t RAWOPS_SM120_WS_ALIGN_BYTES = 512;

inline size_t align_up_ws(size_t v, size_t a) {
    return (v + a - 1) / a * a;
}

struct CudaDriverApi {
    std::mutex init_mu;
    bool loaded = false;
    bool failed = false;
    void* lib = nullptr;

    CUresult (*cuCtxGetCurrent)(CUcontext*) = nullptr;
    CUresult (*cuCtxGetDevice)(CUdevice*) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;
    CUresult (*cuTensorMapEncodeTiled)(
        RawopsTensorMap*, int, uint32_t, void*,
        const uint64_t*, const uint64_t*, const uint32_t*, const uint32_t*,
        int, int, int, int
    ) = nullptr;

    template <typename T>
    bool load_sym(T& fn, const char* name) {
        void* p = dlsym(lib, name);
        if (!p) return false;
        fn = reinterpret_cast<T>(p);
        return true;
    }

    bool ensure_loaded() {
        std::lock_guard<std::mutex> lk(init_mu);
        if (loaded) return true;
        if (failed) return false;
        lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!lib) {
            failed = true;
            return false;
        }
        bool ok =
            load_sym(cuCtxGetCurrent, "cuCtxGetCurrent") &&
            load_sym(cuCtxGetDevice, "cuCtxGetDevice") &&
            load_sym(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
            load_sym(cuMemAlloc, "cuMemAlloc_v2") &&
            load_sym(cuMemFree, "cuMemFree_v2") &&
            load_sym(cuStreamSynchronize, "cuStreamSynchronize") &&
            load_sym(cuModuleLoadData, "cuModuleLoadData") &&
            load_sym(cuModuleGetFunction, "cuModuleGetFunction") &&
            load_sym(cuFuncSetAttribute, "cuFuncSetAttribute") &&
            load_sym(cuLaunchKernel, "cuLaunchKernel") &&
            load_sym(cuTensorMapEncodeTiled, "cuTensorMapEncodeTiled");
        if (!ok) {
            dlclose(lib);
            lib = nullptr;
            failed = true;
            return false;
        }
        loaded = true;
        return true;
    }
};

static CudaDriverApi g_cu;

// Custom cubin override (optional)
static std::mutex g_cubin_mu;
static std::vector<uint8_t> g_override_cubin;

struct ContextModule {
    CUcontext ctx = nullptr;
    CUdevice dev = -1;
    int sm_count = 0;
    CUmodule mod = nullptr;

    // BF16 functions
    CUfunction fn_l2_m1 = nullptr;
    CUfunction fn_wsk_16x8_256 = nullptr;
    CUfunction fn_wsk_16x8_128 = nullptr;
    CUfunction fn_wsk_16x16_256 = nullptr;
    CUfunction fn_wsk_16x16_128 = nullptr;
    CUfunction fn_wsk_16x32_128 = nullptr;
    CUfunction fn_wsk_32x8_256 = nullptr;
    CUfunction fn_sk_16x64 = nullptr;
    CUfunction fn_sk_64x64 = nullptr;
    CUfunction fn_mma_64x32 = nullptr;
    CUfunction fn_mma_32x64 = nullptr;
    CUfunction fn_mma_64x64 = nullptr;
    CUfunction fn_mma_128x128 = nullptr;
    CUfunction fn_tma_bf16_128x128 = nullptr;
    CUfunction fn_splitk_reduce = nullptr;

    // MXFP8 functions
    CUfunction fn_mx_quant = nullptr;
    CUfunction fn_mx_wsk_16x8 = nullptr;
    CUfunction fn_mx_wsk_16x16 = nullptr;
    CUfunction fn_mx_wsk_16x32 = nullptr;
    CUfunction fn_mx_wsk_32x8 = nullptr;
    CUfunction fn_mx_sk_64x64 = nullptr;
    CUfunction fn_mx_tma_128x128 = nullptr;
};

static std::mutex g_mod_mu;
static std::vector<std::shared_ptr<ContextModule>> g_ctx_modules;

std::shared_ptr<ContextModule> get_context_module() {
    if (!g_cu.ensure_loaded()) return nullptr;
    CUcontext ctx = nullptr;
    if (g_cu.cuCtxGetCurrent(&ctx) != 0 || ctx == nullptr) return nullptr;
    CUdevice dev = -1;
    if (g_cu.cuCtxGetDevice(&dev) != 0 || dev < 0) return nullptr;

    {
        std::lock_guard<std::mutex> lk(g_mod_mu);
        for (const auto& m : g_ctx_modules) {
            if (m->ctx == ctx) return m;
        }
    }

    int sm_count = 0;
    if (g_cu.cuDeviceGetAttribute(&sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != 0 || sm_count <= 0) {
        return nullptr;
    }

    const void* cubin_ptr = nullptr;
    std::vector<uint8_t> env_cubin;
    {
        std::lock_guard<std::mutex> lk(g_cubin_mu);
        if (!g_override_cubin.empty()) {
            cubin_ptr = g_override_cubin.data();
        }
    }
    if (!cubin_ptr) {
        const char* env_path = std::getenv("RAWOPS_SM120_CUBIN_PATH");
        if (env_path && env_path[0] != '\0') {
            std::ifstream f(env_path, std::ios::binary | std::ios::ate);
            if (!f) return nullptr;
            size_t sz = static_cast<size_t>(f.tellg());
            f.seekg(0);
            env_cubin.resize(sz);
            f.read(reinterpret_cast<char*>(env_cubin.data()), static_cast<std::streamsize>(sz));
            if (!f) return nullptr;
            cubin_ptr = env_cubin.data();
        } else if (rawops_sm120_cubin_size > 0) {
            cubin_ptr = rawops_sm120_cubin_data;
        } else {
            return nullptr;
        }
    }

    CUmodule mod = nullptr;
    if (g_cu.cuModuleLoadData(&mod, cubin_ptr) != 0 || !mod) return nullptr;

    auto cm = std::make_shared<ContextModule>();
    cm->ctx = ctx;
    cm->dev = dev;
    cm->sm_count = sm_count;
    cm->mod = mod;

    auto bind = [&](CUfunction& fn, const char* name, int optin_smem = 0) -> bool {
        if (g_cu.cuModuleGetFunction(&fn, mod, name) != 0 || !fn) return false;
        if (optin_smem > 49152) {
            if (g_cu.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, optin_smem) != 0) {
                return false;
            }
        }
        return true;
    };

    using namespace rawops::sm120;
    bool ok =
        bind(cm->fn_l2_m1, "gemm_l2_decode_gemv_m1") &&
        bind(cm->fn_wsk_16x8_256, "gemm_l3_warp_splitk_n16_m8_k256_s6",
             static_cast<int>(warp_splitk_smem_bytes(16, 8, 256, 6))) &&
        bind(cm->fn_wsk_16x8_128, "gemm_l3_warp_splitk_n16_m8_k128_s5") &&
        bind(cm->fn_wsk_16x16_256, "gemm_l3_warp_splitk_n16_m16_k256_s5",
             static_cast<int>(warp_splitk_smem_bytes(16, 16, 256, 5))) &&
        bind(cm->fn_wsk_16x16_128, "gemm_l3_warp_splitk_n16_m16_k128_s4") &&
        bind(cm->fn_wsk_16x32_128, "gemm_l3_warp_splitk_n16_m32_k128_s5",
             static_cast<int>(warp_splitk_smem_bytes(16, 32, 128, 5))) &&
        bind(cm->fn_wsk_32x8_256, "gemm_l3_warp_splitk_n32_m8_k256_s4",
             static_cast<int>(warp_splitk_smem_bytes(32, 8, 256, 4))) &&
        bind(cm->fn_sk_16x64, "gemm_l3_mma_splitk_16x64") &&
        bind(cm->fn_sk_64x64, "gemm_l3_mma_splitk_64x64") &&
        bind(cm->fn_mma_64x32, "gemm_l3_mma_64x32") &&
        bind(cm->fn_mma_32x64, "gemm_l3_mma_32x64") &&
        bind(cm->fn_mma_64x64, "gemm_l3_mma_64x64") &&
        bind(cm->fn_mma_128x128, "gemm_l3_mma_128x128", 3 * (128 * 64 + 128 * 64) * 2) &&
        bind(cm->fn_tma_bf16_128x128, "gemm_l3_tma_bf16_128x128", 3 * (128 * 64 + 128 * 64) * 2 + 48) &&
        bind(cm->fn_splitk_reduce, "splitk_reduce_bf16") &&
        bind(cm->fn_mx_quant, "quantize_bf16_to_mxfp8_ue8m0") &&
        bind(cm->fn_mx_wsk_16x8, "mxfp8_wsk_n16_m8_k256_s6") &&
        bind(cm->fn_mx_wsk_16x16, "mxfp8_wsk_n16_m16_k256_s6",
             static_cast<int>(mxfp8_wsk_smem_bytes(16, 16, 256, 6))) &&
        bind(cm->fn_mx_wsk_16x32, "mxfp8_wsk_n16_m32_k256_s5",
             static_cast<int>(mxfp8_wsk_smem_bytes(16, 32, 256, 5))) &&
        bind(cm->fn_mx_wsk_32x8, "mxfp8_wsk_n32_m8_k256_s5",
             static_cast<int>(mxfp8_wsk_smem_bytes(32, 8, 256, 5))) &&
        bind(cm->fn_mx_sk_64x64, "mxfp8_mma_splitk_64x64_k128") &&
        bind(cm->fn_mx_tma_128x128, "mxfp8_tma_128x128_k128", 3 * (128 * 128 + 128 * 128) + 48);

    if (!ok) return nullptr;

    std::lock_guard<std::mutex> lk(g_mod_mu);
    for (const auto& m : g_ctx_modules) {
        if (m->ctx == ctx) return m;
    }
    g_ctx_modules.push_back(cm);
    return cm;
}

// ============================================================================
// Thread-safe per-(device, context, stream) Split-K scratchpad cache
// Lock ordering: never acquire entry->submit_mu while holding g_ws_mu.
// ============================================================================
struct ScratchEntry {
    CUdevice dev = -1;
    CUcontext ctx = nullptr;
    CUstream stream = nullptr;
    std::mutex submit_mu;
    CUdeviceptr ptr = 0;
    size_t bytes = 0;
    bool retired = false;
};

static std::mutex g_ws_mu;
static std::vector<std::shared_ptr<ScratchEntry>> g_ws_cache;

struct ScratchLease {
    std::shared_ptr<ScratchEntry> entry;
    std::unique_lock<std::mutex> lock;
    CUdeviceptr ptr = 0;
};

ScratchLease acquire_stream_scratch(CUdevice dev, CUcontext ctx, CUstream st, size_t needed_bytes) {
    ScratchLease lease{};
    if (needed_bytes == 0) return lease;
    size_t target_bytes = align_up_ws(
        needed_bytes > RAWOPS_SM120_SCRATCH_MIN_BYTES ? needed_bytes : RAWOPS_SM120_SCRATCH_MIN_BYTES,
        RAWOPS_SM120_WS_ALIGN_BYTES);

    for (;;) {
        std::shared_ptr<ScratchEntry> entry;
        {
            std::lock_guard<std::mutex> lk(g_ws_mu);
            for (const auto& e : g_ws_cache) {
                if (e->dev == dev && e->ctx == ctx && e->stream == st) {
                    entry = e;
                    break;
                }
            }
            if (!entry) {
                entry = std::make_shared<ScratchEntry>();
                entry->dev = dev;
                entry->ctx = ctx;
                entry->stream = st;
                g_ws_cache.push_back(entry);
            }
        }

        std::unique_lock<std::mutex> submit_lk(entry->submit_mu);
        if (entry->retired) continue;

        if (entry->ptr == 0 || entry->bytes < needed_bytes) {
            CUdeviceptr new_ptr = 0;
            if (g_cu.cuMemAlloc(&new_ptr, target_bytes) != 0 || new_ptr == 0) {
                return lease;
            }
            if (entry->ptr != 0) {
                if (g_cu.cuStreamSynchronize(st) != 0) {
                    (void)g_cu.cuMemFree(new_ptr);
                    return lease;
                }
                if (g_cu.cuMemFree(entry->ptr) != 0) {
                    (void)g_cu.cuMemFree(new_ptr);
                    return lease;
                }
            }
            entry->ptr = new_ptr;
            entry->bytes = target_bytes;
        }
        lease.ptr = entry->ptr;
        lease.entry = std::move(entry);
        lease.lock = std::move(submit_lk);
        return lease;
    }
}

int32_t release_scratch_entry(const std::shared_ptr<ScratchEntry>& entry) {
    if (!entry) return 0;
    std::lock_guard<std::mutex> submit_lk(entry->submit_mu);
    if (entry->retired) return 0;
    if (entry->ptr != 0) {
        if (g_cu.cuStreamSynchronize(entry->stream) != 0) return -1;
        if (g_cu.cuMemFree(entry->ptr) != 0) return -1;
        entry->ptr = 0;
        entry->bytes = 0;
    }
    std::lock_guard<std::mutex> cache_lk(g_ws_mu);
    entry->retired = true;
    auto it = std::find(g_ws_cache.begin(), g_ws_cache.end(), entry);
    if (it != g_ws_cache.end()) g_ws_cache.erase(it);
    return 0;
}

bool encode_tma_2d(
    RawopsTensorMap& tmap,
    const void* base_ptr,
    int data_type,
    uint64_t dim_k,
    uint64_t dim_mn,
    uint64_t stride_bytes,
    uint32_t box_k,
    uint32_t box_mn)
{
    std::memset(&tmap, 0, sizeof(tmap));
    uint64_t gdim[2] = {dim_k, dim_mn};
    uint64_t gstr[1] = {stride_bytes};
    uint32_t bdim[2] = {box_k, box_mn};
    uint32_t estr[2] = {1u, 1u};
    return g_cu.cuTensorMapEncodeTiled(
        &tmap, data_type, 2u, const_cast<void*>(base_ptr),
        gdim, gstr, bdim, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == 0;
}

inline int current_sm_count_or_default() {
    if (g_cu.ensure_loaded()) {
        CUdevice dev = -1;
        int sm = 0;
        if (g_cu.cuCtxGetDevice(&dev) == 0 && dev >= 0 &&
            g_cu.cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) == 0 && sm > 0) {
            return sm;
        }
    }
    return 156;
}

}  // namespace

extern "C" {

int32_t rawops_sm120_abi_version(void) {
    return RAWOPS_SM120_ABI_VERSION;
}

int32_t rawops_sm120_load_cubin(const char* cubin_path) {
    if (!cubin_path || cubin_path[0] == '\0') return -1;
    std::ifstream f(cubin_path, std::ios::binary | std::ios::ate);
    if (!f) return -1;
    size_t sz = static_cast<size_t>(f.tellg());
    if (sz == 0) return -1;
    f.seekg(0);
    std::vector<uint8_t> buf(sz);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    if (!f) return -1;
    {
        std::lock_guard<std::mutex> lk(g_cubin_mu);
        g_override_cubin = std::move(buf);
    }
    {
        std::lock_guard<std::mutex> lk(g_mod_mu);
        g_ctx_modules.clear();
    }
    return 0;
}

size_t rawops_sm120_bf16_gemm_workspace_bytes(
    int32_t M, int32_t N, int32_t K, uint32_t flags)
{
    if ((flags & ~RAWOPS_SM120_FLAG_VALID_MASK) != 0u) return 0;
    bool use_tma = (flags & RAWOPS_SM120_FLAG_DISABLE_TMA) == 0u;
    auto plan = rawops::sm120::select_sm120_plan(M, N, K, current_sm_count_or_default(), use_tma);
    if (!plan.valid || !plan.needs_reduce) return 0;
    size_t raw = static_cast<size_t>(plan.split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    return align_up_ws(raw, RAWOPS_SM120_WS_ALIGN_BYTES);
}

int32_t rawops_sm120_bf16_gemm_ex(
    const void* a, const void* b, void* c,
    void* ws, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K,
    uint32_t flags, void* stream)
{
    if (!a || !b || !c) return -1;
    if ((flags & ~RAWOPS_SM120_FLAG_VALID_MASK) != 0u) return -1;
    if ((reinterpret_cast<uintptr_t>(a) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(b) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(c) & 3u) != 0u) {
        return -1;
    }

    auto cm = get_context_module();
    if (!cm) return -1;

    bool use_tma = (flags & RAWOPS_SM120_FLAG_DISABLE_TMA) == 0u;
    auto plan = rawops::sm120::select_sm120_plan(M, N, K, cm->sm_count, use_tma);
    if (!plan.valid) return -1;

    CUstream st = reinterpret_cast<CUstream>(stream);
    CUdeviceptr dA = reinterpret_cast<CUdeviceptr>(a);
    CUdeviceptr dB = reinterpret_cast<CUdeviceptr>(b);
    CUdeviceptr dC = reinterpret_cast<CUdeviceptr>(c);

    using rawops::sm120::KernelId;
    if (plan.needs_reduce) {
        size_t raw_needed = static_cast<size_t>(plan.split_k) * static_cast<size_t>(M) *
                            static_cast<size_t>(N) * sizeof(float);
        ScratchLease lease{};
        CUdeviceptr dPartial = 0;
        if (ws != nullptr) {
            if ((reinterpret_cast<uintptr_t>(ws) & 7u) != 0u) return -1;
            if (ws_bytes < raw_needed) {
                return -2;
            }
            dPartial = reinterpret_cast<CUdeviceptr>(ws);
        } else {
            lease = acquire_stream_scratch(cm->dev, cm->ctx, st, raw_needed);
            if (lease.ptr == 0) return -1;
            dPartial = lease.ptr;
        }

        CUfunction fn = (plan.kernel == KernelId::L3_SPLITK_16x64) ? cm->fn_sk_16x64 : cm->fn_sk_64x64;
        int m_arg = M, n_arg = N, k_arg = K, sk_arg = plan.split_k;
        void* args1[] = {&dA, &dB, &dPartial, &m_arg, &n_arg, &k_arg, &sk_arg};
        if (g_cu.cuLaunchKernel(fn, plan.gx, plan.gy, plan.gz, plan.block_x, 1, 1,
                                plan.smem_bytes, st, args1, nullptr) != 0) {
            return -1;
        }
        int elems = M * N;
        unsigned int rblocks = static_cast<unsigned int>(((elems + 1) / 2 + 255) / 256);
        void* args2[] = {&dPartial, &dC, &elems, &sk_arg};
        if (g_cu.cuLaunchKernel(cm->fn_splitk_reduce, rblocks, 1, 1, 256, 1, 1,
                                0, st, args2, nullptr) != 0) {
            return -1;
        }
        return 0;
    }

    if (plan.uses_tma) {
        RawopsTensorMap tmap_a{}, tmap_b{};
        uint64_t stride_bytes = static_cast<uint64_t>(K) * 2u;
        if (!encode_tma_2d(tmap_a, a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(M), stride_bytes, 64u, 128u) ||
            !encode_tma_2d(tmap_b, b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(N), stride_bytes, 64u, 128u)) {
            return -1;
        }
        int m_arg = M, n_arg = N, k_arg = K;
        void* args[] = {&tmap_a, &tmap_b, &dC, &m_arg, &n_arg, &k_arg};
        return (g_cu.cuLaunchKernel(cm->fn_tma_bf16_128x128, plan.gx, 1, 1, plan.block_x, 1, 1,
                                    plan.smem_bytes, st, args, nullptr) == 0) ? 0 : -1;
    }

    CUfunction fn = nullptr;
    switch (plan.kernel) {
        case KernelId::L2_GEMV_M1:         fn = cm->fn_l2_m1; break;
        case KernelId::WSK_N16_M8_K256_S6: fn = cm->fn_wsk_16x8_256; break;
        case KernelId::WSK_N16_M8_K128_S5: fn = cm->fn_wsk_16x8_128; break;
        case KernelId::WSK_N16_M16_K256_S5: fn = cm->fn_wsk_16x16_256; break;
        case KernelId::WSK_N16_M16_K128_S4: fn = cm->fn_wsk_16x16_128; break;
        case KernelId::WSK_N16_M32_K128_S5: fn = cm->fn_wsk_16x32_128; break;
        case KernelId::WSK_N32_M8_K256_S4: fn = cm->fn_wsk_32x8_256; break;
        case KernelId::L3_MMA_64x32:       fn = cm->fn_mma_64x32; break;
        case KernelId::L3_MMA_32x64:       fn = cm->fn_mma_32x64; break;
        case KernelId::L3_MMA_64x64:       fn = cm->fn_mma_64x64; break;
        case KernelId::L3_MMA_128x128:     fn = cm->fn_mma_128x128; break;
        default: return -1;
    }
    int m_arg = M, n_arg = N, k_arg = K;
    void* args[] = {&dA, &dB, &dC, &m_arg, &n_arg, &k_arg};
    return (g_cu.cuLaunchKernel(fn, plan.gx, plan.gy, plan.gz, plan.block_x, 1, 1,
                                plan.smem_bytes, st, args, nullptr) == 0) ? 0 : -1;
}

int32_t rawops_sm120_bf16_gemm(
    const void* a, const void* b, void* c,
    int32_t M, int32_t N, int32_t K, void* stream)
{
    return rawops_sm120_bf16_gemm_ex(a, b, c, nullptr, 0, M, N, K, RAWOPS_SM120_FLAG_NONE, stream);
}

int32_t rawops_sm120_mxfp8_quantize_bf16(
    const void* src_bf16, void* dst_e4m3, void* dst_sf_ue8m0,
    int32_t rows, int32_t K, void* stream)
{
    if (!src_bf16 || !dst_e4m3 || !dst_sf_ue8m0) return -1;
    if (rows <= 0 || K <= 0 || (K & 31) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(dst_e4m3) & 7u) != 0u) {
        return -1;
    }
    auto cm = get_context_module();
    if (!cm) return -1;

    int64_t total_blocks = static_cast<int64_t>(rows) * (K >> 5);
    int64_t grid_x64 = (total_blocks + 31) / 32;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return -1;

    CUstream st = reinterpret_cast<CUstream>(stream);
    CUdeviceptr dSrc = reinterpret_cast<CUdeviceptr>(src_bf16);
    CUdeviceptr dFp8 = reinterpret_cast<CUdeviceptr>(dst_e4m3);
    CUdeviceptr dSf = reinterpret_cast<CUdeviceptr>(dst_sf_ue8m0);
    int r_arg = rows, k_arg = K;
    void* args[] = {&dSrc, &dFp8, &dSf, &r_arg, &k_arg};
    return (g_cu.cuLaunchKernel(cm->fn_mx_quant, static_cast<unsigned int>(grid_x64), 1, 1,
                                128, 1, 1, 0, st, args, nullptr) == 0) ? 0 : -1;
}

size_t rawops_sm120_mxfp8_gemm_workspace_bytes(
    int32_t M, int32_t N, int32_t K, uint32_t flags)
{
    if ((flags & ~RAWOPS_SM120_FLAG_VALID_MASK) != 0u) return 0;
    bool use_tma = (flags & RAWOPS_SM120_FLAG_DISABLE_TMA) == 0u;
    auto plan = rawops::sm120::select_sm120_mxfp8_plan(M, N, K, current_sm_count_or_default(), use_tma);
    if (!plan.valid || !plan.needs_reduce) return 0;
    size_t raw = static_cast<size_t>(plan.split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
    return align_up_ws(raw, RAWOPS_SM120_WS_ALIGN_BYTES);
}

int32_t rawops_sm120_mxfp8_gemm_ex(
    const void* a_e4m3, const void* a_sf_ue8m0,
    const void* b_e4m3, const void* b_sf_ue8m0,
    void* c_bf16,
    void* ws, size_t ws_bytes,
    int32_t M, int32_t N, int32_t K,
    uint32_t flags, void* stream)
{
    if (!a_e4m3 || !a_sf_ue8m0 || !b_e4m3 || !b_sf_ue8m0 || !c_bf16) return -1;
    if ((flags & ~RAWOPS_SM120_FLAG_VALID_MASK) != 0u) return -1;
    if ((reinterpret_cast<uintptr_t>(a_e4m3) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(b_e4m3) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(a_sf_ue8m0) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(b_sf_ue8m0) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(c_bf16) & 3u) != 0u) {
        return -1;
    }

    auto cm = get_context_module();
    if (!cm) return -1;

    bool use_tma = (flags & RAWOPS_SM120_FLAG_DISABLE_TMA) == 0u;
    auto plan = rawops::sm120::select_sm120_mxfp8_plan(M, N, K, cm->sm_count, use_tma);
    if (!plan.valid) return -1;

    CUstream st = reinterpret_cast<CUstream>(stream);
    CUdeviceptr dA = reinterpret_cast<CUdeviceptr>(a_e4m3);
    CUdeviceptr dSFA = reinterpret_cast<CUdeviceptr>(a_sf_ue8m0);
    CUdeviceptr dB = reinterpret_cast<CUdeviceptr>(b_e4m3);
    CUdeviceptr dSFB = reinterpret_cast<CUdeviceptr>(b_sf_ue8m0);
    CUdeviceptr dC = reinterpret_cast<CUdeviceptr>(c_bf16);

    using rawops::sm120::Mxfp8KernelId;
    if (plan.uses_tma) {
        RawopsTensorMap tmap_a{}, tmap_b{};
        uint64_t stride_bytes = static_cast<uint64_t>(K);
        if (!encode_tma_2d(tmap_a, a_e4m3, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(M), stride_bytes, 128u, 128u) ||
            !encode_tma_2d(tmap_b, b_e4m3, CU_TENSOR_MAP_DATA_TYPE_UINT8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(N), stride_bytes, 128u, 128u)) {
            return -1;
        }
        int m_arg = M, n_arg = N, k_arg = K;
        void* args[] = {&tmap_a, &dSFA, &tmap_b, &dSFB, &dC, &m_arg, &n_arg, &k_arg};
        return (g_cu.cuLaunchKernel(cm->fn_mx_tma_128x128, plan.gx, 1, 1, plan.block_x, 1, 1,
                                    plan.smem_bytes, st, args, nullptr) == 0) ? 0 : -1;
    }

    if (plan.needs_reduce) {
        size_t raw_needed = static_cast<size_t>(plan.split_k) * static_cast<size_t>(M) *
                            static_cast<size_t>(N) * sizeof(float);
        ScratchLease lease{};
        CUdeviceptr dPartial = 0;
        if (ws != nullptr) {
            if ((reinterpret_cast<uintptr_t>(ws) & 7u) != 0u) return -1;
            if (ws_bytes < raw_needed) return -2;
            dPartial = reinterpret_cast<CUdeviceptr>(ws);
        } else {
            lease = acquire_stream_scratch(cm->dev, cm->ctx, st, raw_needed);
            if (lease.ptr == 0) return -1;
            dPartial = lease.ptr;
        }

        int m_arg = M, n_arg = N, k_arg = K, sk_arg = plan.split_k;
        void* args1[] = {&dA, &dSFA, &dB, &dSFB, &dPartial, &m_arg, &n_arg, &k_arg, &sk_arg};
        if (g_cu.cuLaunchKernel(cm->fn_mx_sk_64x64, plan.gx, plan.gy, plan.gz, plan.block_x, 1, 1,
                                plan.smem_bytes, st, args1, nullptr) != 0) {
            return -1;
        }
        int elems = M * N;
        unsigned int rblocks = static_cast<unsigned int>(((elems + 1) / 2 + 255) / 256);
        void* args2[] = {&dPartial, &dC, &elems, &sk_arg};
        if (g_cu.cuLaunchKernel(cm->fn_splitk_reduce, rblocks, 1, 1, 256, 1, 1,
                                0, st, args2, nullptr) != 0) {
            return -1;
        }
        return 0;
    }

    CUfunction fn = nullptr;
    switch (plan.kernel) {
        case Mxfp8KernelId::WSK_N16_M8_K256_S6:  fn = cm->fn_mx_wsk_16x8; break;
        case Mxfp8KernelId::WSK_N16_M16_K256_S6: fn = cm->fn_mx_wsk_16x16; break;
        case Mxfp8KernelId::WSK_N16_M32_K256_S5: fn = cm->fn_mx_wsk_16x32; break;
        case Mxfp8KernelId::WSK_N32_M8_K256_S5:  fn = cm->fn_mx_wsk_32x8; break;
        default: return -1;
    }
    int m_arg = M, n_arg = N, k_arg = K;
    void* args[] = {&dA, &dSFA, &dB, &dSFB, &dC, &m_arg, &n_arg, &k_arg};
    return (g_cu.cuLaunchKernel(fn, plan.gx, plan.gy, plan.gz, plan.block_x, 1, 1,
                                plan.smem_bytes, st, args, nullptr) == 0) ? 0 : -1;
}

int32_t rawops_sm120_mxfp8_gemm(
    const void* a_e4m3, const void* a_sf_ue8m0,
    const void* b_e4m3, const void* b_sf_ue8m0,
    void* c_bf16,
    int32_t M, int32_t N, int32_t K, void* stream)
{
    return rawops_sm120_mxfp8_gemm_ex(
        a_e4m3, a_sf_ue8m0, b_e4m3, b_sf_ue8m0, c_bf16,
        nullptr, 0, M, N, K, RAWOPS_SM120_FLAG_NONE, stream);
}

int32_t rawops_sm120_release_stream_scratch(void* stream) {
    if (!g_cu.ensure_loaded()) return -1;
    CUcontext ctx = nullptr;
    CUdevice dev = -1;
    if (g_cu.cuCtxGetCurrent(&ctx) != 0 || ctx == nullptr) return -1;
    if (g_cu.cuCtxGetDevice(&dev) != 0 || dev < 0) return -1;
    CUstream st = reinterpret_cast<CUstream>(stream);

    std::shared_ptr<ScratchEntry> target;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        for (const auto& e : g_ws_cache) {
            if (e->dev == dev && e->ctx == ctx && e->stream == st) {
                target = e;
                break;
            }
        }
    }
    return release_scratch_entry(target);
}

int32_t rawops_sm120_release_device_scratch(void) {
    if (!g_cu.ensure_loaded()) return -1;
    CUcontext ctx = nullptr;
    CUdevice dev = -1;
    if (g_cu.cuCtxGetCurrent(&ctx) != 0 || ctx == nullptr) return -1;
    if (g_cu.cuCtxGetDevice(&dev) != 0 || dev < 0) return -1;

    std::vector<std::shared_ptr<ScratchEntry>> targets;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        for (const auto& e : g_ws_cache) {
            if (e->dev == dev && e->ctx == ctx) targets.push_back(e);
        }
    }
    int32_t rc = 0;
    for (const auto& e : targets) {
        if (release_scratch_entry(e) != 0) rc = -1;
    }
    return rc;
}

}  // extern "C"
