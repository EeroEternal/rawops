// Zero-PyTorch Ascend 910C / 950PR Operator Benchmark & Verification Harness
// Designed for ftlc -std=c++23 -O3 -fdlopen (50ms compile) and standard g++/clang++.
//
// Usage:
//   ./bench_ascend --lib ./librawops_950.so [--device 0] [--mode all|probe|gemm|moe] [--graph 1]

#include "ascend_dl.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace rawops_host;

namespace {

inline void acl_check(aclError rc, const char* what) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "[FATAL] %s failed with aclError=%d\n", what, rc);
        std::exit(2);
    }
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Measures per-iteration GPU/NPU kernel time in microseconds.
// When use_graph=true and ACLGraph is available, uses differential graph replay
// (n2 - n1 launches) so fixed graph launch overhead is completely subtracted.
template <typename LaunchFn>
double measure_us(
    AscendRT& rt,
    aclrtStream stream,
    bool use_graph,
    int n_warm,
    int n_iter,
    LaunchFn&& launch_one,
    double* out_cpu_launch_us = nullptr)
{
    for (int i = 0; i < n_warm; ++i) launch_one(i);
    acl_check(rt.aclrtSynchronizeStream(stream), "warmup sync");

    // Measure pure CPU host launch overhead (outside graph)
    if (out_cpu_launch_us) {
        constexpr int N_CPU = 200;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < N_CPU; ++i) launch_one(i);
        auto t1 = std::chrono::steady_clock::now();
        *out_cpu_launch_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / N_CPU;
        acl_check(rt.aclrtSynchronizeStream(stream), "cpu_launch sync");
    }

    aclrtEvent ev0 = nullptr, ev1 = nullptr;
    acl_check(rt.aclrtCreateEvent(&ev0), "create ev0");
    acl_check(rt.aclrtCreateEvent(&ev1), "create ev1");

    auto time_stream_loop = [&](int count) -> double {
        acl_check(rt.aclrtRecordEvent(ev0, stream), "rec ev0");
        for (int i = 0; i < count; ++i) launch_one(i);
        acl_check(rt.aclrtRecordEvent(ev1, stream), "rec ev1");
        acl_check(rt.aclrtSynchronizeEvent(ev1), "sync ev1");
        float ms = 0.0f;
        acl_check(rt.aclrtEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return static_cast<double>(ms) * 1000.0;
    };

    double per_iter_us = 0.0;
    if (use_graph && rt.has_graph()) {
        auto capture_and_time = [&](int k_launches, int reps) -> double {
            aclmdlRI graph = nullptr;
            acl_check(rt.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL),
                      "capture begin");
            for (int i = 0; i < k_launches; ++i) launch_one(i);
            acl_check(rt.aclmdlRICaptureEnd(stream, &graph), "capture end");

            // Warmup graph
            for (int r = 0; r < 3; ++r) {
                acl_check(rt.aclmdlRIExecuteAsync(graph, stream), "graph warm");
            }
            acl_check(rt.aclrtSynchronizeStream(stream), "graph warm sync");

            acl_check(rt.aclrtRecordEvent(ev0, stream), "graph ev0");
            for (int r = 0; r < reps; ++r) {
                acl_check(rt.aclmdlRIExecuteAsync(graph, stream), "graph exec");
            }
            acl_check(rt.aclrtRecordEvent(ev1, stream), "graph ev1");
            acl_check(rt.aclrtSynchronizeEvent(ev1), "graph sync");
            float ms = 0.0f;
            acl_check(rt.aclrtEventElapsedTime(&ms, ev0, ev1), "graph elapsed");
            acl_check(rt.aclmdlRIDestroy(graph), "graph destroy");
            return static_cast<double>(ms) * 1000.0 / reps;
        };

        int n1 = 8;
        int n2 = n1 + n_iter;
        int reps = (n_iter >= 32) ? 16 : 24;
        double t1 = capture_and_time(n1, reps);
        double t2 = capture_and_time(n2, reps);
        per_iter_us = (t2 - t1) / static_cast<double>(n2 - n1);
        if (per_iter_us < 0.2) per_iter_us = t2 / n2;
    } else {
        double total = time_stream_loop(n_iter);
        per_iter_us = total / static_cast<double>(n_iter);
    }

    rt.aclrtDestroyEvent(ev0);
    rt.aclrtDestroyEvent(ev1);
    return per_iter_us;
}

void run_probes(AscendRT& rt, RawOpsLib& ops, const rawops_info_t& info,
                aclrtStream stream, bool use_graph)
{
    if (!ops.probe || !(info.capabilities & RAWOPS_CAP_PROBE)) {
        std::printf("\n[probe] skipped (not supported by library)\n");
        return;
    }
    std::printf("\n=== [1] Microarchitecture & Launch Overhead Probes (%s, graph=%d) ===\n",
                info.soc_name, use_graph ? 1 : 0);

    // Allocate 256 MiB src + 256 MiB dst to exceed L2 cache (112 MiB on 950PR, 192 MiB on 910C)
    const uint64_t bw_bytes = 256ull * 1024ull * 1024ull;
    void* d_src = nullptr;
    void* d_dst = nullptr;
    acl_check(rt.aclrtMalloc(&d_src, bw_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_src");
    acl_check(rt.aclrtMalloc(&d_dst, bw_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d_dst");
    acl_check(rt.aclrtMemset(d_src, bw_bytes, 0x3c, bw_bytes), "memset d_src");
    acl_check(rt.aclrtMemset(d_dst, bw_bytes, 0x00, bw_bytes), "memset d_dst");
    acl_check(rt.aclrtSynchronizeStream(stream), "init sync");

    auto run_one = [&](const char* label, int32_t mode, int32_t blk, int32_t sync_iters,
                       uint64_t bytes, int iters, bool show_bw, bool rw_2x) {
        rawops_probe_desc_t d{};
        d.struct_size = sizeof(d);
        d.src = d_src;
        d.dst = d_dst;
        d.bytes = bytes;
        d.mode = mode;
        d.block_dim = blk;
        d.sync_iters = sync_iters;

        int32_t rc = ops.probe(&d, stream);
        if (rc != 0) {
            std::printf("  %-34s : unsupported (rc=%d)\n", label, rc);
            return;
        }
        acl_check(rt.aclrtSynchronizeStream(stream), "probe check sync");

        double cpu_us = 0.0;
        double dev_us = measure_us(
            rt, stream, use_graph, 5, iters,
            [&](int) {
                int32_t r = ops.probe(&d, stream);
                if (r != 0) {
                    std::fprintf(stderr, "probe failed rc=%d\n", r);
                    std::exit(3);
                }
            },
            &cpu_us);
        if (show_bw) {
            double moved = static_cast<double>(bytes) * (rw_2x ? 2.0 : 1.0);
            double gbps = (moved / 1e9) / (dev_us / 1e6);
            std::printf("  %-34s : dev=%8.2f us | bw=%7.1f GB/s | host_launch=%5.2f us\n",
                        label, dev_us, gbps, cpu_us);
        } else {
            std::printf("  %-34s : dev=%8.2f us | host_launch=%5.2f us\n",
                        label, dev_us, cpu_us);
        }
    };

    int32_t aic = static_cast<int32_t>(info.aic_cores);
    int32_t aiv = static_cast<int32_t>(info.aiv_cores);
    run_one("AIV_ONLY noop (all AIV)",       RAWOPS_PROBE_AIV_NOOP,     aiv, 0,  0,        40, false, false);
    run_one("AIC_ONLY noop (all AIC)",       RAWOPS_PROBE_AIC_NOOP,     aic, 0,  0,        40, false, false);
    run_one("MIX_AIC_1_2 noop (all AIC)",    RAWOPS_PROBE_MIX_NOOP,     aic, 0,  0,        40, false, false);
    run_one("MIX + 1x SyncAll",              RAWOPS_PROBE_MIX_SYNCALL,  aic, 1,  0,        40, false, false);
    run_one("MIX + 10x SyncAll",             RAWOPS_PROBE_MIX_SYNCALL,  aic, 10, 0,        40, false, false);
    run_one("AIV HBM Read-Only 256 MiB",     RAWOPS_PROBE_AIV_HBM_READ, aiv, 0,  bw_bytes, 16, true,  false);
    run_one("AIV HBM Copy R+W 256+256 MiB",  RAWOPS_PROBE_AIV_HBM_COPY, aiv, 0,  bw_bytes, 16, true,  true);

    rt.aclrtFree(d_src);
    rt.aclrtFree(d_dst);
}

void run_gemm_bench(AscendRT& rt, RawOpsLib& ops, const rawops_info_t& info,
                    aclrtStream stream, bool use_graph)
{
    if (!ops.gemm_bf16 || !(info.capabilities & RAWOPS_CAP_GEMM_BF16)) {
        std::printf("\n[gemm] skipped (not supported by library)\n");
        return;
    }
    std::printf("\n=== [2] BF16 Cube GEMM Accuracy & Cold-HBM Perf (%s, graph=%d) ===\n",
                info.soc_name, use_graph ? 1 : 0);

    // 1. Accuracy check against CPU FP32 reference (zero PyTorch!)
    {
        const int32_t M = 32, N = 256, K = 512;
        std::vector<uint16_t> hA(M * K), hB(N * K), hC(M * N, 0);
        for (int i = 0; i < M * K; ++i) {
            float v = static_cast<float>((i * 17 % 29) - 14) * 0.03125f;
            hA[i] = f32_to_bf16(v);
        }
        for (int i = 0; i < N * K; ++i) {
            float v = static_cast<float>((i * 13 % 23) - 11) * 0.03125f;
            hB[i] = f32_to_bf16(v);
        }
        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        acl_check(rt.aclrtMalloc(&dA, hA.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc A");
        acl_check(rt.aclrtMalloc(&dB, hB.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc B");
        acl_check(rt.aclrtMalloc(&dC, hC.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc C");
        acl_check(rt.aclrtMemcpy(dA, hA.size() * 2, hA.data(), hA.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D A");
        acl_check(rt.aclrtMemcpy(dB, hB.size() * 2, hB.data(), hB.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D B");

        rawops_gemm_bf16_desc_t desc{};
        desc.struct_size = sizeof(desc);
        desc.flags = RAWOPS_GEMM_TRANS_B;
        desc.a = dA;
        desc.b = dB;
        desc.c = dC;
        desc.M = M;
        desc.N = N;
        desc.K = K;
        desc.max_aic = static_cast<int32_t>(info.aic_cores);

        int32_t rc = ops.gemm_bf16(&desc, stream);
        acl_check(rt.aclrtSynchronizeStream(stream), "gemm acc sync");
        acl_check(rt.aclrtMemcpy(hC.data(), hC.size() * 2, dC, hC.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H C");

        double dot = 0.0, n_ref = 0.0, n_got = 0.0, max_err = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += bf16_to_f32(hA[m * K + k]) * bf16_to_f32(hB[n * K + k]);
                }
                float got = bf16_to_f32(hC[m * N + n]);
                double err = std::fabs(static_cast<double>(got) - static_cast<double>(acc));
                if (err > max_err) max_err = err;
                dot   += static_cast<double>(acc) * static_cast<double>(got);
                n_ref += static_cast<double>(acc) * static_cast<double>(acc);
                n_got += static_cast<double>(got) * static_cast<double>(got);
            }
        }
        double cos_sim = dot / (std::sqrt(n_ref * n_got) + 1e-18);
        std::printf("  [verify] M=%d N=%d K=%d (trans_b=1 ND) rc=%d | cos=%.7f | max_abs_err=%.5f %s\n",
                    M, N, K, rc, cos_sim, max_err, (rc == 0 && cos_sim > 0.9999) ? "[PASS]" : "[FAIL]");

        rt.aclrtFree(dA);
        rt.aclrtFree(dB);
        rt.aclrtFree(dC);
    }

    // 2. Cold-HBM rotating-weight performance sweep (16 distinct weight buffers > L2)
    struct Shape { int32_t M, N, K; const char* tag; };
    const Shape shapes[] = {
        {1,    4096, 4096, "decode M=1  4096x4096"},
        {4,    4096, 4096, "decode M=4  4096x4096"},
        {16,   4096, 4096, "decode M=16 4096x4096"},
        {32,   4096, 4096, "decode M=32 4096x4096"},
        {64,   4096, 4096, "batch  M=64 4096x4096"},
        {512,  4096, 4096, "prefill M=512 4096x4096"},
        {16,   256,  4096, "hc_down M=16 256x4096"},
        {16,   4096, 256,  "hc_up   M=16 4096x256"},
    };

    const int SLOTS = 12;  // 12 * 32 MiB = 384 MiB > L2 cache
    const size_t max_A = 512ull * 4096 * 2;
    const size_t max_B = 4096ull * 4096 * 2;
    const size_t max_C = 512ull * 4096 * 2;
    void* dA = nullptr;
    void* dC = nullptr;
    void* dB[SLOTS] = {};
    acl_check(rt.aclrtMalloc(&dA, max_A, ACL_MEM_MALLOC_HUGE_FIRST), "malloc A");
    acl_check(rt.aclrtMalloc(&dC, max_C, ACL_MEM_MALLOC_HUGE_FIRST), "malloc C");
    acl_check(rt.aclrtMemset(dA, max_A, 0x3c, max_A), "memset A");
    for (int s = 0; s < SLOTS; ++s) {
        acl_check(rt.aclrtMalloc(&dB[s], max_B, ACL_MEM_MALLOC_HUGE_FIRST), "malloc B slot");
        acl_check(rt.aclrtMemset(dB[s], max_B, 0x3c, max_B), "memset B slot");
    }
    acl_check(rt.aclrtSynchronizeStream(stream), "gemm buf sync");

    for (const auto& sh : shapes) {
        rawops_gemm_bf16_desc_t desc{};
        desc.struct_size = sizeof(desc);
        desc.flags = RAWOPS_GEMM_TRANS_B;
        desc.a = dA;
        desc.c = dC;
        desc.M = sh.M;
        desc.N = sh.N;
        desc.K = sh.K;
        desc.max_aic = static_cast<int32_t>(info.aic_cores);

        double cpu_us = 0.0;
        double dev_us = measure_us(
            rt, stream, use_graph, 4, 24,
            [&](int iter) {
                desc.b = dB[iter % SLOTS];
                int32_t r = ops.gemm_bf16(&desc, stream);
                if (r != 0) {
                    std::fprintf(stderr, "gemm failed rc=%d on %s\n", r, sh.tag);
                    std::exit(4);
                }
            },
            &cpu_us);
        double flops = 2.0 * sh.M * sh.N * sh.K;
        double tflops = (flops / 1e12) / (dev_us / 1e6);
        double bytes = 2.0 * (static_cast<double>(sh.M) * sh.K +
                              static_cast<double>(sh.N) * sh.K +
                              static_cast<double>(sh.M) * sh.N);
        double gbps = (bytes / 1e9) / (dev_us / 1e6);
        std::printf("  %-26s : dev=%7.2f us | %6.1f TFLOPS | %7.1f GB/s | host=%4.2f us\n",
                    sh.tag, dev_us, tflops, gbps, cpu_us);
    }

    rt.aclrtFree(dA);
    rt.aclrtFree(dC);
    for (int s = 0; s < SLOTS; ++s) rt.aclrtFree(dB[s]);
}

void run_moe_bench(AscendRT& rt, RawOpsLib& ops, const rawops_info_t& info,
                   aclrtStream stream, bool use_graph)
{
    if (!ops.moe_w8a8 || !(info.capabilities & RAWOPS_CAP_MOE_W8A8)) {
        std::printf("\n[moe] skipped (not supported by library)\n");
        return;
    }
    std::printf("\n=== [3] Zero-SyncAll W8A8 MoE via Descriptor ABI v5 (%s, graph=%d) ===\n",
                info.soc_name, use_graph ? 1 : 0);

    const int32_t H = 4096, I = 512, E_loc = 16, top_k = 8, max_slots = 256, max_T = 64;
    const int SLOTS = 8;  // 8 layers * 32 MiB = 256 MiB cold HBM

    auto dalloc = [&](size_t bytes, int fill = 0) -> void* {
        void* p = nullptr;
        acl_check(rt.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "moe malloc");
        acl_check(rt.aclrtMemset(p, bytes, fill, bytes), "moe memset");
        return p;
    };

    void* x        = dalloc(static_cast<size_t>(max_T) * H * 2, 0x3c);
    void* topk_ids = dalloc(static_cast<size_t>(max_T) * top_k * 4, 0);
    void* topk_w   = dalloc(static_cast<size_t>(max_T) * top_k * 4, 0);
    void* sh_part  = dalloc(static_cast<size_t>(max_T) * H * 2, 0x3c);
    void* sh_gate  = dalloc(static_cast<size_t>(max_T) * 4, 0);
    void* out      = dalloc(static_cast<size_t>(max_T) * H * 2, 0);

    void* num_act  = dalloc(256, 0);
    void* slot_eid = dalloc(max_slots * 4, 0);
    void* slot_cnt = dalloc(max_slots * 4, 0);
    void* slot_xsc = dalloc(max_slots * 16 * 4, 0);
    void* tok_map  = dalloc(static_cast<size_t>(max_T) * top_k * 4, 0);
    void* a13_zz   = dalloc(static_cast<size_t>(max_slots) * 16 * H, 0);
    void* c13_i32  = dalloc(static_cast<size_t>(max_slots) * 16 * (2 * I) * 4, 0);
    void* a2_zz    = dalloc(static_cast<size_t>(max_slots) * 16 * I, 0);
    void* a2_sc    = dalloc(static_cast<size_t>(max_slots) * 16 * 4, 0);
    void* c2_i32   = dalloc(static_cast<size_t>(max_slots) * 16 * H * 4, 0);

    void* w13_nz[SLOTS] = {};
    void* w13_sc[SLOTS] = {};
    void* w2_nz[SLOTS]  = {};
    void* w2_sc[SLOTS]  = {};
    for (int s = 0; s < SLOTS; ++s) {
        w13_nz[s] = dalloc(static_cast<size_t>(E_loc) * (2 * I) * H, 1);
        w13_sc[s] = dalloc(static_cast<size_t>(E_loc) * (2 * I) * 4, 0);
        w2_nz[s]  = dalloc(static_cast<size_t>(E_loc) * H * I, 1);
        w2_sc[s]  = dalloc(static_cast<size_t>(E_loc) * H * 4, 0);
    }

    // Populate deterministic routing: ~1 local hit per token (like EP=8: 8/8 = 1 hit/tok)
    std::vector<int32_t> h_ids(max_T * top_k);
    std::vector<float>   h_w(max_T * top_k, 0.125f);
    std::vector<float>   h_sg(max_T, 0.5f);
    for (int t = 0; t < max_T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            // k==0 hits local rank [0..E_loc-1], k>0 hits remote ranks [E_loc..127]
            h_ids[t * top_k + k] = (k == 0) ? (t % E_loc) : (E_loc + ((t * 7 + k * 13) % 112));
        }
    }
    acl_check(rt.aclrtMemcpy(topk_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ids");
    acl_check(rt.aclrtMemcpy(topk_w,   h_w.size() * 4,   h_w.data(),   h_w.size() * 4,   ACL_MEMCPY_HOST_TO_DEVICE), "H2D w");
    acl_check(rt.aclrtMemcpy(sh_gate,  h_sg.size() * 4,  h_sg.data(),  h_sg.size() * 4,  ACL_MEMCPY_HOST_TO_DEVICE), "H2D sg");
    acl_check(rt.aclrtSynchronizeStream(stream), "moe init sync");

    const int32_t Ts[] = {1, 4, 16, 32, 64};
    for (int32_t T : Ts) {
        rawops_moe_w8a8_desc_t desc{};
        desc.struct_size    = sizeof(desc);
        desc.flags          = RAWOPS_MOE_HAS_SHARED;
        desc.x              = x;
        desc.topk_ids       = topk_ids;
        desc.topk_w         = topk_w;
        desc.shared_partial = sh_part;
        desc.shared_gate    = sh_gate;
        desc.num_act        = num_act;
        desc.slot_eid       = slot_eid;
        desc.slot_cnt       = slot_cnt;
        desc.slot_xsc       = slot_xsc;
        desc.tok_map        = tok_map;
        desc.a13_zz         = a13_zz;
        desc.c13_i32        = c13_i32;
        desc.a2_zz          = a2_zz;
        desc.a2_sc          = a2_sc;
        desc.c2_i32         = c2_i32;
        desc.out            = out;
        desc.T              = T;
        desc.H              = H;
        desc.I              = I;
        desc.e_lo           = 0;
        desc.E_loc          = E_loc;
        desc.top_k          = top_k;
        desc.max_slots      = max_slots;
        desc.max_aic        = static_cast<int32_t>(info.aic_cores);

        double cpu_us = 0.0;
        double dev_us = measure_us(
            rt, stream, use_graph, 4, 24,
            [&](int iter) {
                int s = iter % SLOTS;
                desc.w13_nz = w13_nz[s];
                desc.w13_sc = w13_sc[s];
                desc.w2_nz  = w2_nz[s];
                desc.w2_sc  = w2_sc[s];
                int32_t r = ops.moe_w8a8(&desc, stream);
                if (r != 0) {
                    std::fprintf(stderr, "moe_w8a8 failed rc=%d at T=%d\n", r, T);
                    std::exit(5);
                }
            },
            &cpu_us);
        std::printf("  MoE W8A8 T=%2d (H=%d,I=%d,E=%d,k=%d) : dev=%7.2f us | host=%4.2f us\n",
                    T, H, I, E_loc, top_k, dev_us, cpu_us);
    }

    // Also measure 0-local-expert fast path (e_lo=128 so 0 local hits)
    {
        rawops_moe_w8a8_desc_t desc{};
        desc.struct_size = sizeof(desc);
        desc.flags = RAWOPS_MOE_HAS_SHARED;
        desc.x = x; desc.topk_ids = topk_ids; desc.topk_w = topk_w;
        desc.shared_partial = sh_part; desc.shared_gate = sh_gate;
        desc.w13_nz = w13_nz[0]; desc.w13_sc = w13_sc[0];
        desc.w2_nz = w2_nz[0]; desc.w2_sc = w2_sc[0];
        desc.num_act = num_act; desc.slot_eid = slot_eid; desc.slot_cnt = slot_cnt;
        desc.slot_xsc = slot_xsc; desc.tok_map = tok_map;
        desc.a13_zz = a13_zz; desc.c13_i32 = c13_i32;
        desc.a2_zz = a2_zz; desc.a2_sc = a2_sc; desc.c2_i32 = c2_i32;
        desc.out = out;
        desc.T = 1; desc.H = H; desc.I = I;
        desc.e_lo = 128; desc.E_loc = E_loc; desc.top_k = top_k;
        desc.max_slots = max_slots; desc.max_aic = static_cast<int32_t>(info.aic_cores);
        double cpu_us = 0.0;
        double dev_us = measure_us(
            rt, stream, use_graph, 4, 24,
            [&](int) { ops.moe_w8a8(&desc, stream); },
            &cpu_us);
        std::printf("  MoE W8A8 T= 1 (0 local experts)      : dev=%7.2f us | host=%4.2f us\n",
                    dev_us, cpu_us);
    }

    rt.aclrtFree(x); rt.aclrtFree(topk_ids); rt.aclrtFree(topk_w);
    rt.aclrtFree(sh_part); rt.aclrtFree(sh_gate); rt.aclrtFree(out);
    rt.aclrtFree(num_act); rt.aclrtFree(slot_eid); rt.aclrtFree(slot_cnt);
    rt.aclrtFree(slot_xsc); rt.aclrtFree(tok_map);
    rt.aclrtFree(a13_zz); rt.aclrtFree(c13_i32); rt.aclrtFree(a2_zz);
    rt.aclrtFree(a2_sc); rt.aclrtFree(c2_i32);
    for (int s = 0; s < SLOTS; ++s) {
        rt.aclrtFree(w13_nz[s]); rt.aclrtFree(w13_sc[s]);
        rt.aclrtFree(w2_nz[s]);  rt.aclrtFree(w2_sc[s]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* lib_path = nullptr;
    const char* mode = "all";
    int32_t device = 0;
    bool use_graph = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) {
            lib_path = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (std::strcmp(argv[i], "--graph") == 0 && i + 1 < argc) {
            use_graph = (std::atoi(argv[++i]) != 0);
        }
    }
    if (!lib_path) {
        std::fprintf(stderr, "Usage: %s --lib <librawops.so> [--device 0] [--mode all|probe|gemm|moe] [--graph 1]\n", argv[0]);
        return 1;
    }

    auto t_start = std::chrono::steady_clock::now();
    AscendRT rt;
    if (!rt.init()) return 1;

    acl_check(rt.aclInit(nullptr), "aclInit");
    uint32_t dev_cnt = 0;
    acl_check(rt.aclrtGetDeviceCount(&dev_cnt), "aclrtGetDeviceCount");
    const char* soc = rt.aclrtGetSocName ? rt.aclrtGetSocName() : "unknown";
    acl_check(rt.aclrtSetDevice(device), "aclrtSetDevice");

    aclrtStream stream = nullptr;
    acl_check(rt.aclrtCreateStream(&stream), "aclrtCreateStream");

    RawOpsLib ops;
    if (!ops.load(lib_path)) return 1;

    rawops_info_t info{};
    info.struct_size = sizeof(info);
    if (ops.get_info(&info) != 0) {
        std::fprintf(stderr, "[FATAL] rawops_get_info failed\n");
        return 1;
    }

    auto t_ready = std::chrono::steady_clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t_ready - t_start).count();

    std::printf("======================================================================\n");
    std::printf("rawops ftlc/C++23 zero-PyTorch Ascend Harness (ready in %.1f ms)\n", init_ms);
    std::printf("  ACL SoC=%s | devices=%u | active_dev=%d | ACLGraph=%s\n",
                soc ? soc : "null", dev_cnt, device, rt.has_graph() ? "YES" : "NO");
    std::printf("  LIB=%s | abi=v%u | lib_soc=%s | AIC=%u AIV=%u | UB=%uKB L1=%uKB L0C=%uKB | caps=0x%x\n",
                lib_path, info.abi_version, info.soc_name,
                info.aic_cores, info.aiv_cores,
                info.ub_bytes / 1024u, info.l1_bytes / 1024u, info.l0c_bytes / 1024u,
                info.capabilities);
    std::printf("======================================================================\n");

    if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "probe") == 0) {
        run_probes(rt, ops, info, stream, use_graph);
    }
    if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "gemm") == 0) {
        run_gemm_bench(rt, ops, info, stream, use_graph);
    }
    if (std::strcmp(mode, "all") == 0 || std::strcmp(mode, "moe") == 0) {
        run_moe_bench(rt, ops, info, stream, use_graph);
    }

    rt.aclrtDestroyStream(stream);
    rt.aclrtResetDevice(device);
    rt.aclFinalize();
    return 0;
}
