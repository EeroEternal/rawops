// Unit & benchmark test for Large-T Prefill Cube W8A8 MoE (T <= 2048, max_slots <= 2048)
// Verifies bit-exact / 0-ULP parity against chunked T=64 decode path across:
//   - Qwen3.8 shape (H=2560, I=512, E_loc=64, top_k=10): T=129, 256, 512, 1024, 2048
//   - Edge cases: 0 local hits, 100% single-expert hot skew (tests MAX_SUB=8 multi-group),
//                 has_shared=0, H=4096 (MAX_SUB=4 fallback), I=1024 (8-row SwiGLU pass),
//                 I=384 (K128 Cube GMM fallback)
//   - Negative validation checks (max_slots too small, unaligned max_slots, T > 2048)
//   - Microbenchmark: 32 x T=64 chunked vs 1 x T=2048 single-call prefill!

#include "rawops/rawops_910c.h"
#include "rawops/rawops_abi.h"
#include "acl/acl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

inline uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    uint32_t r = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + r) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void* dalloc(size_t bytes) {
    void* p = nullptr;
    if (aclrtMalloc(&p, std::max<size_t>(bytes, 256), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::fprintf(stderr, "FATAL aclrtMalloc(%zu) failed\n", bytes);
        std::abort();
    }
    return p;
}

struct CaseSpec {
    const char* name;
    int32_t T;
    int32_t H;
    int32_t I;
    int32_t E_loc;
    int32_t top_k;
    int32_t has_shared;
    int32_t mode;  // 0=EP8 uniform, 1=zero local hits, 2=100% hot expert 0
};

bool run_case(const CaseSpec& cs, const rawops_info_t& info, aclrtStream stream, bool bench) {
    const int32_t T = cs.T;
    const int32_t H = cs.H;
    const int32_t I = cs.I;
    const int32_t E_loc = cs.E_loc;
    const int32_t top_k = cs.top_k;
    const int32_t e_lo = 0;

    int64_t nh = static_cast<int64_t>(T) * top_k;
    int64_t ws = std::min<int64_t>(nh, static_cast<int64_t>(E_loc) + (nh - 1) / 16);
    int32_t max_slots = static_cast<int32_t>(std::max<int64_t>(256, (ws + 7) & ~7LL));

    std::mt19937 rng(20270102u + static_cast<uint32_t>(T) * 17u + static_cast<uint32_t>(H));
    std::uniform_real_distribution<float> dist_x(-0.8f, 0.8f);
    std::uniform_int_distribution<int> dist_w(-60, 60);
    std::uniform_real_distribution<float> dist_sc(0.002f, 0.012f);

    std::vector<uint16_t> h_x(static_cast<size_t>(T) * H);
    std::vector<uint16_t> h_sh(static_cast<size_t>(T) * H);
    std::vector<uint16_t> h_sg(static_cast<size_t>(T));
    for (auto& v : h_x) v = f32_to_bf16(dist_x(rng));
    for (auto& v : h_sh) v = f32_to_bf16(dist_x(rng) * 0.5f);
    for (auto& v : h_sg) v = f32_to_bf16(0.3f + 0.4f * (dist_x(rng) + 0.8f));

    std::vector<int32_t> h_ids(static_cast<size_t>(T) * top_k);
    std::vector<float> h_tw(static_cast<size_t>(T) * top_k);
    for (int32_t t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t eid = 0;
            if (cs.mode == 0) {
                eid = static_cast<int32_t>((t * 131 + k * 53 + (rng() & 511)) % (E_loc * 8));
            } else if (cs.mode == 1) {
                eid = E_loc + (k % 16);
            } else {
                eid = (k == 0) ? 0 : (E_loc + k);
            }
            h_ids[static_cast<size_t>(t) * top_k + k] = eid;
            float w = 0.05f + 0.2f * ((k + 1) / static_cast<float>(top_k));
            h_tw[static_cast<size_t>(t) * top_k + k] = w;
            wsum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) {
            h_tw[static_cast<size_t>(t) * top_k + k] /= wsum;
        }
    }

    size_t w13_bytes = static_cast<size_t>(E_loc) * (2 * I) * H;
    size_t w2_bytes  = static_cast<size_t>(E_loc) * H * I;
    std::vector<int8_t> h_w13(w13_bytes);
    std::vector<int8_t> h_w2(w2_bytes);
    std::vector<float> h_w13_sc(static_cast<size_t>(E_loc) * (2 * I));
    std::vector<float> h_w2_sc(static_cast<size_t>(E_loc) * H);
    for (auto& v : h_w13) v = static_cast<int8_t>(dist_w(rng));
    for (auto& v : h_w2) v = static_cast<int8_t>(dist_w(rng));
    for (auto& v : h_w13_sc) v = dist_sc(rng);
    for (auto& v : h_w2_sc) v = dist_sc(rng);

    void* d_x       = dalloc(h_x.size() * 2);
    void* d_sh      = dalloc(h_sh.size() * 2);
    void* d_sg      = dalloc(h_sg.size() * 2);
    void* d_ids     = dalloc(h_ids.size() * 4);
    void* d_tw      = dalloc(h_tw.size() * 4);
    void* d_w13     = dalloc(w13_bytes);
    void* d_w13_sc  = dalloc(h_w13_sc.size() * 4);
    void* d_w2      = dalloc(w2_bytes);
    void* d_w2_sc   = dalloc(h_w2_sc.size() * 4);
    void* d_num_act = dalloc(256);
    void* d_eid     = dalloc(static_cast<size_t>(max_slots) * 2 * 4);
    void* d_cnt     = dalloc(static_cast<size_t>(max_slots) * 4);
    void* d_xsc     = dalloc(static_cast<size_t>(max_slots) * 16 * 4);
    void* d_tmap    = dalloc(static_cast<size_t>(T) * 16 * 4);
    void* d_a13     = dalloc(static_cast<size_t>(max_slots) * 16 * H);
    void* d_c13     = dalloc(static_cast<size_t>(max_slots) * 16 * (2 * I) * 4);
    void* d_a2      = dalloc(static_cast<size_t>(max_slots) * 16 * I);
    void* d_a2_sc   = dalloc(static_cast<size_t>(max_slots) * 16 * 4);
    void* d_c2      = dalloc(static_cast<size_t>(max_slots) * 16 * H * 4);
    void* d_out_ref = dalloc(h_x.size() * 2);
    void* d_out_pf  = dalloc(h_x.size() * 2);

    aclrtMemcpy(d_x, h_x.size() * 2, h_x.data(), h_x.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_sh, h_sh.size() * 2, h_sh.data(), h_sh.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_sg, h_sg.size() * 2, h_sg.data(), h_sg.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_tw, h_tw.size() * 4, h_tw.data(), h_tw.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_w13, w13_bytes, h_w13.data(), w13_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_w13_sc, h_w13_sc.size() * 4, h_w13_sc.data(), h_w13_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_w2, w2_bytes, h_w2.data(), w2_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(d_w2_sc, h_w2_sc.size() * 4, h_w2_sc.data(), h_w2_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE);

    // Reference: chunked T=64 decode path
    auto run_chunked_ref = [&]() -> int32_t {
        constexpr int32_t CH = 64;
        for (int32_t r0 = 0; r0 < T; r0 += CH) {
            int32_t cur = std::min(CH, T - r0);
            int32_t rc = rawops_910c_moe_w8a8(
                static_cast<const uint8_t*>(d_x) + static_cast<size_t>(r0) * H * 2,
                static_cast<const uint8_t*>(d_ids) + static_cast<size_t>(r0) * top_k * 4,
                static_cast<const uint8_t*>(d_tw) + static_cast<size_t>(r0) * top_k * 4,
                cs.has_shared ? (static_cast<const uint8_t*>(d_sh) + static_cast<size_t>(r0) * H * 2) : nullptr,
                cs.has_shared ? (static_cast<const uint8_t*>(d_sg) + static_cast<size_t>(r0) * 2) : nullptr,
                d_w13, d_w13_sc, d_w2, d_w2_sc,
                d_num_act, d_eid, d_cnt, d_xsc, d_tmap,
                d_a13, d_c13, d_a2, d_a2_sc, d_c2,
                static_cast<uint8_t*>(d_out_ref) + static_cast<size_t>(r0) * H * 2,
                cur, H, I, e_lo, E_loc, top_k, 256, cs.has_shared,
                static_cast<int32_t>(info.aic_cores), stream);
            if (rc != 0) return rc;
        }
        return 0;
    };

    // Single-call large-T prefill path
    auto run_pf = [&]() -> int32_t {
        return rawops_910c_moe_w8a8(
            d_x, d_ids, d_tw,
            cs.has_shared ? d_sh : nullptr,
            cs.has_shared ? d_sg : nullptr,
            d_w13, d_w13_sc, d_w2, d_w2_sc,
            d_num_act, d_eid, d_cnt, d_xsc, d_tmap,
            d_a13, d_c13, d_a2, d_a2_sc, d_c2,
            d_out_pf,
            T, H, I, e_lo, E_loc, top_k, max_slots, cs.has_shared,
            static_cast<int32_t>(info.aic_cores), stream);
    };

    int32_t rc_ref = run_chunked_ref();
    int32_t rc_pf  = run_pf();
    aclrtSynchronizeStream(stream);

    bool ok = (rc_ref == 0 && rc_pf == 0);
    float max_abs = 0.0f;
    int64_t mismatches = 0;
    if (ok) {
        std::vector<uint16_t> h_ref(h_x.size()), h_pf(h_x.size());
        aclrtMemcpy(h_ref.data(), h_ref.size() * 2, d_out_ref, h_ref.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(h_pf.data(), h_pf.size() * 2, d_out_pf, h_pf.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST);
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float a = bf16_to_f32(h_ref[i]);
            float b = bf16_to_f32(h_pf[i]);
            float d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
            if (h_ref[i] != h_pf[i]) mismatches += 1;
        }
        if (max_abs > 1e-4f || mismatches > 0) ok = false;
    }

    double ref_ms = 0.0, pf_ms = 0.0;
    if (ok && bench) {
        for (int w = 0; w < 3; ++w) { run_chunked_ref(); run_pf(); }
        aclrtSynchronizeStream(stream);

        constexpr int ITERS = 15;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) run_chunked_ref();
        aclrtSynchronizeStream(stream);
        auto t1 = std::chrono::steady_clock::now();
        ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) run_pf();
        aclrtSynchronizeStream(stream);
        auto t3 = std::chrono::steady_clock::now();
        pf_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / ITERS;
    }

    if (bench) {
        std::printf("[%-22s] T=%4d H=%4d I=%4d max_slots=%4d rc=(%d,%d) bit_diff=%lld max_abs=%.6f | chunk64=%.3fms -> pf=%.3fms (%.2fx) %s\n",
                    cs.name, T, H, I, max_slots, rc_ref, rc_pf,
                    static_cast<long long>(mismatches), max_abs,
                    ref_ms, pf_ms, (pf_ms > 0 ? ref_ms / pf_ms : 0.0),
                    ok ? "PASS" : "FAIL");
    } else {
        std::printf("[%-22s] T=%4d H=%4d I=%4d max_slots=%4d rc=(%d,%d) bit_diff=%lld max_abs=%.6f %s\n",
                    cs.name, T, H, I, max_slots, rc_ref, rc_pf,
                    static_cast<long long>(mismatches), max_abs,
                    ok ? "PASS" : "FAIL");
    }

    aclrtFree(d_x); aclrtFree(d_sh); aclrtFree(d_sg); aclrtFree(d_ids); aclrtFree(d_tw);
    aclrtFree(d_w13); aclrtFree(d_w13_sc); aclrtFree(d_w2); aclrtFree(d_w2_sc);
    aclrtFree(d_num_act); aclrtFree(d_eid); aclrtFree(d_cnt); aclrtFree(d_xsc); aclrtFree(d_tmap);
    aclrtFree(d_a13); aclrtFree(d_c13); aclrtFree(d_a2); aclrtFree(d_a2_sc); aclrtFree(d_c2);
    aclrtFree(d_out_ref); aclrtFree(d_out_pf);
    return ok;
}

}  // namespace

int main() {
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    rawops_info_t info{};
    info.struct_size = sizeof(info);
    if (rawops_get_info(&info) != 0) {
        std::fprintf(stderr, "rawops_get_info failed\n");
        return 1;
    }
    std::printf("rawops_get_info: soc=%s aic=%u aiv=%u caps=0x%x (prefill_cap=%d)\n",
                info.soc_name, info.aic_cores, info.aiv_cores, info.capabilities,
                (info.capabilities & RAWOPS_CAP_MOE_W8A8_PREFILL) ? 1 : 0);
    if ((info.capabilities & RAWOPS_CAP_MOE_W8A8_PREFILL) == 0u) {
        std::fprintf(stderr, "FAIL: RAWOPS_CAP_MOE_W8A8_PREFILL not advertised\n");
        return 1;
    }

    // Negative validation checks
    {
        char dummy[64];
        int32_t rc1 = rawops_910c_moe_w8a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            2049, 2560, 512, 0, 64, 10, 1408, 1, 0, stream);
        int32_t rc2 = rawops_910c_moe_w8a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            512, 2560, 512, 0, 64, 10, 256, 1, 0, stream);  // max_slots < worst_slots (383)
        int32_t rc3 = rawops_910c_moe_w8a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            512, 2560, 512, 0, 64, 10, 404, 1, 0, stream);  // max_slots % 8 != 0
        if (rc1 != -1 || rc2 != -1 || rc3 != -1) {
            std::fprintf(stderr, "FAIL negative checks rc=(%d,%d,%d)\n", rc1, rc2, rc3);
            return 1;
        }
        std::printf("[negative_checks       ] rc=(%d,%d,%d) PASS\n", rc1, rc2, rc3);
    }

    bool all_ok = true;
    all_ok &= run_case({"qwen38_T129_edge",   129, 2560, 512, 64, 10, 1, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T512_ep8",    512, 2560, 512, 64, 10, 1, 0}, info, stream, true);
    all_ok &= run_case({"qwen38_T1024_ep8",  1024, 2560, 512, 64, 10, 1, 0}, info, stream, true);
    all_ok &= run_case({"qwen38_T2048_ep8",  2048, 2560, 512, 64, 10, 1, 0}, info, stream, true);
    all_ok &= run_case({"qwen38_T512_0hits",  512, 2560, 512, 64, 10, 1, 1}, info, stream, false);
    all_ok &= run_case({"qwen38_T512_nosh",   512, 2560, 512, 64, 10, 0, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T1024_hot0", 1024, 2560, 512, 64, 10, 1, 2}, info, stream, false);
    all_ok &= run_case({"wide_H4096_I1024",   256, 4096, 1024, 32, 8, 1, 0}, info, stream, false);
    all_ok &= run_case({"k128_I384_T256",     256, 2560, 384, 32, 8, 1, 0}, info, stream, false);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    std::printf("=== ALL LARGE-T MOE PREFILL TESTS %s ===\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
