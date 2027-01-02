// Unit & benchmark test for Large-T Prefill Cube W8A8 MoE (T <= 2048, max_slots <= 2048)
// Verifies bit-exact / 0-ULP parity against chunked T=64 decode path across:
//   - Qwen3.8 shape (H=2560, I=512, E_loc=64, top_k=10): T=128 (hits=1280 > 1024), 129, 512, 1024, 2048
//   - Edge cases: 0 local hits, 100% single-expert hot skew, 100% local hit rate across all 64 experts,
//                 has_shared=0, H=4096/I=1024 (MAX_SUB=4 + 8-row SwiGLU), I=384 (K128 Cube GMM)
//   - Alternating routing on REUSED scratch with max_slots=264 (8 mod 16) spanning > 16 groups
//     (verifies DCCI cacheline invalidation across misaligned 32B/64B boundaries in BOTH decode & prefill!)
//   - Strict ACL error checks + non-finite & non-zero output guards + negative validation checks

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

#define ACL_CHECK(expr)                                                               \
    do {                                                                              \
        aclError _e = (expr);                                                         \
        if (_e != ACL_SUCCESS) {                                                      \
            std::fprintf(stderr, "FATAL %s failed with aclError=%d\n", #expr, _e);    \
            std::abort();                                                             \
        }                                                                             \
    } while (0)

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
    ACL_CHECK(aclrtMalloc(&p, std::max<size_t>(bytes, 256), ACL_MEM_MALLOC_HUGE_FIRST));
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
    int32_t mode;       // 0=EP8 uniform, 1=0 local hits, 2=100% hot expert 0, 3=100% local uniform
    int32_t force_ms;   // 0=auto, else explicit max_slots (e.g. 264)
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
    int32_t max_slots = (cs.force_ms > 0)
        ? cs.force_ms
        : static_cast<int32_t>(std::max<int64_t>(256, (ws + 7) & ~7LL));
    int32_t ref_ms = (cs.force_ms > 0) ? cs.force_ms : 256;

    std::mt19937 rng(20270102u + static_cast<uint32_t>(T) * 17u + static_cast<uint32_t>(H) +
                     static_cast<uint32_t>(cs.mode) * 101u);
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
            } else if (cs.mode == 2) {
                eid = (k == 0) ? 0 : (E_loc + k);
            } else {
                // 100% local uniform hits across all E_loc experts
                eid = (t * top_k + k) % E_loc;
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

    ACL_CHECK(aclrtMemcpy(d_x, h_x.size() * 2, h_x.data(), h_x.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sh, h_sh.size() * 2, h_sh.data(), h_sh.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sg, h_sg.size() * 2, h_sg.data(), h_sg.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_tw, h_tw.size() * 4, h_tw.data(), h_tw.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13, w13_bytes, h_w13.data(), w13_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13_sc, h_w13_sc.size() * 4, h_w13_sc.data(), h_w13_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2, w2_bytes, h_w2.data(), w2_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2_sc, h_w2_sc.size() * 4, h_w2_sc.data(), h_w2_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));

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
                cur, H, I, e_lo, E_loc, top_k, ref_ms, cs.has_shared,
                static_cast<int32_t>(info.aic_cores), stream);
            if (rc != 0) return rc;
        }
        return 0;
    };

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
    ACL_CHECK(aclrtSynchronizeStream(stream));

    bool ok = (rc_ref == 0 && rc_pf == 0);
    float max_abs = 0.0f;
    float max_mag = 0.0f;
    int64_t mismatches = 0;
    int64_t non_finite = 0;
    if (ok) {
        std::vector<uint16_t> h_ref(h_x.size()), h_pf(h_x.size());
        ACL_CHECK(aclrtMemcpy(h_ref.data(), h_ref.size() * 2, d_out_ref, h_ref.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(h_pf.data(), h_pf.size() * 2, d_out_pf, h_pf.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float a = bf16_to_f32(h_ref[i]);
            float b = bf16_to_f32(h_pf[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) {
                non_finite += 1;
                continue;
            }
            if (std::fabs(b) > max_mag) max_mag = std::fabs(b);
            float d = std::fabs(a - b);
            if (d > max_abs) max_abs = d;
            if (h_ref[i] != h_pf[i]) mismatches += 1;
        }
        bool expect_nonzero = (cs.has_shared != 0 || cs.mode != 1);
        if (non_finite > 0 || max_abs > 1e-4f || mismatches > 0 || (expect_nonzero && max_mag < 1e-5f)) {
            ok = false;
        }
    }

    double ref_ms_t = 0.0, pf_ms_t = 0.0;
    if (ok && bench) {
        for (int w = 0; w < 3; ++w) {
            if (run_chunked_ref() != 0 || run_pf() != 0) { ok = false; break; }
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
        constexpr int ITERS = 15;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) run_chunked_ref();
        ACL_CHECK(aclrtSynchronizeStream(stream));
        auto t1 = std::chrono::steady_clock::now();
        ref_ms_t = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;

        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) run_pf();
        ACL_CHECK(aclrtSynchronizeStream(stream));
        auto t3 = std::chrono::steady_clock::now();
        pf_ms_t = std::chrono::duration<double, std::milli>(t3 - t2).count() / ITERS;
    }

    if (bench) {
        std::printf("[%-24s] T=%4d H=%4d I=%4d ms=%4d rc=(%d,%d) diff=%lld nf=%lld mag=%.2f | ch64=%.3fms -> pf=%.3fms (%.2fx) %s\n",
                    cs.name, T, H, I, max_slots, rc_ref, rc_pf,
                    static_cast<long long>(mismatches), static_cast<long long>(non_finite), max_mag,
                    ref_ms_t, pf_ms_t, (pf_ms_t > 0 ? ref_ms_t / pf_ms_t : 0.0),
                    ok ? "PASS" : "FAIL");
    } else {
        std::printf("[%-24s] T=%4d H=%4d I=%4d ms=%4d rc=(%d,%d) diff=%lld nf=%lld mag=%.2f %s\n",
                    cs.name, T, H, I, max_slots, rc_ref, rc_pf,
                    static_cast<long long>(mismatches), static_cast<long long>(non_finite), max_mag,
                    ok ? "PASS" : "FAIL");
    }

    aclrtFree(d_x); aclrtFree(d_sh); aclrtFree(d_sg); aclrtFree(d_ids); aclrtFree(d_tw);
    aclrtFree(d_w13); aclrtFree(d_w13_sc); aclrtFree(d_w2); aclrtFree(d_w2_sc);
    aclrtFree(d_num_act); aclrtFree(d_eid); aclrtFree(d_cnt); aclrtFree(d_xsc); aclrtFree(d_tmap);
    aclrtFree(d_a13); aclrtFree(d_c13); aclrtFree(d_a2); aclrtFree(d_a2_sc); aclrtFree(d_c2);
    aclrtFree(d_out_ref); aclrtFree(d_out_pf);
    return ok;
}

// Alternating routing regression on REUSED scratch with max_slots=264 (8 mod 16) spanning > 16 groups
// Tests BOTH decode (T=64) and prefill (T=192) DCCI cacheline invalidation across 32B/64B boundaries!
bool run_reused_scratch_264_regression(const rawops_info_t& info, aclrtStream stream) {
    constexpr int32_t T = 192, H = 2560, I = 512, E_loc = 64, top_k = 10, MS = 264;
    std::mt19937 rng(991122u);
    std::uniform_real_distribution<float> dist_x(-0.7f, 0.7f);
    std::uniform_int_distribution<int> dist_w(-50, 50);
    std::uniform_real_distribution<float> dist_sc(0.003f, 0.01f);

    std::vector<uint16_t> h_x(T * H), h_sh(T * H), h_sg(T);
    for (auto& v : h_x) v = f32_to_bf16(dist_x(rng));
    for (auto& v : h_sh) v = f32_to_bf16(dist_x(rng) * 0.4f);
    for (auto& v : h_sg) v = f32_to_bf16(0.5f);

    std::vector<int8_t> h_w13(static_cast<size_t>(E_loc) * 2 * I * H);
    std::vector<int8_t> h_w2(static_cast<size_t>(E_loc) * H * I);
    std::vector<float> h_w13_sc(E_loc * 2 * I), h_w2_sc(E_loc * H);
    for (auto& v : h_w13) v = static_cast<int8_t>(dist_w(rng));
    for (auto& v : h_w2) v = static_cast<int8_t>(dist_w(rng));
    for (auto& v : h_w13_sc) v = dist_sc(rng);
    for (auto& v : h_w2_sc) v = dist_sc(rng);

    // Two completely disjoint routing patterns A (experts 0..31) & B (experts 32..63), > 32 groups each!
    std::vector<int32_t> idsA(T * top_k), idsB(T * top_k);
    std::vector<float> h_tw(T * top_k, 1.0f / top_k);
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t k = 0; k < top_k; ++k) {
            idsA[t * top_k + k] = (t * top_k + k) % 32;
            idsB[t * top_k + k] = 32 + ((t * top_k + k) % 32);
        }
    }

    void* d_x       = dalloc(h_x.size() * 2);
    void* d_sh      = dalloc(h_sh.size() * 2);
    void* d_sg      = dalloc(h_sg.size() * 2);
    void* d_idsA    = dalloc(idsA.size() * 4);
    void* d_idsB    = dalloc(idsB.size() * 4);
    void* d_tw      = dalloc(h_tw.size() * 4);
    void* d_w13     = dalloc(h_w13.size());
    void* d_w13_sc  = dalloc(h_w13_sc.size() * 4);
    void* d_w2      = dalloc(h_w2.size());
    void* d_w2_sc   = dalloc(h_w2_sc.size() * 4);
    void* d_num_act = dalloc(256);
    void* d_eid     = dalloc(MS * 2 * 4);
    void* d_cnt     = dalloc(MS * 4);
    void* d_xsc     = dalloc(MS * 16 * 4);
    void* d_tmap    = dalloc(T * 16 * 4);
    void* d_a13     = dalloc(static_cast<size_t>(MS) * 16 * H);
    void* d_c13     = dalloc(static_cast<size_t>(MS) * 16 * (2 * I) * 4);
    void* d_a2      = dalloc(static_cast<size_t>(MS) * 16 * I);
    void* d_a2_sc   = dalloc(MS * 16 * 4);
    void* d_c2      = dalloc(static_cast<size_t>(MS) * 16 * H * 4);
    void* d_out_pf  = dalloc(h_x.size() * 2);
    void* d_out_ref = dalloc(h_x.size() * 2);

    ACL_CHECK(aclrtMemcpy(d_x, h_x.size() * 2, h_x.data(), h_x.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sh, h_sh.size() * 2, h_sh.data(), h_sh.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sg, h_sg.size() * 2, h_sg.data(), h_sg.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_idsA, idsA.size() * 4, idsA.data(), idsA.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_idsB, idsB.size() * 4, idsB.data(), idsB.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_tw, h_tw.size() * 4, h_tw.data(), h_tw.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13, h_w13.size(), h_w13.data(), h_w13.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13_sc, h_w13_sc.size() * 4, h_w13_sc.data(), h_w13_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2, h_w2.size(), h_w2.data(), h_w2.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2_sc, h_w2_sc.size() * 4, h_w2_sc.data(), h_w2_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));

    auto run_pf = [&](void* d_ids) {
        return rawops_910c_moe_w8a8(
            d_x, d_ids, d_tw, d_sh, d_sg, d_w13, d_w13_sc, d_w2, d_w2_sc,
            d_num_act, d_eid, d_cnt, d_xsc, d_tmap, d_a13, d_c13, d_a2, d_a2_sc, d_c2,
            d_out_pf, T, H, I, 0, E_loc, top_k, MS, 1, static_cast<int32_t>(info.aic_cores), stream);
    };
    auto run_ref = [&](void* d_ids) {
        for (int32_t r0 = 0; r0 < T; r0 += 64) {
            int32_t rc = rawops_910c_moe_w8a8(
                static_cast<uint8_t*>(d_x) + static_cast<size_t>(r0) * H * 2,
                static_cast<uint8_t*>(d_ids) + static_cast<size_t>(r0) * top_k * 4,
                static_cast<uint8_t*>(d_tw) + static_cast<size_t>(r0) * top_k * 4,
                static_cast<uint8_t*>(d_sh) + static_cast<size_t>(r0) * H * 2,
                static_cast<uint8_t*>(d_sg) + static_cast<size_t>(r0) * 2,
                d_w13, d_w13_sc, d_w2, d_w2_sc,
                d_num_act, d_eid, d_cnt, d_xsc, d_tmap, d_a13, d_c13, d_a2, d_a2_sc, d_c2,
                static_cast<uint8_t*>(d_out_ref) + static_cast<size_t>(r0) * H * 2,
                64, H, I, 0, E_loc, top_k, MS, 1, static_cast<int32_t>(info.aic_cores), stream);
            if (rc != 0) return rc;
        }
        return 0;
    };

    bool ok = true;
    int64_t total_diff = 0;
    for (int step = 0; step < 6; ++step) {
        void* ids = (step & 1) ? d_idsB : d_idsA;
        if (run_pf(ids) != 0 || run_ref(ids) != 0) { ok = false; break; }
        ACL_CHECK(aclrtSynchronizeStream(stream));
        std::vector<uint16_t> hp(h_x.size()), hr(h_x.size());
        ACL_CHECK(aclrtMemcpy(hp.data(), hp.size() * 2, d_out_pf, hp.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        ACL_CHECK(aclrtMemcpy(hr.data(), hr.size() * 2, d_out_ref, hr.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        float mag = 0.0f;
        for (size_t i = 0; i < hp.size(); ++i) {
            float v = bf16_to_f32(hp[i]);
            if (!std::isfinite(v)) { ok = false; break; }
            mag = std::max(mag, std::fabs(v));
            if (hp[i] != hr[i]) total_diff += 1;
        }
        if (mag < 1e-5f || total_diff > 0) ok = false;
    }
    std::printf("[reused_scratch_ms264_alt] T=%4d ms=%4d 6x_alt_A_B diff=%lld %s\n",
                T, MS, static_cast<long long>(total_diff), ok ? "PASS" : "FAIL");

    aclrtFree(d_x); aclrtFree(d_sh); aclrtFree(d_sg); aclrtFree(d_idsA); aclrtFree(d_idsB); aclrtFree(d_tw);
    aclrtFree(d_w13); aclrtFree(d_w13_sc); aclrtFree(d_w2); aclrtFree(d_w2_sc);
    aclrtFree(d_num_act); aclrtFree(d_eid); aclrtFree(d_cnt); aclrtFree(d_xsc); aclrtFree(d_tmap);
    aclrtFree(d_a13); aclrtFree(d_c13); aclrtFree(d_a2); aclrtFree(d_a2_sc); aclrtFree(d_c2);
    aclrtFree(d_out_pf); aclrtFree(d_out_ref);
    return ok;
}

}  // namespace

int main() {
    ACL_CHECK(aclInit(nullptr));
    ACL_CHECK(aclrtSetDevice(0));
    aclrtStream stream = nullptr;
    ACL_CHECK(aclrtCreateStream(&stream));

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

    // Negative validation checks (both prefill & decode paths)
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
            512, 2560, 512, 0, 64, 10, 404, 1, 0, stream);  // prefill max_slots % 8 != 0
        int32_t rc4 = rawops_910c_moe_w8a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            16, 2560, 512, 0, 64, 10, 260, 1, 0, stream);   // decode max_slots % 8 != 0
        if (rc1 != -1 || rc2 != -1 || rc3 != -1 || rc4 != -1) {
            std::fprintf(stderr, "FAIL negative checks rc=(%d,%d,%d,%d)\n", rc1, rc2, rc3, rc4);
            return 1;
        }
        std::printf("[negative_checks         ] rc=(%d,%d,%d,%d) PASS\n", rc1, rc2, rc3, rc4);
    }

    bool all_ok = true;
    all_ok &= run_case({"qwen38_T128_hits1280",  128, 2560, 512, 64, 10, 1, 0, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T129_edge",      129, 2560, 512, 64, 10, 1, 0, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T512_ep8",       512, 2560, 512, 64, 10, 1, 0, 0}, info, stream, true);
    all_ok &= run_case({"qwen38_T1024_ep8",     1024, 2560, 512, 64, 10, 1, 0, 0}, info, stream, true);
    all_ok &= run_case({"qwen38_T2048_ep8",     2048, 2560, 512, 64, 10, 1, 0, 0}, info, stream, true);
    all_ok &= run_case({"qwen38_T512_0hits",     512, 2560, 512, 64, 10, 1, 1, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T512_nosh",      512, 2560, 512, 64, 10, 0, 0, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T1024_hot0",    1024, 2560, 512, 64, 10, 1, 2, 0}, info, stream, false);
    all_ok &= run_case({"qwen38_T512_100pctloc", 512, 2560, 512, 64, 10, 1, 3, 0}, info, stream, false);
    all_ok &= run_case({"wide_H4096_I1024",      256, 4096, 1024, 32, 8, 1, 0, 0}, info, stream, false);
    all_ok &= run_case({"k128_I384_T256",        256, 2560, 384, 32, 8, 1, 0, 0}, info, stream, false);
    all_ok &= run_reused_scratch_264_regression(info, stream);

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    std::printf("=== ALL LARGE-T MOE PREFILL TESTS %s ===\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
