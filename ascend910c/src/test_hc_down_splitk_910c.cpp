// Ascend 910C regression & L2-cold benchmark for rawops_910c_hc_down_act_bf16(_ex):
//   1. ABI v4 workspace query, strict/fallback ws_bytes validation, and stream scratch lifecycle
//   2. Element-wise low_out & inj_out parity across N={64,128,192,256,288,384}, M={1,8,16,32,48}
//   3. Dual-stream concurrent stress test (ws=nullptr, distinct inputs & shapes, 200 iters)
//   4. Full-chain (Cube + AIV) L2-cold latency sweep: split=2 vs dynamic Split-K, nz_t vs nz_nt

#include "rawops/rawops_910c.h"
#include "rawops/rawops_abi.h"
#include "acl/acl.h"

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline int32_t bf16_ulp_diff(uint16_t a, uint16_t b) {
    if (a == b) return 0;
    auto to_ord = [](uint16_t h) -> int32_t {
        if (h & 0x8000u) return -static_cast<int32_t>(h & 0x7FFFu);
        return static_cast<int32_t>(h);
    };
    int32_t d = to_ord(a) - to_ord(b);
    return d < 0 ? -d : d;
}

// Pack row-major B[N, K] into FRACTAL_NZ trans_b=1: [K/16, N/16, 16(n), 16(k)]
std::vector<uint16_t> pack_b_nz_t(const std::vector<uint16_t>& b_nk, int32_t N, int32_t K) {
    std::vector<uint16_t> nz(static_cast<size_t>(N) * K);
    int32_t n_blks = N / 16;
    int32_t k_blks = K / 16;
    for (int32_t kb = 0; kb < k_blks; ++kb) {
        for (int32_t nb = 0; nb < n_blks; ++nb) {
            uint16_t* dst = &nz[(static_cast<size_t>(kb) * n_blks + nb) * 256];
            for (int32_t r = 0; r < 16; ++r) {
                const uint16_t* src = &b_nk[static_cast<size_t>(nb * 16 + r) * K + kb * 16];
                std::memcpy(dst + r * 16, src, 16 * sizeof(uint16_t));
            }
        }
    }
    return nz;
}

// Pack row-major B[N, K] (logical B^T = [K, N]) into FRACTAL_NZ trans_b=0: [N/16, K/16, 16(k), 16(n)]
std::vector<uint16_t> pack_b_nz_nt(const std::vector<uint16_t>& b_nk, int32_t N, int32_t K) {
    std::vector<uint16_t> nz(static_cast<size_t>(N) * K);
    int32_t n_blks = N / 16;
    int32_t k_blks = K / 16;
    for (int32_t nb = 0; nb < n_blks; ++nb) {
        for (int32_t kb = 0; kb < k_blks; ++kb) {
            uint16_t* dst = &nz[(static_cast<size_t>(nb) * k_blks + kb) * 256];
            for (int32_t kr = 0; kr < 16; ++kr) {
                for (int32_t nc = 0; nc < 16; ++nc) {
                    dst[kr * 16 + nc] = b_nk[static_cast<size_t>(nb * 16 + nc) * K + kb * 16 + kr];
                }
            }
        }
    }
    return nz;
}

void fill_bf16_pattern(std::vector<uint16_t>& buf, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (auto& v : buf) {
        s = s * 1664525u + 1013904223u;
        float r = (static_cast<float>((s >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        v = f32_to_bf16_rne(r * scale);
    }
}

void cpu_ref_hc_down(
    const std::vector<uint16_t>& a,
    const std::vector<uint16_t>& b_nk,
    std::vector<uint16_t>& low_ref,
    std::vector<uint16_t>& inj_ref,
    int32_t M, int32_t N, int32_t K, int32_t hc_low)
{
    low_ref.resize(static_cast<size_t>(M) * hc_low);
    inj_ref.resize(static_cast<size_t>(M) * 4);
    for (int32_t m = 0; m < M; ++m) {
        for (int32_t n = 0; n < hc_low + 4 && n < N; ++n) {
            double acc = 0.0;
            for (int32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(bf16_to_f32(a[static_cast<size_t>(m) * K + k])) *
                       static_cast<double>(bf16_to_f32(b_nk[static_cast<size_t>(n) * K + k]));
            }
            float y = bf16_to_f32(f32_to_bf16_rne(static_cast<float>(acc))) * 0.25f;
            float sig = 1.0f / (1.0f + std::exp(-y));
            if (n < hc_low) {
                low_ref[static_cast<size_t>(m) * hc_low + n] = f32_to_bf16_rne(y * sig);
            } else {
                inj_ref[static_cast<size_t>(m) * 4 + (n - hc_low)] = f32_to_bf16_rne(2.0f * sig);
            }
        }
    }
}

struct DiffStats {
    float max_abs = 0.0f;
    int32_t max_ulp = 0;
    int32_t mismatches = 0;
};

DiffStats compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    DiffStats st{};
    for (size_t i = 0; i < got.size(); ++i) {
        float d = std::fabs(bf16_to_f32(got[i]) - bf16_to_f32(ref[i]));
        if (d > st.max_abs) st.max_abs = d;
        int32_t u = bf16_ulp_diff(got[i], ref[i]);
        if (u > st.max_ulp) st.max_ulp = u;
        if (got[i] != ref[i]) st.mismatches++;
    }
    return st;
}

#define CHECK_ACL(expr) do { \
    aclError _e = (expr); \
    if (_e != ACL_SUCCESS) { \
        std::fprintf(stderr, "ACL error %d at %s:%d (%s)\n", (int)_e, __FILE__, __LINE__, #expr); \
        std::exit(1); \
    } \
} while (0)

}  // namespace

int main() {
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));
    aclrtStream s0 = nullptr, s1 = nullptr;
    CHECK_ACL(aclrtCreateStream(&s0));
    CHECK_ACL(aclrtCreateStream(&s1));

    int32_t abi = rawops_910c_abi_version();
    std::printf("ABI version = %d\n", abi);
    if (abi != RAWOPS_910C_ABI_VERSION) {
        std::fprintf(stderr, "FAIL: unexpected ABI version %d\n", abi);
        return 1;
    }

    // ------------------------------------------------------------------------
    // [1] Workspace query & explicit ws_bytes contract checks
    // ------------------------------------------------------------------------
    std::printf("\n=== [1] Workspace Query & Contract Checks ===\n");
    const int32_t test_Ns[] = {64, 128, 192, 256, 288, 384};
    for (int32_t N : test_Ns) {
        size_t ws_s2 = rawops_910c_hc_down_act_workspace_bytes(32, N, 10240, 24, RAWOPS_910C_HC_DOWN_FLAG_NONE);
        size_t ws_dy = rawops_910c_hc_down_act_workspace_bytes(32, N, 10240, 24, RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT);
        size_t min_s2 = 2ull * 32 * N * 4;
        std::printf("  N=%3d: split2_ws=%zu B, dyn_ws=%zu B (eff_splits=%zu)\n",
                    N, ws_s2, ws_dy, static_cast<size_t>(ws_dy / (static_cast<size_t>(32) * N * 4)));
        if (ws_s2 < min_s2 || ws_dy < ws_s2) {
            std::fprintf(stderr, "FAIL: bad workspace sizes for N=%d\n", N);
            return 1;
        }
    }

    // Test strict ws_bytes rejection (-2) and split=2 fallback on N=288 (dyn needs 4x, s2 needs 2x)
    {
        int32_t M = 16, N = 288, K = 1024, hc_low = 256;
        void *dA = nullptr, *dB = nullptr, *dLow = nullptr, *dInj = nullptr, *dWs = nullptr;
        size_t s2_bytes = 2ull * M * N * 4;
        CHECK_ACL(aclrtMalloc(&dA, static_cast<size_t>(M) * K * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dB, static_cast<size_t>(N) * K * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dLow, static_cast<size_t>(M) * hc_low * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dInj, static_cast<size_t>(M) * 4 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dWs, s2_bytes, ACL_MEM_MALLOC_HUGE_FIRST));

        int32_t rc_strict = rawops_910c_hc_down_act_bf16_ex(
            dA, dB, dLow, dInj, dWs, s2_bytes, M, N, K, hc_low, 24,
            RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT | RAWOPS_910C_HC_DOWN_FLAG_STRICT_WS, s0);
        int32_t rc_tiny = rawops_910c_hc_down_act_bf16_ex(
            dA, dB, dLow, dInj, dWs, s2_bytes - 4, M, N, K, hc_low, 24,
            RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, s0);
        int32_t rc_fb = rawops_910c_hc_down_act_bf16_ex(
            dA, dB, dLow, dInj, dWs, s2_bytes, M, N, K, hc_low, 24,
            RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, s0);
        size_t ws_bad_flag = rawops_910c_hc_down_act_workspace_bytes(M, N, K, 24, 1u << 16);
        int32_t rc_bad_flag = rawops_910c_hc_down_act_bf16_ex(
            dA, dB, dLow, dInj, dWs, s2_bytes, M, N, K, hc_low, 24, 1u << 16, s0);
        CHECK_ACL(aclrtSynchronizeStream(s0));
        std::printf("  ws_bytes/flags contract: strict_under=%d (-2), tiny=%d (-2), fallback=%d (0), "
                    "unknown_flag_ws=%zu (0), unknown_flag_rc=%d (-1)\n",
                    rc_strict, rc_tiny, rc_fb, ws_bad_flag, rc_bad_flag);
        if (rc_strict != -2 || rc_tiny != -2 || rc_fb != 0 || ws_bad_flag != 0 || rc_bad_flag != -1) {
            std::fprintf(stderr, "FAIL: ws_bytes/flags contract mismatch!\n");
            return 1;
        }
        aclrtFree(dA); aclrtFree(dB); aclrtFree(dLow); aclrtFree(dInj); aclrtFree(dWs);
    }

    // ------------------------------------------------------------------------
    // [2] Element-wise Accuracy Verification (low_out + inj_out) across shapes
    // ------------------------------------------------------------------------
    std::printf("\n=== [2] Element-wise Accuracy (low_out & inj_out) ===\n");
    struct ShapeCase { int32_t M, N, K, hc_low; };
    const ShapeCase cases[] = {
        {1,  64,  2048,  48},
        {8,  128, 4096,  112},
        {16, 192, 4096,  176},
        {16, 256, 4096,  240},
        {1,  288, 10240, 256},
        {16, 288, 10240, 256},
        {32, 288, 10240, 256},
        {48, 288, 10240, 256},
        {32, 384, 4096,  368},
    };
    for (const auto& c : cases) {
        std::vector<uint16_t> hA(static_cast<size_t>(c.M) * c.K);
        std::vector<uint16_t> hB(static_cast<size_t>(c.N) * c.K);
        fill_bf16_pattern(hA, 1337u + c.N, 0.5f);
        fill_bf16_pattern(hB, 7331u + c.M, 0.1f / std::sqrt(static_cast<float>(c.K) / 1024.0f));
        auto hB_t  = pack_b_nz_t(hB, c.N, c.K);
        auto hB_nt = pack_b_nz_nt(hB, c.N, c.K);

        std::vector<uint16_t> low_cpu, inj_cpu;
        cpu_ref_hc_down(hA, hB, low_cpu, inj_cpu, c.M, c.N, c.K, c.hc_low);

        void *dA = nullptr, *dBt = nullptr, *dBnt = nullptr, *dLow = nullptr, *dInj = nullptr;
        CHECK_ACL(aclrtMalloc(&dA, hA.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dBt, hB_t.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dBnt, hB_nt.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dLow, low_cpu.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dInj, inj_cpu.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dA, hA.size() * 2, hA.data(), hA.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dBt, hB_t.size() * 2, hB_t.data(), hB_t.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dBnt, hB_nt.size() * 2, hB_nt.data(), hB_nt.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));

        auto run_variant = [&](bool b_nt, uint32_t flags, std::vector<uint16_t>& lo, std::vector<uint16_t>& in) {
            lo.assign(low_cpu.size(), 0);
            in.assign(inj_cpu.size(), 0);
            int32_t rc = (flags == 0xFFFFFFFFu)
                ? rawops_910c_hc_down_act_bf16(dA, dBt, dLow, dInj, nullptr, c.M, c.N, c.K, c.hc_low, 24, s0)
                : rawops_910c_hc_down_act_bf16_ex(dA, b_nt ? dBnt : dBt, dLow, dInj, nullptr, 0, c.M, c.N, c.K, c.hc_low, 24, flags, s0);
            if (rc != 0) {
                std::fprintf(stderr, "FAIL: launch rc=%d for M=%d N=%d K=%d flags=0x%x\n", rc, c.M, c.N, c.K, flags);
                std::exit(1);
            }
            CHECK_ACL(aclrtSynchronizeStream(s0));
            CHECK_ACL(aclrtMemcpy(lo.data(), lo.size() * 2, dLow, lo.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(in.data(), in.size() * 2, dInj, in.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        };

        std::vector<uint16_t> lo_v3, in_v3, lo_nt2, in_nt2, lo_dt, in_dt, lo_dnt, in_dnt;
        run_variant(false, 0xFFFFFFFFu, lo_v3, in_v3);
        run_variant(true,  RAWOPS_910C_HC_DOWN_FLAG_B_NT, lo_nt2, in_nt2);
        run_variant(false, RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, lo_dt, in_dt);
        run_variant(true,  RAWOPS_910C_HC_DOWN_FLAG_B_NT | RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, lo_dnt, in_dnt);

        auto d_v3_cpu_lo = compare_bf16(lo_v3, low_cpu);
        auto d_nt2_v3_lo = compare_bf16(lo_nt2, lo_v3);
        auto d_nt2_v3_in = compare_bf16(in_nt2, in_v3);
        auto d_dt_v3_lo  = compare_bf16(lo_dt, lo_v3);
        auto d_dt_v3_in  = compare_bf16(in_dt, in_v3);
        auto d_dnt_dt_lo = compare_bf16(lo_dnt, lo_dt);
        auto d_dnt_dt_in = compare_bf16(in_dnt, in_dt);
        auto d_dnt_v3_lo = compare_bf16(lo_dnt, lo_v3);
        auto d_dnt_v3_in = compare_bf16(in_dnt, in_v3);

        std::printf("  M=%2d N=%3d K=%5d | v3_vs_cpu(lo max=%.4f) | nt2_vs_v3(lo=%d in=%d diff) | "
                    "dynT_vs_v3(lo ulp=%d abs=%.4f, in ulp=%d) | dynNT_vs_v3(lo ulp=%d abs=%.4f, in ulp=%d) | dynNT_vs_dynT(lo=%d in=%d)\n",
                    c.M, c.N, c.K, d_v3_cpu_lo.max_abs,
                    d_nt2_v3_lo.mismatches, d_nt2_v3_in.mismatches,
                    d_dt_v3_lo.max_ulp, d_dt_v3_lo.max_abs, d_dt_v3_in.max_ulp,
                    d_dnt_v3_lo.max_ulp, d_dnt_v3_lo.max_abs, d_dnt_v3_in.max_ulp,
                    d_dnt_dt_lo.mismatches, d_dnt_dt_in.mismatches);

        if (d_nt2_v3_lo.mismatches != 0 || d_nt2_v3_in.mismatches != 0) {
            std::fprintf(stderr, "FAIL: split=2 B_NT not 0-ULP bit-exact vs v3!\n");
            return 1;
        }
        if (d_dnt_dt_lo.mismatches != 0 || d_dnt_dt_in.mismatches != 0) {
            std::fprintf(stderr, "FAIL: dyn B_NT not 0-ULP bit-exact vs dyn B_T (lo=%d, in=%d)!\n",
                         d_dnt_dt_lo.mismatches, d_dnt_dt_in.mismatches);
            return 1;
        }
        if (d_dnt_v3_lo.max_abs > 0.05f || d_dnt_v3_in.max_abs > 0.05f || d_v3_cpu_lo.max_abs > 0.05f) {
            std::fprintf(stderr, "FAIL: accuracy exceeded threshold!\n");
            return 1;
        }
        aclrtFree(dA); aclrtFree(dBt); aclrtFree(dBnt); aclrtFree(dLow); aclrtFree(dInj);
    }

    // ------------------------------------------------------------------------
    // [3] Dual-Stream Concurrent Stress Test (ws=nullptr, distinct inputs & shapes)
    // ------------------------------------------------------------------------
    std::printf("\n=== [3] Dual-Stream Concurrent Stress Test (ws=nullptr, 200 iters) ===\n");
    {
        const int32_t Ma = 32, Na = 288, Ka = 10240, hca = 256;
        const int32_t Mb = 16, Nb = 256, Kb = 10240, hcb = 240;
        std::vector<uint16_t> hAa(Ma * Ka), hBa(Na * Ka), hAb(Mb * Kb), hBb(Nb * Kb);
        fill_bf16_pattern(hAa, 1111u, 0.5f);
        fill_bf16_pattern(hBa, 2222u, 0.03f);
        fill_bf16_pattern(hAb, 9999u, -0.6f);
        fill_bf16_pattern(hBb, 8888u, 0.04f);
        auto hBa_nt = pack_b_nz_nt(hBa, Na, Ka);
        auto hBb_t  = pack_b_nz_t(hBb, Nb, Kb);

        void *dAa, *dBa, *dLowA, *dInjA, *dAb, *dBb, *dLowB, *dInjB;
        CHECK_ACL(aclrtMalloc(&dAa, hAa.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dBa, hBa_nt.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dLowA, static_cast<size_t>(Ma) * hca * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dInjA, static_cast<size_t>(Ma) * 4 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dAb, hAb.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dBb, hBb_t.size() * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dLowB, static_cast<size_t>(Mb) * hcb * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dInjB, static_cast<size_t>(Mb) * 4 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dAa, hAa.size() * 2, hAa.data(), hAa.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dBa, hBa_nt.size() * 2, hBa_nt.data(), hBa_nt.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dAb, hAb.size() * 2, hAb.data(), hAb.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dBb, hBb_t.size() * 2, hBb_t.data(), hBb_t.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));

        // Golden single-stream outputs
        std::vector<uint16_t> goldLoA(Ma * hca), goldInA(Ma * 4), goldLoB(Mb * hcb), goldInB(Mb * 4);
        CHECK_ACL(aclrtMemset(dLowA, goldLoA.size() * 2, 0, goldLoA.size() * 2));
        CHECK_ACL(aclrtMemset(dInjA, goldInA.size() * 2, 0, goldInA.size() * 2));
        if (rawops_910c_hc_down_act_bf16_ex(
                dAa, dBa, dLowA, dInjA, nullptr, 0, Ma, Na, Ka, hca, 24,
                RAWOPS_910C_HC_DOWN_FLAG_B_NT | RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, s0) != 0) {
            std::fprintf(stderr, "FAIL: golden A launch failed!\n");
            return 1;
        }
        CHECK_ACL(aclrtSynchronizeStream(s0));
        CHECK_ACL(aclrtMemcpy(goldLoA.data(), goldLoA.size() * 2, dLowA, goldLoA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(goldInA.data(), goldInA.size() * 2, dInjA, goldInA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));

        CHECK_ACL(aclrtMemset(dLowB, goldLoB.size() * 2, 0, goldLoB.size() * 2));
        CHECK_ACL(aclrtMemset(dInjB, goldInB.size() * 2, 0, goldInB.size() * 2));
        if (rawops_910c_hc_down_act_bf16(dAb, dBb, dLowB, dInjB, nullptr, Mb, Nb, Kb, hcb, 24, s1) != 0) {
            std::fprintf(stderr, "FAIL: golden B launch failed!\n");
            return 1;
        }
        CHECK_ACL(aclrtSynchronizeStream(s1));
        CHECK_ACL(aclrtMemcpy(goldLoB.data(), goldLoB.size() * 2, dLowB, goldLoB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(goldInB.data(), goldInB.size() * 2, dInjB, goldInB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));

        // 200 concurrent dual-stream iterations (Stream 0 = dynamic split B_NT, Stream 1 = legacy v3 split2 B_T)
        std::vector<uint16_t> curLoA(Ma * hca), curInA(Ma * 4), curLoB(Mb * hcb), curInB(Mb * 4);
        int32_t total_bad = 0;
        for (int iter = 0; iter < 200; ++iter) {
            CHECK_ACL(aclrtMemsetAsync(dLowA, goldLoA.size() * 2, 0, goldLoA.size() * 2, s0));
            CHECK_ACL(aclrtMemsetAsync(dInjA, goldInA.size() * 2, 0, goldInA.size() * 2, s0));
            CHECK_ACL(aclrtMemsetAsync(dLowB, goldLoB.size() * 2, 0, goldLoB.size() * 2, s1));
            CHECK_ACL(aclrtMemsetAsync(dInjB, goldInB.size() * 2, 0, goldInB.size() * 2, s1));
            // Queue 4 back-to-back launches on both streams concurrently before syncing
            for (int rep = 0; rep < 4; ++rep) {
                if (rawops_910c_hc_down_act_bf16_ex(
                        dAa, dBa, dLowA, dInjA, nullptr, 0, Ma, Na, Ka, hca, 24,
                        RAWOPS_910C_HC_DOWN_FLAG_B_NT | RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, s0) != 0) {
                    std::fprintf(stderr, "FAIL: dual-stream s0 launch failed at iter=%d!\n", iter);
                    return 1;
                }
                if (rawops_910c_hc_down_act_bf16(dAb, dBb, dLowB, dInjB, nullptr, Mb, Nb, Kb, hcb, 24, s1) != 0) {
                    std::fprintf(stderr, "FAIL: dual-stream s1 launch failed at iter=%d!\n", iter);
                    return 1;
                }
            }
            CHECK_ACL(aclrtSynchronizeStream(s0));
            CHECK_ACL(aclrtSynchronizeStream(s1));
            CHECK_ACL(aclrtMemcpy(curLoA.data(), curLoA.size() * 2, dLowA, curLoA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(curInA.data(), curInA.size() * 2, dInjA, curInA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(curLoB.data(), curLoB.size() * 2, dLowB, curLoB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(curInB.data(), curInB.size() * 2, dInjB, curInB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            total_bad += compare_bf16(curLoA, goldLoA).mismatches + compare_bf16(curInA, goldInA).mismatches
                       + compare_bf16(curLoB, goldLoB).mismatches + compare_bf16(curInB, goldInB).mismatches;
            if (total_bad > 0) {
                std::fprintf(stderr, "FAIL: dual-stream corruption detected at iter=%d (bad=%d)!\n", iter, total_bad);
                return 1;
            }
        }
        std::printf("  PASS: 200 x 4 dual-stream concurrent launches (ws=nullptr), 0 corrupted elements!\n");

        // Multi-thread SAME-stream concurrent submission + interleaved release stress test
        {
            aclrtContext main_ctx = nullptr;
            CHECK_ACL(aclrtGetCurrentContext(&main_ctx));
            std::atomic<int> mt_fail{0};
            auto worker = [&](bool is_a) {
                if (aclrtSetCurrentContext(main_ctx) != ACL_SUCCESS) {
                    mt_fail.store(1);
                    return;
                }
                for (int i = 0; i < 40; ++i) {
                    int32_t rc = is_a
                        ? rawops_910c_hc_down_act_bf16_ex(
                              dAa, dBa, dLowA, dInjA, nullptr, 0, Ma, Na, Ka, hca, 24,
                              RAWOPS_910C_HC_DOWN_FLAG_B_NT | RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT, s0)
                        : rawops_910c_hc_down_act_bf16(dAb, dBb, dLowB, dInjB, nullptr, Mb, Nb, Kb, hcb, 24, s0);
                    if (rc != 0) {
                        mt_fail.store(2);
                        return;
                    }
                    if ((i % 10) == 9) {
                        if (rawops_910c_release_stream_scratch(s0) != 0) {
                            mt_fail.store(3);
                            return;
                        }
                    }
                }
            };
            CHECK_ACL(aclrtMemset(dLowA, goldLoA.size() * 2, 0, goldLoA.size() * 2));
            CHECK_ACL(aclrtMemset(dInjA, goldInA.size() * 2, 0, goldInA.size() * 2));
            CHECK_ACL(aclrtMemset(dLowB, goldLoB.size() * 2, 0, goldLoB.size() * 2));
            CHECK_ACL(aclrtMemset(dInjB, goldInB.size() * 2, 0, goldInB.size() * 2));
            std::thread t0(worker, true);
            std::thread t1(worker, false);
            t0.join();
            t1.join();
            CHECK_ACL(aclrtSynchronizeStream(s0));
            CHECK_ACL(aclrtMemcpy(curLoA.data(), curLoA.size() * 2, dLowA, curLoA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(curInA.data(), curInA.size() * 2, dInjA, curInA.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(curLoB.data(), curLoB.size() * 2, dLowB, curLoB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(curInB.data(), curInB.size() * 2, dInjB, curInB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
            int32_t mt_bad = compare_bf16(curLoA, goldLoA).mismatches + compare_bf16(curInA, goldInA).mismatches
                           + compare_bf16(curLoB, goldLoB).mismatches + compare_bf16(curInB, goldInB).mismatches;
            if (mt_fail.load() != 0 || mt_bad != 0) {
                std::fprintf(stderr, "FAIL: same-stream multi-thread stress failed (rc=%d, bad=%d)!\n",
                             mt_fail.load(), mt_bad);
                return 1;
            }
            std::printf("  PASS: 2-thread same-stream concurrent launches + interleaved release, 0 corrupted elements!\n");
        }

        // Also test default stream (nullptr) + scratch release hooks (zero outputs first!)
        CHECK_ACL(aclrtMemset(dLowB, goldLoB.size() * 2, 0, goldLoB.size() * 2));
        CHECK_ACL(aclrtMemset(dInjB, goldInB.size() * 2, 0, goldInB.size() * 2));
        if (rawops_910c_hc_down_act_bf16(dAb, dBb, dLowB, dInjB, nullptr, Mb, Nb, Kb, hcb, 24, nullptr) != 0) {
            std::fprintf(stderr, "FAIL: default-stream launch failed!\n");
            return 1;
        }
        CHECK_ACL(aclrtSynchronizeStream(nullptr));
        CHECK_ACL(aclrtMemcpy(curLoB.data(), curLoB.size() * 2, dLowB, curLoB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(curInB.data(), curInB.size() * 2, dInjB, curInB.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        if (compare_bf16(curLoB, goldLoB).mismatches != 0 || compare_bf16(curInB, goldInB).mismatches != 0) {
            std::fprintf(stderr, "FAIL: default-stream output mismatch!\n");
            return 1;
        }
        if (rawops_910c_release_stream_scratch(s0) != 0 || rawops_910c_release_device_scratch() != 0) {
            std::fprintf(stderr, "FAIL: scratch release failed!\n");
            return 1;
        }
        std::printf("  PASS: default-stream parity & stream/device scratch release lifecycle verified!\n");
        aclrtFree(dAa); aclrtFree(dBa); aclrtFree(dLowA); aclrtFree(dInjA);
        aclrtFree(dAb); aclrtFree(dBb); aclrtFree(dLowB); aclrtFree(dInjB);
    }

    // ------------------------------------------------------------------------
    // [4] L2-Cold Full-Chain (Cube + AIV) Latency Benchmark (K = 10240)
    // ------------------------------------------------------------------------
    std::printf("\n=== [4] L2-Cold Full-Chain (Cube + AIV) Benchmark (K=10240, >256 MiB ring) ===\n");
    std::printf("%-4s %-4s | %9s %9s %9s %9s | %10s %10s\n",
                "M", "N", "s2_nzT", "s2_nzNT", "dyn_nzT", "dyn_nzNT", "dynT/s2T", "dynNT/s2NT");
    std::printf("------------------------------------------------------------------------------------\n");

    const int32_t bench_Ms[] = {1, 8, 32};
    const int32_t bench_Ns[] = {64, 128, 192, 256, 288, 384};
    const int32_t K = 10240;
    aclrtEvent ev0 = nullptr, ev1 = nullptr;
    CHECK_ACL(aclrtCreateEvent(&ev0));
    CHECK_ACL(aclrtCreateEvent(&ev1));

    for (int32_t N : bench_Ns) {
        int32_t hc_low = (N == 288) ? 256 : (N - 16);
        size_t w_bytes = static_cast<size_t>(N) * K * 2;
        int32_t ring = static_cast<int32_t>((256ull * 1024 * 1024 + w_bytes - 1) / w_bytes);
        if (ring < 4) ring = 4;
        if (ring > 64) ring = 64;

        void *dA = nullptr, *dLow = nullptr, *dInj = nullptr;
        CHECK_ACL(aclrtMalloc(&dA, 48ull * K * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dLow, 48ull * hc_low * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(&dInj, 48ull * 4 * 2, ACL_MEM_MALLOC_HUGE_FIRST));
        std::vector<void*> dW(ring, nullptr);
        for (int32_t i = 0; i < ring; ++i) {
            CHECK_ACL(aclrtMalloc(&dW[i], w_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        }

        for (int32_t M : bench_Ms) {
            auto time_us = [&](uint32_t flags) -> float {
                for (int i = 0; i < 8; ++i) {
                    rawops_910c_hc_down_act_bf16_ex(
                        dA, dW[i % ring], dLow, dInj, nullptr, 0, M, N, K, hc_low, 24, flags, s0);
                }
                CHECK_ACL(aclrtSynchronizeStream(s0));
                constexpr int ITERS = 64;
                CHECK_ACL(aclrtRecordEvent(ev0, s0));
                for (int i = 0; i < ITERS; ++i) {
                    rawops_910c_hc_down_act_bf16_ex(
                        dA, dW[i % ring], dLow, dInj, nullptr, 0, M, N, K, hc_low, 24, flags, s0);
                }
                CHECK_ACL(aclrtRecordEvent(ev1, s0));
                CHECK_ACL(aclrtSynchronizeEvent(ev1));
                float ms = 0.0f;
                CHECK_ACL(aclrtEventElapsedTime(&ms, ev0, ev1));
                return (ms * 1000.0f) / ITERS;
            };

            float t_s2_t  = time_us(RAWOPS_910C_HC_DOWN_FLAG_NONE);
            float t_s2_nt = time_us(RAWOPS_910C_HC_DOWN_FLAG_B_NT);
            float t_dy_t  = time_us(RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT);
            float t_dy_nt = time_us(RAWOPS_910C_HC_DOWN_FLAG_B_NT | RAWOPS_910C_HC_DOWN_FLAG_DYNAMIC_SPLIT);
            std::printf("%-4d %-4d | %7.2fus %7.2fus %7.2fus %7.2fus | %+8.2f%% %+8.2f%%\n",
                        M, N, t_s2_t, t_s2_nt, t_dy_t, t_dy_nt,
                        100.0f * (t_s2_t / t_dy_t - 1.0f),
                        100.0f * (t_s2_nt / t_dy_nt - 1.0f));
        }

        for (void* p : dW) aclrtFree(p);
        aclrtFree(dA); aclrtFree(dLow); aclrtFree(dInj);
    }

    // ------------------------------------------------------------------------
    // [5] ABI v5 MoE & P2P Descriptor Boundary Rejection Regression Tests
    // ------------------------------------------------------------------------
    std::printf("\n=== [5] ABI v5 MoE / P2P / Descriptor Boundary Rejection Checks ===\n");
    {
        uint64_t dummy = 1;
        void* p = &dummy;

        // MoE: T*top_k > 1024 (128 * 16 = 2048) must be rejected
        rawops_moe_w8a8_desc_t md{};
        md.struct_size = sizeof(md);
        md.flags = 0;
        md.x = p; md.topk_ids = p; md.topk_w = p;
        md.w13_nz = p; md.w13_sc = p; md.w2_nz = p; md.w2_sc = p;
        md.num_act = p; md.slot_eid = p; md.slot_cnt = p; md.slot_xsc = p; md.tok_map = p;
        md.a13_zz = p; md.c13_i32 = p; md.a2_zz = p; md.a2_sc = p; md.c2_i32 = p; md.out = p;
        md.T = 128; md.H = 2560; md.I = 512; md.e_lo = 0; md.E_loc = 64;
        md.top_k = 16; md.max_slots = 256; md.max_aic = 24;
        int32_t rc_moe_hits = rawops_moe_w8a8(&md, s0);

        // MoE: HAS_SHARED with missing shared_partial or shared_gate must be rejected
        md.T = 32; md.top_k = 8; md.flags = RAWOPS_MOE_HAS_SHARED;
        md.shared_partial = nullptr; md.shared_gate = p;
        int32_t rc_moe_sh1 = rawops_moe_w8a8(&md, s0);
        md.shared_partial = p; md.shared_gate = nullptr;
        int32_t rc_moe_sh2 = rawops_moe_w8a8(&md, s0);

        // MoE: small max_aic (2 * 1 * 8 = 16 < worst_slots=32) & negative max_aic must be rejected
        md.flags = 0; md.shared_partial = nullptr; md.shared_gate = nullptr;
        md.T = 32; md.top_k = 1; md.E_loc = 64; md.max_aic = 1;
        int32_t rc_moe_cap1 = rawops_moe_w8a8(&md, s0);
        md.T = 16; md.top_k = 1; md.E_loc = 64; md.max_aic = -1;
        int32_t rc_moe_neg = rawops_moe_w8a8(&md, s0);

        // P2P: world_size * T * H * 2 > 8 MiB (e.g. 8 * 512 * 2560 * 2 = 20 MiB) must be rejected
        rawops_p2p_ar_hc_rmsnorm_desc_t pd{};
        pd.struct_size = sizeof(pd);
        pd.local_in = p; pd.peer_ptrs = p; pd.epoch_buf = p; pd.hyper_io = p; pd.inj = p;
        pd.T = 512; pd.H = 2560; pd.rank = 0; pd.world_size = 8; pd.eps = 1e-6f; pd.max_aiv = 48;
        int32_t rc_p2p_slot = rawops_p2p_ar_hc_rmsnorm(&pd, s0);

        // P2P: T * 4 int32 overflow (world_size == 1 bypasses slot check, must still reject huge T)
        pd.world_size = 1; pd.T = INT_MAX / 2;
        int32_t rc_p2p_t4 = rawops_p2p_ar_hc_rmsnorm(&pd, s0);

        // hc_down descriptor: unknown flags must be rejected
        rawops_hc_down_desc_t hd{};
        hd.struct_size = sizeof(hd);
        hd.flags = (1u << 8);
        hd.a = p; hd.b_nz_t = p; hd.low_out = p; hd.M = 16; hd.N = 288; hd.K = 1024; hd.hc_low = 256;
        int32_t rc_hd_flag = rawops_hc_down_act(&hd, s0);

        std::printf("  moe_hits=%d (-1), moe_sh1=%d (-1), moe_sh2=%d (-1), moe_cap1=%d (-1), moe_neg=%d (-1), "
                    "p2p_slot=%d (-1), p2p_t4=%d (-1), hd_flag=%d (-1)\n",
                    rc_moe_hits, rc_moe_sh1, rc_moe_sh2, rc_moe_cap1, rc_moe_neg,
                    rc_p2p_slot, rc_p2p_t4, rc_hd_flag);
        if (rc_moe_hits != -1 || rc_moe_sh1 != -1 || rc_moe_sh2 != -1 ||
            rc_moe_cap1 != -1 || rc_moe_neg != -1 ||
            rc_p2p_slot != -1 || rc_p2p_t4 != -1 || rc_hd_flag != -1) {
            std::fprintf(stderr, "FAIL: ABI v5 boundary rejection check failed!\n");
            return 1;
        }
        std::printf("  PASS: all MoE / P2P / descriptor boundary rejections verified!\n");
    }

    rawops_910c_release_device_scratch();
    aclrtDestroyEvent(ev0);
    aclrtDestroyEvent(ev1);
    aclrtDestroyStream(s0);
    aclrtDestroyStream(s1);
    aclFinalize();
    return 0;
}
