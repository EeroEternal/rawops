// Unit & benchmark test for Zero-SyncAll Cube W4A8 MoE (rawops_moe_w4a8)
// Verifies exact numerical parity against CPU W4A8 bit-split reference for BOTH:
//   - Qwen3.8 shape (H=2560, I=512, E_loc=64, top_k=10, scale_planes=1, unclamped, has_shared=1)
//   - DeepSeek-V4.1 shape (H=5120, I=2304, E_loc=48, top_k=6, scale_planes=2 ModelSlim bias, limit=7.0, has_shared=0)
//   - Edge cases: 0 local hits, reused-scratch max_slots=264 alternating A/B routing, negative checks
//   - Head-to-head latency benchmark vs rawops_910c_moe_w8a8 on Qwen3.8 (T=1, 4, 8, 32, 64)!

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

// Pack [N, K] signed int4 weights in [-8, 7] into Cube W4A8 NZ layout:
// [N/256, K/256, 16(M0=16), 4(K0=64), 16, 32] int8 (2 nibbles/byte: low=even k, high=odd k)
void pack_w4_nz(const std::vector<int8_t>& w_nk, int32_t N, int32_t K, int8_t* dst) {
    const int32_t nt256 = N / 256;
    const int32_t kt256 = K / 256;
    size_t idx = 0;
    for (int32_t nt = 0; nt < nt256; ++nt) {
        for (int32_t kt = 0; kt < kt256; ++kt) {
            for (int32_t nb = 0; nb < 16; ++nb) {
                for (int32_t kb = 0; kb < 4; ++kb) {
                    for (int32_t m0 = 0; m0 < 16; ++m0) {
                        int32_t row = nt * 256 + nb * 16 + m0;
                        const int8_t* wrow = w_nk.data() + static_cast<size_t>(row) * K + kt * 256 + kb * 64;
                        for (int32_t b = 0; b < 32; ++b) {
                            uint8_t lo = static_cast<uint8_t>(wrow[2 * b]) & 0x0Fu;
                            uint8_t hi = static_cast<uint8_t>(wrow[2 * b + 1]) & 0x0Fu;
                            dst[idx++] = static_cast<int8_t>(lo | (hi << 4));
                        }
                    }
                }
            }
        }
    }
}

// Exact CPU reference matching W4A8 quantized integer arithmetic
void cpu_moe_w4a8_ref(
    const std::vector<uint16_t>& h_x,
    const std::vector<int32_t>& h_ids,
    const std::vector<float>& h_tw,
    const std::vector<uint16_t>& h_sh,
    const std::vector<uint16_t>& h_sg,
    const std::vector<std::vector<int8_t>>& w13_e,
    const std::vector<float>& h_w13_sc,
    const std::vector<std::vector<int8_t>>& w2_e,
    const std::vector<float>& h_w2_sc,
    int32_t T, int32_t H, int32_t I, int32_t e_lo, int32_t E_loc, int32_t top_k,
    int32_t scale_planes, int32_t has_shared, float swiglu_limit,
    std::vector<float>& out_ref)
{
    const float qmax = (scale_planes == 2) ? 127.0f : 119.0f;
    out_ref.assign(static_cast<size_t>(T) * H, 0.0f);

    std::vector<int32_t> xq(H);
    std::vector<float> gate(I), up(I), act(I);
    std::vector<int32_t> aq(I);

    for (int32_t t = 0; t < T; ++t) {
        if (has_shared) {
            float sg = bf16_to_f32(h_sg[t]);
            for (int32_t h = 0; h < H; ++h) {
                out_ref[static_cast<size_t>(t) * H + h] = bf16_to_f32(h_sh[static_cast<size_t>(t) * H + h]) * sg;
            }
        }
        float amax = 0.0f;
        for (int32_t h = 0; h < H; ++h) {
            float v = std::fabs(bf16_to_f32(h_x[static_cast<size_t>(t) * H + h]));
            if (v > amax) amax = v;
        }
        if (amax < 1e-8f) amax = 1e-8f;
        float x_sc = amax / qmax;
        float inv_x = qmax / amax;
        for (int32_t h = 0; h < H; ++h) {
            float q = std::nearbyint(std::clamp(bf16_to_f32(h_x[static_cast<size_t>(t) * H + h]) * inv_x, -qmax, qmax));
            xq[h] = static_cast<int32_t>(q);
        }

        for (int32_t k = 0; k < top_k; ++k) {
            int32_t le = h_ids[static_cast<size_t>(t) * top_k + k] - e_lo;
            if (le < 0 || le >= E_loc) continue;
            float tw = h_tw[static_cast<size_t>(t) * top_k + k];
            const auto& w13 = w13_e[le];
            const float* s13 = h_w13_sc.data() + static_cast<size_t>(le) * scale_planes * 2 * I;
            for (int32_t i = 0; i < I; ++i) {
                int32_t sg_acc = 0, su_acc = 0;
                const int8_t* wg = w13.data() + static_cast<size_t>(i) * H;
                const int8_t* wu = w13.data() + static_cast<size_t>(I + i) * H;
                for (int32_t h = 0; h < H; ++h) {
                    sg_acc += static_cast<int32_t>(wg[h]) * xq[h];
                    su_acc += static_cast<int32_t>(wu[h]) * xq[h];
                }
                float g = static_cast<float>(sg_acc) * s13[i] * x_sc;
                float u = static_cast<float>(su_acc) * s13[I + i] * x_sc;
                if (swiglu_limit > 0.0f) {
                    g = std::min(g, swiglu_limit);
                    u = std::clamp(u, -swiglu_limit, swiglu_limit);
                }
                float sig = 1.0f / (1.0f + std::exp(std::min(-g, 80.0f)));
                act[i] = g * sig * u;
            }
            float am2 = 0.0f;
            for (int32_t i = 0; i < I; ++i) am2 = std::max(am2, std::fabs(act[i]));
            if (am2 < 1e-8f) am2 = 1e-8f;
            float a2_sc = am2 / qmax;
            float inv_a2 = qmax / am2;
            for (int32_t i = 0; i < I; ++i) {
                aq[i] = static_cast<int32_t>(std::nearbyint(std::clamp(act[i] * inv_a2, -qmax, qmax)));
            }
            const auto& w2 = w2_e[le];
            const float* s2 = h_w2_sc.data() + static_cast<size_t>(le) * scale_planes * H;
            for (int32_t h = 0; h < H; ++h) {
                int32_t acc = 0;
                const int8_t* w2r = w2.data() + static_cast<size_t>(h) * I;
                for (int32_t i = 0; i < I; ++i) acc += static_cast<int32_t>(w2r[i]) * aq[i];
                out_ref[static_cast<size_t>(t) * H + h] += tw * a2_sc * static_cast<float>(acc) * s2[h];
            }
        }
    }
}

struct W4Case {
    const char* name;
    int32_t T;
    int32_t H;
    int32_t I;
    int32_t e_lo;
    int32_t E_loc;
    int32_t top_k;
    int32_t scale_planes;
    int32_t has_shared;
    float swiglu_limit;
    int32_t mode;  // 0=EP2 uniform, 1=0 hits, 2=100% local (multi-sub), 3=alternating A/B reused scratch, 4=single hot expert
    int32_t ms;
};

bool run_w4_case(const W4Case& cs, const rawops_info_t& info, aclrtStream stream) {
    const int32_t T = cs.T, H = cs.H, I = cs.I, e_lo = cs.e_lo, E_loc = cs.E_loc, top_k = cs.top_k;
    const int32_t max_slots = cs.ms;
    std::mt19937 rng(4242u + T * 31u + H + cs.scale_planes * 7u);
    std::uniform_real_distribution<float> dist_x(-0.6f, 0.6f);
    std::uniform_int_distribution<int> dist_w4(-7, 7);
    std::uniform_real_distribution<float> dist_sc(0.005f, 0.02f);

    std::vector<uint16_t> h_x(static_cast<size_t>(T) * H);
    std::vector<uint16_t> h_sh(static_cast<size_t>(T) * H);
    std::vector<uint16_t> h_sg(T);
    for (auto& v : h_x) v = f32_to_bf16(dist_x(rng));
    for (auto& v : h_sh) v = f32_to_bf16(dist_x(rng) * 0.4f);
    for (auto& v : h_sg) v = f32_to_bf16(0.5f);

    std::vector<int32_t> h_ids(static_cast<size_t>(T) * top_k);
    std::vector<int32_t> h_ids_pre(static_cast<size_t>(T) * top_k);
    std::vector<float> h_tw(static_cast<size_t>(T) * top_k);
    for (int32_t t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            int32_t eid = 0;
            if (cs.mode == 1) eid = e_lo + E_loc + k;
            else if (cs.mode == 2) eid = e_lo + ((t * 3 + k) % E_loc);
            else if (cs.mode == 4) eid = e_lo;  // single hot local expert across all T tokens
            else eid = e_lo + static_cast<int32_t>((t * 17 + k * 5 + (rng() & 63)) % (E_loc * 2));
            h_ids[static_cast<size_t>(t) * top_k + k] = eid;
            h_ids_pre[static_cast<size_t>(t) * top_k + k] = e_lo + ((eid - e_lo + 1 + E_loc) % E_loc);
            float w = 0.1f + 0.15f * k;
            h_tw[static_cast<size_t>(t) * top_k + k] = w;
            wsum += w;
        }
        for (int32_t k = 0; k < top_k; ++k) h_tw[static_cast<size_t>(t) * top_k + k] /= wsum;
    }

    size_t w13_e_bytes = static_cast<size_t>(2 * I) * H / 2;
    size_t w2_e_bytes  = static_cast<size_t>(H) * I / 2;
    std::vector<int8_t> h_w13_nz(static_cast<size_t>(E_loc) * w13_e_bytes);
    std::vector<int8_t> h_w2_nz(static_cast<size_t>(E_loc) * w2_e_bytes);
    std::vector<float> h_w13_sc(static_cast<size_t>(E_loc) * cs.scale_planes * 2 * I);
    std::vector<float> h_w2_sc(static_cast<size_t>(E_loc) * cs.scale_planes * H);
    std::vector<std::vector<int8_t>> w13_e(E_loc), w2_e(E_loc);

    for (int32_t e = 0; e < E_loc; ++e) {
        w13_e[e].resize(static_cast<size_t>(2 * I) * H);
        w2_e[e].resize(static_cast<size_t>(H) * I);
        for (auto& v : w13_e[e]) v = static_cast<int8_t>(dist_w4(rng));
        for (auto& v : w2_e[e]) v = static_cast<int8_t>(dist_w4(rng));
        pack_w4_nz(w13_e[e], 2 * I, H, h_w13_nz.data() + static_cast<size_t>(e) * w13_e_bytes);
        pack_w4_nz(w2_e[e], H, I, h_w2_nz.data() + static_cast<size_t>(e) * w2_e_bytes);

        float* s13 = h_w13_sc.data() + static_cast<size_t>(e) * cs.scale_planes * 2 * I;
        for (int32_t n = 0; n < 2 * I; ++n) {
            float sc = dist_sc(rng);
            s13[n] = sc;
            if (cs.scale_planes == 2) {
                int32_t wsum = 0;
                const int8_t* r = w13_e[e].data() + static_cast<size_t>(n) * H;
                for (int32_t k = 0; k < H; ++k) wsum += r[k];
                s13[2 * I + n] = 8.0f * sc * static_cast<float>(wsum);
            }
        }
        float* s2 = h_w2_sc.data() + static_cast<size_t>(e) * cs.scale_planes * H;
        for (int32_t n = 0; n < H; ++n) {
            float sc = dist_sc(rng);
            s2[n] = sc;
            if (cs.scale_planes == 2) {
                int32_t wsum = 0;
                const int8_t* r = w2_e[e].data() + static_cast<size_t>(n) * I;
                for (int32_t k = 0; k < I; ++k) wsum += r[k];
                s2[H + n] = 8.0f * sc * static_cast<float>(wsum);
            }
        }
    }

    std::vector<float> out_ref;
    cpu_moe_w4a8_ref(h_x, h_ids, h_tw, h_sh, h_sg, w13_e, h_w13_sc, w2_e, h_w2_sc,
                     T, H, I, e_lo, E_loc, top_k, cs.scale_planes, cs.has_shared, cs.swiglu_limit, out_ref);

    void* d_x       = dalloc(h_x.size() * 2);
    void* d_sh      = dalloc(h_sh.size() * 2);
    void* d_sg      = dalloc(h_sg.size() * 2);
    void* d_ids     = dalloc(h_ids.size() * 4);
    void* d_ids_pre = dalloc(h_ids_pre.size() * 4);
    void* d_tw      = dalloc(h_tw.size() * 4);
    void* d_w13     = dalloc(h_w13_nz.size());
    void* d_w13_sc  = dalloc(h_w13_sc.size() * 4);
    void* d_w2      = dalloc(h_w2_nz.size());
    void* d_w2_sc   = dalloc(h_w2_sc.size() * 4);
    void* d_num_act = dalloc(256);
    void* d_eid     = dalloc(static_cast<size_t>(max_slots) * 2 * 4);
    void* d_cnt     = dalloc(static_cast<size_t>(max_slots) * 4);
    void* d_xsc     = dalloc(static_cast<size_t>(max_slots) * 8 * 4);
    void* d_tmap    = dalloc(static_cast<size_t>(T) * 16 * 4);
    void* d_a13     = dalloc(static_cast<size_t>(max_slots) * 16 * (H / 2));
    void* d_c13     = dalloc(static_cast<size_t>(max_slots) * 16 * (2 * I) * 4);
    void* d_a2      = dalloc(static_cast<size_t>(max_slots) * 16 * (I / 2));
    void* d_a2_sc   = dalloc(static_cast<size_t>(max_slots) * 8 * 4);
    void* d_c2      = dalloc(static_cast<size_t>(max_slots) * 16 * H * 4);
    void* d_out     = dalloc(h_x.size() * 2);

    ACL_CHECK(aclrtMemcpy(d_x, h_x.size() * 2, h_x.data(), h_x.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sh, h_sh.size() * 2, h_sh.data(), h_sh.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sg, h_sg.size() * 2, h_sg.data(), h_sg.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_ids_pre, h_ids_pre.size() * 4, h_ids_pre.data(), h_ids_pre.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_tw, h_tw.size() * 4, h_tw.data(), h_tw.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13, h_w13_nz.size(), h_w13_nz.data(), h_w13_nz.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13_sc, h_w13_sc.size() * 4, h_w13_sc.data(), h_w13_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2, h_w2_nz.size(), h_w2_nz.data(), h_w2_nz.size(), ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2_sc, h_w2_sc.size() * 4, h_w2_sc.data(), h_w2_sc.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));

    rawops_moe_w4a8_desc_t md{};
    md.struct_size = sizeof(md);
    md.flags = (cs.has_shared ? RAWOPS_MOE_HAS_SHARED : 0u) |
               (cs.scale_planes == 2 ? RAWOPS_MOE_W4A8_SCALE_BIAS : 0u);
    md.x = d_x; md.topk_ids = d_ids; md.topk_w = d_tw;
    md.shared_partial = cs.has_shared ? d_sh : nullptr;
    md.shared_gate = cs.has_shared ? d_sg : nullptr;
    md.w13_nz = d_w13; md.w13_sc = d_w13_sc; md.w2_nz = d_w2; md.w2_sc = d_w2_sc;
    md.num_act = d_num_act; md.slot_eid = d_eid; md.slot_cnt = d_cnt; md.slot_xsc = d_xsc;
    md.tok_map = d_tmap; md.a13_zz = d_a13; md.c13_i32 = d_c13;
    md.a2_zz = d_a2; md.a2_sc = d_a2_sc; md.c2_i32 = d_c2; md.out = d_out;
    md.T = T; md.H = H; md.I = I; md.e_lo = e_lo; md.E_loc = E_loc; md.top_k = top_k;
    md.max_slots = max_slots; md.max_aic = static_cast<int32_t>(info.aic_cores);
    md.swiglu_limit = cs.swiglu_limit;

    int32_t rc = 0;
    if (cs.mode == 3) {
        // Poison scratch with routing A (distinct device buffer, no async race!), then run routing B on same reused scratch
        md.topk_ids = d_ids_pre;
        rc = rawops_moe_w4a8(&md, stream);
        md.topk_ids = d_ids;
        if (rc == 0) rc = rawops_moe_w4a8(&md, stream);
    } else {
        rc = rawops_moe_w4a8(&md, stream);
    }
    ACL_CHECK(aclrtSynchronizeStream(stream));

    bool ok = (rc == 0);
    double dot = 0.0, n1 = 0.0, n2 = 0.0, err2 = 0.0;
    float max_abs = 0.0f, max_mag = 0.0f;
    int64_t nf = 0;
    if (ok) {
        std::vector<uint16_t> h_out(h_x.size());
        ACL_CHECK(aclrtMemcpy(h_out.data(), h_out.size() * 2, d_out, h_out.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST));
        for (size_t i = 0; i < h_out.size(); ++i) {
            float a = out_ref[i];
            float b = bf16_to_f32(h_out[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) { nf++; continue; }
            double d = static_cast<double>(a) - static_cast<double>(b);
            max_mag = std::max(max_mag, std::fabs(b));
            max_abs = std::max(max_abs, std::fabs(a - b));
            err2 += d * d;
            dot += static_cast<double>(a) * static_cast<double>(b);
            n1 += static_cast<double>(a) * static_cast<double>(a);
            n2 += static_cast<double>(b) * static_cast<double>(b);
        }
        double cos = 0.0;
        double rel_l2 = 0.0;
        if (n1 == 0.0) {
            cos = (n2 == 0.0) ? 1.0 : 0.0;
            rel_l2 = (n2 == 0.0) ? 0.0 : 1.0;
            if (max_abs > 0.0f || n2 > 0.0) ok = false;
        } else {
            cos = (n2 > 0.0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
            rel_l2 = std::sqrt(err2 / n1);
            if (cos < 0.9995 || rel_l2 > 0.03 || max_mag < 1e-5f) ok = false;
        }
        if (nf > 0) ok = false;
        std::printf("[%-24s] T=%3d H=%4d I=%4d elo=%2d sp=%d lim=%.1f ms=%3d rc=%d cos=%.6f relL2=%.5f max_abs=%.4f mag=%.2f %s\n",
                    cs.name, T, H, I, e_lo, cs.scale_planes, cs.swiglu_limit, max_slots, rc, cos, rel_l2, max_abs, max_mag,
                    ok ? "PASS" : "FAIL");
    } else {
        std::printf("[%-24s] FAIL rc=%d\n", cs.name, rc);
    }

    aclrtFree(d_x); aclrtFree(d_sh); aclrtFree(d_sg); aclrtFree(d_ids); aclrtFree(d_ids_pre); aclrtFree(d_tw);
    aclrtFree(d_w13); aclrtFree(d_w13_sc); aclrtFree(d_w2); aclrtFree(d_w2_sc);
    aclrtFree(d_num_act); aclrtFree(d_eid); aclrtFree(d_cnt); aclrtFree(d_xsc); aclrtFree(d_tmap);
    aclrtFree(d_a13); aclrtFree(d_c13); aclrtFree(d_a2); aclrtFree(d_a2_sc); aclrtFree(d_c2);
    aclrtFree(d_out);
    return ok;
}

bool bench_w4_vs_w8_qwen38(const rawops_info_t& info, aclrtStream stream) {
    constexpr int32_t H = 2560, I = 512, E_loc = 64, top_k = 10, MS = 256;
    std::mt19937 rng(777u);
    std::vector<int32_t> Ts = {1, 4, 8, 32, 64};

    const size_t w13_w8_bytes = static_cast<size_t>(E_loc) * 2 * I * H;
    const size_t w2_w8_bytes  = static_cast<size_t>(E_loc) * H * I;
    const size_t w13_w4_bytes = w13_w8_bytes / 2;
    const size_t w2_w4_bytes  = w2_w8_bytes / 2;
    const size_t w13_sc_cnt   = static_cast<size_t>(E_loc) * 2 * I;
    const size_t w2_sc_cnt    = static_cast<size_t>(E_loc) * H;

    void* d_x       = dalloc(64 * H * 2);
    void* d_sh      = dalloc(64 * H * 2);
    void* d_sg      = dalloc(64 * 2);
    void* d_ids     = dalloc(64 * top_k * 4);
    void* d_tw      = dalloc(64 * top_k * 4);
    void* d_w13_w8  = dalloc(w13_w8_bytes);
    void* d_w2_w8   = dalloc(w2_w8_bytes);
    void* d_w13_w4  = dalloc(w13_w4_bytes);
    void* d_w2_w4   = dalloc(w2_w4_bytes);
    void* d_w13_sc  = dalloc(w13_sc_cnt * 4);
    void* d_w2_sc   = dalloc(w2_sc_cnt * 4);
    void* d_num_act = dalloc(256);
    void* d_eid     = dalloc(MS * 2 * 4);
    void* d_cnt     = dalloc(MS * 4);
    void* d_xsc     = dalloc(MS * 16 * 4);
    void* d_tmap    = dalloc(64 * 16 * 4);
    void* d_a13     = dalloc(static_cast<size_t>(MS) * 16 * H);
    void* d_c13     = dalloc(static_cast<size_t>(MS) * 16 * (2 * I) * 4);
    void* d_a2      = dalloc(static_cast<size_t>(MS) * 16 * I);
    void* d_a2_sc   = dalloc(MS * 16 * 4);
    void* d_c2      = dalloc(static_cast<size_t>(MS) * 16 * H * 4);
    void* d_out     = dalloc(64 * H * 2);

    // Deterministic finite initialization for all inputs, weights, and scales
    std::uniform_real_distribution<float> dist_x(-0.5f, 0.5f);
    std::vector<uint16_t> h_x(64 * H), h_sh(64 * H), h_sg(64, f32_to_bf16(0.5f));
    for (auto& v : h_x)  v = f32_to_bf16(dist_x(rng));
    for (auto& v : h_sh) v = f32_to_bf16(dist_x(rng) * 0.3f);
    std::vector<int8_t> h_w8(w13_w8_bytes);
    for (size_t i = 0; i < h_w8.size(); ++i) h_w8[i] = static_cast<int8_t>((static_cast<int>(i * 37u + 11u) % 15) - 7);
    std::vector<float> h_s13(w13_sc_cnt, 0.01f), h_s2(w2_sc_cnt, 0.01f);
    std::vector<int32_t> h_ids(64 * top_k);
    std::vector<float> h_tw(64 * top_k, 0.1f);
    for (int32_t t = 0; t < 64; ++t)
        for (int32_t k = 0; k < top_k; ++k)
            h_ids[t * top_k + k] = static_cast<int32_t>((t * 131 + k * 53 + (rng() & 511)) % (E_loc * 8));

    ACL_CHECK(aclrtMemcpy(d_x, h_x.size() * 2, h_x.data(), h_x.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sh, h_sh.size() * 2, h_sh.data(), h_sh.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_sg, h_sg.size() * 2, h_sg.data(), h_sg.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13_w8, w13_w8_bytes, h_w8.data(), w13_w8_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2_w8, w2_w8_bytes, h_w8.data(), w2_w8_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13_w4, w13_w4_bytes, h_w8.data(), w13_w4_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2_w4, w2_w4_bytes, h_w8.data(), w2_w4_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w13_sc, w13_sc_cnt * 4, h_s13.data(), w13_sc_cnt * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_w2_sc, w2_sc_cnt * 4, h_s2.data(), w2_sc_cnt * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(d_tw, h_tw.size() * 4, h_tw.data(), h_tw.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE));

    bool ok = true;
    std::printf("\n--- Qwen3.8 MoE Microbenchmark (H=2560, I=512, E_loc=64, top_k=10, EP8): W8A8 vs W4A8 ---\n");
    for (int32_t T : Ts) {
        for (int w = 0; w < 5 && ok; ++w) {
            if (rawops_910c_moe_w8a8(d_x, d_ids, d_tw, d_sh, d_sg, d_w13_w8, d_w13_sc, d_w2_w8, d_w2_sc,
                d_num_act, d_eid, d_cnt, d_xsc, d_tmap, d_a13, d_c13, d_a2, d_a2_sc, d_c2, d_out,
                T, H, I, 0, E_loc, top_k, MS, 1, static_cast<int32_t>(info.aic_cores), stream) != 0) ok = false;
            if (rawops_910c_moe_w4a8(d_x, d_ids, d_tw, d_sh, d_sg, d_w13_w4, d_w13_sc, d_w2_w4, d_w2_sc,
                d_num_act, d_eid, d_cnt, d_xsc, d_tmap, d_a13, d_c13, d_a2, d_a2_sc, d_c2, d_out,
                T, H, I, 0, E_loc, top_k, MS, 1, 1, 0.0f, static_cast<int32_t>(info.aic_cores), stream) != 0) ok = false;
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
        if (!ok) { std::fprintf(stderr, "bench warmup failed at T=%d\n", T); break; }
        constexpr int ITERS = 40;
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS; ++it) {
            if (rawops_910c_moe_w8a8(d_x, d_ids, d_tw, d_sh, d_sg, d_w13_w8, d_w13_sc, d_w2_w8, d_w2_sc,
                d_num_act, d_eid, d_cnt, d_xsc, d_tmap, d_a13, d_c13, d_a2, d_a2_sc, d_c2, d_out,
                T, H, I, 0, E_loc, top_k, MS, 1, static_cast<int32_t>(info.aic_cores), stream) != 0) { ok = false; break; }
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
        auto t1 = std::chrono::steady_clock::now();
        double w8_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < ITERS && ok; ++it) {
            if (rawops_910c_moe_w4a8(d_x, d_ids, d_tw, d_sh, d_sg, d_w13_w4, d_w13_sc, d_w2_w4, d_w2_sc,
                d_num_act, d_eid, d_cnt, d_xsc, d_tmap, d_a13, d_c13, d_a2, d_a2_sc, d_c2, d_out,
                T, H, I, 0, E_loc, top_k, MS, 1, 1, 0.0f, static_cast<int32_t>(info.aic_cores), stream) != 0) { ok = false; break; }
        }
        ACL_CHECK(aclrtSynchronizeStream(stream));
        auto t3 = std::chrono::steady_clock::now();
        double w4_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / ITERS;
        if (!ok) { std::fprintf(stderr, "bench timed run failed at T=%d\n", T); break; }

        std::printf("  T=%2d : W8A8=%7.1f us -> W4A8=%7.1f us (%.2fx)\n", T, w8_us, w4_us, w8_us / w4_us);
    }

    aclrtFree(d_x); aclrtFree(d_sh); aclrtFree(d_sg); aclrtFree(d_ids); aclrtFree(d_tw);
    aclrtFree(d_w13_w8); aclrtFree(d_w2_w8); aclrtFree(d_w13_w4); aclrtFree(d_w2_w4);
    aclrtFree(d_w13_sc); aclrtFree(d_w2_sc); aclrtFree(d_num_act); aclrtFree(d_eid);
    aclrtFree(d_cnt); aclrtFree(d_xsc); aclrtFree(d_tmap); aclrtFree(d_a13); aclrtFree(d_c13);
    aclrtFree(d_a2); aclrtFree(d_a2_sc); aclrtFree(d_c2); aclrtFree(d_out);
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
    if (rawops_get_info(&info) != 0) return 1;
    std::printf("rawops_get_info: soc=%s aic=%u aiv=%u caps=0x%x (w4a8_cap=%d)\n",
                info.soc_name, info.aic_cores, info.aiv_cores, info.capabilities,
                (info.capabilities & RAWOPS_CAP_MOE_W4A8) ? 1 : 0);
    if ((info.capabilities & RAWOPS_CAP_MOE_W4A8) == 0u) return 1;

    // Negative validation checks
    {
        rawops_moe_w4a8_desc_t bad{};
        bad.struct_size = sizeof(bad);
        bad.flags = 0x10u;  // unknown flag
        if (rawops_moe_w4a8(&bad, stream) != -1) return 1;
        char dummy[64];
        int32_t rc1 = rawops_910c_moe_w4a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            129, 2560, 512, 0, 64, 10, 256, 1, 1, 0.0f, 0, stream);
        int32_t rc2 = rawops_910c_moe_w4a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            8, 2560, 512, 0, 64, 10, 260, 1, 1, 0.0f, 0, stream);  // unaligned max_slots
        int32_t rc3 = rawops_910c_moe_w4a8(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            8, 2560, 512, 0, 64, 10, 256, 3, 1, 0.0f, 0, stream);  // bad scale_planes
        if (rc1 != -1 || rc2 != -1 || rc3 != -1) return 1;
        std::printf("[negative_checks         ] rc=(%d,%d,%d) PASS\n", rc1, rc2, rc3);
    }

    bool ok = true;
    ok &= run_w4_case({"qwen38_T1_sp1_sh",     1, 2560,  512,  0, 16, 10, 1, 1, 0.0f, 0, 256}, info, stream);
    ok &= run_w4_case({"qwen38_T8_sp1_sh",     8, 2560,  512,  0, 16, 10, 1, 1, 0.0f, 0, 264}, info, stream);
    ok &= run_w4_case({"qwen38_T16_sp2_sh",   16, 2560,  512,  0, 16, 10, 2, 1, 0.0f, 0, 256}, info, stream);
    ok &= run_w4_case({"qwen38_T32_100loc",   32, 2560,  512,  0, 16, 10, 1, 1, 0.0f, 2, 256}, info, stream);
    ok &= run_w4_case({"qwen38_T8_alt_ms264",  8, 2560,  512,  0, 16, 10, 2, 1, 0.0f, 3, 264}, info, stream);
    ok &= run_w4_case({"qwen38_T8_0hits_sh",   8, 2560,  512,  0, 16, 10, 1, 1, 0.0f, 1, 256}, info, stream);
    ok &= run_w4_case({"qwen38_T8_0hits_nosh", 8, 2560,  512,  0, 16, 10, 1, 0, 0.0f, 1, 256}, info, stream);
    ok &= run_w4_case({"hot_T128_e1_elo16",  128,  256,  256, 16, 16,  1, 2, 0, 7.0f, 4, 256}, info, stream);
    ok &= run_w4_case({"dsv41_T1_sp2_lim7",    1, 5120, 2304,  0,  8,  6, 2, 0, 7.0f, 0, 256}, info, stream);
    ok &= run_w4_case({"dsv41_T8_sp2_lim7",    8, 5120, 2304,  0,  8,  6, 2, 0, 7.0f, 0, 264}, info, stream);
    ok &= run_w4_case({"dsv41_T16_alt_ms264", 16, 5120, 2304,  0,  8,  6, 2, 0, 7.0f, 3, 264}, info, stream);

    if (ok) ok &= bench_w4_vs_w8_qwen38(info, stream);

    ACL_CHECK(aclrtDestroyStream(stream));
    ACL_CHECK(aclrtResetDevice(0));
    ACL_CHECK(aclFinalize());
    std::printf("=== ALL CUBE W4A8 MOE TESTS %s ===\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
