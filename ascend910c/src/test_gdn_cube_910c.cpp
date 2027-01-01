// Unit, contract & microbenchmark suite for rawops_q4_gdn_prefill_cube (Ascend 910C MIX_AIC_1_2).
// Compares Cube Chunkwise WY GDN Prefill (outputs + final FP32 SSM states) against pure-AIV
// rawops_q4_gdn_recurrence across:
//   [1] C-ABI descriptor, alignment, workspace & INT32 upper-bound contract checks
//   [2] Single-seq & multi-seq prefill (L=1, 17, 63, 64, 65, 128, 513, 1024; zero-init & nonzero-init S)
//   [3] Mid-chunk pos == 0 state reset & variable-length ragged sequences
//   [4] Single-die microbenchmark (AIV Dv-split vs Cube Chunkwise WY across 1x128..8x512)

#include "rawops/rawops_qwen4.h"
#include "acl/acl.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static void acl_check_ok(int rc, const char* what) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "FATAL: %s failed (rc=%d)\n", what, rc);
        std::exit(2);
    }
}

static uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static float bf2f(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void* dalloc_zero(size_t bytes) {
    void* p = nullptr;
    acl_check_ok(aclrtMalloc(&p, bytes ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    acl_check_ok(aclrtMemset(p, bytes ? bytes : 64, 0, bytes ? bytes : 64), "aclrtMemset");
    return p;
}

struct GdnTestCtx {
    aclrtStream stream = nullptr;
    static constexpr int32_t NK = 2;
    static constexpr int32_t NV = 6;
    static constexpr int32_t D = 128;
    static constexpr int32_t CONV_DIM = (2 * NK + NV) * D;                        // 1280
    static constexpr int32_t PROJ_DIM = ((CONV_DIM + NV * D + 2 * NV + 15) / 16) * 16;  // 2064
    static constexpr int32_t MAX_SEQS = 8;
    static constexpr int32_t MAX_T = 4096;
    static constexpr uint64_t WS_BYTES = 24ull * 384ull * 1024ull;

    void* d_qkv = nullptr;
    void* d_zba = nullptr;
    void* d_ssm_a = nullptr;
    void* d_ssm_c = nullptr;
    void* d_al = nullptr;
    void* d_dt = nullptr;
    void* d_nw = nullptr;
    void* d_yr = nullptr;
    void* d_out_a = nullptr;
    void* d_out_c = nullptr;
    void* d_qsl = nullptr;
    void* d_sl = nullptr;
    void* d_pos = nullptr;
    void* d_ws = nullptr;

    std::vector<float> h_ssm_init;

    void init() {
        acl_check_ok(aclInit(nullptr), "aclInit");
        acl_check_ok(aclrtSetDevice(0), "aclrtSetDevice");
        acl_check_ok(aclrtCreateStream(&stream), "aclrtCreateStream");

        d_qkv   = dalloc_zero(static_cast<size_t>(MAX_T) * CONV_DIM * 2);
        d_zba   = dalloc_zero(static_cast<size_t>(MAX_T) * PROJ_DIM * 2);
        d_ssm_a = dalloc_zero(static_cast<size_t>(MAX_SEQS) * NV * D * D * 4);
        d_ssm_c = dalloc_zero(static_cast<size_t>(MAX_SEQS) * NV * D * D * 4);
        d_al    = dalloc_zero(NV * 4);
        d_dt    = dalloc_zero(NV * 4);
        d_nw    = dalloc_zero(D * 2);
        d_yr    = dalloc_zero(static_cast<size_t>(MAX_T) * NV * D * 2);
        d_out_a = dalloc_zero(static_cast<size_t>(MAX_T) * NV * D * 2);
        d_out_c = dalloc_zero(static_cast<size_t>(MAX_T) * NV * D * 2);
        d_qsl   = dalloc_zero((MAX_SEQS + 1) * 4);
        d_sl    = dalloc_zero(MAX_SEQS * 4);
        d_pos   = dalloc_zero(static_cast<size_t>(MAX_T) * 4);
        d_ws    = dalloc_zero(WS_BYTES);

        uint32_t rng = 0x55AA1234u;
        auto rnd = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return (static_cast<float>(rng >> 8) / 16777216.0f - 0.5f) * 2.0f;
        };

        std::vector<uint16_t> hqkv(static_cast<size_t>(MAX_T) * CONV_DIM);
        std::vector<uint16_t> hzba(static_cast<size_t>(MAX_T) * PROJ_DIM);
        for (auto& x : hqkv) x = f2bf(rnd() * 0.5f);
        for (auto& x : hzba) x = f2bf(rnd() * 0.5f);
        acl_check_ok(aclrtMemcpy(d_qkv, hqkv.size() * 2, hqkv.data(), hqkv.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D qkv");
        acl_check_ok(aclrtMemcpy(d_zba, hzba.size() * 2, hzba.data(), hzba.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D zba");

        std::vector<float> hal(NV), hdt(NV);
        for (int i = 0; i < NV; ++i) { hal[i] = -1.5f + 0.3f * i; hdt[i] = -0.5f + 0.2f * i; }
        acl_check_ok(aclrtMemcpy(d_al, hal.size() * 4, hal.data(), hal.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D al");
        acl_check_ok(aclrtMemcpy(d_dt, hdt.size() * 4, hdt.data(), hdt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D dt");

        std::vector<uint16_t> hnw(D);
        for (auto& x : hnw) x = f2bf(0.8f + 0.4f * rnd());
        acl_check_ok(aclrtMemcpy(d_nw, hnw.size() * 2, hnw.data(), hnw.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D nw");

        h_ssm_init.resize(static_cast<size_t>(MAX_SEQS) * NV * D * D);
        for (auto& x : h_ssm_init) x = rnd() * 0.25f;
        acl_check_ok(aclrtSynchronizeStream(stream), "init sync");
    }

    bool check_case(const char* name, const std::vector<int32_t>& qsl,
                    const std::vector<int32_t>& pos, bool nonzero_init,
                    float out_tol = 0.02f, float state_tol = 0.02f) {
        int32_t nseq = static_cast<int32_t>(qsl.size()) - 1;
        int32_t tot = qsl.back();
        std::vector<int32_t> sl(nseq);
        for (int i = 0; i < nseq; ++i) sl[i] = i;

        acl_check_ok(aclrtMemcpy(d_qsl, qsl.size() * 4, qsl.data(), qsl.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D qsl");
        acl_check_ok(aclrtMemcpy(d_sl, sl.size() * 4, sl.data(), sl.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D sl");
        acl_check_ok(aclrtMemcpy(d_pos, pos.size() * 4, pos.data(), pos.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D pos");

        size_t ssm_bytes = static_cast<size_t>(nseq) * NV * D * D * 4;
        if (nonzero_init) {
            acl_check_ok(aclrtMemcpy(d_ssm_a, ssm_bytes, h_ssm_init.data(), ssm_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ssm_a");
            acl_check_ok(aclrtMemcpy(d_ssm_c, ssm_bytes, h_ssm_init.data(), ssm_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ssm_c");
        } else {
            acl_check_ok(aclrtMemset(d_ssm_a, ssm_bytes, 0, ssm_bytes), "zero ssm_a");
            acl_check_ok(aclrtMemset(d_ssm_c, ssm_bytes, 0, ssm_bytes), "zero ssm_c");
        }

        rawops_q4_gdn_rec_desc_t ad{};
        ad.struct_size = sizeof(ad);
        ad.qkv_conv = d_qkv; ad.qkvzba = d_zba; ad.ssm_states = d_ssm_a;
        ad.a_log = d_al; ad.dt_bias = d_dt; ad.norm_w = d_nw;
        ad.y_raw = d_yr; ad.out_bf16 = d_out_a;
        ad.qsl_i32 = d_qsl; ad.req_slots_i32 = d_sl; ad.positions_i32 = d_pos;
        ad.num_seqs = nseq; ad.num_rows = tot; ad.n_k = NK; ad.n_v = NV;
        ad.conv_dim = CONV_DIM; ad.proj_dim = PROJ_DIM; ad.eps = 1e-6f;
        ad.gate_is_sigmoid = 0; ad.is_decode = 0; ad.v_splits = 2; ad.max_aiv = 48;
        if (rawops_q4_gdn_recurrence(&ad, stream) != 0) {
            std::fprintf(stderr, "FAIL %s: aiv launch\n", name);
            return false;
        }
        acl_check_ok(aclrtSynchronizeStream(stream), "sync aiv");

        rawops_q4_gdn_prefill_cube_desc_t cd{};
        cd.struct_size = sizeof(cd);
        cd.flags = 0u;
        cd.qkv_conv = d_qkv; cd.qkvzba = d_zba; cd.ssm_states = d_ssm_c;
        cd.a_log = d_al; cd.dt_bias = d_dt; cd.norm_w = d_nw;
        cd.y_raw = d_yr; cd.out_bf16 = d_out_c;
        cd.qsl_i32 = d_qsl; cd.req_slots_i32 = d_sl; cd.positions_i32 = d_pos;
        cd.ws = d_ws; cd.ws_bytes = WS_BYTES;
        cd.num_seqs = nseq; cd.num_rows = tot; cd.n_k = NK; cd.n_v = NV;
        cd.conv_dim = CONV_DIM; cd.proj_dim = PROJ_DIM; cd.eps = 1e-6f;
        cd.gate_is_sigmoid = 0; cd.max_aic = 0; cd.max_aiv = 48;
        if (rawops_q4_gdn_prefill_cube(&cd, stream) != 0) {
            std::fprintf(stderr, "FAIL %s: cube launch\n", name);
            return false;
        }
        acl_check_ok(aclrtSynchronizeStream(stream), "sync cube");

        size_t n_out = static_cast<size_t>(tot) * NV * D;
        std::vector<uint16_t> oa(n_out), oc(n_out);
        acl_check_ok(aclrtMemcpy(oa.data(), n_out * 2, d_out_a, n_out * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H oa");
        acl_check_ok(aclrtMemcpy(oc.data(), n_out * 2, d_out_c, n_out * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H oc");

        float max_out = 0.0f;
        for (size_t i = 0; i < n_out; ++i) {
            float fa = bf2f(oa[i]), fc = bf2f(oc[i]);
            if (!std::isfinite(fa) || !std::isfinite(fc)) {
                std::fprintf(stderr, "FAIL %s: non-finite out at %zu (a=%g c=%g)\n", name, i, fa, fc);
                return false;
            }
            max_out = std::max(max_out, std::fabs(fa - fc));
        }

        size_t n_s = static_cast<size_t>(nseq) * NV * D * D;
        std::vector<float> sa(n_s), sc(n_s);
        acl_check_ok(aclrtMemcpy(sa.data(), ssm_bytes, d_ssm_a, ssm_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "D2H sa");
        acl_check_ok(aclrtMemcpy(sc.data(), ssm_bytes, d_ssm_c, ssm_bytes, ACL_MEMCPY_DEVICE_TO_HOST), "D2H sc");

        float max_st = 0.0f;
        for (size_t i = 0; i < n_s; ++i) {
            if (!std::isfinite(sa[i]) || !std::isfinite(sc[i])) {
                std::fprintf(stderr, "FAIL %s: non-finite state at %zu\n", name, i);
                return false;
            }
            max_st = std::max(max_st, std::fabs(sa[i] - sc[i]));
        }

        if (max_out > out_tol || max_st > state_tol) {
            std::fprintf(stderr, "FAIL %s: max_out=%.5f (tol %.5f) max_state=%.5f (tol %.5f)\n",
                         name, max_out, out_tol, max_st, state_tol);
            return false;
        }
        std::printf("  PASS %-28s (seqs=%d rows=%4d out_err=%.5f state_err=%.5f)\n",
                    name, nseq, tot, max_out, max_st);
        return true;
    }
};

}  // namespace

int main() {
    GdnTestCtx ctx;
    ctx.init();

    // [1] Contract checks
    std::printf("[1] C-ABI contract validation\n");
    {
        rawops_q4_gdn_prefill_cube_desc_t d{};
        if (rawops_q4_gdn_prefill_cube(nullptr, ctx.stream) != -1) return 1;
        d.struct_size = sizeof(d) - 4;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.struct_size = sizeof(d);
        d.flags = 1u;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.flags = 0u;
        d.num_seqs = 0; d.num_rows = 0; d.n_k = 2; d.n_v = 6;
        d.conv_dim = GdnTestCtx::CONV_DIM; d.proj_dim = GdnTestCtx::PROJ_DIM;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != 0) return 1;

        d.num_seqs = -1;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.num_seqs = 1; d.num_rows = -1;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = (INT32_MAX - 48) / 6 + 1;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = 1; d.n_v = 5;  // not divisible by n_k=2
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.n_v = 6; d.max_aic = -1;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.max_aic = 0;
        d.conv_dim = 1048576 + 16;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.conv_dim = GdnTestCtx::CONV_DIM;
        d.proj_dim = (INT32_MAX / 2) + 16;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.proj_dim = GdnTestCtx::PROJ_DIM;

        d.qkv_conv = ctx.d_qkv; d.qkvzba = ctx.d_zba; d.ssm_states = ctx.d_ssm_c;
        d.a_log = ctx.d_al; d.dt_bias = ctx.d_dt; d.norm_w = ctx.d_nw;
        d.y_raw = ctx.d_yr; d.out_bf16 = ctx.d_out_c;
        d.qsl_i32 = ctx.d_qsl; d.req_slots_i32 = ctx.d_sl; d.positions_i32 = ctx.d_pos;
        d.ws = static_cast<char*>(ctx.d_ws) + 32; d.ws_bytes = GdnTestCtx::WS_BYTES;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -1) return 1;
        d.ws = ctx.d_ws; d.ws_bytes = 6ull * 384ull * 1024ull - 1;
        if (rawops_q4_gdn_prefill_cube(&d, ctx.stream) != -2) return 1;
        std::printf("  PASS all C-ABI contract checks\n");
    }

    // [2] Accuracy checks (single-seq, non-multiple lengths, nonzero initial state)
    std::printf("[2] Single-seq & multi-seq chunkwise WY accuracy\n");
    for (int32_t L : {1, 17, 63, 64, 65, 128, 513, 1024}) {
        std::vector<int32_t> qsl = {0, L}, pos(L);
        for (int i = 0; i < L; ++i) pos[i] = i;
        char nm[64];
        std::snprintf(nm, sizeof(nm), "gdn_seq1_L%d_reset", L);
        if (!ctx.check_case(nm, qsl, pos, true)) return 1;
    }
    // Continuation chunk (pos starts at 256, nonzero initial S must be preserved!)
    {
        int32_t L = 195;
        std::vector<int32_t> qsl = {0, L}, pos(L);
        for (int i = 0; i < L; ++i) pos[i] = 256 + i;
        if (!ctx.check_case("gdn_seq1_L195_cont", qsl, pos, true)) return 1;
    }
    // Mid-chunk pos == 0 reset + ragged multi-seq
    {
        std::vector<int32_t> qsl = {0, 80, 150, 290};
        std::vector<int32_t> pos(290);
        for (int i = 0; i < 80; ++i) pos[i] = (i == 37) ? 0 : (10 + i);  // mid-chunk reset at j=37!
        for (int i = 0; i < 70; ++i) pos[80 + i] = i;
        for (int i = 0; i < 140; ++i) pos[150 + i] = 500 + i;
        if (!ctx.check_case("gdn_ragged_midreset", qsl, pos, true)) return 1;
    }
    // Multi-wave wraparound (> 24 AIC cores: 6 seqs x 6 heads = 36 tasks, incl. empty seq)
    {
        std::vector<int32_t> qsl = {0, 70, 70, 200, 330, 410, 550};
        std::vector<int32_t> pos(550);
        for (int s = 0; s < 6; ++s) {
            for (int i = qsl[s]; i < qsl[s + 1]; ++i) {
                pos[i] = (s & 1) ? (100 + (i - qsl[s])) : (i - qsl[s]);
            }
        }
        if (!ctx.check_case("gdn_multiwave_36tasks", qsl, pos, true)) return 1;
    }

    // [3] Single-die microbenchmark
    std::printf("[3] Single-die microbenchmark (x36 layers)\n");
    {
        aclrtEvent e0 = nullptr, e1 = nullptr;
        acl_check_ok(aclrtCreateEvent(&e0), "e0");
        acl_check_ok(aclrtCreateEvent(&e1), "e1");
        struct BenchCase { const char* name; int nseq; int seqlen; int vs; };
        BenchCase bc[] = {
            {"gdn_1x128",  1,  128, 8},
            {"gdn_1x512",  1,  512, 8},
            {"gdn_1x1024", 1, 1024, 8},
            {"gdn_4x1024", 4, 1024, 2},
            {"gdn_1x4096", 1, 4096, 8},
            {"gdn_8x512",  8,  512, 1},
        };
        for (auto& c : bc) {
            int tot = c.nseq * c.seqlen;
            std::vector<int32_t> qsl(c.nseq + 1), sl(c.nseq), gp(tot);
            for (int s = 0; s < c.nseq; ++s) {
                qsl[s] = s * c.seqlen; sl[s] = s;
                for (int t = 0; t < c.seqlen; ++t) gp[s * c.seqlen + t] = t;
            }
            qsl[c.nseq] = tot;
            acl_check_ok(aclrtMemcpy(ctx.d_qsl, qsl.size() * 4, qsl.data(), qsl.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "qsl");
            acl_check_ok(aclrtMemcpy(ctx.d_sl, sl.size() * 4, sl.data(), sl.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "sl");
            acl_check_ok(aclrtMemcpy(ctx.d_pos, gp.size() * 4, gp.data(), gp.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "pos");

            rawops_q4_gdn_rec_desc_t ad{};
            ad.struct_size = sizeof(ad);
            ad.qkv_conv = ctx.d_qkv; ad.qkvzba = ctx.d_zba; ad.ssm_states = ctx.d_ssm_a;
            ad.a_log = ctx.d_al; ad.dt_bias = ctx.d_dt; ad.norm_w = ctx.d_nw;
            ad.y_raw = ctx.d_yr; ad.out_bf16 = ctx.d_out_a;
            ad.qsl_i32 = ctx.d_qsl; ad.req_slots_i32 = ctx.d_sl; ad.positions_i32 = ctx.d_pos;
            ad.num_seqs = c.nseq; ad.num_rows = tot; ad.n_k = GdnTestCtx::NK; ad.n_v = GdnTestCtx::NV;
            ad.conv_dim = GdnTestCtx::CONV_DIM; ad.proj_dim = GdnTestCtx::PROJ_DIM; ad.eps = 1e-6f;
            ad.gate_is_sigmoid = 0; ad.is_decode = 0; ad.v_splits = c.vs; ad.max_aiv = 48;

            rawops_q4_gdn_prefill_cube_desc_t cd{};
            cd.struct_size = sizeof(cd);
            cd.flags = 0u;
            cd.qkv_conv = ctx.d_qkv; cd.qkvzba = ctx.d_zba; cd.ssm_states = ctx.d_ssm_c;
            cd.a_log = ctx.d_al; cd.dt_bias = ctx.d_dt; cd.norm_w = ctx.d_nw;
            cd.y_raw = ctx.d_yr; cd.out_bf16 = ctx.d_out_c;
            cd.qsl_i32 = ctx.d_qsl; cd.req_slots_i32 = ctx.d_sl; cd.positions_i32 = ctx.d_pos;
            cd.ws = ctx.d_ws; cd.ws_bytes = GdnTestCtx::WS_BYTES;
            cd.num_seqs = c.nseq; cd.num_rows = tot; cd.n_k = GdnTestCtx::NK; cd.n_v = GdnTestCtx::NV;
            cd.conv_dim = GdnTestCtx::CONV_DIM; cd.proj_dim = GdnTestCtx::PROJ_DIM; cd.eps = 1e-6f;
            cd.gate_is_sigmoid = 0; cd.max_aic = 24; cd.max_aiv = 48;

            int it = 10;
            for (int i = 0; i < 2; ++i) rawops_q4_gdn_recurrence(&ad, ctx.stream);
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync a");
            acl_check_ok(aclrtRecordEvent(e0, ctx.stream), "e0");
            for (int i = 0; i < it; ++i) rawops_q4_gdn_recurrence(&ad, ctx.stream);
            acl_check_ok(aclrtRecordEvent(e1, ctx.stream), "e1");
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync a2");
            float ms_a = 0; acl_check_ok(aclrtEventElapsedTime(&ms_a, e0, e1), "el a");

            for (int i = 0; i < 2; ++i) rawops_q4_gdn_prefill_cube(&cd, ctx.stream);
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync c");
            acl_check_ok(aclrtRecordEvent(e0, ctx.stream), "e0c");
            for (int i = 0; i < it; ++i) rawops_q4_gdn_prefill_cube(&cd, ctx.stream);
            acl_check_ok(aclrtRecordEvent(e1, ctx.stream), "e1c");
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync c2");
            float ms_c = 0; acl_check_ok(aclrtEventElapsedTime(&ms_c, e0, e1), "el c");

            float usa = ms_a * 1000.0f / it, usc = ms_c * 1000.0f / it;
            std::printf("  %-12s | AIV=%7.1f us (%5.1f ms) | CUBE=%7.1f us (%5.1f ms) | speedup=%5.2fx\n",
                        c.name, usa, usa * 36.0f / 1000.0f, usc, usc * 36.0f / 1000.0f, usa / usc);
        }
    }

    std::printf("ALL GDN CUBE 910C TESTS PASSED!\n");
    return 0;
}
