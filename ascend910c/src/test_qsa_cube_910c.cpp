// Unit & contract verification suite for rawops_q4_qsa_paged_gqa_cube (Ascend 910C MIX_AIC_1_2).
// Compares Cube Paged GQA against the pure-AIV reference rawops_q4_qsa_paged_gqa across:
//   [1] C-ABI descriptor validation & workspace bounds checks
//   [2] Dense causal prefill with Q-row grouping (non-multiple lengths, mixed seqs, dummy pos=-1, varied Hq)
//   [3] Dense decode (num_splits = 1, 3, 16; varied batch & kv lengths)
//   [4] Block-4 sparse long-context (num_splits = 1, 3, 16; open-group tails 0..3, -1 invalid blks, >512 fallback)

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
    if (aclrtMalloc(&p, bytes ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        std::fprintf(stderr, "FATAL: aclrtMalloc(%zu) failed\n", bytes);
        std::exit(2);
    }
    if (aclrtMemset(p, bytes ? bytes : 64, 0, bytes ? bytes : 64) != ACL_SUCCESS) {
        std::fprintf(stderr, "FATAL: aclrtMemset(%zu) failed\n", bytes);
        std::exit(2);
    }
    return p;
}

struct TestCtx {
    aclrtStream stream = nullptr;
    static constexpr int32_t D = 256;
    static constexpr int32_t MAX_ROWS = 1024;
    static constexpr int32_t MAX_HQ = 16;
    static constexpr int32_t MAX_SEQS = 32;
    static constexpr int32_t MAX_PAGES = 256;
    static constexpr int32_t MAX_SPARSE = 600;
    static constexpr uint64_t WS_BYTES = 24ull * 192ull * 1024ull;

    void* d_q = nullptr;
    void* d_g = nullptr;
    void* d_kc = nullptr;
    void* d_vc = nullptr;
    void* d_bt = nullptr;
    void* d_sb = nullptr;
    void* d_pos = nullptr;
    void* d_tts = nullptr;
    void* d_po = nullptr;
    void* d_pm = nullptr;
    void* d_pl = nullptr;
    void* d_oa = nullptr;
    void* d_oc = nullptr;
    void* d_ws = nullptr;

    void init() {
        if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS ||
            aclrtCreateStream(&stream) != ACL_SUCCESS) {
            std::fprintf(stderr, "FATAL: ACL init failed\n");
            std::exit(2);
        }
        d_q   = dalloc_zero(static_cast<size_t>(MAX_ROWS) * MAX_HQ * D * 2);
        d_g   = dalloc_zero(static_cast<size_t>(MAX_ROWS) * MAX_HQ * D * 2);
        d_kc  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * MAX_PAGES * 16 * D * 2);
        d_vc  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * MAX_PAGES * 16 * D * 2);
        d_bt  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * MAX_PAGES * 4);
        d_sb  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * MAX_SPARSE * 4);
        d_pos = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 4);
        d_tts = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 4);
        d_po  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * 16 * MAX_HQ * D * 4);
        d_pm  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * 16 * MAX_HQ * 4);
        d_pl  = dalloc_zero(static_cast<size_t>(MAX_SEQS) * 16 * MAX_HQ * 4);
        d_oa  = dalloc_zero(static_cast<size_t>(MAX_ROWS) * MAX_HQ * D * 2);
        d_oc  = dalloc_zero(static_cast<size_t>(MAX_ROWS) * MAX_HQ * D * 2);
        d_ws  = dalloc_zero(WS_BYTES);

        uint32_t rng = 0x12345678u;
        auto rnd = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return (static_cast<float>(rng >> 8) / 16777216.0f - 0.5f) * 2.0f;
        };

        std::vector<uint16_t> hq(static_cast<size_t>(MAX_ROWS) * MAX_HQ * D);
        std::vector<uint16_t> hg(static_cast<size_t>(MAX_ROWS) * MAX_HQ * D);
        for (auto& x : hq) x = f2bf(rnd());
        for (auto& x : hg) x = f2bf(rnd());
        acl_check_ok(aclrtMemcpy(d_q, hq.size() * 2, hq.data(), hq.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D q");
        acl_check_ok(aclrtMemcpy(d_g, hg.size() * 2, hg.data(), hg.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D g");

        std::vector<uint16_t> hkv(static_cast<size_t>(MAX_PAGES) * 16 * D);
        for (auto& x : hkv) x = f2bf(rnd() * 0.5f);
        for (int s = 0; s < MAX_SEQS; ++s) {
            auto off = static_cast<size_t>(s) * hkv.size() * 2;
            acl_check_ok(aclrtMemcpy(static_cast<char*>(d_kc) + off, hkv.size() * 2, hkv.data(), hkv.size() * 2,
                        ACL_MEMCPY_HOST_TO_DEVICE), "H2D kc");
            acl_check_ok(aclrtMemcpy(static_cast<char*>(d_vc) + off, hkv.size() * 2, hkv.data(), hkv.size() * 2,
                        ACL_MEMCPY_HOST_TO_DEVICE), "H2D vc");
        }
        std::vector<int32_t> hbt(static_cast<size_t>(MAX_SEQS) * MAX_PAGES);
        for (int s = 0; s < MAX_SEQS; ++s) {
            for (int p = 0; p < MAX_PAGES; ++p) hbt[s * MAX_PAGES + p] = s * MAX_PAGES + p;
        }
        acl_check_ok(aclrtMemcpy(d_bt, hbt.size() * 4, hbt.data(), hbt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D bt");
        acl_check_ok(aclrtSynchronizeStream(stream), "init sync");
    }

    bool check_case(const char* name, int32_t rows, int32_t Hq,
                    const std::vector<int32_t>& hpos, const std::vector<int32_t>& htts,
                    const std::vector<int32_t>* hsb, int32_t max_sparse_blks,
                    uint32_t flags, int32_t aiv_sp, int32_t cube_sp,
                    int32_t max_pages_override = MAX_PAGES,
                    const std::vector<int32_t>* ref_hpos = nullptr,
                    float tol = 0.01f) {
        const std::vector<int32_t>& aiv_pos = ref_hpos ? *ref_hpos : hpos;
        acl_check_ok(aclrtMemcpy(d_pos, aiv_pos.size() * 4, aiv_pos.data(), aiv_pos.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D aiv pos");
        acl_check_ok(aclrtMemcpy(d_tts, htts.size() * 4, htts.data(), htts.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D tts");
        if (hsb && !hsb->empty()) {
            acl_check_ok(aclrtMemcpy(d_sb, hsb->size() * 4, hsb->data(), hsb->size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D sb");
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));

        rawops_q4_qsa_gqa_desc_t ad{};
        ad.struct_size = sizeof(ad);
        ad.q = d_q; ad.gate = d_g; ad.k_cache = d_kc; ad.v_cache = d_vc;
        ad.block_table_i32 = d_bt; ad.positions_i32 = d_pos; ad.tok_to_seq_i32 = d_tts;
        ad.sparse_blks_i32 = (max_sparse_blks > 0) ? d_sb : nullptr;
        ad.part_o_f32 = (aiv_sp > 1) ? d_po : nullptr;
        ad.part_m_f32 = (aiv_sp > 1) ? d_pm : nullptr;
        ad.part_l_f32 = (aiv_sp > 1) ? d_pl : nullptr;
        ad.out_bf16 = d_oa;
        ad.num_rows = rows; ad.Hq = Hq; ad.max_pages = max_pages_override;
        ad.max_sparse_blks = max_sparse_blks; ad.num_splits = aiv_sp;
        ad.sm_scale = scale; ad.max_aiv = 48;

        int32_t rc_a = rawops_q4_qsa_paged_gqa(&ad, stream);
        if (rc_a != 0) {
            std::fprintf(stderr, "FAIL %s: rc_a=%d\n", name, rc_a);
            return false;
        }
        if (ref_hpos) {
            acl_check_ok(aclrtSynchronizeStream(stream), "sync before cube pos");
            acl_check_ok(aclrtMemcpy(d_pos, hpos.size() * 4, hpos.data(), hpos.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D cube pos");
        }

        rawops_q4_qsa_gqa_cube_desc_t cd{};
        cd.struct_size = sizeof(cd);
        cd.flags = flags;
        cd.q = d_q; cd.gate = d_g; cd.k_cache = d_kc; cd.v_cache = d_vc;
        cd.block_table_i32 = d_bt; cd.positions_i32 = d_pos; cd.tok_to_seq_i32 = d_tts;
        cd.sparse_blks_i32 = (max_sparse_blks > 0) ? d_sb : nullptr;
        cd.part_o_f32 = (cube_sp > 1) ? d_po : nullptr;
        cd.part_m_f32 = (cube_sp > 1) ? d_pm : nullptr;
        cd.part_l_f32 = (cube_sp > 1) ? d_pl : nullptr;
        cd.out_bf16 = d_oc; cd.ws = d_ws; cd.ws_bytes = WS_BYTES;
        cd.num_rows = rows; cd.Hq = Hq; cd.max_pages = max_pages_override;
        cd.max_sparse_blks = max_sparse_blks; cd.num_splits = cube_sp;
        cd.sm_scale = scale; cd.max_aic = 0; cd.max_aiv = 48;

        int32_t rc_c = rawops_q4_qsa_paged_gqa_cube(&cd, stream);
        if (rc_c != 0) {
            std::fprintf(stderr, "FAIL %s: rc_c=%d\n", name, rc_c);
            return false;
        }
        acl_check_ok(aclrtSynchronizeStream(stream), "sync after cube");
        size_t n = static_cast<size_t>(rows) * Hq * D;
        std::vector<uint16_t> oa(n), oc(n);
        acl_check_ok(aclrtMemcpy(oa.data(), n * 2, d_oa, n * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H oa");
        acl_check_ok(aclrtMemcpy(oc.data(), n * 2, d_oc, n * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H oc");

        float max_abs = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float fa = bf2f(oa[i]), fc = bf2f(oc[i]);
            if (!std::isfinite(fa)) {
                std::fprintf(stderr, "FAIL %s: non-finite ref output at idx %zu\n", name, i);
                return false;
            }
            if (!std::isfinite(fc)) {
                std::fprintf(stderr, "FAIL %s: non-finite cube output at idx %zu\n", name, i);
                return false;
            }
            max_abs = std::max(max_abs, std::fabs(fa - fc));
        }
        if (max_abs > tol) {
            std::fprintf(stderr, "FAIL %s: max_abs=%.6f > tol=%.6f\n", name, max_abs, tol);
            return false;
        }
        std::printf("  PASS %-30s (rows=%4d Hq=%2d sp=%2d max_abs=%.5f)\n",
                    name, rows, Hq, cube_sp, max_abs);
        return true;
    }
};

}  // namespace

int main() {
    TestCtx ctx;
    ctx.init();

    // [1] Contract checks
    std::printf("[1] C-ABI contract validation\n");
    {
        rawops_q4_qsa_gqa_cube_desc_t d{};
        if (rawops_q4_qsa_paged_gqa_cube(nullptr, ctx.stream) != -1) return 1;
        d.struct_size = sizeof(d) - 4;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.struct_size = sizeof(d);
        d.flags = 0x2u;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.flags = 0u;

        // Invalid Hq <= 0 or num_rows < 0 must return -1 even when num_rows == 0
        d.num_rows = 0; d.Hq = 0; d.max_pages = 16; d.num_splits = 1;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.Hq = -1;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.Hq = 3; d.num_rows = -1;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = 0; d.max_pages = 0;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.max_pages = 16; d.max_aic = -1;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.max_aic = 0;
        // Valid no-op num_rows == 0
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != 0) return 1;

        d.q = ctx.d_q; d.gate = ctx.d_g; d.k_cache = ctx.d_kc; d.v_cache = ctx.d_vc;
        d.block_table_i32 = ctx.d_bt; d.positions_i32 = ctx.d_pos; d.tok_to_seq_i32 = ctx.d_tts;
        d.out_bf16 = ctx.d_oc; d.ws = ctx.d_ws; d.ws_bytes = TestCtx::WS_BYTES;
        d.num_rows = 1; d.Hq = 3; d.max_pages = 16; d.num_splits = 1; d.max_aic = 24; d.max_aiv = 48;

        // INT32 upper-bound contract rejections
        d.num_rows = INT32_MAX - 15;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = 1; d.max_pages = (INT32_MAX / 16) + 1;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.max_pages = 16; d.max_sparse_blks = INT32_MAX - 127; d.sparse_blks_i32 = ctx.d_sb;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.max_sparse_blks = 0; d.sparse_blks_i32 = nullptr;

        // Split-K reduce index overflow (num_rows * Hq > INT32_MAX - 48)
        d.num_rows = (INT32_MAX - 48) / 16 + 1; d.Hq = 16; d.num_splits = 2;
        d.part_o_f32 = ctx.d_po; d.part_m_f32 = ctx.d_pm; d.part_l_f32 = ctx.d_pl;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;

        // Task count overflow (num_rows * num_splits > INT32_MAX)
        d.num_rows = (INT32_MAX / 2) + 1; d.Hq = 1; d.num_splits = 2;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = 1; d.Hq = 3; d.num_splits = 1;
        d.part_o_f32 = nullptr; d.part_m_f32 = nullptr; d.part_l_f32 = nullptr;

        // Unaligned ws
        d.ws = static_cast<char*>(ctx.d_ws) + 32;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.ws = ctx.d_ws;

        // Insufficient ws_bytes
        d.ws_bytes = 192ull * 1024ull - 1;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -2) return 1;
        d.ws_bytes = TestCtx::WS_BYTES;

        // Invalid Hq > 16
        d.Hq = 17;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.Hq = 3;

        // Split-K missing part_*
        d.num_splits = 2;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        d.num_splits = 1;

        // Sparse missing pointer
        d.max_sparse_blks = 16;
        if (rawops_q4_qsa_paged_gqa_cube(&d, ctx.stream) != -1) return 1;
        std::printf("  PASS all C-ABI contract checks\n");
    }

    // [2] Dense Prefill with Q-row grouping
    std::printf("[2] Dense causal prefill (GROUP_Q)\n");
    for (int32_t L : {1, 5, 17, 63, 128, 513}) {
        std::vector<int32_t> pos(L), tts(L, 0);
        for (int i = 0; i < L; ++i) pos[i] = i;
        char nm[64];
        std::snprintf(nm, sizeof(nm), "prefill_L%d_Hq3", L);
        if (!ctx.check_case(nm, L, 3, pos, tts, nullptr, 0, RAWOPS_Q4_QSA_CUBE_GROUP_Q, 1, 1)) return 1;
    }
    for (int32_t Hq : {1, 4, 8, 16}) {
        int32_t L = 37;
        std::vector<int32_t> pos(L), tts(L, 0);
        for (int i = 0; i < L; ++i) pos[i] = i;
        char nm[64];
        std::snprintf(nm, sizeof(nm), "prefill_L37_Hq%d", Hq);
        if (!ctx.check_case(nm, L, Hq, pos, tts, nullptr, 0, RAWOPS_Q4_QSA_CUBE_GROUP_Q, 1, 1)) return 1;
    }
    // Mixed sequence chunk + dummy pos=-1 rows
    {
        std::vector<int32_t> pos = {0, 1, -1, 0, 1, 2, 3, 4, 5, 0, 1, 2};
        std::vector<int32_t> tts = {0, 0,  0, 1, 1, 1, 1, 1, 1, 2, 2, 2};
        if (!ctx.check_case("prefill_mixed_seqs_dummy", 12, 3, pos, tts, nullptr, 0,
                            RAWOPS_Q4_QSA_CUBE_GROUP_Q, 1, 1)) return 1;
    }

    // [3] Dense Decode (flags=0, split-K & non-split-K)
    std::printf("[3] Dense decode\n");
    {
        std::vector<int32_t> p1 = {127}, t1 = {0};
        if (!ctx.check_case("decode_b1_kv128_sp1",  1, 3, p1, t1, nullptr, 0, 0u, 16, 1)) return 1;
        if (!ctx.check_case("decode_b1_kv128_sp16", 1, 3, p1, t1, nullptr, 0, 0u, 16, 16)) return 1;
        std::vector<int32_t> p8(8, 511), t8(8);
        for (int i = 0; i < 8; ++i) t8[i] = i;
        if (!ctx.check_case("decode_b8_kv512_sp3",  8, 3, p8, t8, nullptr, 0, 0u, 6, 3)) return 1;
        std::vector<int32_t> p32(32), t32(32);
        for (int i = 0; i < 32; ++i) { p32[i] = 64 + i * 17; t32[i] = i; }
        if (!ctx.check_case("decode_b32_var_kv", 32, 3, p32, t32, nullptr, 0, 0u, 1, 1)) return 1;
    }

    // [4] Sparse Block-4 Long-Context (tails 0..3, -1 invalid blks, >512 fallback)
    std::printf("[4] Sparse Block-4 long-context\n");
    for (int tail = 0; tail < 4; ++tail) {
        int32_t vis = 4088 + tail;
        std::vector<int32_t> pos = {vis - 1}, tts = {0};
        std::vector<int32_t> sb(512);
        for (int k = 0; k < 512; ++k) sb[k] = (k % 19 == 0) ? -1 : ((k * 2) % (vis >> 2));
        char nm[64];
        std::snprintf(nm, sizeof(nm), "sparse_b1_tail%d_sp16", tail);
        if (!ctx.check_case(nm, 1, 3, pos, tts, &sb, 512, 0u, 16, 16)) return 1;
    }
    {
        // Multi-seq sparse with max_sparse_blks = 560 (> 512 UB cache cap fallback!)
        int32_t B = 8, SB = 560;
        std::vector<int32_t> pos(B, 4094), tts(B);
        std::vector<int32_t> sb(B * SB);
        for (int s = 0; s < B; ++s) {
            tts[s] = s;
            for (int k = 0; k < SB; ++k) sb[s * SB + k] = (k * 7 + s) % 1020;
        }
        if (!ctx.check_case("sparse_b8_sb560_sp3", B, 3, pos, tts, &sb, SB, 0u, 6, 3)) return 1;
    }
    {
        // Sparse & dense over-capacity clamp: max_pages = 1 (capacity 16 tokens), pos = 16 (vis=17) and INT32_MAX!
        // Poison bt[1] with an out-of-range physical page so any OOB read at pg==max_pages faults immediately.
        std::vector<int32_t> poison_bt = {0, 0x3fffffff};
        acl_check_ok(aclrtMemcpy(ctx.d_bt, poison_bt.size() * 4, poison_bt.data(), poison_bt.size() * 4,
                                 ACL_MEMCPY_HOST_TO_DEVICE), "H2D poison_bt");
        std::vector<int32_t> tts = {0};
        std::vector<int32_t> sb = {0, 1, 2, 3, 4, 5, -1, 0};  // blks >= 4 must be ignored
        std::vector<int32_t> ref_pos = {15};
        std::vector<int32_t> over_pos16 = {16};
        std::vector<int32_t> over_posmax = {INT32_MAX};
        if (!ctx.check_case("sparse_overcap_p1_pos16", 1, 3, over_pos16, tts, &sb, 8, 0u, 1, 1, 1, &ref_pos)) return 1;
        if (!ctx.check_case("sparse_overcap_p1_pos16_sp4", 1, 3, over_pos16, tts, &sb, 8, 0u, 1, 4, 1, &ref_pos)) return 1;
        if (!ctx.check_case("sparse_overcap_p1_posMAX", 1, 3, over_posmax, tts, &sb, 8, 0u, 1, 1, 1, &ref_pos)) return 1;
        // Dense over-capacity clamp: max_pages = 1, pos = 16 & INT32_MAX vs truncated pos = 15
        if (!ctx.check_case("dense_overcap_p1_pos16", 1, 3, over_pos16, tts, nullptr, 0, 0u, 1, 1, 1, &ref_pos)) return 1;
        if (!ctx.check_case("dense_overcap_p1_posMAX", 1, 3, over_posmax, tts, nullptr, 0, RAWOPS_Q4_QSA_CUBE_GROUP_Q, 1, 1, 1, &ref_pos)) return 1;
    }

    std::printf("ALL QSA CUBE 910C TESTS PASSED!\n");
    return 0;
}
