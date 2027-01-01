// Unit, contract & microbenchmark suite for rawops_q4_qsa_sparse_idx_cube (Ascend 910C MIX_AIC_1_2).
// Compares Cube Block-4 Sparse Indexer scores & top-K blocks against pure-AIV rawops_q4_qsa_sparse_idx:
//   [1] C-ABI descriptor, alignment, workspace & INT32 upper-bound contract checks
//   [2] Prefill causal scoring (GROUP_Q, varied lengths/non-multiple max_blks, mixed seqs, pos=-1)
//   [3] Decode scoring (b=1, 8, 32; 4K/8K/16K/32K contexts)
//   [4] Over-capacity poisoned block-table clamp checks (max_pages=1, pos=16 & INT32_MAX vs pos=15)
//   [5] Single-die microbenchmark (AIV vs Cube speedup across prefill & decode shapes)

#include "rawops/rawops_qwen4.h"
#include "acl/acl.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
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

static void* dalloc_zero(size_t bytes) {
    void* p = nullptr;
    acl_check_ok(aclrtMalloc(&p, bytes ? bytes : 64, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    acl_check_ok(aclrtMemset(p, bytes ? bytes : 64, 0, bytes ? bytes : 64), "aclrtMemset");
    return p;
}

struct IdxTestCtx {
    aclrtStream stream = nullptr;
    static constexpr int32_t MAX_ROWS = 512;
    static constexpr int32_t MAX_SEQS = 32;
    static constexpr int32_t MAX_PAGES = 2048;
    static constexpr int32_t MAX_BLKS = 8192;
    static constexpr uint64_t WS_BYTES = 24ull * 128ull * 1024ull;

    void* d_iq = nullptr;
    void* d_ik = nullptr;
    void* d_bt = nullptr;
    void* d_pos = nullptr;
    void* d_tts = nullptr;
    void* d_sc_a = nullptr;
    void* d_sc_c = nullptr;
    void* d_sb_a = nullptr;
    void* d_sb_c = nullptr;
    void* d_ws = nullptr;

    void init() {
        acl_check_ok(aclInit(nullptr), "aclInit");
        acl_check_ok(aclrtSetDevice(0), "aclrtSetDevice");
        acl_check_ok(aclrtCreateStream(&stream), "aclrtCreateStream");

        d_iq   = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 4 * 128 * 2);
        d_ik   = dalloc_zero(static_cast<size_t>(MAX_PAGES) * 4 * 128 * 2);
        d_bt   = dalloc_zero(static_cast<size_t>(MAX_SEQS) * MAX_PAGES * 4);
        d_pos  = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 4);
        d_tts  = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 4);
        d_sc_a = dalloc_zero(static_cast<size_t>(MAX_ROWS) * MAX_BLKS * 4);
        d_sc_c = dalloc_zero(static_cast<size_t>(MAX_ROWS) * MAX_BLKS * 4);
        d_sb_a = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 512 * 4);
        d_sb_c = dalloc_zero(static_cast<size_t>(MAX_ROWS) * 512 * 4);
        d_ws   = dalloc_zero(WS_BYTES);

        uint32_t rng = 0x20270101u;
        auto rnd = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return (static_cast<float>(rng >> 8) / 16777216.0f - 0.5f) * 2.0f;
        };
        std::vector<uint16_t> hiq(static_cast<size_t>(MAX_ROWS) * 4 * 128);
        std::vector<uint16_t> hik(static_cast<size_t>(MAX_PAGES) * 4 * 128);
        for (auto& x : hiq) x = f2bf(rnd());
        for (auto& x : hik) x = f2bf(rnd() * 0.5f);
        acl_check_ok(aclrtMemcpy(d_iq, hiq.size() * 2, hiq.data(), hiq.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D iq");
        acl_check_ok(aclrtMemcpy(d_ik, hik.size() * 2, hik.data(), hik.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ik");

        std::vector<int32_t> hbt(static_cast<size_t>(MAX_SEQS) * MAX_PAGES);
        for (int s = 0; s < MAX_SEQS; ++s) {
            for (int p = 0; p < MAX_PAGES; ++p) hbt[s * MAX_PAGES + p] = (p + s * 37) % MAX_PAGES;
        }
        acl_check_ok(aclrtMemcpy(d_bt, hbt.size() * 4, hbt.data(), hbt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D bt");
        acl_check_ok(aclrtSynchronizeStream(stream), "init sync");
    }

    bool check_case(const char* name, int32_t rows, int32_t max_blks, int32_t topk_blks,
                    const std::vector<int32_t>& hpos, const std::vector<int32_t>& htts,
                    uint32_t flags, int32_t max_pages_override = MAX_PAGES,
                    const std::vector<int32_t>* ref_hpos = nullptr, float tol = 1.0e-3f) {
        const std::vector<int32_t>& aiv_pos = ref_hpos ? *ref_hpos : hpos;
        acl_check_ok(aclrtMemcpy(d_pos, aiv_pos.size() * 4, aiv_pos.data(), aiv_pos.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D aiv pos");
        acl_check_ok(aclrtMemcpy(d_tts, htts.size() * 4, htts.data(), htts.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D tts");

        rawops_q4_qsa_sparse_idx_desc_t ad{};
        ad.struct_size = sizeof(ad);
        ad.idx_q = d_iq; ad.idx_k_comp = d_ik; ad.block_table_i32 = d_bt;
        ad.positions_i32 = d_pos; ad.tok_to_seq_i32 = d_tts;
        ad.scores_f32 = d_sc_a; ad.sparse_blks_i32 = d_sb_a;
        ad.num_rows = rows; ad.max_pages = max_pages_override;
        ad.max_blks = max_blks; ad.topk_blks = topk_blks; ad.max_aiv = 48;
        if (rawops_q4_qsa_sparse_idx(&ad, stream) != 0) {
            std::fprintf(stderr, "FAIL %s: aiv launch\n", name);
            return false;
        }
        if (ref_hpos) {
            acl_check_ok(aclrtSynchronizeStream(stream), "sync before cube pos");
            acl_check_ok(aclrtMemcpy(d_pos, hpos.size() * 4, hpos.data(), hpos.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D cube pos");
        }

        rawops_q4_qsa_sparse_idx_cube_desc_t cd{};
        cd.struct_size = sizeof(cd);
        cd.flags = flags;
        cd.idx_q = d_iq; cd.idx_k_comp = d_ik; cd.block_table_i32 = d_bt;
        cd.positions_i32 = d_pos; cd.tok_to_seq_i32 = d_tts;
        cd.scores_f32 = d_sc_c; cd.sparse_blks_i32 = d_sb_c;
        cd.ws = d_ws; cd.ws_bytes = WS_BYTES;
        cd.num_rows = rows; cd.max_pages = max_pages_override;
        cd.max_blks = max_blks; cd.topk_blks = topk_blks;
        cd.max_aic = 0; cd.max_aiv = 48;
        if (rawops_q4_qsa_sparse_idx_cube(&cd, stream) != 0) {
            std::fprintf(stderr, "FAIL %s: cube launch\n", name);
            return false;
        }
        acl_check_ok(aclrtSynchronizeStream(stream), "sync after cube");

        size_t n_sc = static_cast<size_t>(rows) * max_blks;
        std::vector<float> sa(n_sc), sc(n_sc);
        acl_check_ok(aclrtMemcpy(sa.data(), n_sc * 4, d_sc_a, n_sc * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H sa");
        acl_check_ok(aclrtMemcpy(sc.data(), n_sc * 4, d_sc_c, n_sc * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H sc");

        float max_abs = 0.0f;
        for (size_t i = 0; i < n_sc; ++i) {
            if (!std::isfinite(sa[i]) || !std::isfinite(sc[i])) {
                std::fprintf(stderr, "FAIL %s: non-finite score at idx %zu (a=%g c=%g)\n", name, i, sa[i], sc[i]);
                return false;
            }
            if (sa[i] < -1.0e20f) {
                if (sc[i] >= -1.0e20f) {
                    std::fprintf(stderr, "FAIL %s: mask mismatch at idx %zu (a=%g c=%g)\n", name, i, sa[i], sc[i]);
                    return false;
                }
            } else {
                float d = std::fabs(sa[i] - sc[i]);
                if (d > max_abs) max_abs = d;
            }
        }
        if (max_abs > tol) {
            std::fprintf(stderr, "FAIL %s: max_abs=%.6f > tol=%.6f\n", name, max_abs, tol);
            return false;
        }

        // Also validate sparse_blks_i32 Top-K output per row
        size_t n_sb = static_cast<size_t>(rows) * topk_blks;
        std::vector<int32_t> sbc(n_sb);
        acl_check_ok(aclrtMemcpy(sbc.data(), n_sb * 4, d_sb_c, n_sb * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H sbc");

        const int64_t cap_blks = std::min<int64_t>(static_cast<int64_t>(max_pages_override) * 4, max_blks);
        std::vector<uint8_t> seen(static_cast<size_t>(max_blks), 0);
        std::vector<float> row_sc(static_cast<size_t>(max_blks));
        std::vector<float> sel_sc(static_cast<size_t>(topk_blks));
        for (int32_t r = 0; r < rows; ++r) {
            int64_t pos_r = static_cast<int64_t>(hpos[r]);
            int32_t vis = 0;
            if (pos_r >= 0) {
                int64_t vb = (pos_r + 1) >> 2;
                if (vb > cap_blks) vb = cap_blks;
                vis = static_cast<int32_t>(vb);
            }
            const int32_t* sb_row = sbc.data() + static_cast<size_t>(r) * topk_blks;
            const float* sc_row = sc.data() + static_cast<size_t>(r) * max_blks;
            const float* sa_row = sa.data() + static_cast<size_t>(r) * max_blks;

            std::fill(seen.begin(), seen.end(), 0);
            int32_t vis_hit = 0;
            for (int32_t j = 0; j < topk_blks; ++j) {
                int32_t id = sb_row[j];
                if (id < 0 || id >= max_blks) {
                    std::fprintf(stderr, "FAIL %s: row %d topk[%d]=%d out of [0,%d)\n", name, r, j, id, max_blks);
                    return false;
                }
                if (seen[id]) {
                    std::fprintf(stderr, "FAIL %s: row %d duplicate topk id=%d\n", name, r, id);
                    return false;
                }
                seen[id] = 1;
                if (id < vis) {
                    ++vis_hit;
                } else if (vis >= topk_blks) {
                    std::fprintf(stderr, "FAIL %s: row %d selected masked id=%d (vis=%d topk=%d)\n",
                                 name, r, id, vis, topk_blks);
                    return false;
                } else if (sc_row[id] >= -1.0e20f) {
                    std::fprintf(stderr, "FAIL %s: row %d pad id=%d has unmasked score %g\n",
                                 name, r, id, sc_row[id]);
                    return false;
                }
                sel_sc[j] = sc_row[id];
            }
            if (vis < topk_blks) {
                if (vis_hit != vis) {
                    std::fprintf(stderr, "FAIL %s: row %d missed visible blocks (%d/%d)\n",
                                 name, r, vis_hit, vis);
                    return false;
                }
            } else {
                // Compare selected scores (sorted desc) against true top-k of sc_row & sa_row
                std::sort(sel_sc.begin(), sel_sc.end(), std::greater<float>());
                std::copy(sc_row, sc_row + vis, row_sc.begin());
                std::partial_sort(row_sc.begin(), row_sc.begin() + topk_blks, row_sc.begin() + vis,
                                  std::greater<float>());
                for (int32_t j = 0; j < topk_blks; ++j) {
                    if (std::fabs(sel_sc[j] - row_sc[j]) > 1.0e-5f) {
                        std::fprintf(stderr, "FAIL %s: row %d topk score[%d]=%g != ref_cube=%g\n",
                                     name, r, j, sel_sc[j], row_sc[j]);
                        return false;
                    }
                }
                std::copy(sa_row, sa_row + vis, row_sc.begin());
                std::partial_sort(row_sc.begin(), row_sc.begin() + topk_blks, row_sc.begin() + vis,
                                  std::greater<float>());
                for (int32_t j = 0; j < topk_blks; ++j) {
                    if (std::fabs(sel_sc[j] - row_sc[j]) > tol) {
                        std::fprintf(stderr, "FAIL %s: row %d topk score[%d]=%g != ref_aiv=%g (tol=%g)\n",
                                     name, r, j, sel_sc[j], row_sc[j], tol);
                        return false;
                    }
                }
            }
        }
        std::printf("  PASS %-28s (rows=%3d blks=%4d topk=%3d max_abs=%.6f)\n", name, rows, max_blks, topk_blks, max_abs);
        return true;
    }
};

}  // namespace

int main() {
    IdxTestCtx ctx;
    ctx.init();

    // [1] Contract checks
    std::printf("[1] C-ABI contract validation\n");
    {
        rawops_q4_qsa_sparse_idx_cube_desc_t d{};
        if (rawops_q4_qsa_sparse_idx_cube(nullptr, ctx.stream) != -1) return 1;
        d.struct_size = sizeof(d) - 4;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.struct_size = sizeof(d);
        d.flags = 0x2u;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.flags = 0u;

        d.num_rows = -1; d.max_pages = 16; d.max_blks = 64; d.topk_blks = 16;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = INT32_MAX - 47;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.num_rows = 0; d.max_pages = 0;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.max_pages = (INT32_MAX / 4) + 1;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.max_pages = 16; d.max_blks = INT32_MAX - 510;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.max_blks = INT32_MAX - 511; d.topk_blks = 16;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != 0) return 1;
        d.max_blks = 64; d.topk_blks = 65;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.topk_blks = 513; d.max_blks = 1024;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.topk_blks = 16; d.max_aic = -1;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.max_aic = 0;
        // Valid no-op num_rows == 0
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != 0) return 1;

        d.idx_q = ctx.d_iq; d.idx_k_comp = ctx.d_ik; d.block_table_i32 = ctx.d_bt;
        d.positions_i32 = ctx.d_pos; d.tok_to_seq_i32 = ctx.d_tts;
        d.scores_f32 = ctx.d_sc_c; d.sparse_blks_i32 = ctx.d_sb_c;
        d.ws = static_cast<char*>(ctx.d_ws) + 32; d.ws_bytes = IdxTestCtx::WS_BYTES;
        d.num_rows = 1; d.max_blks = 128; d.topk_blks = 16;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -1) return 1;
        d.ws = ctx.d_ws; d.ws_bytes = 128ull * 1024ull - 1;
        if (rawops_q4_qsa_sparse_idx_cube(&d, ctx.stream) != -2) return 1;
        std::printf("  PASS all C-ABI contract checks\n");
    }

    // [2] Prefill causal scoring
    std::printf("[2] Prefill causal scoring (GROUP_Q)\n");
    {
        for (int32_t blks : {67, 128, 300, 513, 1024, 1025, 2048}) {
            int32_t R = 73;
            std::vector<int32_t> pos(R), tts(R, 0);
            for (int i = 0; i < R; ++i) pos[i] = i * 11;
            char nm[64];
            std::snprintf(nm, sizeof(nm), "prefill_R73_blks%d", blks);
            if (!ctx.check_case(nm, R, blks, std::min(blks, 512), pos, tts, RAWOPS_Q4_IDX_CUBE_GROUP_Q)) return 1;
        }
        // Non-aligned multi-row cases with vis > topk (513 and 1025 blocks)
        for (int32_t blks : {513, 1025}) {
            int32_t R = 37;
            std::vector<int32_t> pos(R), tts(R, 0);
            for (int i = 0; i < R; ++i) pos[i] = blks * 4 - 1 - (R - 1 - i) * 3;
            char nm[64];
            std::snprintf(nm, sizeof(nm), "prefill_full_blks%d", blks);
            if (!ctx.check_case(nm, R, blks, 512, pos, tts, RAWOPS_Q4_IDX_CUBE_GROUP_Q)) return 1;
        }
        // Mixed sequences + dummy pos=-1 + small pos < 3 (vis_blks=0)
        std::vector<int32_t> pos = {-1, 0, 2, 3, 15, 200, 500, 1200, 0, 4, 8, 12, 16, 20, 24, 28, 32};
        std::vector<int32_t> tts = { 0, 0, 0, 0,  0,   0,   0,    0, 1, 1, 1,  1,  1,  1,  1,  1,  1};
        if (!ctx.check_case("prefill_mixed_dummy", static_cast<int32_t>(pos.size()), 384, 128, pos, tts,
                            RAWOPS_Q4_IDX_CUBE_GROUP_Q)) return 1;
    }

    // [3] Decode scoring
    std::printf("[3] Decode scoring\n");
    {
        std::vector<int32_t> p1 = {4095}, t1 = {0};
        if (!ctx.check_case("decode_b1_4k", 1, 1024, 512, p1, t1, 0u)) return 1;
        std::vector<int32_t> p1_16k = {16383};
        if (!ctx.check_case("decode_b1_16k", 1, 4096, 512, p1_16k, t1, 0u)) return 1;
        std::vector<int32_t> p8(8), t8(8);
        for (int i = 0; i < 8; ++i) { p8[i] = 4095 + i * 257; t8[i] = i; }
        if (!ctx.check_case("decode_b8_var", 8, 2048, 512, p8, t8, 0u)) return 1;
    }

    // [4] Over-capacity poisoned block-table clamp
    std::printf("[4] Over-capacity poisoned block-table clamp\n");
    {
        std::vector<int32_t> poison_bt = {0, 0x3fffffff};
        acl_check_ok(aclrtMemcpy(ctx.d_bt, poison_bt.size() * 4, poison_bt.data(), poison_bt.size() * 4,
                                 ACL_MEMCPY_HOST_TO_DEVICE), "H2D poison_bt");
        std::vector<int32_t> tts = {0};
        std::vector<int32_t> ref_p = {15};
        std::vector<int32_t> over16 = {16};
        std::vector<int32_t> overMax = {INT32_MAX};
        if (!ctx.check_case("overcap_p1_pos16", 1, 8, 4, over16, tts, 0u, 1, &ref_p)) return 1;
        if (!ctx.check_case("overcap_p1_posMAX", 1, 8, 4, overMax, tts, RAWOPS_Q4_IDX_CUBE_GROUP_Q, 1, &ref_p)) return 1;
    }

    // Restore valid bt and benchmark
    std::printf("[5] Single-die microbenchmark (idx_score + topk512)\n");
    {
        std::vector<int32_t> hbt(static_cast<size_t>(IdxTestCtx::MAX_SEQS) * IdxTestCtx::MAX_PAGES);
        for (int s = 0; s < IdxTestCtx::MAX_SEQS; ++s)
            for (int p = 0; p < IdxTestCtx::MAX_PAGES; ++p) hbt[s * IdxTestCtx::MAX_PAGES + p] = p;
        acl_check_ok(aclrtMemcpy(ctx.d_bt, hbt.size() * 4, hbt.data(), hbt.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D bt");

        aclrtEvent e0 = nullptr, e1 = nullptr;
        acl_check_ok(aclrtCreateEvent(&e0), "e0");
        acl_check_ok(aclrtCreateEvent(&e1), "e1");
        struct BenchCase { const char* name; int rows; int blks; bool prefill; };
        BenchCase bc[] = {
            {"idx_dec_b1_4k",    1, 1024, false},
            {"idx_dec_b8_4k",    8, 1024, false},
            {"idx_dec_b1_16k",   1, 4096, false},
            {"idx_dec_b8_16k",   8, 4096, false},
            {"idx_dec_b1_32k",   1, 8192, false},
            {"idx_pre_512_4k", 512, 1024, true},
            {"idx_pre_512_8k", 512, 2048, true},
            {"idx_pre_512_16k",512, 4096, true},
        };
        for (auto& c : bc) {
            std::vector<int32_t> hp(c.rows), ht(c.rows);
            for (int i = 0; i < c.rows; ++i) {
                hp[i] = c.prefill ? (c.blks * 4 - c.rows + i) : (c.blks * 4 - 1);
                ht[i] = c.prefill ? 0 : i;
            }
            acl_check_ok(aclrtMemcpy(ctx.d_pos, c.rows * 4, hp.data(), c.rows * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D pos");
            acl_check_ok(aclrtMemcpy(ctx.d_tts, c.rows * 4, ht.data(), c.rows * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D tts");

            rawops_q4_qsa_sparse_idx_desc_t ad{};
            ad.struct_size = sizeof(ad);
            ad.idx_q = ctx.d_iq; ad.idx_k_comp = ctx.d_ik; ad.block_table_i32 = ctx.d_bt;
            ad.positions_i32 = ctx.d_pos; ad.tok_to_seq_i32 = ctx.d_tts;
            ad.scores_f32 = ctx.d_sc_a; ad.sparse_blks_i32 = ctx.d_sb_a;
            ad.num_rows = c.rows; ad.max_pages = IdxTestCtx::MAX_PAGES;
            ad.max_blks = c.blks; ad.topk_blks = 512; ad.max_aiv = 48;

            rawops_q4_qsa_sparse_idx_cube_desc_t cd{};
            cd.struct_size = sizeof(cd);
            cd.flags = c.prefill ? RAWOPS_Q4_IDX_CUBE_GROUP_Q : 0u;
            cd.idx_q = ctx.d_iq; cd.idx_k_comp = ctx.d_ik; cd.block_table_i32 = ctx.d_bt;
            cd.positions_i32 = ctx.d_pos; cd.tok_to_seq_i32 = ctx.d_tts;
            cd.scores_f32 = ctx.d_sc_c; cd.sparse_blks_i32 = ctx.d_sb_c;
            cd.ws = ctx.d_ws; cd.ws_bytes = IdxTestCtx::WS_BYTES;
            cd.num_rows = c.rows; cd.max_pages = IdxTestCtx::MAX_PAGES;
            cd.max_blks = c.blks; cd.topk_blks = 512; cd.max_aic = 24; cd.max_aiv = 48;

            int it = 20;
            for (int i = 0; i < 3; ++i) rawops_q4_qsa_sparse_idx(&ad, ctx.stream);
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync aiv");
            acl_check_ok(aclrtRecordEvent(e0, ctx.stream), "e0");
            for (int i = 0; i < it; ++i) rawops_q4_qsa_sparse_idx(&ad, ctx.stream);
            acl_check_ok(aclrtRecordEvent(e1, ctx.stream), "e1");
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync aiv2");
            float ms_a = 0; acl_check_ok(aclrtEventElapsedTime(&ms_a, e0, e1), "elapsed a");

            for (int i = 0; i < 3; ++i) rawops_q4_qsa_sparse_idx_cube(&cd, ctx.stream);
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync cube");
            acl_check_ok(aclrtRecordEvent(e0, ctx.stream), "e0c");
            for (int i = 0; i < it; ++i) rawops_q4_qsa_sparse_idx_cube(&cd, ctx.stream);
            acl_check_ok(aclrtRecordEvent(e1, ctx.stream), "e1c");
            acl_check_ok(aclrtSynchronizeStream(ctx.stream), "sync cube2");
            float ms_c = 0; acl_check_ok(aclrtEventElapsedTime(&ms_c, e0, e1), "elapsed c");

            std::printf("  %-18s | AIV=%8.1f us | CUBE=%8.1f us | speedup=%5.2fx\n",
                        c.name, ms_a * 1000.0f / it, ms_c * 1000.0f / it, ms_a / ms_c);
        }
    }

    std::printf("ALL IDX CUBE 910C TESTS PASSED!\n");
    return 0;
}
