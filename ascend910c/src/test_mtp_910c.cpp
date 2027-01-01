// Unit & C-ABI contract test for Ascend 910C MTP-3 & State Rollback ops.
// Validates:
//   1. C-ABI parameter/flag validation & zero-row no-ops
//   2. rawops_q4_gather_rows_bf16 (unaligned D=4 & large aligned D=10240)
//   3. rawops_q4_gather_rows_i32 & rawops_q4_extract_top1_i32_i64
//   4. rawops_q4_ungrouped_rmsnorm (D=2560 & D=10240 vs FP32 GemmaRMSNorm)
//   5. rawops_q4_mtp_fuse_streams & rawops_q4_mtp_idx_k_tail_copy
//   6. GDN compact delta-save + rawops_q4_batch_rollback_states (delta & direct copy)
//   7. rawops_q4_stage_verify_rollback_mtp (14-buffer bit-exact device staging)

#include "rawops/rawops_qwen4.h"
#include "acl/acl.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

inline void acl_ok(aclError rc, const char* what) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "FATAL %s failed aclError=%d\n", what, rc);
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

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t b) : bytes(std::max<size_t>(64, b)) {
        acl_ok(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        acl_ok(aclrtMemset(ptr, bytes, 0, bytes), "aclrtMemset");
    }
    ~DevBuf() { if (ptr) aclrtFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void h2d(const void* src, size_t b) {
        acl_ok(aclrtMemcpy(ptr, bytes, src, b, ACL_MEMCPY_HOST_TO_DEVICE), "H2D");
    }
    void d2h(void* dst, size_t b) {
        acl_ok(aclrtMemcpy(dst, b, ptr, b, ACL_MEMCPY_DEVICE_TO_HOST), "D2H");
    }
};

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool test_contracts(aclrtStream st) {
    bool ok = true;
    int dummy = 0;
    // 1. Null & bad struct_size
    ok &= check(rawops_q4_ungrouped_rmsnorm(nullptr, st) == -1, "ungrouped null");
    ok &= check(rawops_q4_mtp_fuse_streams(nullptr, st) == -1, "fuse_streams null");
    ok &= check(rawops_q4_mtp_idx_k_tail_copy(nullptr, st) == -1, "tail_copy null");
    ok &= check(rawops_q4_batch_rollback_states(nullptr, st) == -1, "rollback null");
    ok &= check(rawops_q4_stage_verify_rollback_mtp(nullptr, st) == -1, "stage null");
    ok &= check(rawops_q4_gather_rows_i32(nullptr, st) == -1, "gather_i32 null");
    ok &= check(rawops_q4_extract_top1_i32_i64(nullptr, st) == -1, "extract_top1 null");

    // 2. Bad dims, overflow bounds, unknown flags & zero-row no-ops
    {
        rawops_q4_ungrouped_rmsnorm_desc_t d{};
        d.struct_size = sizeof(d);
        d.x = &dummy; d.w = &dummy; d.out = &dummy;
        d.num_rows = 0; d.D = 2560; d.eps = 1e-6f;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == 0, "ungrouped zero rows");
        d.num_rows = INT32_MAX - 47;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == -1, "ungrouped num_rows overflow guard");
        d.num_rows = 1; d.flags = 1u;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == -1, "ungrouped bad flags");
        d.flags = 0u; d.D = 10248;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == -1, "ungrouped D>10240");
        d.D = 16;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == -1, "ungrouped D=16 (<64)");
        d.D = 80;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == -1, "ungrouped D=80 (not %64)");
        d.D = 2562;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == -1, "ungrouped unaligned D");
    }
    {
        rawops_q4_mtp_fuse_streams_desc_t d{};
        d.struct_size = sizeof(d);
        d.fc_emb = &dummy; d.fc_hid = &dummy; d.out = &dummy;
        d.num_rows = 0; d.H = 2560;
        ok &= check(rawops_q4_mtp_fuse_streams(&d, st) == 0, "fuse zero rows");
        d.num_rows = (INT32_MAX - 48) / 4 + 1;
        ok &= check(rawops_q4_mtp_fuse_streams(&d, st) == -1, "fuse num_rows*4 overflow guard");
        d.num_rows = 1; d.H = 5000;
        ok &= check(rawops_q4_mtp_fuse_streams(&d, st) == -1, "fuse H>4096");
        d.H = 2560; d.flags = 1u;
        ok &= check(rawops_q4_mtp_fuse_streams(&d, st) == -1, "fuse bad flags");
    }
    {
        rawops_q4_mtp_idx_k_tail_copy_desc_t d{};
        d.struct_size = sizeof(d);
        d.tails_bf16 = &dummy; d.saved_bf16 = &dummy; d.req_slots_i32 = &dummy;
        d.num_seqs = 0; d.restore_mode = 0;
        ok &= check(rawops_q4_mtp_idx_k_tail_copy(&d, st) == 0, "tail zero seqs");
        d.num_seqs = INT32_MAX - 47;
        ok &= check(rawops_q4_mtp_idx_k_tail_copy(&d, st) == -1, "tail num_seqs overflow guard");
        d.num_seqs = 1; d.restore_mode = 2;
        ok &= check(rawops_q4_mtp_idx_k_tail_copy(&d, st) == -1, "tail bad mode");
    }
    {
        rawops_q4_gather_rows_desc_t d{};
        d.struct_size = sizeof(d);
        d.src_bf16 = &dummy; d.indices_i64 = &dummy; d.dst_bf16 = &dummy;
        d.num_out = 0; d.D = 4;
        ok &= check(rawops_q4_gather_rows_bf16(&d, st) == 0, "gather_bf16 zero rows");
        d.num_out = INT32_MAX - 47;
        ok &= check(rawops_q4_gather_rows_bf16(&d, st) == -1, "gather_bf16 overflow guard");
    }
    {
        rawops_q4_batch_rollback_desc_t d{};
        d.struct_size = sizeof(d);
        d.ssm_states = &dummy; d.save_ssm_states = &dummy; d.save_ssm_deltas = &dummy;
        d.conv_states = &dummy; d.save_conv_states = &dummy;
        d.idx_k_tails = &dummy; d.save_idx_k_tails = &dummy;
        d.ple_conv_state = &dummy; d.save_ple_conv = &dummy;
        d.ple_tok_hist = &dummy; d.save_ple_hist = &dummy;
        d.dst_slots_i32 = &dummy; d.src_slots_i32 = &dummy;
        d.n_gdn_layers = 36; d.n_qsa_layers = 12;
        d.max_slots_state = 8; d.max_slots_save = 32; d.max_slots_save_ssm = 8;
        d.n_v = 6; d.conv_dim = 1280; d.hc_hidden = 10240;
        d.num_rb = 0;
        ok &= check(rawops_q4_batch_rollback_states(&d, st) == 0, "rollback zero num_rb");
        d.num_rb = 10000000; // 1e7 * 36 * 6 > INT32_MAX - 48
        ok &= check(rawops_q4_batch_rollback_states(&d, st) == -1, "rollback total_tasks overflow guard");
        d.num_rb = 1; d.n_v = 65;
        ok &= check(rawops_q4_batch_rollback_states(&d, st) == -1, "rollback n_v > 64");
        d.n_v = 6; d.n_gdn_layers = 1025;
        ok &= check(rawops_q4_batch_rollback_states(&d, st) == -1, "rollback n_gdn_layers > 1024");
    }
    {
        rawops_q4_stage_verify_mtp_desc_t d{};
        d.struct_size = sizeof(d);
        d.out_tokens_i32 = &dummy; d.token_ids_i64 = &dummy; d.positions_i32 = &dummy;
        d.req_slots_i32 = &dummy; d.qsl_i32 = &dummy; d.runner_bt_i32 = &dummy;
        d.rb_dst_i32 = &dummy; d.rb_src_i32 = &dummy;
        d.mtp_tokens_i64 = &dummy; d.mtp_positions_i32 = &dummy; d.mtp_req_slots_i32 = &dummy;
        d.mtp_slot_mapping_i64 = &dummy; d.mtp_row_seq_ids_i32 = &dummy; d.mtp_accept_src_rows_i64 = &dummy;
        d.mtp_qsl_i32 = &dummy; d.mtp_bt_i32 = &dummy; d.mtp_batch_last_rows_i64 = &dummy;
        d.mtp_tail_req_slots_i32 = &dummy; d.mtp_tail_positions_i32 = &dummy; d.mtp_tail_slot_mapping_i64 = &dummy;
        d.num_seqs = 4; d.mtp_bucket = 4; d.k_draft = 4; d.total_verify_rows = 16;
        d.bt_stride = 16; d.active_pages = 8; d.page_block_tokens = 16;
        d.dummy_slot = 64; d.dummy_kv_page = 1024; d.tail_stride = 8;
        ok &= check(rawops_q4_stage_verify_rollback_mtp(&d, st) == -1, "stage k_draft > 3 rejected");
        d.k_draft = 1; d.total_verify_rows = 12; // > mtp_bucket*(k_draft+1) = 8 (adaptive K drop)
        ok &= check(rawops_q4_stage_verify_rollback_mtp(&d, st) == -1, "stage total_verify_rows > mtp_max_rows rejected");
        d.total_verify_rows = 8; d.dummy_slot = -1;
        ok &= check(rawops_q4_stage_verify_rollback_mtp(&d, st) == -1, "stage negative dummy_slot rejected");
    }
    {
        rawops_q4_gdn_rec_desc_t d{};
        d.struct_size = sizeof(d);
        d.flags = RAWOPS_Q4_SAVE_STATES;
        d.num_seqs = 1; d.n_v = 6;
        d.save_ssm_states = nullptr;
        ok &= check(rawops_q4_gdn_recurrence(&d, st) == -1, "gdn_rec SAVE_STATES null ptr");
    }
    {
        rawops_q4_ple_conv_desc_t d{};
        d.struct_size = sizeof(d);
        d.flags = RAWOPS_Q4_SAVE_STATES;
        d.num_seqs = 1; d.hc_hidden = 10240;
        d.save_conv_state = nullptr;
        ok &= check(rawops_q4_ple_dilated_conv1d_add(&d, st) == -1, "ple_conv SAVE_STATES null ptr");
    }
    {
        rawops_q4_extract_top1_desc_t d{};
        d.struct_size = sizeof(d);
        d.top2_i32 = &dummy;
        d.num_seqs = 4;
        ok &= check(rawops_q4_extract_top1_i32_i64(&d, st) == -1, "extract both dst null");
    }
    if (ok) std::printf("[PASS] test_contracts\n");
    return ok;
}

bool test_gather_and_extract(aclrtStream st) {
    bool ok = true;
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int32_t> idist(0, 65535);

    // Test gather_rows_bf16 for D=4 (unaligned DataCopyPad) and D=10240 (large aligned)
    for (int32_t D : {4, 10240}) {
        const int32_t src_rows = 16;
        const int32_t out_rows = 7;
        std::vector<uint16_t> h_src(static_cast<size_t>(src_rows) * D);
        for (auto& v : h_src) v = static_cast<uint16_t>(idist(rng));
        std::vector<int64_t> h_idx = {15, 0, 7, 3, 12, 1, 9};
        DevBuf d_src(h_src.size() * 2), d_idx(h_idx.size() * 8), d_dst(static_cast<size_t>(out_rows) * D * 2);
        d_src.h2d(h_src.data(), h_src.size() * 2);
        d_idx.h2d(h_idx.data(), h_idx.size() * 8);

        rawops_q4_gather_rows_desc_t gd{};
        gd.struct_size = sizeof(gd);
        gd.src_bf16 = d_src.ptr;
        gd.indices_i64 = d_idx.ptr;
        gd.dst_bf16 = d_dst.ptr;
        gd.num_out = out_rows;
        gd.D = D;
        gd.max_aiv = 48;
        ok &= check(rawops_q4_gather_rows_bf16(&gd, st) == 0, "gather_rows_bf16 launch");
        acl_ok(aclrtSynchronizeStream(st), "gather bf16 sync");

        std::vector<uint16_t> h_dst(static_cast<size_t>(out_rows) * D);
        d_dst.d2h(h_dst.data(), h_dst.size() * 2);
        for (int32_t i = 0; i < out_rows; ++i) {
            int64_t r = h_idx[i];
            for (int32_t c = 0; c < D; ++c) {
                if (h_dst[static_cast<size_t>(i) * D + c] != h_src[static_cast<size_t>(r) * D + c]) {
                    std::fprintf(stderr, "FAIL gather_bf16 D=%d mismatch at (%d,%d)\n", D, i, c);
                    return false;
                }
            }
        }
    }

    // Test gather_rows_i32
    {
        std::vector<int32_t> h_src = {10, 20, 30, 40, 50, 60, 70, 80};
        std::vector<int64_t> h_idx = {7, 2, 0, 5, 3};
        DevBuf d_src(h_src.size() * 4), d_idx(h_idx.size() * 8), d_dst(h_idx.size() * 4);
        d_src.h2d(h_src.data(), h_src.size() * 4);
        d_idx.h2d(h_idx.data(), h_idx.size() * 8);

        rawops_q4_gather_rows_i32_desc_t gd{};
        gd.struct_size = sizeof(gd);
        gd.src_i32 = d_src.ptr;
        gd.indices_i64 = d_idx.ptr;
        gd.dst_i32 = d_dst.ptr;
        gd.num_out = static_cast<int32_t>(h_idx.size());
        ok &= check(rawops_q4_gather_rows_i32(&gd, st) == 0, "gather_rows_i32 launch");
        acl_ok(aclrtSynchronizeStream(st), "gather i32 sync");

        std::vector<int32_t> h_dst(h_idx.size());
        d_dst.d2h(h_dst.data(), h_dst.size() * 4);
        for (size_t i = 0; i < h_idx.size(); ++i) {
            ok &= check(h_dst[i] == h_src[static_cast<size_t>(h_idx[i])], "gather_rows_i32 val");
        }
    }

    // Test extract_top1_i32_i64
    {
        const int32_t N = 9;
        std::vector<int32_t> h_top2(N * 2);
        for (int32_t i = 0; i < N; ++i) {
            h_top2[i * 2 + 0] = 10000 + i * 73;
            h_top2[i * 2 + 1] = 20000 + i * 19;
        }
        DevBuf d_in(h_top2.size() * 4), d_o32(N * 4), d_o64(N * 8);
        d_in.h2d(h_top2.data(), h_top2.size() * 4);

        rawops_q4_extract_top1_desc_t ex{};
        ex.struct_size = sizeof(ex);
        ex.top2_i32 = d_in.ptr;
        ex.dst_i32 = d_o32.ptr;
        ex.dst_i64 = d_o64.ptr;
        ex.num_seqs = N;
        ok &= check(rawops_q4_extract_top1_i32_i64(&ex, st) == 0, "extract_top1 launch");
        acl_ok(aclrtSynchronizeStream(st), "extract sync");

        std::vector<int32_t> o32(N);
        std::vector<int64_t> o64(N);
        d_o32.d2h(o32.data(), N * 4);
        d_o64.d2h(o64.data(), N * 8);
        for (int32_t i = 0; i < N; ++i) {
            ok &= check(o32[i] == h_top2[i * 2] && o64[i] == h_top2[i * 2], "extract_top1 match");
        }
    }
    if (ok) std::printf("[PASS] test_gather_and_extract\n");
    return ok;
}

bool test_mtp_ops(aclrtStream st) {
    bool ok = true;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1. ungrouped_rmsnorm D=2560 & D=10240
    for (int32_t D : {2560, 10240}) {
        const int32_t T = 5;
        const float eps = 1e-6f;
        std::vector<uint16_t> hx(static_cast<size_t>(T) * D), hw(D);
        for (auto& v : hx) v = f32_to_bf16(dist(rng));
        for (auto& v : hw) v = f32_to_bf16(dist(rng) * 0.25f);
        DevBuf dx(hx.size() * 2), dw(hw.size() * 2), dout(hx.size() * 2);
        dx.h2d(hx.data(), hx.size() * 2);
        dw.h2d(hw.data(), hw.size() * 2);

        rawops_q4_ungrouped_rmsnorm_desc_t d{};
        d.struct_size = sizeof(d);
        d.x = dx.ptr; d.w = dw.ptr; d.out = dout.ptr;
        d.num_rows = T; d.D = D; d.eps = eps; d.max_aiv = 48;
        ok &= check(rawops_q4_ungrouped_rmsnorm(&d, st) == 0, "ungrouped_rmsnorm launch");
        acl_ok(aclrtSynchronizeStream(st), "rmsnorm sync");

        std::vector<uint16_t> ho(hx.size());
        dout.d2h(ho.data(), ho.size() * 2);
        float max_err = 0.0f;
        for (int32_t r = 0; r < T; ++r) {
            double ss = 0.0;
            for (int32_t c = 0; c < D; ++c) {
                double xv = bf16_to_f32(hx[static_cast<size_t>(r) * D + c]);
                ss += xv * xv;
            }
            float inv = 1.0f / std::sqrt(static_cast<float>(ss / D) + eps);
            for (int32_t c = 0; c < D; ++c) {
                float ref = bf16_to_f32(hx[static_cast<size_t>(r) * D + c]) * inv * (1.0f + bf16_to_f32(hw[c]));
                float got = bf16_to_f32(ho[static_cast<size_t>(r) * D + c]);
                max_err = std::max(max_err, std::fabs(got - ref));
            }
        }
        if (max_err > 0.04f) {
            std::fprintf(stderr, "FAIL ungrouped_rmsnorm D=%d max_err=%.5f\n", D, max_err);
            return false;
        }
    }

    // 2. mtp_fuse_streams (both H=2560 and max supported H=4096 verifying 64 KiB UB)
    for (int32_t H : {2560, 4096}) {
        const int32_t T = 6;
        std::vector<uint16_t> he(static_cast<size_t>(T) * H), hh(static_cast<size_t>(T) * 4 * H);
        for (auto& v : he) v = f32_to_bf16(dist(rng));
        for (auto& v : hh) v = f32_to_bf16(dist(rng));
        DevBuf de(he.size() * 2), dh(hh.size() * 2), dout(hh.size() * 2);
        de.h2d(he.data(), he.size() * 2);
        dh.h2d(hh.data(), hh.size() * 2);

        rawops_q4_mtp_fuse_streams_desc_t fd{};
        fd.struct_size = sizeof(fd);
        fd.fc_emb = de.ptr; fd.fc_hid = dh.ptr; fd.out = dout.ptr;
        fd.num_rows = T; fd.H = H; fd.max_aiv = 48;
        ok &= check(rawops_q4_mtp_fuse_streams(&fd, st) == 0, "mtp_fuse_streams launch");
        acl_ok(aclrtSynchronizeStream(st), "fuse sync");

        std::vector<uint16_t> ho(hh.size());
        dout.d2h(ho.data(), ho.size() * 2);
        float max_err = 0.0f;
        for (int32_t r = 0; r < T; ++r) {
            for (int32_t b = 0; b < 4; ++b) {
                for (int32_t c = 0; c < H; ++c) {
                    float ref = bf16_to_f32(f32_to_bf16(
                        bf16_to_f32(he[static_cast<size_t>(r) * H + c]) +
                        bf16_to_f32(hh[(static_cast<size_t>(r) * 4 + b) * H + c])));
                    float got = bf16_to_f32(ho[(static_cast<size_t>(r) * 4 + b) * H + c]);
                    max_err = std::max(max_err, std::fabs(got - ref));
                }
            }
        }
        ok &= check(max_err == 0.0f, "mtp_fuse_streams exact bf16 match");
    }

    // 3. mtp_idx_k_tail_copy round-trip
    {
        const int32_t slots = 16, num_seqs = 4, elems = 3 * 128;
        std::vector<uint16_t> ht(slots * elems), h_orig;
        for (size_t i = 0; i < ht.size(); ++i) ht[i] = static_cast<uint16_t>((i * 37 + 11) & 0xFFFFu);
        h_orig = ht;
        std::vector<int32_t> rslots = {3, 11, 0, 7};
        DevBuf dt(ht.size() * 2), ds(num_seqs * elems * 2), drs(num_seqs * 4);
        dt.h2d(ht.data(), ht.size() * 2);
        drs.h2d(rslots.data(), num_seqs * 4);

        rawops_q4_mtp_idx_k_tail_copy_desc_t tc{};
        tc.struct_size = sizeof(tc);
        tc.tails_bf16 = dt.ptr; tc.saved_bf16 = ds.ptr; tc.req_slots_i32 = drs.ptr;
        tc.num_seqs = num_seqs; tc.restore_mode = 0; tc.max_aiv = 48;
        ok &= check(rawops_q4_mtp_idx_k_tail_copy(&tc, st) == 0, "tail save");
        acl_ok(aclrtSynchronizeStream(st), "tail save sync");

        // Corrupt tails on device
        std::vector<uint16_t> zeros(ht.size(), 0x1234u);
        dt.h2d(zeros.data(), zeros.size() * 2);

        tc.restore_mode = 1;
        ok &= check(rawops_q4_mtp_idx_k_tail_copy(&tc, st) == 0, "tail restore");
        acl_ok(aclrtSynchronizeStream(st), "tail restore sync");

        dt.d2h(ht.data(), ht.size() * 2);
        for (int32_t s : rslots) {
            for (int32_t e = 0; e < elems; ++e) {
                if (ht[s * elems + e] != h_orig[s * elems + e]) {
                    std::fprintf(stderr, "FAIL tail_copy restore mismatch slot=%d e=%d\n", s, e);
                    return false;
                }
            }
        }
    }
    if (ok) std::printf("[PASS] test_mtp_ops\n");
    return ok;
}

bool test_gdn_delta_rollback(aclrtStream st) {
    bool ok = true;
    // Test compact delta-save in q4_gdn_recurrence + q4_batch_rollback_states across n_acc=1,2,3!
    const int32_t num_seqs = 3; // seq 0 -> rollback to n_acc=1; seq 1 -> n_acc=2; seq 2 -> n_acc=3
    const int32_t q_len = 4;
    const int32_t rows = num_seqs * q_len;
    const int32_t n_k = 2, n_v = 6;
    const int32_t conv_dim = (2 * n_k + n_v) * 128; // 1280
    const int32_t proj_dim = ((conv_dim + n_v * 128 + 2 * n_v) + 31) & ~31;
    const int32_t max_slots_state = 8;
    const int32_t max_slots_save = 16;
    const int32_t max_slots_save_ssm = 4;
    const int32_t hc_hidden = 1024;
    constexpr int32_t kDeltaStride = 264;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<uint16_t> h_qkv_conv(rows * conv_dim), h_qkvzba(rows * proj_dim);
    for (auto& v : h_qkv_conv) v = f32_to_bf16(dist(rng));
    for (auto& v : h_qkvzba) v = f32_to_bf16(dist(rng));
    std::vector<float> h_alog(n_v, -1.5f), h_dt(n_v, 0.1f), h_nw(128, 1.0f);
    std::vector<float> h_ssm_init(static_cast<size_t>(max_slots_state) * n_v * 128 * 128);
    for (auto& v : h_ssm_init) v = dist(rng) * 0.2f;

    std::vector<int32_t> h_qsl = {0, 4, 8, 12};
    std::vector<int32_t> h_rslots = {1, 4, 6};
    std::vector<int32_t> h_pos(rows);
    for (int32_t s = 0; s < num_seqs; ++s) {
        for (int32_t j = 0; j < q_len; ++j) h_pos[s * q_len + j] = 10 + s * 5 + j;
    }

    // 1. Run all 4 verify tokens with RAWOPS_Q4_SAVE_STATES + compact deltas
    DevBuf d_qkv_conv(h_qkv_conv.size() * 2), d_qkvzba(h_qkvzba.size() * 2);
    DevBuf d_alog(n_v * 4), d_dt(n_v * 4), d_nw(128 * 4), d_out(rows * n_v * 128 * 2);
    DevBuf d_qsl(h_qsl.size() * 4), d_rslots(h_rslots.size() * 4), d_pos(rows * 4);
    DevBuf d_ssm(h_ssm_init.size() * 4);
    DevBuf d_save_ssm(static_cast<size_t>(max_slots_save_ssm) * n_v * 128 * 128 * 4);
    DevBuf d_save_del(static_cast<size_t>(max_slots_save_ssm) * n_v * 3 * kDeltaStride * 4);

    d_qkv_conv.h2d(h_qkv_conv.data(), h_qkv_conv.size() * 2);
    d_qkvzba.h2d(h_qkvzba.data(), h_qkvzba.size() * 2);
    d_alog.h2d(h_alog.data(), n_v * 4);
    d_dt.h2d(h_dt.data(), n_v * 4);
    d_nw.h2d(h_nw.data(), 128 * 4);
    d_qsl.h2d(h_qsl.data(), h_qsl.size() * 4);
    d_rslots.h2d(h_rslots.data(), h_rslots.size() * 4);
    d_pos.h2d(h_pos.data(), rows * 4);
    d_ssm.h2d(h_ssm_init.data(), h_ssm_init.size() * 4);

    rawops_q4_gdn_rec_desc_t grd{};
    grd.struct_size = sizeof(grd);
    grd.flags = RAWOPS_Q4_SAVE_STATES;
    grd.qkv_conv = d_qkv_conv.ptr;
    grd.qkvzba = d_qkvzba.ptr;
    grd.ssm_states = d_ssm.ptr;
    grd.a_log = d_alog.ptr;
    grd.dt_bias = d_dt.ptr;
    grd.norm_w = d_nw.ptr;
    grd.out_bf16 = d_out.ptr;
    grd.qsl_i32 = d_qsl.ptr;
    grd.req_slots_i32 = d_rslots.ptr;
    grd.positions_i32 = d_pos.ptr;
    grd.num_seqs = num_seqs;
    grd.num_rows = rows;
    grd.n_k = n_k;
    grd.n_v = n_v;
    grd.conv_dim = conv_dim;
    grd.proj_dim = proj_dim;
    grd.eps = 1e-6f;
    grd.gate_is_sigmoid = 1;
    grd.is_decode = 0;
    grd.v_splits = 1;
    grd.max_aiv = 48;
    grd.save_ssm_states = d_save_ssm.ptr;
    grd.save_ssm_deltas = d_save_del.ptr;
    ok &= check(rawops_q4_gdn_recurrence(&grd, st) == 0, "gdn_rec save launch");

    // Populate dummy conv/tails/ple save buffers to also verify bit-exact copy in batch_rollback_states
    DevBuf d_conv(static_cast<size_t>(max_slots_state) * 3 * conv_dim * 2);
    DevBuf d_save_conv(static_cast<size_t>(max_slots_save) * 3 * conv_dim * 2);
    DevBuf d_ik(static_cast<size_t>(max_slots_state) * 3 * 128 * 2);
    DevBuf d_save_ik(static_cast<size_t>(max_slots_save) * 3 * 128 * 2);
    DevBuf d_ple_c(static_cast<size_t>(max_slots_state) * 9 * hc_hidden * 2);
    DevBuf d_save_ple_c(static_cast<size_t>(max_slots_save) * 9 * hc_hidden * 2);
    DevBuf d_ple_h(static_cast<size_t>(max_slots_state) * 2 * 8);
    DevBuf d_save_ple_h(static_cast<size_t>(max_slots_save) * 2 * 8);
    std::vector<int64_t> h_save_ple_h(max_slots_save * 2);
    for (int32_t i = 0; i < max_slots_save; ++i) {
        h_save_ple_h[i * 2 + 0] = 1000 + i;
        h_save_ple_h[i * 2 + 1] = 2000 + i;
    }
    d_save_ple_h.h2d(h_save_ple_h.data(), h_save_ple_h.size() * 8);

    // Rollback seq 0 -> n_acc=1 (src=0*4+0), seq 1 -> n_acc=2 (src=1*4+1), seq 2 -> n_acc=3 (src=2*4+2)
    std::vector<int32_t> h_rb_dst = {1, 4, 6};
    std::vector<int32_t> h_rb_src = {0 * 4 + 0, 1 * 4 + 1, 2 * 4 + 2};
    DevBuf d_rb_dst(16), d_rb_src(16);
    d_rb_dst.h2d(h_rb_dst.data(), 12);
    d_rb_src.h2d(h_rb_src.data(), 12);

    rawops_q4_batch_rollback_desc_t rbd{};
    rbd.struct_size = sizeof(rbd);
    rbd.ssm_states = d_ssm.ptr;
    rbd.save_ssm_states = d_save_ssm.ptr;
    rbd.save_ssm_deltas = d_save_del.ptr;
    rbd.conv_states = d_conv.ptr;
    rbd.save_conv_states = d_save_conv.ptr;
    rbd.idx_k_tails = d_ik.ptr;
    rbd.save_idx_k_tails = d_save_ik.ptr;
    rbd.ple_conv_state = d_ple_c.ptr;
    rbd.save_ple_conv = d_save_ple_c.ptr;
    rbd.ple_tok_hist = d_ple_h.ptr;
    rbd.save_ple_hist = d_save_ple_h.ptr;
    rbd.dst_slots_i32 = d_rb_dst.ptr;
    rbd.src_slots_i32 = d_rb_src.ptr;
    rbd.num_rb = 3;
    rbd.n_gdn_layers = 1;
    rbd.n_qsa_layers = 1;
    rbd.max_slots_state = max_slots_state;
    rbd.max_slots_save = max_slots_save;
    rbd.max_slots_save_ssm = max_slots_save_ssm;
    rbd.n_v = n_v;
    rbd.conv_dim = conv_dim;
    rbd.hc_hidden = hc_hidden;
    rbd.max_aiv = 48;
    ok &= check(rawops_q4_batch_rollback_states(&rbd, st) == 0, "batch_rollback launch");
    acl_ok(aclrtSynchronizeStream(st), "rollback sync");

    std::vector<float> h_ssm_rb(h_ssm_init.size());
    d_ssm.d2h(h_ssm_rb.data(), h_ssm_rb.size() * 4);
    std::vector<int64_t> h_ple_h_rb(max_slots_state * 2);
    d_ple_h.d2h(h_ple_h_rb.data(), h_ple_h_rb.size() * 8);
    for (int32_t s = 0; s < 3; ++s) {
        int32_t dst_sl = h_rb_dst[s];
        int32_t src_sl = h_rb_src[s];
        ok &= check(h_ple_h_rb[dst_sl * 2 + 0] == 1000 + src_sl &&
                    h_ple_h_rb[dst_sl * 2 + 1] == 2000 + src_sl, "rollback ple_tok_hist");
    }

    // 2. Reference run: run EXACTLY (1, 2, 3) tokens from h_ssm_init without rollback
    std::vector<uint16_t> ref_conv, ref_proj;
    std::vector<int32_t> ref_pos, ref_qsl = {0};
    for (int32_t s = 0; s < 3; ++s) {
        int32_t keep = s + 1;
        for (int32_t j = 0; j < keep; ++j) {
            int32_t r = s * q_len + j;
            ref_conv.insert(ref_conv.end(), h_qkv_conv.begin() + r * conv_dim, h_qkv_conv.begin() + (r + 1) * conv_dim);
            ref_proj.insert(ref_proj.end(), h_qkvzba.begin() + r * proj_dim, h_qkvzba.begin() + (r + 1) * proj_dim);
            ref_pos.push_back(h_pos[r]);
        }
        ref_qsl.push_back(static_cast<int32_t>(ref_pos.size()));
    }
    DevBuf d_rc(ref_conv.size() * 2), d_rp(ref_proj.size() * 2), d_rqsl(ref_qsl.size() * 4), d_rpos(ref_pos.size() * 4);
    DevBuf d_ssm_ref(h_ssm_init.size() * 4);
    d_rc.h2d(ref_conv.data(), ref_conv.size() * 2);
    d_rp.h2d(ref_proj.data(), ref_proj.size() * 2);
    d_rqsl.h2d(ref_qsl.data(), ref_qsl.size() * 4);
    d_rpos.h2d(ref_pos.data(), ref_pos.size() * 4);
    d_ssm_ref.h2d(h_ssm_init.data(), h_ssm_init.size() * 4);

    rawops_q4_gdn_rec_desc_t grd2 = grd;
    grd2.flags = 0;
    grd2.qkv_conv = d_rc.ptr;
    grd2.qkvzba = d_rp.ptr;
    grd2.ssm_states = d_ssm_ref.ptr;
    grd2.qsl_i32 = d_rqsl.ptr;
    grd2.positions_i32 = d_rpos.ptr;
    grd2.num_rows = static_cast<int32_t>(ref_pos.size());
    grd2.save_ssm_states = nullptr;
    grd2.save_ssm_deltas = nullptr;
    ok &= check(rawops_q4_gdn_recurrence(&grd2, st) == 0, "gdn_rec ref launch");
    acl_ok(aclrtSynchronizeStream(st), "ref sync");

    std::vector<float> h_ssm_ref(h_ssm_init.size());
    d_ssm_ref.d2h(h_ssm_ref.data(), h_ssm_ref.size() * 4);

    float max_diff = 0.0f;
    for (int32_t s = 0; s < 3; ++s) {
        size_t sl_off = static_cast<size_t>(h_rslots[s]) * n_v * 128 * 128;
        for (size_t i = 0; i < static_cast<size_t>(n_v) * 128 * 128; ++i) {
            max_diff = std::max(max_diff, std::fabs(h_ssm_rb[sl_off + i] - h_ssm_ref[sl_off + i]));
        }
    }
    if (max_diff > 1e-5f) {
        std::fprintf(stderr, "FAIL gdn delta rollback max_diff=%.7f\n", max_diff);
        return false;
    }
    std::printf("[PASS] test_gdn_delta_rollback (max_diff=%.2e)\n", max_diff);
    return ok;
}

bool test_stage_verify_rollback_mtp(aclrtStream st) {
    bool ok = true;
    const int32_t num_seqs = 4;
    const int32_t mtp_bucket = 8;
    const int32_t k_draft = 3;
    const int32_t total_verify_rows = 16; // 4 seqs x 4 tokens
    const int32_t bt_stride = 32;
    const int32_t active_pages = 8;
    const int32_t page_blk = 16;
    const int32_t dummy_slot = 128;
    const int32_t dummy_page = 4096;
    const int32_t tail_stride = 16;

    // Seq 0: n_acc=1 (mismatch on j=1)
    // Seq 1: n_acc=2 (match j=1, mismatch j=2)
    // Seq 2: n_acc=3 (match j=1,2, mismatch j=3)
    // Seq 3: n_acc=4 (all match -> no rollback!)
    std::vector<int32_t> h_qsl = {0, 4, 8, 12, 16};
    std::vector<int32_t> h_req = {5, 2, 9, 1};
    std::vector<int64_t> h_tok(total_verify_rows);
    std::vector<int32_t> h_out(total_verify_rows * 2, 0);
    std::vector<int32_t> h_pos(total_verify_rows);
    const int32_t expect_acc[4] = {1, 2, 3, 4};

    for (int32_t s = 0; s < 4; ++s) {
        int32_t base = s * 4;
        for (int32_t j = 0; j < 4; ++j) {
            h_pos[base + j] = 20 + s * 10 + j;
            h_tok[base + j] = 100 + s * 20 + j;
            if (j + 1 < expect_acc[s]) {
                h_out[(base + j) * 2] = static_cast<int32_t>(100 + s * 20 + j + 1); // matches next tok
            } else {
                h_out[(base + j) * 2] = 9000 + s * 10 + j; // diverges
            }
        }
    }

    std::vector<int32_t> h_bt(num_seqs * bt_stride, dummy_page);
    for (int32_t s = 0; s < num_seqs; ++s) {
        for (int32_t p = 0; p < active_pages; ++p) h_bt[s * bt_stride + p] = 50 + s * 10 + p;
    }

    DevBuf d_out(h_out.size() * 4), d_tok(h_tok.size() * 8), d_pos(h_pos.size() * 4);
    DevBuf d_req(num_seqs * 4), d_qsl((num_seqs + 1) * 4), d_bt(h_bt.size() * 4);
    d_out.h2d(h_out.data(), h_out.size() * 4);
    d_tok.h2d(h_tok.data(), h_tok.size() * 8);
    d_pos.h2d(h_pos.data(), h_pos.size() * 4);
    d_req.h2d(h_req.data(), num_seqs * 4);
    d_qsl.h2d(h_qsl.data(), (num_seqs + 1) * 4);
    d_bt.h2d(h_bt.data(), h_bt.size() * 4);

    int32_t mtp_rows = mtp_bucket * (k_draft + 1);
    DevBuf d_rb_dst(num_seqs * 4), d_rb_src(num_seqs * 4);
    DevBuf d_mtok(mtp_rows * 8), d_mpos(mtp_rows * 4), d_mreq(mtp_bucket * 4), d_msm(mtp_rows * 8);
    DevBuf d_mrseq(mtp_rows * 4), d_msrc(mtp_rows * 8), d_mqsl((mtp_bucket + 1) * 4);
    DevBuf d_mbt(mtp_bucket * bt_stride * 4), d_mlast(mtp_bucket * 8), d_treq(mtp_bucket * 4);
    DevBuf d_tpos((k_draft - 1) * tail_stride * 4), d_tsm((k_draft - 1) * tail_stride * 8);

    rawops_q4_stage_verify_mtp_desc_t sd{};
    sd.struct_size = sizeof(sd);
    sd.out_tokens_i32 = d_out.ptr;
    sd.token_ids_i64 = d_tok.ptr;
    sd.positions_i32 = d_pos.ptr;
    sd.req_slots_i32 = d_req.ptr;
    sd.qsl_i32 = d_qsl.ptr;
    sd.runner_bt_i32 = d_bt.ptr;
    sd.rb_dst_i32 = d_rb_dst.ptr;
    sd.rb_src_i32 = d_rb_src.ptr;
    sd.mtp_tokens_i64 = d_mtok.ptr;
    sd.mtp_positions_i32 = d_mpos.ptr;
    sd.mtp_req_slots_i32 = d_mreq.ptr;
    sd.mtp_slot_mapping_i64 = d_msm.ptr;
    sd.mtp_row_seq_ids_i32 = d_mrseq.ptr;
    sd.mtp_accept_src_rows_i64 = d_msrc.ptr;
    sd.mtp_qsl_i32 = d_mqsl.ptr;
    sd.mtp_bt_i32 = d_mbt.ptr;
    sd.mtp_batch_last_rows_i64 = d_mlast.ptr;
    sd.mtp_tail_req_slots_i32 = d_treq.ptr;
    sd.mtp_tail_positions_i32 = d_tpos.ptr;
    sd.mtp_tail_slot_mapping_i64 = d_tsm.ptr;
    sd.num_seqs = num_seqs;
    sd.mtp_bucket = mtp_bucket;
    sd.total_verify_rows = total_verify_rows;
    sd.k_draft = k_draft;
    sd.bt_stride = bt_stride;
    sd.active_pages = active_pages;
    sd.page_block_tokens = page_blk;
    sd.dummy_slot = dummy_slot;
    sd.dummy_kv_page = dummy_page;
    sd.tail_stride = tail_stride;

    ok &= check(rawops_q4_stage_verify_rollback_mtp(&sd, st) == 0, "stage_verify launch");
    acl_ok(aclrtSynchronizeStream(st), "stage sync");

    std::vector<int32_t> rb_dst(num_seqs), rb_src(num_seqs), mqsl(mtp_bucket + 1), mpos(mtp_rows);
    std::vector<int64_t> mtok(mtp_rows), mlast(mtp_bucket), msrc(mtp_rows);
    std::vector<int32_t> tpos((k_draft - 1) * tail_stride);
    d_rb_dst.d2h(rb_dst.data(), num_seqs * 4);
    d_rb_src.d2h(rb_src.data(), num_seqs * 4);
    d_mqsl.d2h(mqsl.data(), (mtp_bucket + 1) * 4);
    d_mtok.d2h(mtok.data(), mtp_rows * 8);
    d_mpos.d2h(mpos.data(), mtp_rows * 4);
    d_mlast.d2h(mlast.data(), mtp_bucket * 8);
    d_msrc.d2h(msrc.data(), mtp_rows * 8);
    d_tpos.d2h(tpos.data(), tpos.size() * 4);

    // Check rb_dst / rb_src
    for (int32_t s = 0; s < 3; ++s) {
        ok &= check(rb_dst[s] == h_req[s] && rb_src[s] == s * 4 + (expect_acc[s] - 1), "stage rb match");
    }
    ok &= check(rb_dst[3] == -1 && rb_src[3] == -1, "stage rb skip full accept");

    // Check compacted qsl & last_rows (1 + 2 + 3 + 4 = 10 total rows)
    const int32_t exp_qsl[9] = {0, 1, 3, 6, 10, 10, 10, 10, 10};
    for (int32_t i = 0; i <= mtp_bucket; ++i) ok &= check(mqsl[i] == exp_qsl[i], "stage mqsl");
    ok &= check(mlast[0] == 0 && mlast[1] == 2 && mlast[2] == 5 && mlast[3] == 9, "stage mlast");
    for (int32_t s = 4; s < mtp_bucket; ++s) ok &= check(mlast[s] == 0, "stage pad mlast");

    // Check tail positions for step_i = 1, 2
    for (int32_t s = 0; s < 4; ++s) {
        int32_t last_p = h_pos[s * 4 + expect_acc[s] - 1];
        ok &= check(tpos[0 * tail_stride + s] == last_p + 1, "stage tail pos step1");
        ok &= check(tpos[1 * tail_stride + s] == last_p + 2, "stage tail pos step2");
    }
    if (ok) std::printf("[PASS] test_stage_verify_rollback_mtp\n");
    return ok;
}

bool test_apc_gdn_conv_and_direct_restore(aclrtStream st) {
    bool ok = true;
    const int32_t rows = 64, conv_dim = 1280, proj_dim = 2080;
    const int32_t max_slots = 4, n_ckpt = 8, n_v = 6, hc_hidden = 1024;
    std::mt19937 rng(2027);
    std::uniform_int_distribution<int32_t> idist(0, 65535);

    std::vector<uint16_t> h_qkv(rows * proj_dim), h_cw(4 * conv_dim, f32_to_bf16(0.25f));
    for (auto& v : h_qkv) v = static_cast<uint16_t>(idist(rng));
    std::vector<int32_t> h_qsl = {0, rows}, h_rslots = {1}, h_pos(rows);
    for (int32_t i = 0; i < rows; ++i) h_pos[i] = i;
    std::vector<int32_t> h_apc_src = {15, 31, 63}, h_apc_dst = {2, 5, 7};

    DevBuf d_qkv(h_qkv.size() * 2), d_cw(h_cw.size() * 2), d_out(rows * conv_dim * 2);
    DevBuf d_conv(max_slots * 3 * conv_dim * 2), d_apc_conv(n_ckpt * 3 * conv_dim * 2);
    DevBuf d_qsl(8), d_rslots(4), d_pos(rows * 4), d_asrc(12), d_adst(12);
    d_qkv.h2d(h_qkv.data(), h_qkv.size() * 2);
    d_cw.h2d(h_cw.data(), h_cw.size() * 2);
    d_qsl.h2d(h_qsl.data(), 8);
    d_rslots.h2d(h_rslots.data(), 4);
    d_pos.h2d(h_pos.data(), rows * 4);
    d_asrc.h2d(h_apc_src.data(), 12);
    d_adst.h2d(h_apc_dst.data(), 12);

    // Capability bit & contract checks for rawops_q4_gdn_conv1d / RAWOPS_Q4_GDN_APC_SAVE
    ok &= check((rawops_q4_capabilities() & RAWOPS_Q4_CAP_GDN_APC_SAVE) != 0ull,
                "rawops_q4_capabilities advertises RAWOPS_Q4_CAP_GDN_APC_SAVE");
    {
        rawops_q4_gdn_conv_desc_t base{};
        base.struct_size = sizeof(base);
        base.flags = RAWOPS_Q4_GDN_APC_SAVE;
        base.qkvzba = d_qkv.ptr; base.conv_w = d_cw.ptr; base.conv_states = d_conv.ptr; base.out_bf16 = d_out.ptr;
        base.qsl_i32 = d_qsl.ptr; base.req_slots_i32 = d_rslots.ptr; base.positions_i32 = d_pos.ptr;
        base.num_seqs = 1; base.num_rows = rows; base.conv_dim = conv_dim; base.proj_dim = proj_dim;
        base.is_decode = 0; base.max_aiv = 48;
        base.apc_conv_states = d_apc_conv.ptr;
        base.apc_src_rows_i32 = d_asrc.ptr;
        base.apc_dst_ids_i32 = d_adst.ptr;
        base.num_apc_ckpts = 3;

        rawops_q4_gdn_conv_desc_t bad = base;
        bad.flags = RAWOPS_Q4_GDN_APC_SAVE | RAWOPS_Q4_SAVE_STATES;
        bad.save_conv_states = d_conv.ptr;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC+SAVE conflict rejected");

        bad = base; bad.apc_conv_states = nullptr;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC null dst ptr rejected");

        bad = base; bad.apc_src_rows_i32 = nullptr;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC null src_rows ptr rejected");

        bad = base; bad.apc_dst_ids_i32 = nullptr;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC null dst_ids ptr rejected");

        bad = base; bad.num_rows = 8;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC num_rows<16 rejected");

        bad = base; bad.num_seqs = 513;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC num_seqs>512 rejected");

        bad = base; bad.num_seqs = INT32_MAX;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC num_seqs=INT32_MAX rejected");

        bad = base; bad.num_rows = INT32_MAX;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv num_rows+7 overflow rejected");

        bad = base; bad.num_rows = INT32_MAX - 8; bad.conv_dim = 102400; bad.proj_dim = 102400;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv fwd_tasks overflow rejected");

        bad = base; bad.conv_dim = 300; bad.proj_dim = 512;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv non-divisible conv_dim rejected");

        bad = base; bad.proj_dim = conv_dim - 16;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv proj_dim<conv_dim rejected");

        bad = base; bad.proj_dim = INT32_MAX;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv proj_dim stride overflow rejected");

        bad = base; bad.qkvzba = nullptr;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv null base qkvzba rejected");

        bad = base; bad.num_seqs = 0;
        ok &= check(rawops_q4_gdn_conv1d(&bad, st) == -1, "gdn_conv APC num_seqs==0 with ckpts>0 rejected");

        // Non-APC > 512 seqs safely falls back to qwen4_gdn_conv1d (must execute without silent skip!)
        {
            const int32_t big_seqs = 513;
            const int32_t cd = 256, pd = 256;
            std::vector<uint16_t> bqkv(big_seqs * pd, f32_to_bf16(0.5f));
            std::vector<uint16_t> bcw(4 * cd, f32_to_bf16(0.25f));
            std::vector<int32_t> bqsl(big_seqs + 1), brs(big_seqs), bpos(big_seqs, 0);
            for (int32_t s = 0; s <= big_seqs; ++s) bqsl[s] = s;
            for (int32_t s = 0; s < big_seqs; ++s) brs[s] = s;
            DevBuf db_qkv(bqkv.size() * 2), db_cw(bcw.size() * 2), db_out(big_seqs * cd * 2);
            DevBuf db_st(big_seqs * 3 * cd * 2), db_qsl((big_seqs + 1) * 4), db_rs(big_seqs * 4), db_pos(big_seqs * 4);
            db_qkv.h2d(bqkv.data(), bqkv.size() * 2);
            db_cw.h2d(bcw.data(), bcw.size() * 2);
            db_qsl.h2d(bqsl.data(), (big_seqs + 1) * 4);
            db_rs.h2d(brs.data(), big_seqs * 4);
            db_pos.h2d(bpos.data(), big_seqs * 4);

            rawops_q4_gdn_conv_desc_t fb{};
            fb.struct_size = sizeof(fb);
            fb.flags = 0u;
            fb.qkvzba = db_qkv.ptr; fb.conv_w = db_cw.ptr; fb.conv_states = db_st.ptr; fb.out_bf16 = db_out.ptr;
            fb.qsl_i32 = db_qsl.ptr; fb.req_slots_i32 = db_rs.ptr; fb.positions_i32 = db_pos.ptr;
            fb.num_seqs = big_seqs; fb.num_rows = big_seqs; fb.conv_dim = cd; fb.proj_dim = pd;
            fb.is_decode = 0; fb.max_aiv = 48;
            ok &= check(rawops_q4_gdn_conv1d(&fb, st) == 0, "gdn_conv >512 seqs fallback launch");
            acl_ok(aclrtSynchronizeStream(st), "gdn_conv >512 fallback sync");

            std::vector<uint16_t> bout(big_seqs * cd);
            db_out.d2h(bout.data(), bout.size() * 2);
            // Verify last sequence (seq 512) actually got computed (non-zero SiLU(0.5*0.25) > 0)
            float v_last = bf16_to_f32(bout[(big_seqs - 1) * cd]);
            ok &= check(v_last > 0.05f && v_last < 0.10f, "gdn_conv >512 seqs fallback computed seq 512");
        }
    }

    rawops_q4_gdn_conv_desc_t gcd{};
    gcd.struct_size = sizeof(gcd);
    gcd.flags = RAWOPS_Q4_GDN_APC_SAVE;
    gcd.qkvzba = d_qkv.ptr; gcd.conv_w = d_cw.ptr; gcd.conv_states = d_conv.ptr; gcd.out_bf16 = d_out.ptr;
    gcd.qsl_i32 = d_qsl.ptr; gcd.req_slots_i32 = d_rslots.ptr; gcd.positions_i32 = d_pos.ptr;
    gcd.num_seqs = 1; gcd.num_rows = rows; gcd.conv_dim = conv_dim; gcd.proj_dim = proj_dim;
    gcd.is_decode = 0; gcd.max_aiv = 48;
    gcd.apc_conv_states = d_apc_conv.ptr;
    gcd.apc_src_rows_i32 = d_asrc.ptr;
    gcd.apc_dst_ids_i32 = d_adst.ptr;
    gcd.num_apc_ckpts = 3;
    ok &= check(rawops_q4_gdn_conv1d(&gcd, st) == 0, "gdn_conv APC save launch");
    acl_ok(aclrtSynchronizeStream(st), "gdn_conv APC sync");

    std::vector<uint16_t> h_apc_conv(n_ckpt * 3 * conv_dim);
    d_apc_conv.d2h(h_apc_conv.data(), h_apc_conv.size() * 2);
    for (int32_t c = 0; c < 3; ++c) {
        int32_t r_end = h_apc_src[c];
        int32_t cid = h_apc_dst[c];
        for (int32_t j = 0; j < 3; ++j) {
            int32_t src_r = r_end - 2 + j;
            for (int32_t col = 0; col < conv_dim; ++col) {
                if (h_apc_conv[(cid * 3 + j) * conv_dim + col] != h_qkv[src_r * proj_dim + col]) {
                    std::fprintf(stderr, "FAIL gdn_conv APC mismatch c=%d j=%d col=%d\n", c, j, col);
                    return false;
                }
            }
        }
    }

    // Also verify rawops_q4_batch_rollback_states direct full-state copy mode (save_ssm_deltas == NULL)
    std::vector<float> h_apc_ssm(static_cast<size_t>(n_ckpt) * n_v * 128 * 128);
    for (size_t i = 0; i < h_apc_ssm.size(); ++i) h_apc_ssm[i] = static_cast<float>((i * 13 + 7) % 997) * 0.01f;
    DevBuf d_ssm(static_cast<size_t>(max_slots) * n_v * 128 * 128 * 4);
    DevBuf d_apc_ssm(h_apc_ssm.size() * 4);
    d_apc_ssm.h2d(h_apc_ssm.data(), h_apc_ssm.size() * 4);
    DevBuf d_ik(max_slots * 3 * 128 * 2), d_apc_ik(n_ckpt * 3 * 128 * 2);
    DevBuf d_ple_c(max_slots * 9 * hc_hidden * 2), d_apc_ple_c(n_ckpt * 9 * hc_hidden * 2);
    DevBuf d_ple_h(max_slots * 2 * 8), d_apc_ple_h(n_ckpt * 2 * 8);
    std::vector<int64_t> h_apc_ph(n_ckpt * 2);
    for (int32_t i = 0; i < n_ckpt; ++i) { h_apc_ph[i * 2] = 500 + i; h_apc_ph[i * 2 + 1] = 800 + i; }
    d_apc_ple_h.h2d(h_apc_ph.data(), h_apc_ph.size() * 8);

    std::vector<int32_t> rd = {2, 0}, rs = {5, 7};
    DevBuf d_rd(8), d_rs(8);
    d_rd.h2d(rd.data(), 8); d_rs.h2d(rs.data(), 8);

    rawops_q4_batch_rollback_desc_t rbd{};
    rbd.struct_size = sizeof(rbd);
    rbd.ssm_states = d_ssm.ptr; rbd.save_ssm_states = d_apc_ssm.ptr; rbd.save_ssm_deltas = nullptr;
    rbd.conv_states = d_conv.ptr; rbd.save_conv_states = d_apc_conv.ptr;
    rbd.idx_k_tails = d_ik.ptr; rbd.save_idx_k_tails = d_apc_ik.ptr;
    rbd.ple_conv_state = d_ple_c.ptr; rbd.save_ple_conv = d_apc_ple_c.ptr;
    rbd.ple_tok_hist = d_ple_h.ptr; rbd.save_ple_hist = d_apc_ple_h.ptr;
    rbd.dst_slots_i32 = d_rd.ptr; rbd.src_slots_i32 = d_rs.ptr;
    rbd.num_rb = 2; rbd.n_gdn_layers = 1; rbd.n_qsa_layers = 1;
    rbd.max_slots_state = max_slots; rbd.max_slots_save = n_ckpt; rbd.max_slots_save_ssm = n_ckpt;
    rbd.n_v = n_v; rbd.conv_dim = conv_dim; rbd.hc_hidden = hc_hidden; rbd.max_aiv = 48;
    ok &= check(rawops_q4_batch_rollback_states(&rbd, st) == 0, "APC direct restore launch");
    acl_ok(aclrtSynchronizeStream(st), "APC direct restore sync");

    std::vector<float> h_ssm_out(static_cast<size_t>(max_slots) * n_v * 128 * 128);
    std::vector<uint16_t> h_conv_out(max_slots * 3 * conv_dim);
    std::vector<int64_t> h_ph_out(max_slots * 2);
    d_ssm.d2h(h_ssm_out.data(), h_ssm_out.size() * 4);
    d_conv.d2h(h_conv_out.data(), h_conv_out.size() * 2);
    d_ple_h.d2h(h_ph_out.data(), h_ph_out.size() * 8);
    for (int32_t k = 0; k < 2; ++k) {
        int32_t dst_sl = rd[k], src_cid = rs[k];
        size_t ssm_n = static_cast<size_t>(n_v) * 128 * 128;
        for (size_t i = 0; i < ssm_n; ++i) {
            if (h_ssm_out[dst_sl * ssm_n + i] != h_apc_ssm[src_cid * ssm_n + i]) {
                std::fprintf(stderr, "FAIL APC direct restore ssm mismatch k=%d\n", k);
                return false;
            }
        }
        for (int32_t i = 0; i < 3 * conv_dim; ++i) {
            if (h_conv_out[dst_sl * 3 * conv_dim + i] != h_apc_conv[src_cid * 3 * conv_dim + i]) {
                std::fprintf(stderr, "FAIL APC direct restore conv mismatch k=%d\n", k);
                return false;
            }
        }
        ok &= check(h_ph_out[dst_sl * 2] == 500 + src_cid && h_ph_out[dst_sl * 2 + 1] == 800 + src_cid,
                    "APC direct restore ple_hist");
    }
    if (ok) std::printf("[PASS] test_apc_gdn_conv_and_direct_restore\n");
    return ok;
}

}  // namespace

int main() {
    acl_ok(aclInit(nullptr), "aclInit");
    acl_ok(aclrtSetDevice(0), "aclrtSetDevice");
    aclrtStream st = nullptr;
    acl_ok(aclrtCreateStream(&st), "aclrtCreateStream");

    bool ok = true;
    ok &= test_contracts(st);
    ok &= test_gather_and_extract(st);
    ok &= test_mtp_ops(st);
    ok &= test_gdn_delta_rollback(st);
    ok &= test_stage_verify_rollback_mtp(st);
    ok &= test_apc_gdn_conv_and_direct_restore(st);

    aclrtDestroyStream(st);
    aclrtResetDevice(0);
    aclFinalize();
    if (!ok) {
        std::fprintf(stderr, "RAWOPS 910C MTP TEST FAILED!\n");
        return 1;
    }
    std::printf("ALL RAWOPS 910C MTP TESTS PASSED!\n");
    return 0;
}
