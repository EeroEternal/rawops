// Zero-Python, Zero-PyTorch, Zero-HCCL Native C++23 DeepSeek-V4.1-Flash W4A8
// Layer-0 Parity Harness & Composite Operator Microbenchmark.
//
// Scope (explicitly a composite operator microbenchmark, NOT a full end-to-end decoder):
//   1. When `--model-dir` is given, loads REAL Layer-0 ModelSlim W4A8 experts directly via mmap
//      (`host/dsv41_w4a8_loader.hpp`) across all `world_size` NPUs (`E_loc` experts/rank) and
//      verifies `rawops_moe_w4a8` numerical parity vs exact CPU reference on rank 0 (`[0, E_loc)`)
//      at T=1 and T=6.
//   2. Captures (when `--graph 1`) & replays a `layers`-iteration composite operator loop per rank:
//        Per iter: synthetic BF16 NZ MLA projections (wq_a, wq_b, wkv, wo_a, wo_b)
//                + HCCS P2P BF16 AllReduce #1 ([2*T, H/2])
//                + synthetic BF16 NZ Router + Shared Expert projections (w13, w2)
//                + Cube W4A8 MoE (rotating 4-slot copies of Layer-0/synthetic W4A8 experts, preset routing)
//                + HCCS P2P BF16 AllReduce #2 ([2*T, H/2])
//      Fixed input `x` is read each iteration; KV-cache/MLA attention, real top-k routing,
//      shared-expert activation/gating, and inter-layer residual propagation are NOT included.
//
// Usage:
//   ./dsv41_runner --lib ./librawops_qwen4_910c.so [--model-dir /path/to/w4a8] [--world 8] [--layers 40] [--graph 1]

#include "ascend_dl.hpp"
#include "dsv41_w4a8_loader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rawops_host;
using namespace dsv41_native;

namespace {

inline void acl_check(aclError rc, const char* what, int rank = -1) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "[FATAL][rank=%d] %s failed with aclError=%d\n", rank, what, rc);
        _exit(2);
    }
}

struct SpinBarrier {
    int total = 1;
    std::atomic<int> arrived{0};
    std::atomic<int> gen{0};

    explicit SpinBarrier(int n) : total(n) {}

    void wait() {
        if (total <= 1) return;
        int g = gen.load(std::memory_order_relaxed);
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == total - 1) {
            arrived.store(0, std::memory_order_relaxed);
            gen.fetch_add(1, std::memory_order_release);
        } else {
            while (gen.load(std::memory_order_acquire) == g) {
                std::this_thread::yield();
            }
        }
    }
};

struct RankCtx {
    int rank = 0;
    aclrtStream stream = nullptr;

    void* p2p_buf = nullptr;
    void* epoch_buf = nullptr;
    void* peer_ptrs_dev = nullptr;

    // Activations & scratch
    void* x = nullptr;
    void* q_a = nullptr;
    void* q_b = nullptr;
    void* kv = nullptr;
    void* o_a = nullptr;
    void* o_b = nullptr;
    void* ar_out = nullptr;
    void* router_out = nullptr;
    void* sh_mid = nullptr;
    void* sh_out = nullptr;

    void* topk_ids = nullptr;
    void* topk_w = nullptr;
    void* num_act = nullptr;
    void* slot_eid = nullptr;
    void* slot_cnt = nullptr;
    void* slot_xsc = nullptr;
    void* tok_map = nullptr;
    void* a13_zz = nullptr;
    void* c13_i32 = nullptr;
    void* a2_zz = nullptr;
    void* a2_sc = nullptr;
    void* c2_i32 = nullptr;
    void* moe_out = nullptr;

    // Rotating cold-HBM weight slots (4 slots x ~1.1 GB = ~4.4 GB/card -> defeats 192 MB L2 cache!)
    static constexpr int SLOTS = 4;
    void* w_qa[SLOTS] = {};
    void* w_qb[SLOTS] = {};
    void* w_kv[SLOTS] = {};
    void* w_oa[SLOTS] = {};
    void* w_ob[SLOTS] = {};
    void* w_rtr[SLOTS] = {};
    void* w_sh13[SLOTS] = {};
    void* w_sh2[SLOTS] = {};
    void* w13_nz[SLOTS] = {};
    void* w13_sc[SLOTS] = {};
    void* w2_nz[SLOTS] = {};
    void* w2_sc[SLOTS] = {};

    double load_s = 0.0;
    double step_ms = 0.0;
    bool parity_ok = true;
};

}  // namespace

int main(int argc, char** argv) {
    const char* lib_path = nullptr;
    const char* model_dir = nullptr;
    int world_size = 8;
    int layers = 40;
    bool layers_override = false;
    bool use_graph = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) lib_path = argv[++i];
        else if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
        else if (std::strcmp(argv[i], "--world") == 0 && i + 1 < argc) world_size = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) { layers = std::atoi(argv[++i]); layers_override = true; }
        else if (std::strcmp(argv[i], "--graph") == 0 && i + 1 < argc) use_graph = (std::atoi(argv[++i]) != 0);
    }
    if (!lib_path) {
        std::fprintf(stderr, "Usage: %s --lib <librawops_qwen4_910c.so> [--model-dir <ds41_w4a8_dir>] [--world 8] [--layers 40] [--graph 1]\n", argv[0]);
        return 1;
    }

    DsV41Config cfg;
    if (model_dir && model_dir[0]) {
        if (!cfg.load_from_dir(model_dir)) {
            std::fprintf(stderr, "[dsv41_runner] FATAL failed to parse %s/config.json\n", model_dir);
            return 1;
        }
        if (!layers_override) layers = cfg.num_hidden_layers;
    }

    AscendRT rt;
    if (!rt.init()) return 1;
    acl_check(rt.aclInit(nullptr), "aclInit");

    uint32_t dev_cnt = 0;
    acl_check(rt.aclrtGetDeviceCount(&dev_cnt), "aclrtGetDeviceCount");

    RawOpsLib ops;
    if (!ops.load(lib_path)) return 1;
    rawops_info_t info{};
    info.struct_size = sizeof(info);
    if (!ops.get_info || ops.get_info(&info) != 0) return 1;
    if (!ops.moe_w4a8 || (info.capabilities & RAWOPS_CAP_MOE_W4A8) == 0u) {
        std::fprintf(stderr, "[dsv41_runner] FATAL library lacks RAWOPS_CAP_MOE_W4A8\n");
        return 1;
    }
    if (!ops.gemm_bf16 || !ops.q4_p2p_ar_bf16) {
        std::fprintf(stderr, "[dsv41_runner] FATAL library lacks gemm_bf16 or q4_p2p_ar_bf16\n");
        return 1;
    }

    const int32_t H = cfg.hidden_size;            // 5120
    const int32_t I = cfg.moe_intermediate_size;  // 2304
    const int32_t E_tot = cfg.n_routed_experts;   // 384
    const int32_t top_k = cfg.num_experts_per_tok;// 6
    const int64_t qb_total = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;  // 32768
    const int64_t oa_total = static_cast<int64_t>(cfg.o_lora_rank) * cfg.o_groups;          // 8192
    const std::vector<int32_t> bench_Ts = {1, 6, 8, 16, 32, 48};
    const int32_t max_bench_T = 48;
    const int32_t max_T = 64;
    const int32_t max_slots = 256;

    if (world_size <= 0 || world_size > 8 || static_cast<uint32_t>(world_size) > dev_cnt || layers <= 0) {
        std::fprintf(stderr, "[dsv41_runner] FATAL invalid --world=%d (supported 1..8, devices=%u) or --layers=%d\n",
                     world_size, dev_cnt, layers);
        return 1;
    }
    if (E_tot <= 0 || (E_tot % world_size) != 0 || (E_tot & 15) != 0) {
        std::fprintf(stderr, "[dsv41_runner] FATAL unsupported E_tot=%d for world=%d\n", E_tot, world_size);
        return 1;
    }
    const int32_t E_loc = E_tot / world_size;
    if (E_loc <= 0 || E_loc > 128 || top_k <= 0 || top_k > 16) {
        std::fprintf(stderr, "[dsv41_runner] FATAL unsupported E_loc=%d (max 128) or top_k=%d (max 16)\n",
                     E_loc, top_k);
        return 1;
    }
    if (H <= 0 || H > 5120 || (H & 255) != 0 || I <= 0 || I > 2560 || (I & 255) != 0) {
        std::fprintf(stderr, "[dsv41_runner] FATAL unsupported W4A8 H=%d (<=5120, %%256==0) or I=%d (<=2560, %%256==0)\n",
                     H, I);
        return 1;
    }
    if (cfg.q_lora_rank <= 0 || (cfg.q_lora_rank & 15) != 0 ||
        cfg.head_dim <= 0 || (cfg.head_dim & 15) != 0 ||
        qb_total <= 0 || (qb_total % world_size) != 0 || ((qb_total / world_size) & 15) != 0 ||
        oa_total <= 0 || (oa_total % world_size) != 0 || ((oa_total / world_size) & 15) != 0) {
        std::fprintf(stderr, "[dsv41_runner] FATAL unsupported MLA dims for world=%d (q_lora=%d head_dim=%d qb_tot=%lld oa_tot=%lld)\n",
                     world_size, cfg.q_lora_rank, cfg.head_dim, (long long)qb_total, (long long)oa_total);
        return 1;
    }
    const int32_t qb_n = static_cast<int32_t>(qb_total / world_size);
    const int32_t oa_n = static_cast<int32_t>(oa_total / world_size);
    const int32_t o_in_k = qb_n;
    const int32_t sh_i = (I / world_size + 15) & ~15;
    if (sh_i <= 0 || (sh_i & 15) != 0) {
        std::fprintf(stderr, "[dsv41_runner] FATAL invalid sh_i=%d\n", sh_i);
        return 1;
    }
    if (world_size > 1) {
        if (!rt.aclrtDeviceCanAccessPeer || !rt.aclrtDeviceEnablePeerAccess) {
            std::fprintf(stderr, "[dsv41_runner] FATAL multi-rank P2P requires aclrtDeviceCanAccessPeer/aclrtDeviceEnablePeerAccess\n");
            return 1;
        }
        const int64_t ar_bytes = static_cast<int64_t>(world_size) * (2LL * max_bench_T) * (H / 2) * 2LL;
        if (ar_bytes > static_cast<int64_t>(RAWOPS_P2P_DATA_SLOT_BYTES)) {
            std::fprintf(stderr, "[dsv41_runner] FATAL P2P AR payload %lld bytes exceeds RAWOPS_P2P_DATA_SLOT_BYTES=%llu for world=%d max_T=%d H=%d\n",
                         (long long)ar_bytes, (unsigned long long)RAWOPS_P2P_DATA_SLOT_BYTES, world_size, max_bench_T, H);
            return 1;
        }
    }
    const bool graph_active = use_graph && rt.has_graph();

    std::printf("=== DeepSeek-V4.1 W4A8 Layer-0 Parity & Composite Op Microbenchmark (Zero-Python / Zero-HCCL) ===\n");
    std::printf("SoC=%s aic=%u aiv=%u world=%d layers=%d H=%d I=%d E=%d(E_loc=%d) top_k=%d lim=%.1f graph=%d model=%s\n",
                info.soc_name, info.aic_cores, info.aiv_cores, world_size, layers,
                H, I, E_tot, E_loc, top_k, cfg.swiglu_limit, graph_active ? 1 : 0,
                (model_dir && model_dir[0]) ? model_dir : "<synthetic>");

    // Allocate & initialize all ranks in parallel
    std::vector<RankCtx> ctxs(static_cast<size_t>(world_size));
    std::vector<void*> peer_bufs(static_cast<size_t>(world_size), nullptr);
    SpinBarrier bar(world_size);

    constexpr size_t P2P_BUF_BYTES = RAWOPS_P2P_BUF_BYTES;
    const size_t w13_nz_bytes = static_cast<size_t>(E_loc) * (2 * I) * H / 2;
    const size_t w13_sc_bytes = static_cast<size_t>(E_loc) * 2 * (2 * I) * 4;
    const size_t w2_nz_bytes  = static_cast<size_t>(E_loc) * H * I / 2;
    const size_t w2_sc_bytes  = static_cast<size_t>(E_loc) * 2 * H * 4;

    std::vector<double> step_ms_results(bench_Ts.size(), 0.0);

    std::vector<std::thread> threads;
    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            auto& c = ctxs[static_cast<size_t>(r)];
            c.rank = r;
            acl_check(rt.aclrtSetDevice(r), "setDevice", r);
            acl_check(rt.aclrtCreateStream(&c.stream), "createStream", r);

            std::vector<void*> owned_dev;
            auto dalloc = [&](size_t bytes, bool p2p = false) -> void* {
                void* p = nullptr;
                size_t sz = std::max<size_t>(bytes, 256);
                acl_check(rt.aclrtMalloc(&p, sz,
                                         p2p ? ACL_MEM_MALLOC_HUGE_FIRST_P2P : ACL_MEM_MALLOC_HUGE_FIRST),
                          "aclrtMalloc", r);
                acl_check(rt.aclrtMemset(p, sz, 0, sz), "aclrtMemset", r);
                owned_dev.push_back(p);
                return p;
            };

            c.p2p_buf   = dalloc(P2P_BUF_BYTES, true);
            c.epoch_buf = dalloc(RAWOPS_P2P_EPOCH_BYTES, true);
            c.peer_ptrs_dev = dalloc(16 * sizeof(uint64_t), true);
            peer_bufs[static_cast<size_t>(r)] = c.p2p_buf;

            // Enable P2P mesh (fail fast if any peer is unreachable or enable fails)
            bar.wait();
            if (world_size > 1) {
                for (int p = 0; p < world_size; ++p) {
                    if (p == r) continue;
                    int32_t can = 0;
                    acl_check(rt.aclrtDeviceCanAccessPeer(&can, r, p), "aclrtDeviceCanAccessPeer", r);
                    if (!can) {
                        std::fprintf(stderr, "[FATAL][rank=%d] P2P peer access unavailable to rank=%d\n", r, p);
                        _exit(2);
                    }
                    acl_check(rt.aclrtDeviceEnablePeerAccess(p, 0), "aclrtDeviceEnablePeerAccess", r);
                }
            }
            std::vector<uint64_t> ptrs_u64(16, 0);
            for (int p = 0; p < world_size; ++p) ptrs_u64[static_cast<size_t>(p)] = reinterpret_cast<uintptr_t>(peer_bufs[static_cast<size_t>(p)]);
            acl_check(rt.aclrtMemcpy(c.peer_ptrs_dev, ptrs_u64.size() * 8, ptrs_u64.data(), ptrs_u64.size() * 8, ACL_MEMCPY_HOST_TO_DEVICE), "peer_ptrs H2D", r);

            // Allocate activations & MoE scratch
            c.x          = dalloc(static_cast<size_t>(max_T) * H * 2);
            c.q_a        = dalloc(static_cast<size_t>(max_T) * cfg.q_lora_rank * 2);
            c.q_b        = dalloc(static_cast<size_t>(max_T) * qb_n * 2);
            c.kv         = dalloc(static_cast<size_t>(max_T) * cfg.head_dim * 2);
            c.o_a        = dalloc(static_cast<size_t>(max_T) * oa_n * 2);
            c.o_b        = dalloc(static_cast<size_t>(max_T) * H * 2);
            c.ar_out     = dalloc(static_cast<size_t>(max_T) * H * 2);
            c.router_out = dalloc(static_cast<size_t>(max_T) * E_tot * 2);
            c.sh_mid     = dalloc(static_cast<size_t>(max_T) * (2 * sh_i) * 2);
            c.sh_out     = dalloc(static_cast<size_t>(max_T) * H * 2);

            c.topk_ids = dalloc(static_cast<size_t>(max_T) * top_k * 4);
            c.topk_w   = dalloc(static_cast<size_t>(max_T) * top_k * 4);
            c.num_act  = dalloc(256);
            c.slot_eid = dalloc(static_cast<size_t>(max_slots) * 2 * 4);
            c.slot_cnt = dalloc(static_cast<size_t>(max_slots) * 4);
            c.slot_xsc = dalloc(static_cast<size_t>(max_slots) * 8 * 4);
            c.tok_map  = dalloc(static_cast<size_t>(max_T) * 16 * 4);
            c.a13_zz   = dalloc(static_cast<size_t>(max_slots) * 16 * (H / 2));
            c.c13_i32  = dalloc(static_cast<size_t>(max_slots) * 16 * (2 * I) * 4);
            c.a2_zz    = dalloc(static_cast<size_t>(max_slots) * 16 * (I / 2));
            c.a2_sc    = dalloc(static_cast<size_t>(max_slots) * 8 * 4);
            c.c2_i32   = dalloc(static_cast<size_t>(max_slots) * 16 * H * 4);
            c.moe_out  = dalloc(static_cast<size_t>(max_T) * H * 2);

            // Load REAL ModelSlim W4A8 Layer-0 experts (if model_dir provided) or deterministic synthetic
            auto lt0 = std::chrono::steady_clock::now();
            PackedW4LayerExperts real_l0;
            bool loaded_real = false;
            if (model_dir && model_dir[0]) {
                st_loader::SafetensorsRepo repo;
                if (!repo.open(model_dir)) {
                    std::fprintf(stderr, "[dsv41_runner][rank=%d] FATAL failed to open safetensors in %s\n", r, model_dir);
                    _exit(2);
                }
                if (!load_dsv41_layer_w4a8_experts(repo, 0, r * E_loc, E_loc, H, I, real_l0, (r == 0))) {
                    std::fprintf(stderr, "[dsv41_runner][rank=%d] FATAL failed to load Layer-0 ModelSlim W4A8 experts\n", r);
                    _exit(2);
                }
                loaded_real = true;
            } else {
                real_l0.w13_nz.assign(w13_nz_bytes, 0x21);
                real_l0.w13_sc.assign(w13_sc_bytes / 4, 0.01f);
                real_l0.w2_nz.assign(w2_nz_bytes, 0x12);
                real_l0.w2_sc.assign(w2_sc_bytes / 4, 0.01f);
            }
            // Small alternating finite BF16 pattern for dense projection weights (prevents zero-shortcut & overflow)
            const size_t max_dense_elems = std::max<size_t>({
                static_cast<size_t>(cfg.q_lora_rank) * H,
                static_cast<size_t>(qb_n) * cfg.q_lora_rank,
                static_cast<size_t>(cfg.head_dim) * H,
                static_cast<size_t>(oa_n) * o_in_k,
                static_cast<size_t>(H) * oa_n,
                static_cast<size_t>(E_tot) * H,
                static_cast<size_t>(2 * sh_i) * H,
                static_cast<size_t>(H) * sh_i,
            });
            std::vector<uint16_t> h_dense(max_dense_elems);
            const uint16_t pos_bf = st_loader::f32_to_bf16_rne(0.002f);
            const uint16_t neg_bf = st_loader::f32_to_bf16_rne(-0.002f);
            for (size_t i = 0; i < max_dense_elems; ++i) h_dense[i] = ((i & 1u) == 0u) ? pos_bf : neg_bf;
            auto fill_dense = [&](void* dst, size_t elems) {
                acl_check(rt.aclrtMemcpy(dst, elems * 2, h_dense.data(), elems * 2, ACL_MEMCPY_HOST_TO_DEVICE), "dense H2D", r);
            };
            for (int s = 0; s < RankCtx::SLOTS; ++s) {
                c.w_qa[s]   = dalloc(static_cast<size_t>(cfg.q_lora_rank) * H * 2);
                c.w_qb[s]   = dalloc(static_cast<size_t>(qb_n) * cfg.q_lora_rank * 2);
                c.w_kv[s]   = dalloc(static_cast<size_t>(cfg.head_dim) * H * 2);
                c.w_oa[s]   = dalloc(static_cast<size_t>(oa_n) * o_in_k * 2);
                c.w_ob[s]   = dalloc(static_cast<size_t>(H) * oa_n * 2);
                c.w_rtr[s]  = dalloc(static_cast<size_t>(E_tot) * H * 2);
                c.w_sh13[s] = dalloc(static_cast<size_t>(2 * sh_i) * H * 2);
                c.w_sh2[s]  = dalloc(static_cast<size_t>(H) * sh_i * 2);
                fill_dense(c.w_qa[s], static_cast<size_t>(cfg.q_lora_rank) * H);
                fill_dense(c.w_qb[s], static_cast<size_t>(qb_n) * cfg.q_lora_rank);
                fill_dense(c.w_kv[s], static_cast<size_t>(cfg.head_dim) * H);
                fill_dense(c.w_oa[s], static_cast<size_t>(oa_n) * o_in_k);
                fill_dense(c.w_ob[s], static_cast<size_t>(H) * oa_n);
                fill_dense(c.w_rtr[s], static_cast<size_t>(E_tot) * H);
                fill_dense(c.w_sh13[s], static_cast<size_t>(2 * sh_i) * H);
                fill_dense(c.w_sh2[s], static_cast<size_t>(H) * sh_i);
                c.w13_nz[s] = dalloc(w13_nz_bytes);
                c.w13_sc[s] = dalloc(w13_sc_bytes);
                c.w2_nz[s]  = dalloc(w2_nz_bytes);
                c.w2_sc[s]  = dalloc(w2_sc_bytes);
                acl_check(rt.aclrtMemcpy(c.w13_nz[s], w13_nz_bytes, real_l0.w13_nz.data(), w13_nz_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "w13 H2D", r);
                acl_check(rt.aclrtMemcpy(c.w13_sc[s], w13_sc_bytes, real_l0.w13_sc.data(), w13_sc_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "w13sc H2D", r);
                acl_check(rt.aclrtMemcpy(c.w2_nz[s], w2_nz_bytes, real_l0.w2_nz.data(), w2_nz_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "w2 H2D", r);
                acl_check(rt.aclrtMemcpy(c.w2_sc[s], w2_sc_bytes, real_l0.w2_sc.data(), w2_sc_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "w2sc H2D", r);
            }
            c.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - lt0).count();

            // Populate deterministic finite inputs & routing
            std::mt19937 rng(2027u + static_cast<uint32_t>(r));
            std::uniform_real_distribution<float> dx(-0.5f, 0.5f);
            std::vector<uint16_t> hx(static_cast<size_t>(max_T) * H);
            for (auto& v : hx) v = st_loader::f32_to_bf16_rne(dx(rng));
            acl_check(rt.aclrtMemcpy(c.x, hx.size() * 2, hx.data(), hx.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "x H2D", r);

            std::vector<int32_t> hids(static_cast<size_t>(max_T) * top_k);
            std::vector<float> htw(static_cast<size_t>(max_T) * top_k, cfg.routed_scaling_factor / top_k);
            for (int32_t t = 0; t < max_T; ++t) {
                for (int32_t k = 0; k < top_k; ++k) {
                    hids[static_cast<size_t>(t) * top_k + k] = (t * 29 + k * 67 + 13) % E_tot;
                }
            }
            acl_check(rt.aclrtMemcpy(c.topk_ids, hids.size() * 4, hids.data(), hids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "ids H2D", r);
            acl_check(rt.aclrtMemcpy(c.topk_w, htw.size() * 4, htw.data(), htw.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "tw H2D", r);

            // Real Layer-0 ModelSlim W4A8 parity verification on rank 0
            if (r == 0 && loaded_real) {
                for (int32_t T_chk : {1, 6}) {
                    // Force all top_k hits into local [0, E_loc) for thorough real-weight parity check
                    std::vector<int32_t> p_ids(static_cast<size_t>(T_chk) * top_k);
                    std::vector<float> p_tw(static_cast<size_t>(T_chk) * top_k, cfg.routed_scaling_factor / top_k);
                    for (int32_t t = 0; t < T_chk; ++t)
                        for (int32_t k = 0; k < top_k; ++k)
                            p_ids[static_cast<size_t>(t) * top_k + k] = (t * 7 + k * 5) % E_loc;
                    acl_check(rt.aclrtMemcpy(c.topk_ids, p_ids.size() * 4, p_ids.data(), p_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "pids H2D", r);

                    rawops_moe_w4a8_desc_t md{};
                    md.struct_size  = sizeof(md);
                    md.flags        = RAWOPS_MOE_W4A8_SCALE_BIAS;
                    md.x            = c.x;
                    md.topk_ids     = c.topk_ids;
                    md.topk_w       = c.topk_w;
                    md.w13_nz       = c.w13_nz[0];
                    md.w13_sc       = c.w13_sc[0];
                    md.w2_nz        = c.w2_nz[0];
                    md.w2_sc        = c.w2_sc[0];
                    md.num_act      = c.num_act;
                    md.slot_eid     = c.slot_eid;
                    md.slot_cnt     = c.slot_cnt;
                    md.slot_xsc     = c.slot_xsc;
                    md.tok_map      = c.tok_map;
                    md.a13_zz       = c.a13_zz;
                    md.c13_i32      = c.c13_i32;
                    md.a2_zz        = c.a2_zz;
                    md.a2_sc        = c.a2_sc;
                    md.c2_i32       = c.c2_i32;
                    md.out          = c.moe_out;
                    md.T            = T_chk;
                    md.H            = H;
                    md.I            = I;
                    md.e_lo         = 0;
                    md.E_loc        = E_loc;
                    md.top_k        = top_k;
                    md.max_slots    = max_slots;
                    md.max_aic      = static_cast<int32_t>(info.aic_cores);
                    md.swiglu_limit = cfg.swiglu_limit;
                    int32_t rc = ops.moe_w4a8(&md, c.stream);
                    acl_check(rt.aclrtSynchronizeStream(c.stream), "parity sync", r);

                    std::vector<uint16_t> hx_sub(hx.begin(), hx.begin() + static_cast<size_t>(T_chk) * H);
                    std::vector<float> ref;
                    cpu_dsv41_moe_w4a8_ref(hx_sub, p_ids, p_tw, real_l0, T_chk, H, I, 0, E_loc, top_k, cfg.swiglu_limit, ref);

                    std::vector<uint16_t> got(static_cast<size_t>(T_chk) * H);
                    acl_check(rt.aclrtMemcpy(got.data(), got.size() * 2, c.moe_out, got.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "parity D2H", r);
                    double dot = 0.0, n1 = 0.0, n2 = 0.0, err2 = 0.0;
                    int64_t nf = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        float a = ref[i], b = st_loader::bf16_to_f32(got[i]);
                        if (!std::isfinite(a) || !std::isfinite(b)) { nf++; continue; }
                        double d = static_cast<double>(a) - static_cast<double>(b);
                        err2 += d * d; dot += static_cast<double>(a) * b;
                        n1 += static_cast<double>(a) * a; n2 += static_cast<double>(b) * b;
                    }
                    double cos = (n1 > 0 && n2 > 0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;
                    double rel_l2 = (n1 > 0) ? std::sqrt(err2 / n1) : 1.0;
                    bool ok = (rc == 0 && nf == 0 && cos >= 0.9995 && rel_l2 <= 0.03);
                    c.parity_ok &= ok;
                    std::printf("[REAL_L0_W4A8_PARITY T=%d] rc=%d cos=%.6f relL2=%.5f %s\n",
                                T_chk, rc, cos, rel_l2, ok ? "PASS" : "FAIL");
                }
                // Restore EP8 uniform routing for benchmark
                acl_check(rt.aclrtMemcpy(c.topk_ids, hids.size() * 4, hids.data(), hids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "ids restore", r);
            }
            bar.wait();

            if (r == 0) {
                if (loaded_real) {
                    std::printf("Loaded Layer-0 real W4A8 experts across %d ranks in %.2fs (%d experts/rank = %d total; parity checked on rank0 L0)\n",
                                world_size, c.load_s, E_loc, E_tot);
                } else {
                    std::printf("Initialized synthetic W4A8 experts across %d ranks in %.2fs (%d experts/rank = %d total; parity skipped without --model-dir)\n",
                                world_size, c.load_s, E_loc, E_tot);
                }
                std::printf("\n--- %d-Layer %d-Rank Composite Op Microbenchmark (mode=%s, fixed x, rotating L0 W4A8 + synthetic dense, no KV/attn/residual) ---\n",
                            layers, world_size, graph_active ? "ACLGraph" : "Eager");
            }

            // Sweep token counts T = {1, 6, 8, 16, 32, 48}
            for (size_t ti = 0; ti < bench_Ts.size(); ++ti) {
                int32_t Tl = bench_Ts[ti];

                auto emit_step = [&]() {
                    for (int l = 0; l < layers; ++l) {
                        int s = l % RankCtx::SLOTS;
                        auto run_gemm = [&](const void* a, const void* b, void* out_p, int32_t M, int32_t N, int32_t K) {
                            rawops_gemm_bf16_desc_t gd{};
                            gd.struct_size = sizeof(gd);
                            gd.flags = RAWOPS_GEMM_B_IS_NZ;
                            gd.a = a; gd.b = b; gd.c = out_p;
                            gd.M = M; gd.N = N; gd.K = K;
                            gd.max_aic = static_cast<int32_t>(info.aic_cores);
                            if (ops.gemm_bf16(&gd, c.stream) != 0) _exit(3);
                        };
                        // 1. MLA Q/KV/O projections (NZ_NT weights)
                        run_gemm(c.x, c.w_qa[s], c.q_a, Tl, cfg.q_lora_rank, H);
                        run_gemm(c.q_a, c.w_qb[s], c.q_b, Tl, qb_n, cfg.q_lora_rank);
                        run_gemm(c.x, c.w_kv[s], c.kv, Tl, cfg.head_dim, H);
                        run_gemm(c.q_b, c.w_oa[s], c.o_a, Tl, oa_n, o_in_k);
                        run_gemm(c.o_a, c.w_ob[s], c.o_b, Tl, H, oa_n);

                        // 2. HCCS P2P AllReduce #1: [Tl, 5120] == [2*Tl, 2560] BF16
                        rawops_q4_p2p_ar_bf16_desc_t ar{};
                        ar.struct_size = sizeof(ar);
                        ar.local_in    = c.o_b;
                        ar.peer_ptrs   = c.peer_ptrs_dev;
                        ar.epoch_buf   = c.epoch_buf;
                        ar.out_bf16    = c.ar_out;
                        ar.T           = 2 * Tl;
                        ar.H           = H / 2;
                        ar.rank        = r;
                        ar.world_size  = world_size;
                        ar.max_aiv     = static_cast<int32_t>(info.aiv_cores);
                        if (ops.q4_p2p_ar_bf16(&ar, c.stream) != 0) _exit(3);

                        // 3. Router + Shared Expert + Real Zero-SyncAll Cube W4A8 MoE
                        run_gemm(c.ar_out, c.w_rtr[s], c.router_out, Tl, E_tot, H);
                        run_gemm(c.ar_out, c.w_sh13[s], c.sh_mid, Tl, 2 * sh_i, H);
                        run_gemm(c.sh_mid, c.w_sh2[s], c.sh_out, Tl, H, sh_i);

                        rawops_moe_w4a8_desc_t md{};
                        md.struct_size  = sizeof(md);
                        md.flags        = RAWOPS_MOE_W4A8_SCALE_BIAS;
                        md.x            = c.ar_out;
                        md.topk_ids     = c.topk_ids;
                        md.topk_w       = c.topk_w;
                        md.w13_nz       = c.w13_nz[s];
                        md.w13_sc       = c.w13_sc[s];
                        md.w2_nz        = c.w2_nz[s];
                        md.w2_sc        = c.w2_sc[s];
                        md.num_act      = c.num_act;
                        md.slot_eid     = c.slot_eid;
                        md.slot_cnt     = c.slot_cnt;
                        md.slot_xsc     = c.slot_xsc;
                        md.tok_map      = c.tok_map;
                        md.a13_zz       = c.a13_zz;
                        md.c13_i32      = c.c13_i32;
                        md.a2_zz        = c.a2_zz;
                        md.a2_sc        = c.a2_sc;
                        md.c2_i32       = c.c2_i32;
                        md.out          = c.moe_out;
                        md.T            = Tl;
                        md.H            = H;
                        md.I            = I;
                        md.e_lo         = r * E_loc;
                        md.E_loc        = E_loc;
                        md.top_k        = top_k;
                        md.max_slots    = max_slots;
                        md.max_aic      = static_cast<int32_t>(info.aic_cores);
                        md.swiglu_limit = cfg.swiglu_limit;
                        if (ops.moe_w4a8(&md, c.stream) != 0) _exit(3);

                        // 4. HCCS P2P AllReduce #2: [Tl, 5120] == [2*Tl, 2560] BF16
                        ar.local_in = c.moe_out;
                        if (ops.q4_p2p_ar_bf16(&ar, c.stream) != 0) _exit(3);
                    }
                };

                aclmdlRI graph = nullptr;
                bool g_on = graph_active;
                if (g_on) {
                    acl_check(rt.aclmdlRICaptureBegin(c.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL), "cap begin", r);
                    emit_step();
                    acl_check(rt.aclmdlRICaptureEnd(c.stream, &graph), "cap end", r);
                }

                // Warmup
                bar.wait();
                for (int w = 0; w < 3; ++w) {
                    if (g_on) acl_check(rt.aclmdlRIExecuteAsync(graph, c.stream), "warm exec", r);
                    else emit_step();
                }
                acl_check(rt.aclrtSynchronizeStream(c.stream), "warm sync", r);
                bar.wait();

                constexpr int ITERS = 20;
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < ITERS; ++it) {
                    if (g_on) acl_check(rt.aclmdlRIExecuteAsync(graph, c.stream), "exec", r);
                    else emit_step();
                }
                acl_check(rt.aclrtSynchronizeStream(c.stream), "timed sync", r);
                bar.wait();
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
                c.step_ms = ms;
                if (r == 0) {
                    // Verify finite output after 40L ACLGraph replay
                    std::vector<uint16_t> out_chk(static_cast<size_t>(Tl) * H);
                    acl_check(rt.aclrtMemcpy(out_chk.data(), out_chk.size() * 2, c.ar_out, out_chk.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "out D2H", r);
                    int64_t nf = 0;
                    for (uint16_t v : out_chk) {
                        if (!std::isfinite(st_loader::bf16_to_f32(v))) nf++;
                    }
                    if (nf > 0) {
                        c.parity_ok = false;
                        std::fprintf(stderr, "[dsv41_runner] FAIL non-finite output (%lld) at T=%d\n", (long long)nf, Tl);
                    }
                    step_ms_results[ti] = ms;
                    std::printf("  T=%2d : %d-iter composite = %6.2f ms  |  T/ms*1000 = %7.1f  (nonfinite=%lld)\n",
                                Tl, layers, ms, (1000.0 * Tl) / ms, (long long)nf);
                }
                if (graph) acl_check(rt.aclmdlRIDestroy(graph), "destroy graph", r);
                bar.wait();
            }

            for (void* p : owned_dev) (void)rt.aclrtFree(p);
            acl_check(rt.aclrtDestroyStream(c.stream), "destroyStream", r);
            acl_check(rt.aclrtResetDevice(r), "resetDevice", r);
        });
    }
    for (auto& th : threads) th.join();
    acl_check(rt.aclFinalize(), "aclFinalize");

    bool all_ok = true;
    for (const auto& c : ctxs) all_ok &= c.parity_ok;
    std::printf("=== DSV41 NATIVE C++23 RUNNER %s ===\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
