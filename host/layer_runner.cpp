// Zero-PyTorch, Zero-Python, Zero-HCCL Multi-NPU Ascend Layer & Full-Model Runner
// Compiled in ~25 ms by ftlc 0.5.10 (-std=c++23 -O3 -fdlopen) on x86_64 (950PR) & aarch64 (910C).
//
// Demonstrates a single ~120 KiB native binary orchestrating TP=world_size NPUs in one process:
//   - Direct hardware P2P (aclrtDeviceEnablePeerAccess) with zero HCCL / MPI / Python bootstrap
//   - Bit-exact verification of multi-rank P2P AllReduce + HC Combine + GroupedGemmaRMSNorm
//   - Standalone multi-rank P2P latency sweep (T = 1, 4, 16, 32) inside per-rank ACLGraph
//   - Full L-layer (e.g. 48L) Qwen3.8-style decode step replay (Attn-proj + P2P#1 + HC + MoE + P2P#2)
//     captured into per-rank ACLGraph and replayed concurrently across all world_size NPUs.
//
// Usage:
//   ./layer_runner --lib ./librawops_910c.so --world 8 --layers 48 --H 2560 --graph 1

#include "ascend_dl.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace rawops_host;

namespace {

inline void acl_check(aclError rc, const char* what, int rank = -1) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "[FATAL][rank=%d] %s failed with aclError=%d\n", rank, what, rc);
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

struct RankState {
    int rank = 0;
    int dev_id = 0;
    aclrtStream stream = nullptr;

    // P2P staging + epoch
    void* p2p_buf = nullptr;
    void* epoch_buf = nullptr;
    void* peer_ptrs_dev = nullptr;

    // Per-rank activations
    void* x = nullptr;          // [max_T, H] BF16
    void* proj_out = nullptr;   // [max_T, H] BF16
    void* hyper_io = nullptr;   // [max_T, 4, H] BF16
    void* next_h_norm = nullptr;// [max_T, 4, H] BF16
    void* inj = nullptr;        // [max_T, 4] BF16
    void* hc_low = nullptr;     // [max_T, 64] BF16
    void* hc_ws = nullptr;      // 2 MiB scratch
    void* norm_w = nullptr;     // [4, H] BF16
    void* ffn_mid = nullptr;    // [max_T, 2*I] BF16 (for dense/proxy FFN on SoCs without MoE)

    // MoE buffers (when RAWOPS_CAP_MOE_W8A8 is supported)
    void* topk_ids = nullptr;
    void* topk_w = nullptr;
    void* sh_part = nullptr;
    void* sh_gate = nullptr;
    void* moe_out = nullptr;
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

    // Cold-HBM rotating layer weight slots
    static constexpr int SLOTS = 8;
    void* w_attn[SLOTS] = {};     // [H, H] BF16
    void* w_hc_down[SLOTS] = {};  // [256, H] BF16 (NZ)
    void* w_ffn13[SLOTS] = {};    // [2*I, H] BF16 (proxy when no MoE)
    void* w_ffn2[SLOTS] = {};     // [H, I] BF16   (proxy when no MoE)
    void* w13_nz[SLOTS] = {};     // [E_loc, 2*I, H] INT8
    void* w13_sc[SLOTS] = {};     // [E_loc, 2*I] FP32
    void* w2_nz[SLOTS] = {};      // [E_loc, H, I] INT8
    void* w2_sc[SLOTS] = {};      // [E_loc, H] FP32

    // Host verification outputs
    std::vector<uint16_t> host_hyper;
    std::vector<uint16_t> host_norm;
    double step_ms = 0.0;
    double host_dispatch_us = 0.0;
    double p2p_us[4] = {};
};

}  // namespace

int main(int argc, char** argv) {
    const char* lib_path = nullptr;
    int world_size = 4;
    int layers = 48;
    int H = 2560;
    int I = 512;
    int E_loc = 16;
    int top_k = 8;
    int max_slots = 256;
    int base_dev = 0;
    bool use_graph = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) lib_path = argv[++i];
        else if (std::strcmp(argv[i], "--world") == 0 && i + 1 < argc) world_size = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--H") == 0 && i + 1 < argc) H = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--I") == 0 && i + 1 < argc) I = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--base-dev") == 0 && i + 1 < argc) base_dev = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--graph") == 0 && i + 1 < argc) use_graph = (std::atoi(argv[++i]) != 0);
    }
    if (!lib_path) {
        std::fprintf(stderr, "Usage: %s --lib <librawops.so> [--world 4] [--layers 48] [--H 2560] [--graph 1]\n", argv[0]);
        return 1;
    }
    if (layers % 2 != 0) layers += 1;  // keep 2*layers P2P calls a multiple of 4 slots

    auto t0 = std::chrono::steady_clock::now();
    AscendRT rt;
    if (!rt.init()) return 1;
    acl_check(rt.aclInit(nullptr), "aclInit");

    uint32_t dev_cnt = 0;
    acl_check(rt.aclrtGetDeviceCount(&dev_cnt), "aclrtGetDeviceCount");
    const char* soc = rt.aclrtGetSocName ? rt.aclrtGetSocName() : "unknown";
    if (world_size > static_cast<int>(dev_cnt) - base_dev) {
        world_size = static_cast<int>(dev_cnt) - base_dev;
    }
    if (world_size <= 0 || world_size > 16) {
        std::fprintf(stderr, "[FATAL] invalid world_size=%d (dev_cnt=%u)\n", world_size, dev_cnt);
        return 1;
    }

    RawOpsLib ops;
    if (!ops.load(lib_path)) return 1;
    rawops_info_t info{};
    info.struct_size = sizeof(info);
    if (ops.get_info(&info) != 0) return 1;
    if (!ops.p2p_ar_hc_rmsnorm || !(info.capabilities & RAWOPS_CAP_P2P_AR_HC_RMSNORM)) {
        std::fprintf(stderr, "[FATAL] library does not support RAWOPS_CAP_P2P_AR_HC_RMSNORM\n");
        return 1;
    }

    const bool has_moe = (ops.moe_w8a8 != nullptr) && ((info.capabilities & RAWOPS_CAP_MOE_W8A8) != 0);
    const bool has_hc_down = (ops.hc_down_act != nullptr) && ((info.capabilities & RAWOPS_CAP_HC_DOWN) != 0);
    const int max_T = 32;

    std::vector<RankState> ranks(world_size);
    uint64_t peer_ptrs_host[16] = {};
    SpinBarrier barrier(world_size);
    std::atomic<int> p2p_ok_cnt{0};

    // Parallel multi-NPU init + P2P enable + verify + standalone P2P sweep + full L-layer replay
    const int T_sweep[4] = {1, 4, 16, 32};
    const int T_layers_list[3] = {1, 4, 16};
    double layer_step_ms[3] = {};
    double layer_host_us[3] = {};

    std::vector<std::thread> threads;
    threads.reserve(world_size);

    for (int r = 0; r < world_size; ++r) {
        threads.emplace_back([&, r]() {
            RankState& st = ranks[r];
            st.rank = r;
            st.dev_id = base_dev + r;
            acl_check(rt.aclrtSetDevice(st.dev_id), "aclrtSetDevice", r);
            acl_check(rt.aclrtCreateStream(&st.stream), "aclrtCreateStream", r);

            // Enable all-to-all hardware P2P access
            if (world_size > 1 && rt.aclrtDeviceCanAccessPeer && rt.aclrtDeviceEnablePeerAccess) {
                for (int q = 0; q < world_size; ++q) {
                    if (q == r) continue;
                    int32_t can = 0;
                    acl_check(rt.aclrtDeviceCanAccessPeer(&can, st.dev_id, base_dev + q), "CanAccessPeer", r);
                    if (!can) {
                        std::fprintf(stderr, "[FATAL][rank=%d] cannot P2P access dev %d\n", r, base_dev + q);
                        std::exit(3);
                    }
                    aclError erc = rt.aclrtDeviceEnablePeerAccess(base_dev + q, 0);
                    if (erc != ACL_SUCCESS) {
                        std::fprintf(stderr, "[FATAL][rank=%d] EnablePeerAccess(%d) rc=%d\n", r, base_dev + q, erc);
                        std::exit(3);
                    }
                }
            }

            auto dalloc = [&](size_t bytes, int fill = 0) -> void* {
                void* p = nullptr;
                acl_check(rt.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc", r);
                acl_check(rt.aclrtMemset(p, bytes, fill, bytes), "aclrtMemset", r);
                return p;
            };

            auto dalloc_p2p = [&](size_t bytes) -> void* {
                void* p = nullptr;
                if (rt.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST_P2P) != ACL_SUCCESS) {
                    acl_check(rt.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc p2p fallback", r);
                }
                acl_check(rt.aclrtMemset(p, bytes, 0, bytes), "aclrtMemset p2p", r);
                return p;
            };

            st.p2p_buf       = dalloc_p2p(RAWOPS_P2P_BUF_BYTES);
            st.epoch_buf     = dalloc(RAWOPS_P2P_EPOCH_BYTES, 0);
            st.peer_ptrs_dev = dalloc(16 * sizeof(uint64_t), 0);
            peer_ptrs_host[r] = reinterpret_cast<uint64_t>(st.p2p_buf);

            st.x           = dalloc(static_cast<size_t>(max_T) * H * 2, 0x3c);
            st.proj_out    = dalloc(static_cast<size_t>(max_T) * H * 2, 0x3c);
            st.hyper_io    = dalloc(static_cast<size_t>(max_T) * 4 * H * 2, 0x3c);
            st.next_h_norm = dalloc(static_cast<size_t>(max_T) * 4 * H * 2, 0);
            st.inj         = dalloc(static_cast<size_t>(max_T) * 4 * 2, 0x3f);
            st.hc_low      = dalloc(static_cast<size_t>(max_T) * 64 * 2, 0);
            st.hc_ws       = dalloc(2ull * 1024 * 1024, 0);
            st.norm_w      = dalloc(4ull * H * 2, 0x3c);
            st.ffn_mid     = dalloc(static_cast<size_t>(max_T) * (2 * I) * 2, 0x3c);

            for (int s = 0; s < RankState::SLOTS; ++s) {
                st.w_attn[s]    = dalloc(static_cast<size_t>(H) * H * 2, 0x3c);
                st.w_hc_down[s] = dalloc(256ull * H * 2, 0x3c);
                if (has_moe) {
                    st.w13_nz[s] = dalloc(static_cast<size_t>(E_loc) * (2 * I) * H, 1);
                    st.w13_sc[s] = dalloc(static_cast<size_t>(E_loc) * (2 * I) * 4, 0);
                    st.w2_nz[s]  = dalloc(static_cast<size_t>(E_loc) * H * I, 1);
                    st.w2_sc[s]  = dalloc(static_cast<size_t>(E_loc) * H * 4, 0);
                } else {
                    st.w_ffn13[s] = dalloc(static_cast<size_t>(2 * I) * H * 2, 0x3c);
                    st.w_ffn2[s]  = dalloc(static_cast<size_t>(H) * I * 2, 0x3c);
                }
            }

            if (has_moe) {
                st.topk_ids = dalloc(static_cast<size_t>(max_T) * top_k * 4, 0);
                st.topk_w   = dalloc(static_cast<size_t>(max_T) * top_k * 4, 0);
                st.sh_part  = dalloc(static_cast<size_t>(max_T) * H * 2, 0x3c);
                st.sh_gate  = dalloc(static_cast<size_t>(max_T) * 4, 0);
                st.moe_out  = dalloc(static_cast<size_t>(max_T) * H * 2, 0);
                st.num_act  = dalloc(256, 0);
                st.slot_eid = dalloc(max_slots * 4, 0);
                st.slot_cnt = dalloc(max_slots * 4, 0);
                st.slot_xsc = dalloc(max_slots * 16 * 4, 0);
                st.tok_map  = dalloc(static_cast<size_t>(max_T) * top_k * 4, 0);
                st.a13_zz   = dalloc(static_cast<size_t>(max_slots) * 16 * H, 0);
                st.c13_i32  = dalloc(static_cast<size_t>(max_slots) * 16 * (2 * I) * 4, 0);
                st.a2_zz    = dalloc(static_cast<size_t>(max_slots) * 16 * I, 0);
                st.a2_sc    = dalloc(static_cast<size_t>(max_slots) * 16 * 4, 0);
                st.c2_i32   = dalloc(static_cast<size_t>(max_slots) * 16 * H * 4, 0);

                std::vector<int32_t> h_ids(max_T * top_k);
                std::vector<float> h_w(max_T * top_k, 0.125f);
                std::vector<float> h_sg(max_T, 0.5f);
                for (int t = 0; t < max_T; ++t) {
                    for (int k = 0; k < top_k; ++k) {
                        h_ids[t * top_k + k] = (k == 0) ? ((t + r) % E_loc) : (E_loc + ((t * 7 + k * 13) % 112));
                    }
                }
                acl_check(rt.aclrtMemcpy(st.topk_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ids", r);
                acl_check(rt.aclrtMemcpy(st.topk_w, h_w.size() * 4, h_w.data(), h_w.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D w", r);
                acl_check(rt.aclrtMemcpy(st.sh_gate, h_sg.size() * 4, h_sg.data(), h_sg.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D sg", r);
            }

            // Exchange raw P2P device addresses in shared host memory (zero HCCL!)
            barrier.wait();
            acl_check(rt.aclrtMemcpy(st.peer_ptrs_dev, 16 * sizeof(uint64_t),
                                     peer_ptrs_host, 16 * sizeof(uint64_t),
                                     ACL_MEMCPY_HOST_TO_DEVICE), "H2D peer_ptrs", r);
            acl_check(rt.aclrtSynchronizeStream(st.stream), "init sync", r);

            // ================================================================
            // [A] Multi-NPU P2P AllReduce + HC Combine + GroupedGemmaRMSNorm Verify
            // ================================================================
            {
                const int Tv = 4;
                std::vector<uint16_t> h_in(Tv * H), h_hyp(Tv * 4 * H), h_inj(Tv * 4), h_w(4 * H);
                for (int t = 0; t < Tv; ++t) {
                    for (int h = 0; h < H; ++h) {
                        float v = 0.0625f * static_cast<float>(r + 1) +
                                  0.005f * static_cast<float>((t * 3 + h) % 11) - 0.025f;
                        h_in[t * H + h] = f32_to_bf16(v);
                    }
                    for (int s = 0; s < 4; ++s) {
                        h_inj[t * 4 + s] = f32_to_bf16(0.5f + 0.125f * s);
                        for (int h = 0; h < H; ++h) {
                            h_hyp[(t * 4 + s) * H + h] = f32_to_bf16(0.25f * (s + 1) + 0.002f * (h % 7));
                        }
                    }
                }
                for (int s = 0; s < 4; ++s) {
                    for (int h = 0; h < H; ++h) {
                        h_w[s * H + h] = f32_to_bf16(0.1f * (s + 1));
                    }
                }
                acl_check(rt.aclrtMemcpy(st.proj_out, h_in.size() * 2, h_in.data(), h_in.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D v_in", r);
                acl_check(rt.aclrtMemcpy(st.hyper_io, h_hyp.size() * 2, h_hyp.data(), h_hyp.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D v_hyp", r);
                acl_check(rt.aclrtMemcpy(st.inj,      h_inj.size() * 2, h_inj.data(), h_inj.size() * 2, ACL_MEMCPY_HOST_TO_DEVICE), "H2D v_inj", r);
                acl_check(rt.aclrtMemcpy(st.norm_w,   h_w.size() * 2,   h_w.data(),   h_w.size() * 2,   ACL_MEMCPY_HOST_TO_DEVICE), "H2D v_w", r);
                acl_check(rt.aclrtSynchronizeStream(st.stream), "verify pre sync", r);

                barrier.wait();
                rawops_p2p_ar_hc_rmsnorm_desc_t d{};
                d.struct_size = sizeof(d);
                d.flags       = 1u;  // do_rmsnorm
                d.local_in    = st.proj_out;
                d.peer_ptrs   = st.peer_ptrs_dev;
                d.epoch_buf   = st.epoch_buf;
                d.hyper_io    = st.hyper_io;
                d.inj         = st.inj;
                d.next_w      = st.norm_w;
                d.next_h_norm = st.next_h_norm;
                d.T           = Tv;
                d.H           = H;
                d.rank        = r;
                d.world_size  = world_size;
                d.eps         = 1e-6f;
                d.max_aiv     = static_cast<int32_t>(info.aiv_cores);

                int32_t rc = ops.p2p_ar_hc_rmsnorm(&d, st.stream);
                if (rc != 0) {
                    std::fprintf(stderr, "[FATAL][rank=%d] p2p_ar_hc_rmsnorm rc=%d\n", r, rc);
                    std::exit(4);
                }
                acl_check(rt.aclrtSynchronizeStream(st.stream), "verify p2p sync", r);

                st.host_hyper.resize(Tv * 4 * H);
                st.host_norm.resize(Tv * 4 * H);
                acl_check(rt.aclrtMemcpy(st.host_hyper.data(), st.host_hyper.size() * 2, st.hyper_io, st.host_hyper.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H hyp", r);
                acl_check(rt.aclrtMemcpy(st.host_norm.data(),  st.host_norm.size() * 2,  st.next_h_norm, st.host_norm.size() * 2, ACL_MEMCPY_DEVICE_TO_HOST), "D2H norm", r);
                p2p_ok_cnt.fetch_add(1);
                barrier.wait();

                if (r == 0) {
                    // Check CPU FP32 reference AND bit-exact agreement across all ranks!
                    double dot = 0.0, nr = 0.0, ng = 0.0, max_err = 0.0;
                    int bit_mismatches = 0;
                    for (int t = 0; t < Tv; ++t) {
                        std::vector<float> reduced(H, 0.0f);
                        for (int h = 0; h < H; ++h) {
                            float acc = 0.0f;
                            for (int rk = 0; rk < world_size; ++rk) {
                                float v = 0.0625f * static_cast<float>(rk + 1) +
                                          0.005f * static_cast<float>((t * 3 + h) % 11) - 0.025f;
                                acc += bf16_to_f32(f32_to_bf16(v));
                            }
                            reduced[h] = bf16_to_f32(f32_to_bf16(acc));
                        }
                        for (int s = 0; s < 4; ++s) {
                            float inj_v = bf16_to_f32(f32_to_bf16(0.5f + 0.125f * s));
                            float sum_sq = 0.0f;
                            std::vector<float> comb(H);
                            for (int h = 0; h < H; ++h) {
                                float h0 = bf16_to_f32(f32_to_bf16(0.25f * (s + 1) + 0.002f * (h % 7)));
                                comb[h] = bf16_to_f32(f32_to_bf16(h0 + inj_v * reduced[h]));
                                sum_sq += comb[h] * comb[h];
                            }
                            float rrms = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + 1e-6f);
                            for (int h = 0; h < H; ++h) {
                                int idx = (t * 4 + s) * H + h;
                                float wv = bf16_to_f32(f32_to_bf16(0.1f * (s + 1))) + 1.0f;
                                float ref = comb[h] * rrms * wv;
                                float got = bf16_to_f32(st.host_norm[idx]);
                                double e = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
                                if (e > max_err) max_err = e;
                                dot += static_cast<double>(ref) * got;
                                nr  += static_cast<double>(ref) * ref;
                                ng  += static_cast<double>(got) * got;
                                for (int rk = 1; rk < world_size; ++rk) {
                                    if (ranks[rk].host_norm[idx] != st.host_norm[idx]) bit_mismatches++;
                                }
                            }
                        }
                    }
                    double cos_sim = dot / (std::sqrt(nr * ng) + 1e-18);
                    double ready_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                    std::printf("============================================================================\n");
                    std::printf("ftlc/C++23 Zero-PyTorch Multi-NPU Layer Runner (init+P2P+verify in %.1f ms)\n", ready_ms);
                    std::printf("  SoC=%s | world=%d | layers=%d | H=%d | graph=%d | MoE=%s | HC_Down=%s\n",
                                soc ? soc : "null", world_size, layers, H,
                                (use_graph && rt.has_graph()) ? 1 : 0,
                                has_moe ? "W8A8_RAW" : "BF16_PROXY",
                                has_hc_down ? "SPLITK2_NZ" : "NONE");
                    std::printf("============================================================================\n");
                    std::printf("\n=== [1] Multi-NPU P2P AllReduce + HC Combine + RMSNorm Verify (world=%d) ===\n", world_size);
                    std::printf("  [verify] T=%d H=%d : cos=%.7f | max_abs_err=%.5f | cross_rank_bit_diff=%d %s\n",
                                Tv, H, cos_sim, max_err, bit_mismatches,
                                (cos_sim > 0.9999 && bit_mismatches == 0) ? "[PASS BIT-EXACT]" : "[FAIL]");
                }
            }

            // ================================================================
            // [B] Standalone Multi-NPU P2P AllReduce + HC + RMSNorm Sweep
            // ================================================================
            for (int ti = 0; ti < 4; ++ti) {
                int Ts = T_sweep[ti];
                rawops_p2p_ar_hc_rmsnorm_desc_t d{};
                d.struct_size = sizeof(d);
                d.flags       = 1u;
                d.local_in    = st.proj_out;
                d.peer_ptrs   = st.peer_ptrs_dev;
                d.epoch_buf   = st.epoch_buf;
                d.hyper_io    = st.hyper_io;
                d.inj         = st.inj;
                d.next_w      = st.norm_w;
                d.next_h_norm = st.next_h_norm;
                d.T           = Ts;
                d.H           = H;
                d.rank        = r;
                d.world_size  = world_size;
                d.eps         = 1e-6f;
                d.max_aiv     = static_cast<int32_t>(info.aiv_cores);

                const int N_CALLS = 32;  // multiple of 4 slots
                const int N_REPS  = 16;
                aclmdlRI graph = nullptr;
                bool graph_on = use_graph && rt.has_graph();
                if (graph_on) {
                    acl_check(rt.aclmdlRICaptureBegin(st.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL), "p2p cap begin", r);
                    for (int k = 0; k < N_CALLS; ++k) ops.p2p_ar_hc_rmsnorm(&d, st.stream);
                    acl_check(rt.aclmdlRICaptureEnd(st.stream, &graph), "p2p cap end", r);
                }

                // Warmup 3 concurrent waves
                for (int w = 0; w < 3; ++w) {
                    barrier.wait();
                    if (graph_on) acl_check(rt.aclmdlRIExecuteAsync(graph, st.stream), "p2p warm", r);
                    else for (int k = 0; k < N_CALLS; ++k) ops.p2p_ar_hc_rmsnorm(&d, st.stream);
                    acl_check(rt.aclrtSynchronizeStream(st.stream), "p2p warm sync", r);
                }

                barrier.wait();
                auto ts0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < N_REPS; ++rep) {
                    if (graph_on) acl_check(rt.aclmdlRIExecuteAsync(graph, st.stream), "p2p exec", r);
                    else for (int k = 0; k < N_CALLS; ++k) ops.p2p_ar_hc_rmsnorm(&d, st.stream);
                }
                acl_check(rt.aclrtSynchronizeStream(st.stream), "p2p timed sync", r);
                barrier.wait();
                auto ts1 = std::chrono::steady_clock::now();

                st.p2p_us[ti] = std::chrono::duration<double, std::micro>(ts1 - ts0).count() /
                                static_cast<double>(N_REPS * N_CALLS);
                if (graph) acl_check(rt.aclmdlRIDestroy(graph), "p2p graph destroy", r);
            }

            if (r == 0) {
                std::printf("\n=== [2] Standalone Multi-NPU P2P AR + HC + RMSNorm (world=%d, H=%d) ===\n",
                            world_size, H);
                for (int ti = 0; ti < 4; ++ti) {
                    int Ts = T_sweep[ti];
                    double msg_kb = static_cast<double>(Ts) * H * 2.0 / 1024.0;
                    std::printf("  T=%2d (%6.1f KB/rank) : %7.2f us/call\n", Ts, msg_kb, st.p2p_us[ti]);
                }
            }

            // ================================================================
            // [C] Full L-Layer Multi-NPU Decode Step Replay (Per-Rank ACLGraph)
            // ================================================================
            for (int li = 0; li < 3; ++li) {
                int Tl = T_layers_list[li];

                auto emit_full_step = [&]() {
                    for (int l = 0; l < layers; ++l) {
                        int s = l % RankState::SLOTS;

                        // 1. Attention / O-proj BF16 GEMM: [T, H] @ [H, H]^T
                        rawops_gemm_bf16_desc_t g_attn{};
                        g_attn.struct_size = sizeof(g_attn);
                        g_attn.flags   = RAWOPS_GEMM_TRANS_B;
                        g_attn.a       = st.x;
                        g_attn.b       = st.w_attn[s];
                        g_attn.c       = st.proj_out;
                        g_attn.M       = Tl;
                        g_attn.N       = H;
                        g_attn.K       = H;
                        g_attn.max_aic = static_cast<int32_t>(info.aic_cores);
                        ops.gemm_bf16(&g_attn, st.stream);

                        // 2. Multi-NPU P2P AllReduce #1 + HC Combine + GroupedGemmaRMSNorm
                        rawops_p2p_ar_hc_rmsnorm_desc_t p1{};
                        p1.struct_size = sizeof(p1);
                        p1.flags       = 1u;
                        p1.local_in    = st.proj_out;
                        p1.peer_ptrs   = st.peer_ptrs_dev;
                        p1.epoch_buf   = st.epoch_buf;
                        p1.hyper_io    = st.hyper_io;
                        p1.inj         = st.inj;
                        p1.next_w      = st.norm_w;
                        p1.next_h_norm = st.next_h_norm;
                        p1.T           = Tl;
                        p1.H           = H;
                        p1.rank        = r;
                        p1.world_size  = world_size;
                        p1.eps         = 1e-6f;
                        p1.max_aiv     = static_cast<int32_t>(info.aiv_cores);
                        ops.p2p_ar_hc_rmsnorm(&p1, st.stream);

                        // 3. Fused Split-K2 HyperConnection Down Activation (if available)
                        if (has_hc_down && Tl <= 48) {
                            rawops_hc_down_desc_t hd{};
                            hd.struct_size = sizeof(hd);
                            hd.a       = st.x;
                            hd.b_nz_t  = st.w_hc_down[s];
                            hd.low_out = st.hc_low;
                            hd.inj_out = st.inj;
                            hd.ws      = st.hc_ws;
                            hd.M       = Tl;
                            hd.N       = 256;
                            hd.K       = H;
                            hd.hc_low  = 64;
                            hd.max_aic = static_cast<int32_t>(info.aic_cores);
                            ops.hc_down_act(&hd, st.stream);
                        }

                        // 4. MoE FFN (910C: real 5-stage W8A8 MoE; 950PR: BF16 up+down proxy)
                        const void* ffn_out_ptr = st.proj_out;
                        if (has_moe) {
                            rawops_moe_w8a8_desc_t md{};
                            md.struct_size    = sizeof(md);
                            md.flags          = RAWOPS_MOE_HAS_SHARED;
                            md.x              = st.x;
                            md.topk_ids       = st.topk_ids;
                            md.topk_w         = st.topk_w;
                            md.shared_partial = st.sh_part;
                            md.shared_gate    = st.sh_gate;
                            md.w13_nz         = st.w13_nz[s];
                            md.w13_sc         = st.w13_sc[s];
                            md.w2_nz          = st.w2_nz[s];
                            md.w2_sc          = st.w2_sc[s];
                            md.num_act        = st.num_act;
                            md.slot_eid       = st.slot_eid;
                            md.slot_cnt       = st.slot_cnt;
                            md.slot_xsc       = st.slot_xsc;
                            md.tok_map        = st.tok_map;
                            md.a13_zz         = st.a13_zz;
                            md.c13_i32        = st.c13_i32;
                            md.a2_zz          = st.a2_zz;
                            md.a2_sc          = st.a2_sc;
                            md.c2_i32         = st.c2_i32;
                            md.out            = st.moe_out;
                            md.T              = Tl;
                            md.H              = H;
                            md.I              = I;
                            md.e_lo           = 0;
                            md.E_loc          = E_loc;
                            md.top_k          = top_k;
                            md.max_slots      = max_slots;
                            md.max_aic        = static_cast<int32_t>(info.aic_cores);
                            ops.moe_w8a8(&md, st.stream);
                            ffn_out_ptr = st.moe_out;
                        } else {
                            rawops_gemm_bf16_desc_t g_up{};
                            g_up.struct_size = sizeof(g_up);
                            g_up.flags   = RAWOPS_GEMM_TRANS_B;
                            g_up.a       = st.x;
                            g_up.b       = st.w_ffn13[s];
                            g_up.c       = st.ffn_mid;
                            g_up.M       = Tl;
                            g_up.N       = 2 * I;
                            g_up.K       = H;
                            g_up.max_aic = static_cast<int32_t>(info.aic_cores);
                            ops.gemm_bf16(&g_up, st.stream);

                            rawops_gemm_bf16_desc_t g_dn{};
                            g_dn.struct_size = sizeof(g_dn);
                            g_dn.flags   = RAWOPS_GEMM_TRANS_B;
                            g_dn.a       = st.ffn_mid;
                            g_dn.b       = st.w_ffn2[s];
                            g_dn.c       = st.proj_out;
                            g_dn.M       = Tl;
                            g_dn.N       = H;
                            g_dn.K       = I;
                            g_dn.max_aic = static_cast<int32_t>(info.aic_cores);
                            ops.gemm_bf16(&g_dn, st.stream);
                        }

                        // 5. Multi-NPU P2P AllReduce #2 + HC Combine + Next-Layer GroupedGemmaRMSNorm
                        p1.local_in = ffn_out_ptr;
                        ops.p2p_ar_hc_rmsnorm(&p1, st.stream);
                    }
                };

                aclmdlRI graph = nullptr;
                bool graph_on = use_graph && rt.has_graph();
                if (graph_on) {
                    acl_check(rt.aclmdlRICaptureBegin(st.stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL), "layer cap begin", r);
                    emit_full_step();
                    acl_check(rt.aclmdlRICaptureEnd(st.stream, &graph), "layer cap end", r);
                }

                // Warmup 3 full L-layer steps
                for (int w = 0; w < 3; ++w) {
                    barrier.wait();
                    if (graph_on) acl_check(rt.aclmdlRIExecuteAsync(graph, st.stream), "layer warm", r);
                    else emit_full_step();
                    acl_check(rt.aclrtSynchronizeStream(st.stream), "layer warm sync", r);
                }

                const int N_STEPS = 20;
                barrier.wait();
                auto ts0 = std::chrono::steady_clock::now();
                double host_acc_us = 0.0;
                for (int rep = 0; rep < N_STEPS; ++rep) {
                    auto h0 = std::chrono::steady_clock::now();
                    if (graph_on) acl_check(rt.aclmdlRIExecuteAsync(graph, st.stream), "layer exec", r);
                    else emit_full_step();
                    auto h1 = std::chrono::steady_clock::now();
                    host_acc_us += std::chrono::duration<double, std::micro>(h1 - h0).count();
                }
                acl_check(rt.aclrtSynchronizeStream(st.stream), "layer timed sync", r);
                barrier.wait();
                auto ts1 = std::chrono::steady_clock::now();

                if (r == 0) {
                    layer_step_ms[li] = std::chrono::duration<double, std::milli>(ts1 - ts0).count() / N_STEPS;
                    layer_host_us[li] = host_acc_us / N_STEPS;
                }
                if (graph) acl_check(rt.aclmdlRIDestroy(graph), "layer graph destroy", r);
            }

            // Cleanup
            rt.aclrtFree(st.p2p_buf); rt.aclrtFree(st.epoch_buf); rt.aclrtFree(st.peer_ptrs_dev);
            rt.aclrtFree(st.x); rt.aclrtFree(st.proj_out); rt.aclrtFree(st.hyper_io);
            rt.aclrtFree(st.next_h_norm); rt.aclrtFree(st.inj); rt.aclrtFree(st.hc_low);
            rt.aclrtFree(st.hc_ws); rt.aclrtFree(st.norm_w); rt.aclrtFree(st.ffn_mid);
            for (int s = 0; s < RankState::SLOTS; ++s) {
                rt.aclrtFree(st.w_attn[s]); rt.aclrtFree(st.w_hc_down[s]);
                if (has_moe) {
                    rt.aclrtFree(st.w13_nz[s]); rt.aclrtFree(st.w13_sc[s]);
                    rt.aclrtFree(st.w2_nz[s]);  rt.aclrtFree(st.w2_sc[s]);
                } else {
                    rt.aclrtFree(st.w_ffn13[s]); rt.aclrtFree(st.w_ffn2[s]);
                }
            }
            if (has_moe) {
                rt.aclrtFree(st.topk_ids); rt.aclrtFree(st.topk_w); rt.aclrtFree(st.sh_part);
                rt.aclrtFree(st.sh_gate); rt.aclrtFree(st.moe_out); rt.aclrtFree(st.num_act);
                rt.aclrtFree(st.slot_eid); rt.aclrtFree(st.slot_cnt); rt.aclrtFree(st.slot_xsc);
                rt.aclrtFree(st.tok_map); rt.aclrtFree(st.a13_zz); rt.aclrtFree(st.c13_i32);
                rt.aclrtFree(st.a2_zz); rt.aclrtFree(st.a2_sc); rt.aclrtFree(st.c2_i32);
            }
            rt.aclrtDestroyStream(st.stream);
            rt.aclrtResetDevice(st.dev_id);
        });
    }

    for (auto& th : threads) th.join();

    std::printf("\n=== [3] Full %d-Layer Multi-NPU Decode Step Replay (world=%d, H=%d, graph=%d) ===\n",
                layers, world_size, H, (use_graph && rt.has_graph()) ? 1 : 0);
    for (int li = 0; li < 3; ++li) {
        int Tl = T_layers_list[li];
        double step_ms = layer_step_ms[li];
        double per_layer_us = step_ms * 1000.0 / layers;
        double out_tps = static_cast<double>(Tl) * 1000.0 / step_ms;
        std::printf("  T=%2d (%2dL) : step=%7.3f ms (%6.1f us/layer) | Output TPS=%7.1f tok/s | host_dispatch=%5.1f us/step\n",
                    Tl, layers, step_ms, per_layer_us, out_tps, layer_host_us[li]);
    }
    std::printf("============================================================================\n");

    rt.aclFinalize();
    return 0;
}
