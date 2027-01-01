// Zero-PyTorch, Zero-Python, Zero-HCCL Native Ascend Worker for XEngine (`xe-wire` v8)
// Compiled in ~45 ms by `ftlc 0.5.10 -std=c++23 -O3 -fdlopen` (~125 KiB binary, zero libstdc++).
//
// Drop-in compatible with unmodified Rust `xe-server` / `xe-scheduler` via:
//   xe-server run --world-size 8 --steps 200 --token-counts 1,4,16 --hidden-size 2560 \
//     --python /path/to/xe_ascend_worker --worker-root /path/to/dir
//
// Architecture:
//   Rust xe-scheduler  <-- POSIX SHM (xe-wire v8) + Linux eventfd -->  N x ftlc xe_ascend_worker
//                                                                             |
//                                                  dlopen("libascendcl.so") + dlopen("librawops_910c.so")
//                                                  Multi-process HCCS P2P via aclrtIpcMemGetExportKey/ImportByKey
//                                                  Per-bucket ACLGraph capture & replay (L layers x [GEMM+P2P+HC+MoE+P2P])

#include "ascend_dl.hpp"
#include "qwen4_engine.hpp"
#include "xe_wire.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <poll.h>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace rawops_host;
using namespace xe_wire;

namespace {

constexpr uint64_t IPC_EXPORT_DISABLE_PID = 1ull;
constexpr uint64_t IPC_IMPORT_ENABLE_PEER = 1ull;

inline void acl_check(aclError rc, const char* what, int rank) {
    if (rc != ACL_SUCCESS) {
        std::fprintf(stderr, "[xe_ascend_worker][rank=%d] FATAL %s failed aclError=%d\n",
                     rank, what, rc);
        std::exit(2);
    }
}

inline void eventfd_signal(int fd, uint64_t val = 1) {
    while (true) {
        ssize_t n = ::write(fd, &val, sizeof(val));
        if (n == static_cast<ssize_t>(sizeof(val))) return;
        if (n < 0 && errno == EINTR) continue;
        std::perror("[xe_ascend_worker] eventfd write failed");
        std::exit(3);
    }
}

struct WorkerArgs {
    const char* shm_name = nullptr;
    int         shm_fd   = -1;
    int         rank     = 0;
    int         plan_fd  = -1;
    int         done_fd  = -1;
    const char* dist_init_file = nullptr;
    const char* model_dir      = nullptr;
    int         hidden_size    = 2560;
    int         num_kv_pages   = 0;
    float       gpu_mem_util   = 0.90f;
    const char* rawops_lib     = nullptr;
    int         layers         = 48;
    bool        use_graph      = true;
};

WorkerArgs parse_args(int argc, char** argv) {
    WorkerArgs a;
    for (int i = 1; i < argc; ++i) {
        const char* k = argv[i];
        auto need_val = [&]() -> const char* {
            return (i + 1 < argc) ? argv[++i] : "";
        };
        if (std::strcmp(k, "--shm-name") == 0)            a.shm_name = need_val();
        else if (std::strcmp(k, "--shm-fd") == 0)         a.shm_fd = std::atoi(need_val());
        else if (std::strcmp(k, "--rank") == 0)           a.rank = std::atoi(need_val());
        else if (std::strcmp(k, "--plan-fd") == 0)        a.plan_fd = std::atoi(need_val());
        else if (std::strcmp(k, "--done-fd") == 0)        a.done_fd = std::atoi(need_val());
        else if (std::strcmp(k, "--dist-init-file") == 0) a.dist_init_file = need_val();
        else if (std::strcmp(k, "--model-dir") == 0)      a.model_dir = need_val();
        else if (std::strcmp(k, "--hidden-size") == 0)    a.hidden_size = std::atoi(need_val());
        else if (std::strcmp(k, "--num-kv-pages") == 0)   a.num_kv_pages = std::atoi(need_val());
        else if (std::strcmp(k, "--gpu-memory-utilization") == 0) a.gpu_mem_util = static_cast<float>(std::atof(need_val()));
        else if (std::strcmp(k, "--rawops-lib") == 0)     a.rawops_lib = need_val();
        else if (std::strcmp(k, "--layers") == 0)         a.layers = std::atoi(need_val());
        // Silently ignore Python launcher args (-u, -m <mod>, --allreduce-*, etc.)
        else if (std::strcmp(k, "-m") == 0)               (void)need_val();
    }
    if (const char* env_lib = std::getenv("XENGINE_RAWOPS_LIB"); env_lib && env_lib[0]) {
        a.rawops_lib = env_lib;
    }
    if (const char* env_l = std::getenv("XENGINE_POC_LAYERS"); env_l && env_l[0]) {
        a.layers = std::atoi(env_l);
    }
    if (const char* env_g = std::getenv("XENGINE_POC_GRAPH"); env_g && env_g[0]) {
        a.use_graph = (std::atoi(env_g) != 0);
    }
    if (const char* env_ng = std::getenv("XENGINE_ASCEND_ENABLE_NPUGRAPH"); env_ng && env_ng[0]) {
        a.use_graph = (std::atoi(env_ng) != 0);
    }
    if (a.layers <= 0) a.layers = 1;
    if (a.layers % 2 != 0 && a.layers > 1) a.layers += 1;  // 2*L P2P calls multiple of 4
    // Clamp hidden_size to rawops MoE/P2P alignment (multiple of 256, <= 4096)
    if (a.hidden_size > 4096) a.hidden_size = 2560;
    a.hidden_size = (a.hidden_size + 255) & ~255;
    if (a.hidden_size < 256) a.hidden_size = 2560;
    return a;
}

const char* resolve_rawops_lib(const char* explicit_path, bool need_qwen4) {
    if (explicit_path && explicit_path[0]) return explicit_path;
    if (need_qwen4) {
        static const char* q4_candidates[] = {
            "/work/build_q4_910c/librawops_qwen4_910c.so",
            "/work/librawops_qwen4_910c.so",
            "./librawops_qwen4_910c.so",
            "/tmp/rawops_ftlc_910c/build_q4_910c/librawops_qwen4_910c.so",
        };
        for (const char* p : q4_candidates) {
            if (::access(p, R_OK) == 0) return p;
        }
        return q4_candidates[0];
    }
    static const char* candidates[] = {
        "/work/build_q4_910c/librawops_qwen4_910c.so",
        "/work/build_910c/librawops_910c.so",
        "/work/librawops_910c.so",
        "./librawops_910c.so",
        "/tmp/rawops_ftlc_910c/build_910c/librawops_910c.so",
        "/tmp/rawops_ftlc_950/build_950/librawops_950.so",
    };
    for (const char* p : candidates) {
        if (::access(p, R_OK) == 0) return p;
    }
    return candidates[0];
}

struct AscendEngine {
    AscendRT      rt;
    RawOpsLib     ops;
    rawops_info_t info{};
    aclrtStream   stream = nullptr;

    int  rank = 0;
    int  world_size = 1;
    int  H = 2560;
    int  I = 512;
    int  E_loc = 16;
    int  top_k = 8;
    int  max_slots = 256;
    int  layers = 48;
    bool use_graph = true;
    bool has_moe = false;
    bool has_hc_down = false;
    bool has_p2p = false;

    uint32_t free_vram_mb = 60000;
    uint32_t total_vram_mb = 65536;

    // P2P IPC state
    void* p2p_buf = nullptr;
    void* epoch_buf = nullptr;
    void* peer_ptrs_dev = nullptr;
    std::vector<std::string> imported_keys;

    // Device activations & weights
    static constexpr int MAX_T = 64;
    static constexpr int SLOTS = 8;
    void* x = nullptr;
    void* proj_out = nullptr;
    void* hyper_io = nullptr;
    void* next_h_norm = nullptr;
    void* inj = nullptr;
    void* hc_low = nullptr;
    void* hc_ws = nullptr;
    void* norm_w = nullptr;
    void* ffn_mid = nullptr;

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

    void* w_attn[SLOTS] = {};
    void* w_hc_down[SLOTS] = {};
    void* w_ffn13[SLOTS] = {};
    void* w_ffn2[SLOTS] = {};
    void* w13_nz[SLOTS] = {};
    void* w13_sc[SLOTS] = {};
    void* w2_nz[SLOTS] = {};
    void* w2_sc[SLOTS] = {};

    std::unordered_map<int, aclmdlRI> graphs;

    void* dalloc(size_t bytes, int fill = 0) {
        void* p = nullptr;
        acl_check(rt.aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc", rank);
        acl_check(rt.aclrtMemset(p, bytes, fill, bytes), "aclrtMemset", rank);
        return p;
    }

    bool init(const WorkerArgs& args, int ws) {
        rank = args.rank;
        world_size = ws;
        H = args.hidden_size;
        layers = args.layers;
        use_graph = args.use_graph;

        if (!rt.init()) return false;
        acl_check(rt.aclInit(nullptr), "aclInit", rank);
        acl_check(rt.aclrtSetDevice(rank), "aclrtSetDevice", rank);
        acl_check(rt.aclrtCreateStream(&stream), "aclrtCreateStream", rank);

        if (rt.aclrtGetMemInfo) {
            size_t free_b = 0, tot_b = 0;
            if (rt.aclrtGetMemInfo(1 /*ACL_HBM_MEM*/, &free_b, &tot_b) == ACL_SUCCESS) {
                free_vram_mb = static_cast<uint32_t>(free_b / (1024ull * 1024ull));
                total_vram_mb = static_cast<uint32_t>(tot_b / (1024ull * 1024ull));
            }
        }

        const char* lib_path = resolve_rawops_lib(args.rawops_lib, false);
        if (!ops.load(lib_path)) return false;
        info.struct_size = sizeof(info);
        if (ops.get_info(&info) != 0) return false;

        has_moe     = (ops.moe_w8a8 != nullptr) && ((info.capabilities & RAWOPS_CAP_MOE_W8A8) != 0);
        has_hc_down = (ops.hc_down_act != nullptr) && ((info.capabilities & RAWOPS_CAP_HC_DOWN) != 0);
        has_p2p     = (ops.p2p_ar_hc_rmsnorm != nullptr) && ((info.capabilities & RAWOPS_CAP_P2P_AR_HC_RMSNORM) != 0);

        // Allocate P2P buffers & exchange multi-process HCCS IPC keys if world_size > 1
        p2p_buf       = dalloc(RAWOPS_P2P_BUF_BYTES, 0);
        epoch_buf     = dalloc(RAWOPS_P2P_EPOCH_BYTES, 0);
        peer_ptrs_dev = dalloc(16 * sizeof(uint64_t), 0);

        uint64_t peer_ptrs_host[16] = {};
        peer_ptrs_host[rank] = reinterpret_cast<uint64_t>(p2p_buf);

        if (world_size > 1 && has_p2p) {
            if (!rt.aclrtIpcMemGetExportKey || !rt.aclrtIpcMemImportByKey) {
                std::fprintf(stderr, "[xe_ascend_worker][rank=%d] FATAL missing aclrtIpcMem symbols!\n", rank);
                return false;
            }
            if (rt.aclrtDeviceEnablePeerAccess) {
                for (int q = 0; q < world_size; ++q) {
                    if (q != rank) (void)rt.aclrtDeviceEnablePeerAccess(q, 0);
                }
            }
            char my_key[128] = {};
            acl_check(rt.aclrtIpcMemGetExportKey(p2p_buf, RAWOPS_P2P_BUF_BYTES,
                                                 my_key, sizeof(my_key),
                                                 IPC_EXPORT_DISABLE_PID),
                      "aclrtIpcMemGetExportKey", rank);

            // Use /dev/shm/<shm_name>.p2p_key_<rank> (always a clean POSIX path!)
            std::string base_dir = std::string("/dev/shm/") +
                                   (args.shm_name ? std::string(args.shm_name) : std::string("xe_ftlc"));
            std::string my_path  = base_dir + ".p2p_key_" + std::to_string(rank);
            std::string tmp_path = my_path + ".tmp";
            {
                FILE* f = std::fopen(tmp_path.c_str(), "wb");
                if (!f) { std::perror("fopen p2p key"); return false; }
                std::fwrite(my_key, 1, std::strlen(my_key) + 1, f);
                std::fclose(f);
                ::rename(tmp_path.c_str(), my_path.c_str());
            }

            // Wait for and import all peer keys
            for (int q = 0; q < world_size; ++q) {
                if (q == rank) continue;
                std::string p_path = base_dir + ".p2p_key_" + std::to_string(q);
                char peer_key[128] = {};
                for (int tries = 0; tries < 6000; ++tries) {
                    FILE* f = std::fopen(p_path.c_str(), "rb");
                    if (f) {
                        size_t n = std::fread(peer_key, 1, sizeof(peer_key) - 1, f);
                        std::fclose(f);
                        if (n > 0) break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                if (peer_key[0] == '\0') {
                    std::fprintf(stderr, "[xe_ascend_worker][rank=%d] timeout waiting for peer %d IPC key\n", rank, q);
                    return false;
                }
                void* peer_ptr = nullptr;
                acl_check(rt.aclrtIpcMemImportByKey(&peer_ptr, peer_key, IPC_IMPORT_ENABLE_PEER),
                          "aclrtIpcMemImportByKey", rank);
                peer_ptrs_host[q] = reinterpret_cast<uint64_t>(peer_ptr);
                imported_keys.emplace_back(peer_key);
            }
            // Wait for all ranks to finish importing before cleaning up keys (never unlink .p2p_done_ before peers exit init)
            std::string done_path = base_dir + ".p2p_done_" + std::to_string(rank);
            if (FILE* f = std::fopen(done_path.c_str(), "wb")) { std::fclose(f); }
            for (int q = 0; q < world_size; ++q) {
                std::string qd = base_dir + ".p2p_done_" + std::to_string(q);
                for (int tries = 0; tries < 6000 && ::access(qd.c_str(), F_OK) != 0; ++tries) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            }
            if (rank == 0) {
                for (int q = 0; q < world_size; ++q) {
                    ::unlink((base_dir + ".p2p_key_" + std::to_string(q)).c_str());
                }
            }
        }
        acl_check(rt.aclrtMemcpy(peer_ptrs_dev, 16 * sizeof(uint64_t),
                                 peer_ptrs_host, 16 * sizeof(uint64_t),
                                 ACL_MEMCPY_HOST_TO_DEVICE), "H2D peer_ptrs", rank);

        // Allocate activations & rotating cold-HBM weights
        x           = dalloc(static_cast<size_t>(MAX_T) * H * 2, 0x3c);
        proj_out    = dalloc(static_cast<size_t>(MAX_T) * H * 2, 0x3c);
        hyper_io    = dalloc(static_cast<size_t>(MAX_T) * 4 * H * 2, 0x3c);
        next_h_norm = dalloc(static_cast<size_t>(MAX_T) * 4 * H * 2, 0);
        inj         = dalloc(static_cast<size_t>(MAX_T) * 4 * 2, 0x3f);
        hc_low      = dalloc(static_cast<size_t>(MAX_T) * 64 * 2, 0);
        hc_ws       = dalloc(2ull * 1024 * 1024, 0);
        norm_w      = dalloc(4ull * H * 2, 0x3c);
        ffn_mid     = dalloc(static_cast<size_t>(MAX_T) * (2 * I) * 2, 0x3c);

        for (int s = 0; s < SLOTS; ++s) {
            w_attn[s]    = dalloc(static_cast<size_t>(H) * H * 2, 0x3c);
            w_hc_down[s] = dalloc(256ull * H * 2, 0x3c);
            if (has_moe) {
                w13_nz[s] = dalloc(static_cast<size_t>(E_loc) * (2 * I) * H, 1);
                w13_sc[s] = dalloc(static_cast<size_t>(E_loc) * (2 * I) * 4, 0);
                w2_nz[s]  = dalloc(static_cast<size_t>(E_loc) * H * I, 1);
                w2_sc[s]  = dalloc(static_cast<size_t>(E_loc) * H * 4, 0);
            } else {
                w_ffn13[s] = dalloc(static_cast<size_t>(2 * I) * H * 2, 0x3c);
                w_ffn2[s]  = dalloc(static_cast<size_t>(H) * I * 2, 0x3c);
            }
        }
        if (has_moe) {
            topk_ids = dalloc(static_cast<size_t>(MAX_T) * top_k * 4, 0);
            topk_w   = dalloc(static_cast<size_t>(MAX_T) * top_k * 4, 0);
            sh_part  = dalloc(static_cast<size_t>(MAX_T) * H * 2, 0x3c);
            sh_gate  = dalloc(static_cast<size_t>(MAX_T) * 4, 0);
            moe_out  = dalloc(static_cast<size_t>(MAX_T) * H * 2, 0);
            num_act  = dalloc(256, 0);
            slot_eid = dalloc(max_slots * 4, 0);
            slot_cnt = dalloc(max_slots * 4, 0);
            slot_xsc = dalloc(max_slots * 16 * 4, 0);
            tok_map  = dalloc(static_cast<size_t>(MAX_T) * top_k * 4, 0);
            a13_zz   = dalloc(static_cast<size_t>(max_slots) * 16 * H, 0);
            c13_i32  = dalloc(static_cast<size_t>(max_slots) * 16 * (2 * I) * 4, 0);
            a2_zz    = dalloc(static_cast<size_t>(max_slots) * 16 * I, 0);
            a2_sc    = dalloc(static_cast<size_t>(max_slots) * 16 * 4, 0);
            c2_i32   = dalloc(static_cast<size_t>(max_slots) * 16 * H * 4, 0);

            std::vector<int32_t> h_ids(MAX_T * top_k);
            std::vector<float> h_w(MAX_T * top_k, 0.125f);
            std::vector<float> h_sg(MAX_T, 0.5f);
            for (int t = 0; t < MAX_T; ++t) {
                for (int k = 0; k < top_k; ++k) {
                    h_ids[t * top_k + k] = (k == 0) ? ((t + rank) % E_loc) : (E_loc + ((t * 7 + k * 13) % 112));
                }
            }
            acl_check(rt.aclrtMemcpy(topk_ids, h_ids.size() * 4, h_ids.data(), h_ids.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D ids", rank);
            acl_check(rt.aclrtMemcpy(topk_w,   h_w.size() * 4,   h_w.data(),   h_w.size() * 4,   ACL_MEMCPY_HOST_TO_DEVICE), "H2D w", rank);
            acl_check(rt.aclrtMemcpy(sh_gate,  h_sg.size() * 4,  h_sg.data(),  h_sg.size() * 4,  ACL_MEMCPY_HOST_TO_DEVICE), "H2D sg", rank);
        }
        acl_check(rt.aclrtSynchronizeStream(stream), "engine init sync", rank);
        return true;
    }

    void emit_step(int T) {
        int eff_T = (T <= 0) ? 1 : (T > MAX_T ? MAX_T : T);
        for (int l = 0; l < layers; ++l) {
            int s = l % SLOTS;

            rawops_gemm_bf16_desc_t g_attn{};
            g_attn.struct_size = sizeof(g_attn);
            g_attn.flags   = RAWOPS_GEMM_TRANS_B;
            g_attn.a       = x;
            g_attn.b       = w_attn[s];
            g_attn.c       = proj_out;
            g_attn.M       = eff_T;
            g_attn.N       = H;
            g_attn.K       = H;
            g_attn.max_aic = static_cast<int32_t>(info.aic_cores);
            ops.gemm_bf16(&g_attn, stream);

            rawops_p2p_ar_hc_rmsnorm_desc_t p{};
            p.struct_size = sizeof(p);
            p.flags       = 1u;
            p.local_in    = proj_out;
            p.peer_ptrs   = peer_ptrs_dev;
            p.epoch_buf   = epoch_buf;
            p.hyper_io    = hyper_io;
            p.inj         = inj;
            p.next_w      = norm_w;
            p.next_h_norm = next_h_norm;
            p.T           = eff_T;
            p.H           = H;
            p.rank        = rank;
            p.world_size  = world_size;
            p.eps         = 1e-6f;
            p.max_aiv     = static_cast<int32_t>(info.aiv_cores);
            if (has_p2p) ops.p2p_ar_hc_rmsnorm(&p, stream);

            if (has_hc_down && eff_T <= 48) {
                rawops_hc_down_desc_t hd{};
                hd.struct_size = sizeof(hd);
                hd.a       = x;
                hd.b_nz_t  = w_hc_down[s];
                hd.low_out = hc_low;
                hd.inj_out = inj;
                hd.ws      = hc_ws;
                hd.M       = eff_T;
                hd.N       = 256;
                hd.K       = H;
                hd.hc_low  = 64;
                hd.max_aic = static_cast<int32_t>(info.aic_cores);
                ops.hc_down_act(&hd, stream);
            }

            const void* ffn_out = proj_out;
            if (has_moe) {
                rawops_moe_w8a8_desc_t md{};
                md.struct_size    = sizeof(md);
                md.flags          = RAWOPS_MOE_HAS_SHARED;
                md.x              = x;
                md.topk_ids       = topk_ids;
                md.topk_w         = topk_w;
                md.shared_partial = sh_part;
                md.shared_gate    = sh_gate;
                md.w13_nz         = w13_nz[s];
                md.w13_sc         = w13_sc[s];
                md.w2_nz          = w2_nz[s];
                md.w2_sc          = w2_sc[s];
                md.num_act        = num_act;
                md.slot_eid       = slot_eid;
                md.slot_cnt       = slot_cnt;
                md.slot_xsc       = slot_xsc;
                md.tok_map        = tok_map;
                md.a13_zz         = a13_zz;
                md.c13_i32        = c13_i32;
                md.a2_zz          = a2_zz;
                md.a2_sc          = a2_sc;
                md.c2_i32         = c2_i32;
                md.out            = moe_out;
                md.T              = eff_T;
                md.H              = H;
                md.I              = I;
                md.e_lo           = 0;
                md.E_loc          = E_loc;
                md.top_k          = top_k;
                md.max_slots      = max_slots;
                md.max_aic        = static_cast<int32_t>(info.aic_cores);
                ops.moe_w8a8(&md, stream);
                ffn_out = moe_out;
            } else {
                rawops_gemm_bf16_desc_t g_up{};
                g_up.struct_size = sizeof(g_up);
                g_up.flags = RAWOPS_GEMM_TRANS_B;
                g_up.a = x; g_up.b = w_ffn13[s]; g_up.c = ffn_mid;
                g_up.M = eff_T; g_up.N = 2 * I; g_up.K = H;
                g_up.max_aic = static_cast<int32_t>(info.aic_cores);
                ops.gemm_bf16(&g_up, stream);

                rawops_gemm_bf16_desc_t g_dn{};
                g_dn.struct_size = sizeof(g_dn);
                g_dn.flags = RAWOPS_GEMM_TRANS_B;
                g_dn.a = ffn_mid; g_dn.b = w_ffn2[s]; g_dn.c = proj_out;
                g_dn.M = eff_T; g_dn.N = H; g_dn.K = I;
                g_dn.max_aic = static_cast<int32_t>(info.aic_cores);
                ops.gemm_bf16(&g_dn, stream);
            }

            if (has_p2p) {
                p.local_in = ffn_out;
                ops.p2p_ar_hc_rmsnorm(&p, stream);
            }
        }
    }

    uint32_t execute_step(int T) {
        int bucket = (T <= 0) ? 1 : (T > MAX_T ? MAX_T : T);
        bool graph_on = use_graph && rt.has_graph();
        aclmdlRI g = nullptr;
        if (graph_on) {
            auto it = graphs.find(bucket);
            if (it == graphs.end()) {
                acl_check(rt.aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL),
                          "capture begin", rank);
                emit_step(bucket);
                acl_check(rt.aclmdlRICaptureEnd(stream, &g), "capture end", rank);
                graphs[bucket] = g;
            } else {
                g = it->second;
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        if (g) {
            acl_check(rt.aclmdlRIExecuteAsync(g, stream), "graph exec", rank);
        } else {
            emit_step(bucket);
        }
        acl_check(rt.aclrtSynchronizeStream(stream), "step sync", rank);
        auto t1 = std::chrono::steady_clock::now();
        return static_cast<uint32_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
    }

    void shutdown() {
        for (auto& kv : graphs) {
            if (kv.second) rt.aclmdlRIDestroy(kv.second);
        }
        graphs.clear();
        if (rt.aclrtIpcMemClose) {
            for (const auto& k : imported_keys) {
                (void)rt.aclrtIpcMemClose(k.c_str());
            }
        }
        rt.aclrtFree(p2p_buf); rt.aclrtFree(epoch_buf); rt.aclrtFree(peer_ptrs_dev);
        rt.aclrtFree(x); rt.aclrtFree(proj_out); rt.aclrtFree(hyper_io);
        rt.aclrtFree(next_h_norm); rt.aclrtFree(inj); rt.aclrtFree(hc_low);
        rt.aclrtFree(hc_ws); rt.aclrtFree(norm_w); rt.aclrtFree(ffn_mid);
        for (int s = 0; s < SLOTS; ++s) {
            rt.aclrtFree(w_attn[s]); rt.aclrtFree(w_hc_down[s]);
            if (has_moe) {
                rt.aclrtFree(w13_nz[s]); rt.aclrtFree(w13_sc[s]);
                rt.aclrtFree(w2_nz[s]);  rt.aclrtFree(w2_sc[s]);
            } else {
                rt.aclrtFree(w_ffn13[s]); rt.aclrtFree(w_ffn2[s]);
            }
        }
        if (has_moe) {
            rt.aclrtFree(topk_ids); rt.aclrtFree(topk_w); rt.aclrtFree(sh_part);
            rt.aclrtFree(sh_gate); rt.aclrtFree(moe_out); rt.aclrtFree(num_act);
            rt.aclrtFree(slot_eid); rt.aclrtFree(slot_cnt); rt.aclrtFree(slot_xsc);
            rt.aclrtFree(tok_map); rt.aclrtFree(a13_zz); rt.aclrtFree(c13_i32);
            rt.aclrtFree(a2_zz); rt.aclrtFree(a2_sc); rt.aclrtFree(c2_i32);
        }
        rt.aclrtDestroyStream(stream);
        rt.aclrtResetDevice(rank);
    }
};

}  // namespace

int main(int argc, char** argv) {
    WorkerArgs args = parse_args(argc, argv);
    if (!args.shm_name || args.plan_fd < 0 || args.done_fd < 0) {
        std::fprintf(stderr, "Usage: %s --shm-name NAME --shm-fd FD --rank R --plan-fd PFD --done-fd DFD\n", argv[0]);
        return 1;
    }

    ShmClient shm;
    if (!shm.attach(args.shm_name, args.shm_fd)) return 1;

    // Validate rank / world_size BEFORE spawning heartbeat thread (touch_heartbeat indexes by rank!)
    if (shm.sb.world_size == 0 || shm.sb.world_size > 16 ||
        args.rank < 0 || static_cast<uint32_t>(args.rank) >= shm.sb.world_size) {
        std::fprintf(stderr, "[xe_ascend_worker] FATAL invalid rank=%d for world_size=%u\n",
                     args.rank, shm.sb.world_size);
        shm.detach();
        return 1;
    }
    if (shm.sb.max_seqs == 0 || shm.sb.max_step_tokens == 0) {
        std::fprintf(stderr, "[xe_ascend_worker][rank=%d] FATAL invalid SHM geometry max_seqs=%u max_step_tokens=%u\n",
                     args.rank, shm.sb.max_seqs, shm.sb.max_step_tokens);
        shm.detach();
        return 1;
    }

    std::atomic<bool> stop_hb{false};
    std::thread hb_thread([&]() {
        while (!stop_hb.load(std::memory_order_relaxed)) {
            shm.touch_heartbeat(static_cast<uint32_t>(args.rank));
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
    });

    const bool real_model = (args.model_dir != nullptr && args.model_dir[0] != '\0');
    AscendEngine poc_eng;
    qwen4_native::Qwen4NativeEngine q4_eng;

    uint32_t free_vram_mb = 60000;
    uint32_t total_vram_mb = 65536;
    uint32_t active_kv_pages = (args.num_kv_pages > 0) ? static_cast<uint32_t>(args.num_kv_pages) : 4096u;

    if (real_model) {
        const char* lib_path = resolve_rawops_lib(args.rawops_lib, true);
        if (!q4_eng.init(
                args.model_dir,
                args.shm_name,
                args.rank,
                static_cast<int32_t>(shm.sb.world_size),
                shm.sb,
                args.num_kv_pages,
                lib_path,
                args.use_graph,
                args.gpu_mem_util)) {
            stop_hb.store(true, std::memory_order_relaxed);
            hb_thread.join();
            shm.detach();
            return 1;
        }
        free_vram_mb = q4_eng.free_vram_mb;
        total_vram_mb = q4_eng.total_vram_mb;
        active_kv_pages = static_cast<uint32_t>(q4_eng.num_kv_pages);
    } else {
        if (!poc_eng.init(args, static_cast<int>(shm.sb.world_size))) {
            stop_hb.store(true, std::memory_order_relaxed);
            hb_thread.join();
            shm.detach();
            return 1;
        }
        free_vram_mb = poc_eng.free_vram_mb;
        total_vram_mb = poc_eng.total_vram_mb;
        if (args.rank == 0) {
            std::fprintf(stderr,
                         "[xe_ascend_worker] READY zero-PyTorch ftlc POC worker: soc=%s world=%u layers=%d H=%d graph=%d moe=%d p2p=%d\n",
                         poc_eng.info.soc_name, shm.sb.world_size, poc_eng.layers, poc_eng.H,
                         poc_eng.use_graph ? 1 : 0, poc_eng.has_moe ? 1 : 0, poc_eng.has_p2p ? 1 : 0);
        }
    }

    // Publish initial READY state & wake Rust coordinator
    shm.write_worker_state(
        static_cast<uint32_t>(args.rank), 0, WORKER_STATUS_READY, 0,
        910, free_vram_mb, total_vram_mb, -1,
        active_kv_pages, 0);
    eventfd_signal(args.done_fd, 1);

    uint64_t current_step = 0;
    uint64_t pending_signals = 0;
    std::vector<SeqStepOutput> outputs(shm.sb.max_seqs);

    pollfd pfd{};
    pfd.fd = args.plan_fd;
    pfd.events = POLLIN;

    while (true) {
        // Wait for plan_fd signal from Rust xe-scheduler
        while (pending_signals == 0) {
            if (shm.is_aborted()) goto done_loop;
            int prc = ::poll(&pfd, 1, 200);
            if (prc < 0) {
                if (errno == EINTR) continue;
                goto done_loop;
            }
            if (prc == 0) continue;
            uint64_t cnt = 0;
            ssize_t rn = ::read(args.plan_fd, &cnt, sizeof(cnt));
            if (rn == static_cast<ssize_t>(sizeof(cnt)) && cnt > 0) {
                pending_signals += cnt;
            }
        }
        pending_signals -= 1;

        uint64_t expected_step = current_step + 1;
        StepHeader hdr = shm.read_plan_header(expected_step);
        if (hdr.step_id != expected_step) {
            // Spin briefly if Release store wasn't visible yet (should never happen after eventfd)
            for (int k = 0; k < 1000 && hdr.step_id != expected_step; ++k) {
                hdr = shm.read_plan_header(expected_step);
            }
            if (hdr.step_id != expected_step) {
                std::fprintf(stderr, "[xe_ascend_worker][rank=%d] expected step %llu got %llu\n",
                             args.rank,
                             static_cast<unsigned long long>(expected_step),
                             static_cast<unsigned long long>(hdr.step_id));
                break;
            }
        }
        current_step = hdr.step_id;

        shm.write_worker_state(
            static_cast<uint32_t>(args.rank), current_step - 1, WORKER_STATUS_RUNNING, 0,
            910, free_vram_mb, total_vram_mb, -1,
            active_kv_pages, 0);

        if (hdr.opcode == OPCODE_SHUTDOWN) {
            if (args.rank == 0) {
                shm.write_step_result(current_step, 0, 0, 0, nullptr);
            }
            shm.write_worker_state(
                static_cast<uint32_t>(args.rank), current_step, WORKER_STATUS_READY, 0,
                910, free_vram_mb, total_vram_mb, -1,
                active_kv_pages, 0);
            eventfd_signal(args.done_fd, 1);
            break;
        }

        if (hdr.opcode == OPCODE_EMPTY || hdr.opcode == OPCODE_SLEEP || hdr.opcode == OPCODE_WAKE) {
            if (args.rank == 0) {
                shm.write_step_result(current_step, 1, 0, 0, nullptr);
            }
            shm.write_worker_state(
                static_cast<uint32_t>(args.rank), current_step, WORKER_STATUS_READY, 0,
                910, free_vram_mb, total_vram_mb, -1,
                active_kv_pages, 0);
            eventfd_signal(args.done_fd, 1);
            continue;
        }

        if (hdr.opcode == OPCODE_KV_TRANSFER) {
            if (args.rank == 0) {
                uint32_t nops = hdr.num_seqs;
                if (nops > shm.sb.max_seqs) nops = shm.sb.max_seqs;
                for (uint32_t i = 0; i < nops; ++i) {
                    SeqStepOutput& o = outputs[i];
                    o.req_slot = i;
                    o.num_accepted = 0;
                    o.accepted_tokens[0] = KV_TRANSFER_STATUS_NOT_SUPPORTED;
                    for (int k = 1; k < 8; ++k) o.accepted_tokens[k] = -1;
                    for (int k = 0; k < 8; ++k) o.next_draft_tokens[k] = -1;
                    for (int k = 0; k < 8; ++k) o.accepted_logprobs_bits[k] = 0u;
                }
                shm.write_step_result(current_step, 1, 0, nops, nops > 0 ? outputs.data() : nullptr);
            }
            shm.write_worker_state(
                static_cast<uint32_t>(args.rank), current_step, WORKER_STATUS_READY, 0,
                910, free_vram_mb, total_vram_mb, -1,
                active_kv_pages, 0);
            eventfd_signal(args.done_fd, 1);
            continue;
        }

        if (hdr.opcode == OPCODE_WARMUP_CAPTURE_GRAPHS) {
            uint32_t us = real_model ? 1u : poc_eng.execute_step(1);
            if (args.rank == 0) {
                shm.write_step_result(current_step, us, 0, 0, nullptr);
            }
            shm.write_worker_state(
                static_cast<uint32_t>(args.rank), current_step, WORKER_STATUS_READY, 0,
                910, free_vram_mb, total_vram_mb, -1,
                active_kv_pages, 0);
            eventfd_signal(args.done_fd, 1);
            continue;
        }

        // OPCODE_NORMAL_STEP (and any other step)
        if (real_model) {
            uint32_t num_res = 0;
            uint32_t gpu_us = q4_eng.execute_plan(shm, hdr, outputs, num_res);
            if (args.rank == 0) {
                shm.write_step_result(current_step, gpu_us, 0, num_res,
                                      num_res > 0 ? outputs.data() : nullptr);
            }
        } else {
            int T = static_cast<int>(hdr.num_decoder_rows > 0 ? hdr.num_decoder_rows
                                   : (hdr.num_encoder_tokens > 0 ? hdr.num_encoder_tokens
                                                                 : hdr.num_seqs));
            uint32_t gpu_us = poc_eng.execute_step(T);

            if (args.rank == 0) {
                uint32_t nseq = hdr.num_seqs;
                if (nseq > shm.sb.max_seqs) nseq = shm.sb.max_seqs;
                const int32_t* req_slots = shm.plan_req_slot_ids(current_step);
                for (uint32_t i = 0; i < nseq; ++i) {
                    SeqStepOutput& o = outputs[i];
                    o.req_slot = (req_slots[i] >= 0) ? static_cast<uint32_t>(req_slots[i]) : i;
                    o.num_accepted = 1;
                    o.accepted_tokens[0] = static_cast<int32_t>((current_step + i) & 0x7FFFu) + 1;
                    for (int k = 1; k < 8; ++k) o.accepted_tokens[k] = -1;
                    for (int k = 0; k < 8; ++k) o.next_draft_tokens[k] = -1;
                    for (int k = 0; k < 8; ++k) o.accepted_logprobs_bits[k] = 0u;
                }
                shm.write_step_result(current_step, gpu_us, 0, nseq, outputs.data());
            }
        }

        shm.write_worker_state(
            static_cast<uint32_t>(args.rank), current_step, WORKER_STATUS_READY, 0,
            910, free_vram_mb, total_vram_mb, -1,
            active_kv_pages, 0);
        eventfd_signal(args.done_fd, 1);
    }

done_loop:
    stop_hb.store(true, std::memory_order_relaxed);
    hb_thread.join();
    if (real_model) {
        q4_eng.shutdown(args.shm_name);
    } else {
        if (args.shm_name) {
            std::string done_path = std::string("/dev/shm/") + args.shm_name +
                                    ".p2p_done_" + std::to_string(args.rank);
            ::unlink(done_path.c_str());
        }
        poc_eng.shutdown();
    }
    shm.detach();
    ::close(args.plan_fd);
    ::close(args.done_fd);
    return 0;
}
