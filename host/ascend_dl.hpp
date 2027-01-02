// Zero-header, zero-PyTorch dynamic loader for Huawei Ascend ACL + rawops C-ABI v5.
// Compiles cleanly with both:
//   ftlc -std=c++23 -O3 -fdlopen -Iinclude host/bench_ascend.cpp -o bench_ascend
//   g++  -std=c++23 -O3 -Iinclude host/bench_ascend.cpp -ldl -o bench_ascend

#pragma once

#include "rawops/rawops_abi.h"
#include "rawops/rawops_qwen4.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>

namespace rawops_host {

using aclError      = int32_t;
using aclrtStream   = void*;
using aclrtEvent    = void*;
using aclmdlRI      = void*;

constexpr aclError ACL_SUCCESS = 0;

// aclrtMemMallocPolicy
constexpr int32_t ACL_MEM_MALLOC_HUGE_FIRST     = 0;
constexpr int32_t ACL_MEM_MALLOC_HUGE_FIRST_P2P = 3;

// aclrtMemcpyKind
constexpr int32_t ACL_MEMCPY_HOST_TO_HOST     = 0;
constexpr int32_t ACL_MEMCPY_HOST_TO_DEVICE   = 1;
constexpr int32_t ACL_MEMCPY_DEVICE_TO_HOST   = 2;
constexpr int32_t ACL_MEMCPY_DEVICE_TO_DEVICE = 3;

// aclmdlRICaptureMode
constexpr int32_t ACL_MODEL_RI_CAPTURE_MODE_GLOBAL       = 0;
constexpr int32_t ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL = 1;
constexpr int32_t ACL_MODEL_RI_CAPTURE_MODE_RELAXED      = 2;

struct AscendRT {
    void* acl_handle = nullptr;

    aclError    (*aclInit)(const char*) = nullptr;
    aclError    (*aclFinalize)(void) = nullptr;
    aclError    (*aclrtSetDevice)(int32_t) = nullptr;
    aclError    (*aclrtResetDevice)(int32_t) = nullptr;
    aclError    (*aclrtGetDeviceCount)(uint32_t*) = nullptr;
    const char* (*aclrtGetSocName)(void) = nullptr;
    aclError    (*aclrtDeviceCanAccessPeer)(int32_t*, int32_t, int32_t) = nullptr;
    aclError    (*aclrtDeviceEnablePeerAccess)(int32_t, uint32_t) = nullptr;
    aclError    (*aclrtGetMemInfo)(int32_t, size_t*, size_t*) = nullptr;
    aclError    (*aclrtIpcMemGetExportKey)(void*, size_t, char*, size_t, uint64_t) = nullptr;
    aclError    (*aclrtIpcMemImportByKey)(void**, const char*, uint64_t) = nullptr;
    aclError    (*aclrtIpcMemClose)(const char*) = nullptr;

    aclError (*aclrtCreateStream)(aclrtStream*) = nullptr;
    aclError (*aclrtDestroyStream)(aclrtStream) = nullptr;
    aclError (*aclrtSynchronizeStream)(aclrtStream) = nullptr;

    aclError (*aclrtMalloc)(void**, size_t, int32_t) = nullptr;
    aclError (*aclrtFree)(void*) = nullptr;
    aclError (*aclrtMemset)(void*, size_t, int32_t, size_t) = nullptr;
    aclError (*aclrtMemcpy)(void*, size_t, const void*, size_t, int32_t) = nullptr;
    aclError (*aclrtMemcpyAsync)(void*, size_t, const void*, size_t, int32_t, aclrtStream) = nullptr;
    aclError (*aclrtMallocHost)(void**, size_t) = nullptr;
    aclError (*aclrtFreeHost)(void*) = nullptr;

    aclError (*aclrtCreateEvent)(aclrtEvent*) = nullptr;
    aclError (*aclrtDestroyEvent)(aclrtEvent) = nullptr;
    aclError (*aclrtRecordEvent)(aclrtEvent, aclrtStream) = nullptr;
    aclError (*aclrtSynchronizeEvent)(aclrtEvent) = nullptr;
    aclError (*aclrtEventElapsedTime)(float*, aclrtEvent, aclrtEvent) = nullptr;

    // Optional ACLGraph (ModelRI) capture/replay APIs
    aclError (*aclmdlRICaptureBegin)(aclrtStream, int32_t) = nullptr;
    aclError (*aclmdlRICaptureEnd)(aclrtStream, aclmdlRI*) = nullptr;
    aclError (*aclmdlRIExecuteAsync)(aclmdlRI, aclrtStream) = nullptr;
    aclError (*aclmdlRIDestroy)(aclmdlRI) = nullptr;

    bool has_graph() const {
        return aclmdlRICaptureBegin && aclmdlRICaptureEnd &&
               aclmdlRIExecuteAsync && aclmdlRIDestroy;
    }

    template <typename Fn>
    static bool load_sym(void* h, const char* name, Fn& out, bool required = true) {
        void* p = dlsym(h, name);
        if (!p && required) {
            std::fprintf(stderr, "[ascend_dl] missing symbol: %s (%s)\n",
                         name, dlerror() ? dlerror() : "unknown");
            return false;
        }
        out = reinterpret_cast<Fn>(p);
        return true;
    }

    bool init(const char* acl_path = nullptr) {
        const char* candidates[] = {
            acl_path,
            "libascendcl.so",
            "/usr/local/Ascend/cann/lib64/libascendcl.so",
            "/usr/local/Ascend/cann/x86_64-linux/lib64/libascendcl.so",
            "/usr/local/Ascend/cann/aarch64-linux/lib64/libascendcl.so",
            "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so",
            "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libascendcl.so",
        };
        for (const char* path : candidates) {
            if (!path || !path[0]) continue;
            acl_handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
            if (acl_handle) break;
        }
        if (!acl_handle) {
            std::fprintf(stderr, "[ascend_dl] dlopen(libascendcl.so) failed: %s\n",
                         dlerror() ? dlerror() : "unknown");
            return false;
        }
        bool ok = true;
        ok &= load_sym(acl_handle, "aclInit", aclInit);
        ok &= load_sym(acl_handle, "aclFinalize", aclFinalize);
        ok &= load_sym(acl_handle, "aclrtSetDevice", aclrtSetDevice);
        ok &= load_sym(acl_handle, "aclrtResetDevice", aclrtResetDevice);
        ok &= load_sym(acl_handle, "aclrtGetDeviceCount", aclrtGetDeviceCount);
        ok &= load_sym(acl_handle, "aclrtGetSocName", aclrtGetSocName);
        ok &= load_sym(acl_handle, "aclrtCreateStream", aclrtCreateStream);
        ok &= load_sym(acl_handle, "aclrtDestroyStream", aclrtDestroyStream);
        ok &= load_sym(acl_handle, "aclrtSynchronizeStream", aclrtSynchronizeStream);
        ok &= load_sym(acl_handle, "aclrtMalloc", aclrtMalloc);
        ok &= load_sym(acl_handle, "aclrtFree", aclrtFree);
        ok &= load_sym(acl_handle, "aclrtMemset", aclrtMemset);
        ok &= load_sym(acl_handle, "aclrtMemcpy", aclrtMemcpy);
        load_sym(acl_handle, "aclrtMemcpyAsync", aclrtMemcpyAsync, false);
        load_sym(acl_handle, "aclrtMallocHost", aclrtMallocHost, false);
        load_sym(acl_handle, "aclrtFreeHost", aclrtFreeHost, false);
        ok &= load_sym(acl_handle, "aclrtCreateEvent", aclrtCreateEvent);
        ok &= load_sym(acl_handle, "aclrtDestroyEvent", aclrtDestroyEvent);
        ok &= load_sym(acl_handle, "aclrtRecordEvent", aclrtRecordEvent);
        ok &= load_sym(acl_handle, "aclrtSynchronizeEvent", aclrtSynchronizeEvent);
        ok &= load_sym(acl_handle, "aclrtEventElapsedTime", aclrtEventElapsedTime);

        load_sym(acl_handle, "aclrtDeviceCanAccessPeer", aclrtDeviceCanAccessPeer, false);
        load_sym(acl_handle, "aclrtDeviceEnablePeerAccess", aclrtDeviceEnablePeerAccess, false);
        load_sym(acl_handle, "aclrtGetMemInfo", aclrtGetMemInfo, false);
        load_sym(acl_handle, "aclrtIpcMemGetExportKey", aclrtIpcMemGetExportKey, false);
        load_sym(acl_handle, "aclrtIpcMemImportByKey", aclrtIpcMemImportByKey, false);
        load_sym(acl_handle, "aclrtIpcMemClose", aclrtIpcMemClose, false);
        load_sym(acl_handle, "aclmdlRICaptureBegin", aclmdlRICaptureBegin, false);
        load_sym(acl_handle, "aclmdlRICaptureEnd", aclmdlRICaptureEnd, false);
        load_sym(acl_handle, "aclmdlRIExecuteAsync", aclmdlRIExecuteAsync, false);
        load_sym(acl_handle, "aclmdlRIDestroy", aclmdlRIDestroy, false);
        return ok;
    }
};

struct RawOpsLib {
    void* handle = nullptr;

    int32_t (*get_info)(rawops_info_t*) = nullptr;
    int32_t (*abi_version_910c)(void) = nullptr;
    int32_t (*probe)(const rawops_probe_desc_t*, void*) = nullptr;
    int32_t (*gemm_bf16)(const rawops_gemm_bf16_desc_t*, void*) = nullptr;
    int32_t (*hc_down_act)(const rawops_hc_down_desc_t*, void*) = nullptr;
    int32_t (*moe_w8a8)(const rawops_moe_w8a8_desc_t*, void*) = nullptr;
    int32_t (*moe_w4a8)(const rawops_moe_w4a8_desc_t*, void*) = nullptr;
    int32_t (*p2p_ar_hc_rmsnorm)(const rawops_p2p_ar_hc_rmsnorm_desc_t*, void*) = nullptr;

    // Optional Qwen4 full-model C-ABI v6 entry points
    uint64_t (*q4_capabilities)(void) = nullptr;
    int32_t (*q4_bf16_nd_to_nz)(const rawops_q4_nd_to_nz_desc_t*, void*) = nullptr;
    int32_t (*q4_quant_pack_w8a8_nz)(const rawops_q4_quant_pack_w8a8_desc_t*, void*) = nullptr;
    int32_t (*q4_embed_hc_expand)(const rawops_q4_embed_desc_t*, void*) = nullptr;
    int32_t (*q4_gather_rows_bf16)(const rawops_q4_gather_rows_desc_t*, void*) = nullptr;
    int32_t (*q4_gather_rows_i32)(const rawops_q4_gather_rows_i32_desc_t*, void*) = nullptr;
    int32_t (*q4_extract_top1_i32_i64)(const rawops_q4_extract_top1_desc_t*, void*) = nullptr;
    int32_t (*q4_device_tokens)(const rawops_q4_dev_tok_desc_t*, void*) = nullptr;
    int32_t (*q4_grouped_rmsnorm)(const rawops_q4_grouped_rmsnorm_desc_t*, void*) = nullptr;
    int32_t (*q4_ungrouped_rmsnorm)(const rawops_q4_ungrouped_rmsnorm_desc_t*, void*) = nullptr;
    int32_t (*q4_hc_down_act_vec)(const rawops_q4_hc_down_vec_desc_t*, void*) = nullptr;
    int32_t (*q4_hc_up_mix_mean)(const rawops_q4_hc_up_mix_desc_t*, void*) = nullptr;
    int32_t (*q4_hc_combine_rmsnorm)(const rawops_q4_hc_combine_desc_t*, void*) = nullptr;
    int32_t (*q4_p2p_ar_bf16)(const rawops_q4_p2p_ar_bf16_desc_t*, void*) = nullptr;
    int32_t (*q4_ple_ngram_lookup)(const rawops_q4_ple_ngram_desc_t*, void*) = nullptr;
    int32_t (*q4_ple_gate_norm)(const rawops_q4_ple_gate_norm_desc_t*, void*) = nullptr;
    int32_t (*q4_ple_dilated_conv1d_add)(const rawops_q4_ple_conv_desc_t*, void*) = nullptr;
    int32_t (*q4_gdn_conv1d)(const rawops_q4_gdn_conv_desc_t*, void*) = nullptr;
    int32_t (*q4_gdn_recurrence)(const rawops_q4_gdn_rec_desc_t*, void*) = nullptr;
    int32_t (*q4_gdn_prefill_cube)(const rawops_q4_gdn_prefill_cube_desc_t*, void*) = nullptr;
    int32_t (*q4_gdn_decode_fused)(const rawops_q4_gdn_decode_fused_desc_t*, void*) = nullptr;
    int32_t (*q4_qsa_prologue)(const rawops_q4_qsa_prologue_desc_t*, void*) = nullptr;
    int32_t (*q4_qsa_paged_gqa)(const rawops_q4_qsa_gqa_desc_t*, void*) = nullptr;
    int32_t (*q4_qsa_paged_gqa_cube)(const rawops_q4_qsa_gqa_cube_desc_t*, void*) = nullptr;
    int32_t (*q4_router_topk_shared)(const rawops_q4_router_desc_t*, void*) = nullptr;
    int32_t (*q4_tp_top2_argmax)(const rawops_q4_tp_top2_desc_t*, void*) = nullptr;
    int32_t (*q4_qsa_sparse_idx)(const rawops_q4_qsa_sparse_idx_desc_t*, void*) = nullptr;
    int32_t (*q4_qsa_sparse_idx_cube)(const rawops_q4_qsa_sparse_idx_cube_desc_t*, void*) = nullptr;
    int32_t (*q4_tp_sample_prep)(const rawops_q4_tp_sample_prep_desc_t*, void*) = nullptr;
    int32_t (*q4_mtp_fuse_streams)(const rawops_q4_mtp_fuse_streams_desc_t*, void*) = nullptr;
    int32_t (*q4_mtp_idx_k_tail_copy)(const rawops_q4_mtp_idx_k_tail_copy_desc_t*, void*) = nullptr;
    int32_t (*q4_batch_rollback_states)(const rawops_q4_batch_rollback_desc_t*, void*) = nullptr;
    int32_t (*q4_stage_verify_rollback_mtp)(const rawops_q4_stage_verify_mtp_desc_t*, void*) = nullptr;

    bool has_q4_gdn_apc_save() const {
        return q4_capabilities && ((q4_capabilities() & RAWOPS_Q4_CAP_GDN_APC_SAVE) != 0ull);
    }

    bool has_qwen4_mtp() const {
        return q4_gather_rows_i32 && q4_extract_top1_i32_i64 && q4_ungrouped_rmsnorm &&
               q4_mtp_fuse_streams && q4_mtp_idx_k_tail_copy &&
               q4_batch_rollback_states && q4_stage_verify_rollback_mtp;
    }

    bool has_qwen4() const {
        return get_info && gemm_bf16 && hc_down_act && moe_w8a8 && p2p_ar_hc_rmsnorm &&
               q4_bf16_nd_to_nz && q4_quant_pack_w8a8_nz && q4_embed_hc_expand &&
               q4_gather_rows_bf16 && q4_device_tokens && q4_grouped_rmsnorm &&
               q4_hc_down_act_vec && q4_hc_up_mix_mean && q4_p2p_ar_bf16 &&
               q4_ple_ngram_lookup && q4_ple_gate_norm && q4_ple_dilated_conv1d_add &&
               q4_gdn_conv1d && q4_gdn_recurrence && q4_qsa_prologue &&
               q4_qsa_paged_gqa && q4_router_topk_shared && q4_tp_top2_argmax;
    }

    bool load(const char* path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "[rawops_dl] dlopen(%s) failed: %s\n",
                         path, dlerror() ? dlerror() : "unknown");
            return false;
        }
        bool ok = AscendRT::load_sym(handle, "rawops_get_info", get_info, true);
        AscendRT::load_sym(handle, "rawops_910c_abi_version", abi_version_910c, false);
        AscendRT::load_sym(handle, "rawops_probe", probe, false);
        AscendRT::load_sym(handle, "rawops_gemm_bf16", gemm_bf16, false);
        AscendRT::load_sym(handle, "rawops_hc_down_act", hc_down_act, false);
        AscendRT::load_sym(handle, "rawops_moe_w8a8", moe_w8a8, false);
        AscendRT::load_sym(handle, "rawops_moe_w4a8", moe_w4a8, false);
        AscendRT::load_sym(handle, "rawops_p2p_ar_hc_rmsnorm", p2p_ar_hc_rmsnorm, false);

        AscendRT::load_sym(handle, "rawops_q4_capabilities", q4_capabilities, false);
        AscendRT::load_sym(handle, "rawops_q4_bf16_nd_to_nz", q4_bf16_nd_to_nz, false);
        AscendRT::load_sym(handle, "rawops_q4_quant_pack_w8a8_nz", q4_quant_pack_w8a8_nz, false);
        AscendRT::load_sym(handle, "rawops_q4_embed_hc_expand", q4_embed_hc_expand, false);
        AscendRT::load_sym(handle, "rawops_q4_gather_rows_bf16", q4_gather_rows_bf16, false);
        AscendRT::load_sym(handle, "rawops_q4_gather_rows_i32", q4_gather_rows_i32, false);
        AscendRT::load_sym(handle, "rawops_q4_extract_top1_i32_i64", q4_extract_top1_i32_i64, false);
        AscendRT::load_sym(handle, "rawops_q4_device_tokens", q4_device_tokens, false);
        AscendRT::load_sym(handle, "rawops_q4_grouped_rmsnorm", q4_grouped_rmsnorm, false);
        AscendRT::load_sym(handle, "rawops_q4_ungrouped_rmsnorm", q4_ungrouped_rmsnorm, false);
        AscendRT::load_sym(handle, "rawops_q4_hc_down_act_vec", q4_hc_down_act_vec, false);
        AscendRT::load_sym(handle, "rawops_q4_hc_up_mix_mean", q4_hc_up_mix_mean, false);
        AscendRT::load_sym(handle, "rawops_q4_hc_combine_rmsnorm", q4_hc_combine_rmsnorm, false);
        AscendRT::load_sym(handle, "rawops_q4_p2p_ar_bf16", q4_p2p_ar_bf16, false);
        AscendRT::load_sym(handle, "rawops_q4_ple_ngram_lookup", q4_ple_ngram_lookup, false);
        AscendRT::load_sym(handle, "rawops_q4_ple_gate_norm", q4_ple_gate_norm, false);
        AscendRT::load_sym(handle, "rawops_q4_ple_dilated_conv1d_add", q4_ple_dilated_conv1d_add, false);
        AscendRT::load_sym(handle, "rawops_q4_gdn_conv1d", q4_gdn_conv1d, false);
        AscendRT::load_sym(handle, "rawops_q4_gdn_recurrence", q4_gdn_recurrence, false);
        AscendRT::load_sym(handle, "rawops_q4_gdn_prefill_cube", q4_gdn_prefill_cube, false);
        AscendRT::load_sym(handle, "rawops_q4_gdn_decode_fused", q4_gdn_decode_fused, false);
        AscendRT::load_sym(handle, "rawops_q4_qsa_prologue", q4_qsa_prologue, false);
        AscendRT::load_sym(handle, "rawops_q4_qsa_paged_gqa", q4_qsa_paged_gqa, false);
        AscendRT::load_sym(handle, "rawops_q4_qsa_paged_gqa_cube", q4_qsa_paged_gqa_cube, false);
        AscendRT::load_sym(handle, "rawops_q4_router_topk_shared", q4_router_topk_shared, false);
        AscendRT::load_sym(handle, "rawops_q4_tp_top2_argmax", q4_tp_top2_argmax, false);
        AscendRT::load_sym(handle, "rawops_q4_qsa_sparse_idx", q4_qsa_sparse_idx, false);
        AscendRT::load_sym(handle, "rawops_q4_qsa_sparse_idx_cube", q4_qsa_sparse_idx_cube, false);
        AscendRT::load_sym(handle, "rawops_q4_tp_sample_prep", q4_tp_sample_prep, false);
        AscendRT::load_sym(handle, "rawops_q4_mtp_fuse_streams", q4_mtp_fuse_streams, false);
        AscendRT::load_sym(handle, "rawops_q4_mtp_idx_k_tail_copy", q4_mtp_idx_k_tail_copy, false);
        AscendRT::load_sym(handle, "rawops_q4_batch_rollback_states", q4_batch_rollback_states, false);
        AscendRT::load_sym(handle, "rawops_q4_stage_verify_rollback_mtp", q4_stage_verify_rollback_mtp, false);
        return ok;
    }
};

}  // namespace rawops_host
