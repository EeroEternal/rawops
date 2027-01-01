// Public Descriptor C-ABI v5 implementation for Ascend 950PR (Ascend950PR_957c).
// Zero PyTorch, zero torch_npu, zero aclnn.

#include "rawops/rawops_abi.h"
#include "acl/acl.h"

#include "aclrtlaunch_raw_950_aiv_noop.h"
#include "aclrtlaunch_raw_950_aic_noop.h"
#include "aclrtlaunch_raw_950_mix_noop.h"
#include "aclrtlaunch_raw_950_mix_syncall.h"
#include "aclrtlaunch_raw_950_aiv_hbm_copy.h"
#include "aclrtlaunch_raw_950_aiv_hbm_read.h"

#include "aclrtlaunch_raw_950_cube_16x96_k512.h"
#include "aclrtlaunch_raw_950_cube_48x96_k512.h"
#include "aclrtlaunch_raw_950_cube_128x128_k256.h"
#include "aclrtlaunch_raw_950_cube_128x256_k256.h"
#include "aclrtlaunch_raw_950_cube_16x96_k512_nt.h"
#include "aclrtlaunch_raw_950_cube_128x256_k256_nt.h"
#include "aclrtlaunch_raw_950_p2p_ar_push_sync.h"
#include "aclrtlaunch_raw_950_p2p_ar_reduce_hc_rmsnorm.h"

#include <climits>
#include <cstring>

namespace {
#define RAWOPS_950_CHECK_LAUNCH(...)                                      \
    do {                                                                  \
        if (static_cast<aclError>(__VA_ARGS__) != ACL_SUCCESS) return -1; \
    } while (0)

inline uint32_t grid_cap(int32_t M, int32_t N, int32_t BM, int32_t BN, int32_t cap) {
    int64_t tasks = ((static_cast<int64_t>(M) + BM - 1) / BM) *
                    ((static_cast<int64_t>(N) + BN - 1) / BN);
    int64_t c = (cap > 0) ? cap : 28;
    return static_cast<uint32_t>(tasks < c ? tasks : c);
}
}  // namespace

extern "C" {

int32_t rawops_get_info(rawops_info_t* out) {
    if (!out || out->struct_size < sizeof(rawops_info_t)) return -1;
    out->abi_version  = RAWOPS_ABI_VERSION;
    out->soc          = RAWOPS_SOC_ASCEND_950PR;
    out->aic_cores    = 28;
    out->aiv_cores    = 56;
    out->ub_bytes     = 253952;
    out->l1_bytes     = 524288;
    out->l0c_bytes    = 262144;
    out->capabilities = RAWOPS_CAP_PROBE | RAWOPS_CAP_GEMM_BF16 | RAWOPS_CAP_P2P_AR_HC_RMSNORM;
    out->reserved     = 0;
    std::strncpy(out->soc_name, "Ascend950PR_957c", sizeof(out->soc_name) - 1);
    out->soc_name[sizeof(out->soc_name) - 1] = '\0';
    return 0;
}

int32_t rawops_probe(const rawops_probe_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_probe_desc_t)) return -1;
    auto st = reinterpret_cast<aclrtStream>(stream);
    void* src = const_cast<void*>(d->src);
    void* dst = d->dst;
    uint32_t blk = (d->block_dim > 0) ? static_cast<uint32_t>(d->block_dim) : 28u;

    switch (d->mode) {
        case RAWOPS_PROBE_AIV_NOOP:
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_aiv_noop)(blk, st, dst));
            return 0;
        case RAWOPS_PROBE_AIC_NOOP:
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_aic_noop)(blk, st, dst));
            return 0;
        case RAWOPS_PROBE_MIX_NOOP:
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_mix_noop)(blk, st, dst));
            return 0;
        case RAWOPS_PROBE_MIX_SYNCALL:
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_mix_syncall)(blk, st, dst, d->sync_iters));
            return 0;
        case RAWOPS_PROBE_AIV_HBM_COPY:
            if (!src || !dst || d->bytes == 0) return -2;
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_aiv_hbm_copy)(blk, st, src, dst, d->bytes));
            return 0;
        case RAWOPS_PROBE_AIV_HBM_READ:
            if (!src || !dst || d->bytes == 0) return -2;
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_aiv_hbm_read)(blk, st, src, dst, d->bytes));
            return 0;
        default:
            return -3;
    }
}

int32_t rawops_gemm_bf16(const rawops_gemm_bf16_desc_t* d, void* stream) {
    if (!d || d->struct_size < sizeof(rawops_gemm_bf16_desc_t)) return -1;
    if (!d->a || !d->b || !d->c) return -1;
    if (d->M <= 0 || d->N <= 0 || d->K <= 0) return -1;
    if ((d->N & 15) != 0 || (d->K & 15) != 0 || d->K > 65535) return -1;
    if (d->flags & RAWOPS_GEMM_B_IS_NZ) return -2;
    if (d->flags & RAWOPS_GEMM_OUT_F32) return -2;

    int32_t cap = (d->max_aic > 0) ? d->max_aic : 28;
    void* a_mut = const_cast<void*>(d->a);
    void* b_mut = const_cast<void*>(d->b);
    auto st = reinterpret_cast<aclrtStream>(stream);
    bool trans_b = (d->flags & RAWOPS_GEMM_TRANS_B) != 0;

    if (trans_b) {
        if (d->M <= 16) {
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_cube_16x96_k512)(
                grid_cap(d->M, d->N, 16, 96, cap), st, a_mut, b_mut, d->c, d->M, d->N, d->K));
        } else if (d->M <= 48) {
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_cube_48x96_k512)(
                grid_cap(d->M, d->N, 48, 96, cap), st, a_mut, b_mut, d->c, d->M, d->N, d->K));
        } else if (d->N >= 256) {
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_cube_128x256_k256)(
                grid_cap(d->M, d->N, 128, 256, cap), st, a_mut, b_mut, d->c, d->M, d->N, d->K));
        } else {
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_cube_128x128_k256)(
                grid_cap(d->M, d->N, 128, 128, cap), st, a_mut, b_mut, d->c, d->M, d->N, d->K));
        }
        return 0;
    } else {
        if (d->M <= 16) {
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_cube_16x96_k512_nt)(
                grid_cap(d->M, d->N, 16, 96, cap), st, a_mut, b_mut, d->c, d->M, d->N, d->K));
        } else {
            RAWOPS_950_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(raw_950_cube_128x256_k256_nt)(
                grid_cap(d->M, d->N, 128, 256, cap), st, a_mut, b_mut, d->c, d->M, d->N, d->K));
        }
        return 0;
    }
}

int32_t rawops_hc_down_act(const rawops_hc_down_desc_t*, void*) { return -99; }
int32_t rawops_moe_w8a8(const rawops_moe_w8a8_desc_t*, void*) { return -99; }

int32_t rawops_p2p_ar_hc_rmsnorm(const rawops_p2p_ar_hc_rmsnorm_desc_t* d, void* stream) {
    constexpr int64_t kP2pDataSlotBytes = 8LL * 1024 * 1024;
    if (!d || d->struct_size < sizeof(rawops_p2p_ar_hc_rmsnorm_desc_t)) return -1;
    if (!d->local_in || !d->hyper_io || !d->inj) return -1;
    if (d->T <= 0 || d->T > (INT_MAX / 4) || d->H <= 0 || d->H > 4096 || (d->H & 63) != 0) return -1;
    if (d->world_size <= 0 || d->world_size > 16 || d->rank < 0 || d->rank >= d->world_size) return -1;
    if (d->world_size > 1 && (!d->peer_ptrs || !d->epoch_buf)) return -1;
    int64_t num_elems = static_cast<int64_t>(d->T) * static_cast<int64_t>(d->H);
    if (num_elems > INT_MAX) return -1;
    if (d->world_size > 1 &&
        static_cast<int64_t>(d->world_size) * num_elems * 2LL > kP2pDataSlotBytes) {
        return -1;
    }

    auto st = reinterpret_cast<aclrtStream>(stream);
    void* in_m    = const_cast<void*>(d->local_in);
    void* p_m     = const_cast<void*>(d->peer_ptrs);
    void* ep_m    = d->epoch_buf;
    void* h_m     = d->hyper_io;
    void* inj_m   = const_cast<void*>(d->inj);
    bool do_norm  = ((d->flags & 1u) != 0) && d->next_w && d->next_h_norm;
    void* w_m     = do_norm ? const_cast<void*>(d->next_w) : nullptr;
    void* nh_m    = do_norm ? d->next_h_norm : nullptr;

    aclError err = ACL_SUCCESS;
    if (d->world_size > 1) {
        err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_950_p2p_ar_push_sync)(
            static_cast<uint32_t>(d->world_size), st,
            in_m, p_m, ep_m, d->T, d->H, d->rank, d->world_size));
        if (err != ACL_SUCCESS) return -1;
    }
    int64_t aiv_cap = (d->max_aiv > 0) ? d->max_aiv : 56;
    int64_t tasks = static_cast<int64_t>(d->T) * 4LL;
    uint32_t p2_grid = static_cast<uint32_t>(tasks < aiv_cap ? tasks : aiv_cap);
    err = static_cast<aclError>(ACLRT_LAUNCH_KERNEL(raw_950_p2p_ar_reduce_hc_rmsnorm)(
        p2_grid, st,
        in_m, p_m, ep_m, h_m, inj_m, w_m, nh_m,
        d->T, d->H, d->rank, d->world_size, d->eps));
    return (err == ACL_SUCCESS) ? 0 : -1;
}

}  // extern "C"
