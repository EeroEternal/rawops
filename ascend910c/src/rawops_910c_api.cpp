// Public C-ABI implementation for rawops_910c (zero aclnn / zero PyTorch dependency).
// Supports BOTH trans_b=1 (B stored [N, K]) and trans_b=0 (B stored [K, N]).

#include "rawops/rawops_910c.h"
#include "acl/acl.h"

#include "aclrtlaunch_raw_910c_cube_16x96_k512.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256.h"
#include "aclrtlaunch_raw_910c_cube_16x96_k512_nt.h"
#include "aclrtlaunch_raw_910c_cube_48x96_k512_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x128_k256_nt.h"
#include "aclrtlaunch_raw_910c_cube_128x256_k256_nt.h"

extern "C" {

int32_t rawops_910c_abi_version(void) {
    return RAWOPS_910C_ABI_VERSION;
}

int32_t rawops_910c_bf16_gemm(
    const void* a,
    const void* b,
    void* c,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t out_f32,
    int32_t max_aic,
    void* stream)
{
    if (!a || !b || !c) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;
    if (out_f32 != 0) return -1;
    if ((N & 15) != 0 || (K & 15) != 0) return -1;
    if (K > 65535 || (!trans_b && N > 65535)) return -1;

    int32_t cap = (max_aic > 0) ? max_aic : 24;
    void* a_mut = const_cast<void*>(a);
    void* b_mut = const_cast<void*>(b);
    auto st = reinterpret_cast<aclrtStream>(stream);

    if (trans_b != 0) {
        if (M <= 16) {
            int32_t tasks = ((M + 15) / 16) * ((N + 95) / 96);
            uint32_t bd = static_cast<uint32_t>(tasks < cap ? tasks : cap);
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512)(bd, st, a_mut, b_mut, c, M, N, K);
            return 0;
        }
        if (M <= 48) {
            int32_t tasks = ((M + 47) / 48) * ((N + 95) / 96);
            uint32_t bd = static_cast<uint32_t>(tasks < cap ? tasks : cap);
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512)(bd, st, a_mut, b_mut, c, M, N, K);
            return 0;
        }
        int32_t tasks_256 = ((M + 127) / 128) * ((N + 255) / 256);
        if (N >= 256 && (M >= 128 || tasks_256 >= cap)) {
            uint32_t bd = static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap);
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256)(bd, st, a_mut, b_mut, c, M, N, K);
            return 0;
        }
        int32_t tasks_128 = ((M + 127) / 128) * ((N + 127) / 128);
        uint32_t bd = static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap);
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256)(bd, st, a_mut, b_mut, c, M, N, K);
        return 0;
    } else {
        if (M <= 16) {
            int32_t tasks = ((M + 15) / 16) * ((N + 95) / 96);
            uint32_t bd = static_cast<uint32_t>(tasks < cap ? tasks : cap);
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_16x96_k512_nt)(bd, st, a_mut, b_mut, c, M, N, K);
            return 0;
        }
        if (M <= 48) {
            int32_t tasks = ((M + 47) / 48) * ((N + 95) / 96);
            uint32_t bd = static_cast<uint32_t>(tasks < cap ? tasks : cap);
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_48x96_k512_nt)(bd, st, a_mut, b_mut, c, M, N, K);
            return 0;
        }
        int32_t tasks_256 = ((M + 127) / 128) * ((N + 255) / 256);
        if (N >= 256 && (M >= 128 || tasks_256 >= cap)) {
            uint32_t bd = static_cast<uint32_t>(tasks_256 < cap ? tasks_256 : cap);
            ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x256_k256_nt)(bd, st, a_mut, b_mut, c, M, N, K);
            return 0;
        }
        int32_t tasks_128 = ((M + 127) / 128) * ((N + 127) / 128);
        uint32_t bd = static_cast<uint32_t>(tasks_128 < cap ? tasks_128 : cap);
        ACLRT_LAUNCH_KERNEL(raw_910c_cube_128x128_k256_nt)(bd, st, a_mut, b_mut, c, M, N, K);
        return 0;
    }
}

}  // extern "C"
