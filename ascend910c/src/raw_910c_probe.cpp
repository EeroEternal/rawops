// Microarchitecture & Launch Overhead Probe Kernels for Ascend 910C (dav-c220)
// Same probe suite as ascend950 for apples-to-apples comparison via ftlc -fdlopen.

#include "kernel_operator.h"

extern "C" __global__ __aicore__ void raw_910c_aiv_noop(GM_ADDR dummy) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)dummy;
}

extern "C" __global__ __aicore__ void raw_910c_aic_noop(GM_ADDR dummy) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    (void)dummy;
}

extern "C" __global__ __aicore__ void raw_910c_mix_noop(GM_ADDR dummy) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)dummy;
}

extern "C" __global__ __aicore__ void raw_910c_mix_syncall(GM_ADDR dummy, int32_t sync_iters) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)dummy;
    for (int32_t i = 0; i < sync_iters; ++i) {
        AscendC::SyncAll<true>();
    }
}

// Pure AIV_ONLY double-buffered streaming HBM copy (2 x 80 KiB = 160 KiB <= 192 KiB UB)
extern "C" __global__ __aicore__ void raw_910c_aiv_hbm_copy(
    GM_ADDR src_gm,
    GM_ADDR dst_gm,
    uint64_t total_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t CHUNK_BYTES = 80 * 1024;
    constexpr uint32_t CHUNK_U32   = CHUNK_BYTES / sizeof(uint32_t);

    uint64_t bid = static_cast<uint64_t>(AscendC::GetBlockIdx());
    uint64_t nblocks = static_cast<uint64_t>(AscendC::GetBlockNum());
    uint64_t total_chunks = total_bytes / CHUNK_BYTES;
    if (bid >= total_chunks) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 2 * CHUNK_BYTES);
    auto buf0 = ub.GetWithOffset<uint32_t>(CHUNK_U32, 0);
    auto buf1 = ub.GetWithOffset<uint32_t>(CHUNK_U32, CHUNK_BYTES);

    AscendC::GlobalTensor<uint32_t> srcG, dstG;
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst_gm));

    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);

    uint64_t step = 0;
    for (uint64_t c = bid; c < total_chunks; c += nblocks, ++step) {
        uint64_t elem_off = c * CHUNK_U32;
        if ((step & 1u) == 0u) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::DataCopy(buf0, srcG[elem_off], CHUNK_U32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
            AscendC::DataCopy(dstG[elem_off], buf0, CHUNK_U32);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        } else {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
            AscendC::DataCopy(buf1, srcG[elem_off], CHUNK_U32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
            AscendC::DataCopy(dstG[elem_off], buf1, CHUNK_U32);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
}

extern "C" __global__ __aicore__ void raw_910c_aiv_hbm_read(
    GM_ADDR src_gm,
    GM_ADDR dst_gm,
    uint64_t total_bytes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t CHUNK_BYTES = 80 * 1024;
    constexpr uint32_t CHUNK_U32   = CHUNK_BYTES / sizeof(uint32_t);

    uint64_t bid = static_cast<uint64_t>(AscendC::GetBlockIdx());
    uint64_t nblocks = static_cast<uint64_t>(AscendC::GetBlockNum());
    uint64_t total_chunks = total_bytes / CHUNK_BYTES;
    if (bid >= total_chunks) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 2 * CHUNK_BYTES);
    auto buf0 = ub.GetWithOffset<uint32_t>(CHUNK_U32, 0);
    auto buf1 = ub.GetWithOffset<uint32_t>(CHUNK_U32, CHUNK_BYTES);

    AscendC::GlobalTensor<uint32_t> srcG, dstG;
    srcG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(src_gm));
    dstG.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(dst_gm));

    uint64_t step = 0;
    for (uint64_t c = bid; c < total_chunks; c += nblocks, ++step) {
        uint64_t elem_off = c * CHUNK_U32;
        if ((step & 1u) == 0u) {
            AscendC::DataCopy(buf0, srcG[elem_off], CHUNK_U32);
        } else {
            AscendC::DataCopy(buf1, srcG[elem_off], CHUNK_U32);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::DataCopy(dstG[bid * 8], buf0, 8);
}
