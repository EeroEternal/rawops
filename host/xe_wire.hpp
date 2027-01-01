// Exact C++23 binary mirror of XEngine's `crates/xe-wire/src/lib.rs` (Protocol v8 & v9).
// Zero Python, zero PyTorch, zero Rust FFI — direct POSIX SHM mmap + C++23 atomics.
// Every struct size, field offset, and the 64-bit FNV-1a layout hash are verified
// with compile-time static_asserts and runtime superblock validation.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

namespace xe_wire {

constexpr uint64_t XENGINE_SHM_MAGIC               = 0x58454E47494E4531ull;
constexpr uint32_t XENGINE_PROTOCOL_VERSION_V8     = 8u;
constexpr uint32_t XENGINE_PROTOCOL_VERSION_V9     = 9u;
constexpr uint32_t XENGINE_PROTOCOL_VERSION        = XENGINE_PROTOCOL_VERSION_V9;
constexpr size_t   MAX_WORKERS                     = 16;
constexpr size_t   SHM_SUPERBLOCK_REGION_BYTES     = 4096;
constexpr size_t   SUPERBLOCK_ABORT_OFFSET         = 128;
constexpr size_t   WORKER_STATES_OFFSET            = 4096;
constexpr size_t   WORKER_STATES_REGION_BYTES      = 4096;
constexpr size_t   VEC_ALIGN                       = 256;
constexpr size_t   PAGE_ALIGN                      = 4096;

constexpr uint32_t WORKER_STATUS_READY             = 1u;
constexpr uint32_t WORKER_STATUS_RUNNING           = 2u;
constexpr uint32_t WORKER_STATUS_ERROR             = 99u;

constexpr uint32_t STEP_FLAG_DECODE_ONLY           = 1u << 0;
constexpr uint32_t STEP_FLAG_DEVICE_TOKENS         = 1u << 1;
constexpr uint32_t STEP_FLAG_NEXT_PREPUBLISHED     = 1u << 2;
constexpr uint32_t STEP_FLAG_SAMPLING              = 1u << 3;
constexpr uint32_t STEP_FLAG_PENALTY               = 1u << 4;
constexpr uint32_t STEP_FLAG_LOGIT_MASK            = 1u << 5;
constexpr uint32_t STEP_FLAG_MULTIMODAL            = 1u << 6;

constexpr int32_t  KV_TRANSFER_DIR_D2H             = 0;
constexpr int32_t  KV_TRANSFER_DIR_H2D             = 1;
constexpr int32_t  KV_TRANSFER_DIR_L2_PUT          = 2;
constexpr int32_t  KV_TRANSFER_DIR_L2_PULL         = 3;
constexpr int32_t  KV_TRANSFER_DIR_SLOT_D2H        = 4;
constexpr int32_t  KV_TRANSFER_DIR_SLOT_H2D        = 5;

constexpr int32_t  KV_TRANSFER_STATUS_OK                = 0;
constexpr int32_t  KV_TRANSFER_STATUS_IO_ERROR          = 1;
constexpr int32_t  KV_TRANSFER_STATUS_CHECKSUM_MISMATCH = 2;
constexpr int32_t  KV_TRANSFER_STATUS_SLOT_MISMATCH     = 3;
constexpr int32_t  KV_TRANSFER_STATUS_NOT_SUPPORTED     = 4;

constexpr size_t   MM_MANIFEST_PATH_BYTES          = 512;
constexpr size_t   MAX_LOGIT_MASK_VOCAB            = 262144;
constexpr size_t   LOGIT_MASK_WORDS                = MAX_LOGIT_MASK_VOCAB / 32;
constexpr uint32_t MAX_DECODE_GRAPH_SEQS           = 512u;

enum StepOpcode : uint32_t {
    OPCODE_EMPTY                 = 0u,
    OPCODE_NORMAL_STEP           = 1u,
    OPCODE_WARMUP_CAPTURE_GRAPHS = 2u,
    OPCODE_RELOAD_FORWARD        = 3u,
    OPCODE_KV_TRANSFER           = 4u,
    OPCODE_ENCODE_MULTIMODAL     = 5u,
    OPCODE_UPDATE_EP_REPLICAS    = 6u,
    OPCODE_SLEEP                 = 7u,
    OPCODE_WAKE                  = 8u,
    OPCODE_SHUTDOWN              = 99u,
};

struct alignas(64) ShmSuperblock {
    uint64_t magic;
    uint32_t protocol_version;
    uint32_t world_size;
    uint32_t max_seqs;
    uint32_t max_step_tokens;
    uint32_t max_decoder_rows;
    uint32_t max_pages_per_seq;
    uint32_t page_block_tokens;
    uint32_t spec_verify_width;
    uint32_t master_pid;
    uint64_t total_shm_bytes;
    uint64_t plan_slot_offsets[2];
    uint64_t plan_slot_stride;
    uint64_t result_slot_offsets[2];
    uint64_t result_slot_stride;
    uint64_t layout_hash;
    uint32_t max_decode_graph_seqs;
    uint32_t _pad_u32;
    uint64_t _reserved[1];
};

struct alignas(64) WorkerSlotState {
    uint64_t ready_step_id;
    uint64_t heartbeat_ns;
    uint32_t worker_pid;
    uint32_t device_sm_arch;
    uint32_t status_code;
    uint32_t error_code;
    uint32_t free_vram_mb;
    uint32_t total_vram_mb;
    int32_t  numa_node;
    uint32_t triton_recompilations;
    uint32_t watched_kernels;
    uint32_t kv_pages;
    uint32_t swa_pages;
    uint32_t _pad_u32;
};

struct alignas(64) StepHeader {
    uint64_t step_id;
    uint32_t opcode;
    uint32_t num_seqs;
    uint32_t num_encoder_tokens;
    uint32_t encoder_graph_bucket;
    uint32_t num_decoder_rows;
    uint32_t decoder_graph_bucket;
    uint32_t num_sample_rows;
    uint32_t is_dspark_verify;
    uint32_t flags;
    uint32_t _reserved[3];
};

struct alignas(64) StepResultHeader {
    uint64_t completed_step_id;
    uint32_t gpu_exec_us;
    uint32_t status_code;
    uint32_t num_seq_results;
    uint32_t _pad[11];
};

struct SeqStepOutput {
    uint32_t req_slot;
    uint32_t num_accepted;
    int32_t  accepted_tokens[8];
    int32_t  next_draft_tokens[8];
    uint32_t accepted_logprobs_bits[8];
};

// Compile-time Rust `crates/xe-wire` layout parity guards
static_assert(sizeof(ShmSuperblock)    == 128, "ShmSuperblock size drift");
static_assert(sizeof(WorkerSlotState)  == 64,  "WorkerSlotState size drift");
static_assert(sizeof(StepHeader)       == 64,  "StepHeader size drift");
static_assert(sizeof(StepResultHeader) == 64,  "StepResultHeader size drift");
static_assert(sizeof(SeqStepOutput)    == 104, "SeqStepOutput size drift");

static_assert(offsetof(ShmSuperblock, total_shm_bytes)       == 48);
static_assert(offsetof(ShmSuperblock, plan_slot_offsets)     == 56);
static_assert(offsetof(ShmSuperblock, plan_slot_stride)      == 72);
static_assert(offsetof(ShmSuperblock, result_slot_offsets)   == 80);
static_assert(offsetof(ShmSuperblock, result_slot_stride)    == 96);
static_assert(offsetof(ShmSuperblock, layout_hash)           == 104);
static_assert(offsetof(ShmSuperblock, max_decode_graph_seqs) == 112);

static_assert(offsetof(WorkerSlotState, heartbeat_ns)          == 8);
static_assert(offsetof(WorkerSlotState, worker_pid)            == 16);
static_assert(offsetof(WorkerSlotState, status_code)           == 24);
static_assert(offsetof(WorkerSlotState, numa_node)             == 40);
static_assert(offsetof(WorkerSlotState, triton_recompilations) == 44);
static_assert(offsetof(WorkerSlotState, watched_kernels)       == 48);
static_assert(offsetof(WorkerSlotState, kv_pages)              == 52);
static_assert(offsetof(WorkerSlotState, swa_pages)             == 56);

static_assert(offsetof(StepHeader, flags)                       == 40);
static_assert(offsetof(SeqStepOutput, accepted_logprobs_bits)   == 72);

constexpr size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

struct StepPlanLayout {
    size_t total_slot_bytes;
    size_t header_offset;
    size_t token_ids_offset;
    size_t positions_offset;
    size_t req_slot_ids_offset;
    size_t replay_mask_offset;
    size_t engram_prev_window_offset;
    size_t narrow_keep_indices_offset;
    size_t sample_row_indices_offset;
    size_t seq_lens_offset;
    size_t query_start_loc_offset;
    size_t global_kv_page_table_offset;
    size_t swa_page_table_offset;
    size_t compressor_slot_ids_offset;
    size_t temperatures_offset;
    size_t top_p_offset;
    size_t top_k_offset;
    size_t rng_seeds_offset;
    size_t presence_penalties_offset;
    size_t frequency_penalties_offset;
    size_t penalty_reset_mask_offset;
    size_t logit_mask_row_flags_offset;
    size_t logit_mask_bits_offset;
    size_t mm_manifest_path_offset;
    size_t admission_ids_offset;

    static StepPlanLayout compute(const ShmSuperblock& sb) {
        size_t max_t   = sb.max_step_tokens;
        size_t max_dec = sb.max_decoder_rows;
        size_t max_b   = sb.max_seqs;
        size_t max_p   = sb.max_pages_per_seq;

        StepPlanLayout l{};
        l.header_offset = 0;
        size_t c = align_up(sizeof(StepHeader), VEC_ALIGN);

        l.token_ids_offset = c;               c = align_up(c + max_t * 4, VEC_ALIGN);
        l.positions_offset = c;               c = align_up(c + max_t * 4, VEC_ALIGN);
        l.req_slot_ids_offset = c;            c = align_up(c + max_t * 4, VEC_ALIGN);
        l.replay_mask_offset = c;             c = align_up(c + max_t, VEC_ALIGN);
        l.engram_prev_window_offset = c;      c = align_up(c + max_t * 3 * 4, VEC_ALIGN);
        l.narrow_keep_indices_offset = c;     c = align_up(c + max_dec * 4, VEC_ALIGN);
        l.sample_row_indices_offset = c;      c = align_up(c + max_dec * 4, VEC_ALIGN);
        l.seq_lens_offset = c;                c = align_up(c + max_b * 4, VEC_ALIGN);
        l.query_start_loc_offset = c;         c = align_up(c + (max_b + 1) * 4, VEC_ALIGN);
        l.global_kv_page_table_offset = c;    c = align_up(c + max_b * max_p * 4, VEC_ALIGN);
        l.swa_page_table_offset = c;          c = align_up(c + max_b * 4 * 4, VEC_ALIGN);
        l.compressor_slot_ids_offset = c;     c = align_up(c + max_b * 4, VEC_ALIGN);
        l.temperatures_offset = c;            c = align_up(c + max_b * 4, VEC_ALIGN);
        l.top_p_offset = c;                   c = align_up(c + max_b * 4, VEC_ALIGN);
        l.top_k_offset = c;                   c = align_up(c + max_b * 4, VEC_ALIGN);
        l.rng_seeds_offset = c;               c = align_up(c + max_b * 8, VEC_ALIGN);
        l.presence_penalties_offset = c;      c = align_up(c + max_b * 4, VEC_ALIGN);
        l.frequency_penalties_offset = c;     c = align_up(c + max_b * 4, VEC_ALIGN);
        l.penalty_reset_mask_offset = c;      c = align_up(c + max_b, VEC_ALIGN);
        l.logit_mask_row_flags_offset = c;    c = align_up(c + max_b, VEC_ALIGN);
        l.logit_mask_bits_offset = c;         c = align_up(c + max_b * LOGIT_MASK_WORDS * 4, VEC_ALIGN);
        l.mm_manifest_path_offset = c;
        if (sb.protocol_version >= XENGINE_PROTOCOL_VERSION_V9) {
            l.admission_ids_offset = align_up(c + MM_MANIFEST_PATH_BYTES, VEC_ALIGN);
            c = align_up(l.admission_ids_offset + max_b * 8, PAGE_ALIGN);
        } else {
            l.admission_ids_offset = 0;
            c = align_up(c + MM_MANIFEST_PATH_BYTES, PAGE_ALIGN);
        }
        l.total_slot_bytes = c;
        return l;
    }

    uint64_t layout_hash(uint32_t proto_ver, size_t result_slot_stride) const {
        constexpr uint64_t FNV_BASIS = 0xcbf29ce484222325ull;
        constexpr uint64_t FNV_PRIME = 0x00000100000001b3ull;
        auto fnv_word = [](uint64_t h, uint64_t w) -> uint64_t {
            for (int b = 0; b < 8; ++b) {
                h ^= ((w >> (b * 8)) & 0xffu);
                h *= FNV_PRIME;
            }
            return h;
        };
        const uint64_t common_words[] = {
            proto_ver,
            sizeof(ShmSuperblock),
            sizeof(WorkerSlotState),
            sizeof(StepHeader),
            sizeof(StepResultHeader),
            sizeof(SeqStepOutput),
            SUPERBLOCK_ABORT_OFFSET,
            WORKER_STATES_OFFSET,
            STEP_FLAG_DECODE_ONLY,
            STEP_FLAG_DEVICE_TOKENS,
            STEP_FLAG_NEXT_PREPUBLISHED,
            STEP_FLAG_SAMPLING,
            STEP_FLAG_PENALTY,
            STEP_FLAG_LOGIT_MASK,
            STEP_FLAG_MULTIMODAL,
            LOGIT_MASK_WORDS,
            MM_MANIFEST_PATH_BYTES,
            MAX_DECODE_GRAPH_SEQS,
            offsetof(ShmSuperblock, total_shm_bytes),
            offsetof(ShmSuperblock, plan_slot_offsets),
            offsetof(ShmSuperblock, plan_slot_stride),
            offsetof(ShmSuperblock, result_slot_offsets),
            offsetof(ShmSuperblock, result_slot_stride),
            offsetof(ShmSuperblock, layout_hash),
            offsetof(ShmSuperblock, max_decode_graph_seqs),
            offsetof(WorkerSlotState, heartbeat_ns),
            offsetof(WorkerSlotState, status_code),
            offsetof(WorkerSlotState, numa_node),
            offsetof(WorkerSlotState, triton_recompilations),
            offsetof(WorkerSlotState, watched_kernels),
            offsetof(WorkerSlotState, kv_pages),
            offsetof(WorkerSlotState, swa_pages),
            offsetof(StepHeader, flags),
            offsetof(SeqStepOutput, accepted_logprobs_bits),
            total_slot_bytes,
            header_offset,
            token_ids_offset,
            positions_offset,
            req_slot_ids_offset,
            replay_mask_offset,
            engram_prev_window_offset,
            narrow_keep_indices_offset,
            sample_row_indices_offset,
            seq_lens_offset,
            query_start_loc_offset,
            global_kv_page_table_offset,
            swa_page_table_offset,
            compressor_slot_ids_offset,
            temperatures_offset,
            top_p_offset,
            top_k_offset,
            rng_seeds_offset,
            presence_penalties_offset,
            frequency_penalties_offset,
            penalty_reset_mask_offset,
            logit_mask_row_flags_offset,
            logit_mask_bits_offset,
            mm_manifest_path_offset,
        };
        uint64_t h = FNV_BASIS;
        for (uint64_t w : common_words) h = fnv_word(h, w);
        if (proto_ver >= XENGINE_PROTOCOL_VERSION_V9) {
            h = fnv_word(h, admission_ids_offset);
        }
        h = fnv_word(h, result_slot_stride);
        return h;
    }
};

inline uint64_t monotonic_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
           static_cast<uint64_t>(ts.tv_nsec);
}

inline uint64_t atomic_load_u64_acq(const void* p) {
    return __atomic_load_n(reinterpret_cast<const uint64_t*>(p), __ATOMIC_ACQUIRE);
}
inline void atomic_store_u64_rel(void* p, uint64_t v) {
    __atomic_store_n(reinterpret_cast<uint64_t*>(p), v, __ATOMIC_RELEASE);
}
inline uint32_t atomic_load_u32_acq(const void* p) {
    return __atomic_load_n(reinterpret_cast<const uint32_t*>(p), __ATOMIC_ACQUIRE);
}
inline void atomic_store_u32_rel(void* p, uint32_t v) {
    __atomic_store_n(reinterpret_cast<uint32_t*>(p), v, __ATOMIC_RELEASE);
}

struct ShmClient {
    uint8_t*       base = nullptr;
    size_t         mapped_bytes = 0;
    ShmSuperblock  sb{};
    StepPlanLayout layout{};

    bool attach(const char* shm_name, int shm_fd) {
        int fd = shm_fd;
        if (fd < 0) {
            char path[256];
            std::snprintf(path, sizeof(path), "/dev/shm/%s", shm_name);
            fd = ::open(path, O_RDWR | O_CLOEXEC);
            if (fd < 0) {
                std::perror("[xe_wire] open /dev/shm failed");
                return false;
            }
        }
        uint8_t prefix[4096];
        ssize_t n = ::pread(fd, prefix, sizeof(prefix), 0);
        if (n != static_cast<ssize_t>(sizeof(prefix))) {
            std::fprintf(stderr, "[xe_wire] superblock pread truncated (%zd)\n", n);
            ::close(fd);
            return false;
        }
        std::memcpy(&sb, prefix, sizeof(sb));
        const bool ver_ok = (sb.protocol_version == XENGINE_PROTOCOL_VERSION_V8 ||
                             sb.protocol_version == XENGINE_PROTOCOL_VERSION_V9);
        if (sb.magic != XENGINE_SHM_MAGIC || !ver_ok) {
            std::fprintf(stderr, "[xe_wire] magic/version mismatch: magic=0x%llx ver=%u (supported: 8, 9)\n",
                         static_cast<unsigned long long>(sb.magic), sb.protocol_version);
            ::close(fd);
            return false;
        }
        layout = StepPlanLayout::compute(sb);
        size_t exp_res_stride = align_up(sizeof(StepResultHeader) + sb.max_seqs * sizeof(SeqStepOutput), PAGE_ALIGN);
        uint64_t exp_hash = layout.layout_hash(sb.protocol_version, exp_res_stride);
        if (sb.plan_slot_stride != layout.total_slot_bytes ||
            sb.result_slot_stride != exp_res_stride ||
            sb.layout_hash != exp_hash) {
            std::fprintf(stderr, "[xe_wire] ABI layout_hash mismatch: shm=0x%016llx != cpp=0x%016llx\n",
                         static_cast<unsigned long long>(sb.layout_hash),
                         static_cast<unsigned long long>(exp_hash));
            ::close(fd);
            return false;
        }
        void* m = ::mmap(nullptr, sb.total_shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) {
            std::perror("[xe_wire] mmap failed");
            return false;
        }
        base = static_cast<uint8_t*>(m);
        mapped_bytes = sb.total_shm_bytes;
        return true;
    }

    void detach() {
        if (base) {
            ::munmap(base, mapped_bytes);
            base = nullptr;
            mapped_bytes = 0;
        }
    }

    bool is_aborted() const {
        return atomic_load_u32_acq(base + SUPERBLOCK_ABORT_OFFSET) != 0u;
    }

    WorkerSlotState* worker_slot(uint32_t rank) const {
        return reinterpret_cast<WorkerSlotState*>(base + WORKER_STATES_OFFSET + rank * sizeof(WorkerSlotState));
    }

    void touch_heartbeat(uint32_t rank) const {
        atomic_store_u64_rel(&worker_slot(rank)->heartbeat_ns, monotonic_ns());
    }

    void write_worker_state(
        uint32_t rank,
        uint64_t ready_step_id,
        uint32_t status_code,
        uint32_t error_code,
        uint32_t device_arch,
        uint32_t free_vram_mb,
        uint32_t total_vram_mb,
        int32_t  numa_node,
        uint32_t kv_pages,
        uint32_t swa_pages) const
    {
        auto* ws = worker_slot(rank);
        atomic_store_u64_rel(&ws->heartbeat_ns, monotonic_ns());
        ws->worker_pid = static_cast<uint32_t>(::getpid());
        ws->device_sm_arch = device_arch;
        ws->error_code = error_code;
        ws->free_vram_mb = free_vram_mb;
        ws->total_vram_mb = total_vram_mb;
        ws->numa_node = numa_node;
        ws->triton_recompilations = 0;
        ws->watched_kernels = 0;
        atomic_store_u32_rel(&ws->kv_pages, kv_pages);
        atomic_store_u32_rel(&ws->swa_pages, swa_pages);
        atomic_store_u64_rel(&ws->ready_step_id, ready_step_id);
        atomic_store_u32_rel(&ws->status_code, status_code);
    }

    uint8_t* plan_slot_base(uint64_t step_id) const {
        return base + sb.plan_slot_offsets[step_id & 1u];
    }

    uint8_t* result_slot_base(uint64_t step_id) const {
        return base + sb.result_slot_offsets[step_id & 1u];
    }

    StepHeader read_plan_header(uint64_t step_id) const {
        const uint8_t* slot = plan_slot_base(step_id);
        StepHeader h{};
        h.step_id = atomic_load_u64_acq(slot);
        std::memcpy(reinterpret_cast<uint8_t*>(&h) + 8, slot + 8, sizeof(StepHeader) - 8);
        return h;
    }

    const int32_t* plan_req_slot_ids(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.req_slot_ids_offset);
    }

    const int32_t* plan_token_ids(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.token_ids_offset);
    }

    const int32_t* plan_positions(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.positions_offset);
    }

    const int32_t* plan_query_start_loc(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.query_start_loc_offset);
    }

    const int32_t* plan_seq_lens(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.seq_lens_offset);
    }

    const int32_t* plan_sample_row_indices(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.sample_row_indices_offset);
    }

    const int32_t* plan_global_kv_page_table(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.global_kv_page_table_offset);
    }

    const int32_t* plan_compressor_slot_ids(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.compressor_slot_ids_offset);
    }

    const uint8_t* plan_replay_mask(uint64_t step_id) const {
        return reinterpret_cast<const uint8_t*>(plan_slot_base(step_id) + layout.replay_mask_offset);
    }

    const float* plan_temperatures(uint64_t step_id) const {
        return reinterpret_cast<const float*>(plan_slot_base(step_id) + layout.temperatures_offset);
    }

    const float* plan_top_p(uint64_t step_id) const {
        return reinterpret_cast<const float*>(plan_slot_base(step_id) + layout.top_p_offset);
    }

    const int32_t* plan_top_k(uint64_t step_id) const {
        return reinterpret_cast<const int32_t*>(plan_slot_base(step_id) + layout.top_k_offset);
    }

    const uint64_t* plan_rng_seeds(uint64_t step_id) const {
        return reinterpret_cast<const uint64_t*>(plan_slot_base(step_id) + layout.rng_seeds_offset);
    }

    const float* plan_presence_penalties(uint64_t step_id) const {
        return reinterpret_cast<const float*>(plan_slot_base(step_id) + layout.presence_penalties_offset);
    }

    const float* plan_frequency_penalties(uint64_t step_id) const {
        return reinterpret_cast<const float*>(plan_slot_base(step_id) + layout.frequency_penalties_offset);
    }

    const uint8_t* plan_penalty_reset_mask(uint64_t step_id) const {
        return reinterpret_cast<const uint8_t*>(plan_slot_base(step_id) + layout.penalty_reset_mask_offset);
    }

    const uint8_t* plan_logit_mask_row_flags(uint64_t step_id) const {
        return reinterpret_cast<const uint8_t*>(plan_slot_base(step_id) + layout.logit_mask_row_flags_offset);
    }

    const uint32_t* plan_logit_mask_bits(uint64_t step_id) const {
        return reinterpret_cast<const uint32_t*>(plan_slot_base(step_id) + layout.logit_mask_bits_offset);
    }

    const uint64_t* plan_admission_ids(uint64_t step_id) const {
        if (sb.protocol_version < XENGINE_PROTOCOL_VERSION_V9 || layout.admission_ids_offset == 0) {
            return nullptr;
        }
        return reinterpret_cast<const uint64_t*>(plan_slot_base(step_id) + layout.admission_ids_offset);
    }

    void write_step_result(
        uint64_t step_id,
        uint32_t gpu_exec_us,
        uint32_t status_code,
        uint32_t num_seqs,
        const SeqStepOutput* outputs) const
    {
        uint8_t* slot = result_slot_base(step_id);
        auto* hdr = reinterpret_cast<StepResultHeader*>(slot);
        hdr->gpu_exec_us = gpu_exec_us;
        hdr->status_code = status_code;
        hdr->num_seq_results = num_seqs;
        std::memset(hdr->_pad, 0, sizeof(hdr->_pad));
        if (num_seqs > 0 && outputs) {
            std::memcpy(slot + sizeof(StepResultHeader), outputs, num_seqs * sizeof(SeqStepOutput));
        }
        atomic_store_u64_rel(&hdr->completed_step_id, step_id);
    }
};

}  // namespace xe_wire
