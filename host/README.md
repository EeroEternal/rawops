# Native Zero-Python Ascend Worker (`ftlc` + `rawops`)

A zero-Python, zero-PyTorch, zero-`aclnn`, zero-HCCL native Ascend 910C inference worker compiled by `ftlc` (`~105 ms` build, `~303 KiB` binary) that plugs directly into an unmodified Rust `xe-server` (`xe-wire` v8 / v9 POSIX SHM + Linux `eventfd`, compatible with both XEngine v1.7.10 and v1.8.0).

## Architecture

```text
Rust xe-server (run / serve, v1.7.10 xe-wire v8 & v1.8.0 xe-wire v9)
   │  xe-wire v8/v9 POSIX SHM + eventfd
   ▼
8 × xe_ascend_worker (C++23 compiled by ftlc -O3 -fdlopen)
   ├── host/safetensors.hpp     mmap direct H2D weight loader + on-NPU NZ / W8A8 packer
   ├── host/qwen4_engine.hpp    48-layer Qwen4 (36 GDN + 12 QSA + Layer-1 PLE + 512-E MoE W8A8)
   ├── host/xe_wire.hpp         xe-wire v8/v9 SHM client & sampling/penalty/logit-mask accessors
   └── host/ascend_dl.hpp       dlopen("libascendcl.so") + dlopen("librawops_qwen4_910c.so")
         ├── HCCS P2P AllReduce via aclrtIpcMemGetExportKey / ImportByKey (zero HCCL)
         ├── Per-bucket short & tiered long-context Decode ACLGraphs
         ├── Block-4 Sparse Indexer (ctx > 2048 -> Top-512 blocks)
         └── Zero-HCCL TP8 SplitMix64 Stochastic Sampler (temp / top_p / top_k / penalties / logit_mask)
```

## Build

### 1. Build Device Kernel Library (`librawops_qwen4_910c.so`)

> Note: AscendC's `merge_aiv_obj_text` mutates object files in-place; always use a clean build directory when rebuilding kernels.

```bash
source /usr/local/Ascend/cann/set_env.sh
rm -rf build_q4_910c
cmake -S ascend910c -B build_q4_910c -DCMAKE_BUILD_TYPE=Release
cmake --build build_q4_910c --target rawops_qwen4_910c -j 16
```

### 2. Compile Native Worker with `ftlc`

```bash
ftlc -std=c++23 -O3 -fdlopen -Iinclude host/xe_ascend_worker.cpp -o xe_ascend_worker
```

## Usage with `xe-server`

### Offline Parity & E2E Benchmark (`xe-server run`)

```bash
export XENGINE_RAWOPS_LIB=/path/to/build_q4_910c/librawops_qwen4_910c.so

xe-server run \
  --model-dir /path/to/Qwen3.8-Flash-Next \
  --world-size 8 \
  --python /path/to/xe_ascend_worker \
  --worker-root /path/to/workdir \
  --num-kv-pages 4096 \
  --max-pages-per-seq 512 \
  --speculative-method none \
  --bench-tiers "decode_c1_128:1:2:128:128;decode_c4_128:4:8:128:128;decode_c16_128:16:16:128:128"
```

### Online OpenAI HTTP/SSE Server (`xe-server serve`)

```bash
export XENGINE_RAWOPS_LIB=/path/to/build_q4_910c/librawops_qwen4_910c.so

xe-server serve \
  --model-dir /path/to/Qwen3.8-Flash-Next \
  --world-size 8 \
  --attention-dp-width 1 \
  --python /path/to/xe_ascend_worker \
  --worker-root /path/to/workdir \
  --host 127.0.0.1 \
  --port 43537 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching \
  --speculative-method none
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `XENGINE_RAWOPS_LIB` | auto-detect | Explicit path to `librawops_qwen4_910c.so` |
| `XENGINE_ASCEND_ENABLE_NPUGRAPH` | `1` | Enable (`1`) or disable (`0`) Decode ACLGraph capture/replay |
| `XENGINE_QWEN4_DISABLE_SPARSE_INDEXER` | `0` | Force dense QSA attention even when `ctx > 2048` (`1` = dense) |

## Verified 8-Die Ascend 910C (`Ascend910_9392`) Results

Model: `Qwen3.8-Flash-Next` (48 layers, 335 GB BF16, TP=8 / EP=8, `spec=none`, `ACLGraph=1`).

- **Cold Init (`init_wall_ms`)**: `11.38 s` (48L load + on-NPU pack + 6 short-ctx ACLGraphs) / `13.33 s` (`serve` with `42,685` KV pages + 6 short-ctx + 4 long-ctx ACLGraphs).
- **Short-Context Decode (`in=128, out=128`)**:
  - `c=1`: **`113.59 tok/s`**, TPOT **`8.55 ms`**, `p99_itl 8.75 ms`, TTFT `40.79 ms` (`+12.8%` over Python `torch_npu` `100.72 tok/s`).
  - `c=4`: `338.47 tok/s` (TPOT `11.05 ms`), `c=8`: `517.39 tok/s` (TPOT `14.03 ms`), `c=16`: `828.76 tok/s` (TPOT `16.46 ms`).
- **Long-Context Block-4 Sparse Indexer (`out=64`)**:
  - 3025-token Needle-In-A-Haystack: exact 12/12 token match vs Dense before `<|im_end|>`.
  - `lc_c1_6144`: TTFT `2465.1 ms` vs Dense `3038.9 ms` (`-18.9%`), TPOT `9.64 ms` vs `10.38 ms`, total throughput **`+20.2%`**.
  - `lc_c4_6144`: TTFT `4665.7 ms` vs Dense `5958.1 ms` (`-21.7%`), output & total throughput **`+25.9%`**.
- **Online `xe-server serve` Suite**: 7/7 checks passed (`/health` & `/v1/models`, deterministic greedy `temp=0`, bit-exact SplitMix64 `seed` repeatability for `top_k/top_p`, exact full-vocab `Z` with `presence_penalty`/`frequency_penalty`, SSE streaming, mixed greedy+stochastic concurrent batch, and 3014-token HTTP long-context retrieval).
