# Static teacher delta sync

The [MOPD RFC](../../docs/rfc/mopd_static_delta_sync.md) has a NumPy correctness oracle and a packaged Torch data plane for rank-local weight switching. The [Torch API](#torch-weight-switching) and [experiment commands](#reproduce-the-experiments) cover checkpoint sizing, bitwise verification, fixed-input logprobs, and TP1/TP2 microbenchmarks.

For the training feature, see the [MOPD recipe, exporter and vLLM score comparison](../on_policy_distillation_trainer/README.md#shared-qwen2-teachers-with-static-delta-weights).

## Core contract

One immutable anchor, one reversible delta per teacher version, and an
independently versioned live state per replica:

```text
register(T_i) -> D_i = bits(T_i) XOR bits(anchor)
switch(A, B)  -> live XOR D_A XOR D_B
```

The codec selects the smallest actual payload among zero, sparse XOR words,
raw XOR, and zlib-compressed XOR by tensor. No pairwise patch table is built.
The store records exact tensor shape/dtype and a content digest; replicas
validate source and target state, and fence on partial failure.

For clarity, this reference accepts C-contiguous native-endian numeric NumPy
arrays. Use uint16 for raw BF16 words and uint8 for raw FP8 codes; include
scale tensors in the state. Overlapping/tied storage is rejected rather than
silently losing alias semantics.

## Minimal example

With this checkout installed:

```python
import numpy as np
from verl.experimental.teacher_weights.static_delta import AnchorDeltaStore, Replica

anchor = {"weight_bits": np.array([0x3F80, 0x4000, 0x4040], dtype=np.uint16)}
store = AnchorDeltaStore(anchor)

a = store.register("math", {"weight_bits": np.array([0x3F80, 0x4001, 0x4040], dtype=np.uint16)})
b = store.register("code", {"weight_bits": np.array([0x3F81, 0x4000, 0x4040], dtype=np.uint16)})
c = store.register("general", anchor)

replica = Replica(store)
replica.load(a)
replica.switch(b, expected_source=a)
replica.switch(c, expected_source=b)
assert replica.weights["weight_bits"].tobytes() == anchor["weight_bits"].tobytes()
```

## Run from the repository root

Use an installed VERL checkout with the test dependencies, CPU PyTorch and safetensors.

```bash
python -m pytest -q tests/experimental/teacher_loop tests/workers/config/test_distillation_config_on_cpu.py
python3 examples/mopd_static_delta_sync/benchmark.py
```

### NumPy oracle results (2026-12-09)

- 10/10 unit tests pass, including raw BF16 bit patterns, FP8 codes/FP32
  scales, codec reversibility, layout/alias rejection, checksum and version
  checks, interrupted-switch fencing and recovery.
- 40 teachers, 3 independently versioned replicas and 300 randomized
  switches in the correctness test. Each target tensor matched its reference
  bytes exactly.
- The separate [synthetic scaling benchmark](results/synthetic_cpu.json)
  verified 1,200 switches across 2/4/8/16/40 teachers and four change
  densities. These are 131,072 uniformly random uint16 words per teacher
  (256 KiB), not learned model weights.

| Synthetic changed words per teacher | Teacher count | Stored teacher deltas | Mean two-delta payload / full tensor | Switches with no byte advantage |
|---:|---:|---:|---:|---:|
| 0.1% | 40 | 40 | 0.60% | 0/60 |
| 1% | 40 | 40 | 6.00% | 0/60 |
| 10% | 40 | 40 | 42.75% | 0/60 |
| 50% | 40 | 40 | 139.23% | 60/60 |

Payload bytes exclude manifests/checksums; each row uses two anchor-relative
deltas per switch, not one direct pair patch. The 50% case deliberately
demonstrates when the planner should prefer a full copy. Timing
fields in the JSON are measurements of this CPU reference, including full-state
hashes; **they are not GPU or MOPD throughput results**.

## Torch weight switching

[WeightSwitcher.restore](../../verl/experimental/teacher_weights/switcher.py) applies the source and target patches to each live tensor. [TorchRuntime.apply_payload](../../verl/experimental/teacher_weights/torch_runtime.py) performs the in-place update on a same-width integer view. [FileDeltaStore](../../verl/experimental/teacher_weights/file_store.py) publishes an immutable anchor and one patch set per version. Teacher names may repeat across different content digests.

For example, given packed, named rank-local Torch tensor mappings `anchor`, `teacher_a`, `teacher_b`, and `live_a` already holding A, the executable sequence is

```python
from verl.experimental.teacher_weights.switcher import WeightSwitcher
from verl.experimental.teacher_weights.torch_runtime import TorchRuntime

layout = "my-model/bf16/tp1/rank0/packing-v1"
store = TorchRuntime(anchor, layout_id=layout).create_store("rank0-store")  # new directory
a = TorchRuntime(teacher_a, layout_id=layout).register_teacher(store, "A")
b = TorchRuntime(teacher_b, layout_id=layout).register_teacher(store, "B")
switcher = WeightSwitcher(store, TorchRuntime(live_a, layout_id=layout))
switcher.adopt_loaded(a)
plan = switcher.prepare(b, expected_source=a, mode="delta")
switcher.restore(plan)
switcher.commit(plan)
```

Use the same packing, dtype, names, tensor order within each buffer, and TP rank for the whole group. Include persistent code and scale tensors. Packed integer/float tensors of 1, 2, 4 or 8 bytes per element are supported. The runtime rejects overlapping and noncontiguous storage. For an eager module, use canonical named parameters and persistent buffers once; the tied embedding and output head then continue pointing to the same storage. [Working model example](verify_logprobs.py)

One writer publishes versions offline. Each serving rank serializes its own switches. The caller drains inference work and joins other CUDA streams before restore, then invalidates old KV and confirms all ranks before publishing. A failed restore clears `active`; call `abort()` on peers, prepare the target in `full` mode, restore, verify, and only then commit. Supply `full_loader(version, name)` returning the independent checkpoint's CPU array in the store's raw word dtype for recovery from unavailable patches. Native GPU codecs require that loader for full recovery. [Runnable recovery test](../../tests/experimental/teacher_loop/test_switcher.py)

In `auto` mode, two patches whose estimated H2D bytes meet or exceed one full copy select the full path. Debug verification hashes every live tensor before/after delta restore. With `verify=False` the caller owns exclusive mutation and version fencing.

## Reproduce the experiments

Run the commands below from `examples/mopd_static_delta_sync`. Use Python 3.12 with this VERL checkout installed, NumPy, PyTorch and safetensors. Install `zstandard` for CPU Zstd, `transformers` for the eager logprob check. The GPU experiments need a CUDA build of PyTorch. For native compression, install the NVIDIA Python wheel matching that CUDA major (for example `nvidia-nvcomp-cu12` or `nvidia-nvcomp-cu13`); use nvCOMP 5.3+ with `Codec.decompression_config` and use the same version to produce and consume native frames. The adapter binds a codec to one CUDA stream. It parses the header on first decode for each distinct output size, then passes the cached config into subsequent decodes. [NVIDIA API](https://docs.nvidia.com/cuda/nvcomp/py_api.html) · [NVIDIA release notes](https://docs.nvidia.com/cuda/nvcomp/release_notes.html)

### CPU sizes and correctness

The inputs are an anchor and two independently fine-tuned descendants. Record their source revisions and common base alongside the output. Each path can be one local safetensors file or a directory containing shards. For the eager check, supply complete local Transformers directories, including compatible configs, and fixed token IDs valid for all teachers. For packed serving layouts, supply exports from that engine. Include all permanent weight buffers.

```bash
inputs=(--anchor /models/base --a /models/teacher-a --b /models/teacher-b)
python measure.py sizes "${inputs[@]}" --cpu-codec zstd1 > sizes.json
python measure.py verify "${inputs[@]}" --device cpu
python verify_logprobs.py "${inputs[@]}" --device cpu --tokens 1 2 3 4
```

`sizes` reports per-tensor and rank totals for changed words/bits, direct pair and anchor-relative payloads, dense compression and sparse indices plus values. `A_to_B` includes both anchor-relative streams. `zlib1` is the dependency-free default CPU compressor. Raw CPU compressed sizes and GPU-framed transfer sizes have separate measurements. `verify` restores B, A and a full B from disk-backed metadata and checks exact bytes and live addresses after each restore. The separate eager script checks selected next-token logprobs against an independently loaded B with identical input, eval mode, eager attention and KV disabled.

### GPU and TP experiments

```bash
python measure.py verify "${inputs[@]}" --device cuda
python verify_logprobs.py "${inputs[@]}" --device cuda --tokens 1 2 3 4
bench=(bench "${inputs[@]}" --device cuda --warmup 3 --repeats 10 --seed 17)
python measure.py "${bench[@]}" --mode full > full.json
python measure.py "${bench[@]}" --mode sparse-xor > sparse.json
for codec in lz4 zstd ans; do
  python measure.py verify "${inputs[@]}" --device cuda --codec "$codec"
  for mode in compressed-full compressed-xor; do
    python measure.py "${bench[@]}" --mode "$mode" --codec "$codec" > "$mode-$codec.json"
  done
done
```

All four modes read from resident pageable host memory. Full copies write directly into live storage. Compressed methods send native frames, decompress on the current Torch stream into at most 4 MiB of output per frame, then copy or XOR into the destination. Four-byte container lengths stay on the host. CPU zlib/zstd patches in the disk store instead transfer the expanded words. Sparse apply counts the actual host index width and values. `payload_bytes` reports the prepared streams separately; `h2d_bytes` counts bytes submitted by the copy calls. PCIe protocol overhead and hidden driver staging require hardware profiling.

`wall_ms` includes host staging, patch integrity checks on encoded paths, device work and final stream synchronization. Encoding, source reset, full-state digest checks and barriers fall outside that interval. A separate profiled iteration supplies CUDA-event intervals for transfer, decode and apply. The CPU wall clock is used for CPU smoke runs. `max_rank_p50_ms` and `max_rank_p95_ms` summarize per-iteration slowest-rank times. `torch_peak_temp_bytes` measures incremental Torch allocations above live weights; profile a separate run with Nsight Systems CUDA memory tracing for the external nvCOMP workspace, CUDA context and allocator reserves. Keep GPU, dtype, inputs, host medium and warmups fixed across modes.

For TP2, give each process the packed snapshot produced by its serving rank. The training recipe’s `export_vllm.py` prints a `snapshot` directory for each rank. Set `BASE_SNAPSHOT`, `A_SNAPSHOT` and `B_SNAPSHOT` to those three exported paths, replacing `rank0` with literal `rank{rank}` in each. The microbenchmark reads the exported raw words with their logical dtype and validates each tensor checksum. Ordinary Hugging Face checkpoint file shards partition the storage files and do not specify tensor-parallel layout. Use a free loopback port on a single host. The verification harness exchanges readiness through the torchrun rendezvous store before committing each target. It executes no serving requests.

```bash
tp=(--anchor "$BASE_SNAPSHOT" --a "$A_SNAPSHOT" --b "$B_SNAPSHOT")
launch=(torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29500)
"${launch[@]}" measure.py verify "${tp[@]}" --device cuda --codec lz4
"${launch[@]}" measure.py bench "${tp[@]}" --device cuda --mode compressed-xor --codec lz4
```

For the other TP2 baselines use the same launcher, inputs and four-mode matrix above. Each rank must see its assigned GPU and the same teacher selection. A stock HF config is sufficient for TP1 eager testing. Quantized custom modules, serving-specific packing, graph capture, concurrent requests and KV lifecycle require a separate engine-level experiment.

### Smallest useful resource handoff

- CPU size study: local read access to one common base plus two full-weight descendants, matching dtype and layouts. One rank can run on CPU immediately. The helpers keep three input states resident or file-mapped and create per-tensor temporary arrays. Budget additional space for a full host snapshot and scratch for the largest tensor.
- TP1: one NVIDIA CUDA GPU with room for a live model, largest transfer/decode scratch and library workspace. For a roughly 0.5B BF16 pilot, 1 × 16 GiB GPU, 16–32 GiB host RAM and about 10 GiB free local disk are starting budgets. These are estimates. Dense sparse-index expansion, vocabulary size, context, and installed libraries affect peak memory.
- TP2: two GPUs on the same host and corresponding rank-local exports of all three models. Preserve a canonical tensor-name map, packing/TP metadata, source revisions, library versions and GPU model with the experiment results.
- Human review: inspect the changes and rerun the relevant commands in the intended environment before any upstream submission.

### Validation record

The standalone suite ran with Torch 2.7.1+cpu. Twenty tests passed and the real CUDA/nvCOMP round trip skipped. The older synthetic scaling benchmark also reverified 1,200 switches. Temporary BF16/code/scale safetensors exercised the file loaders, size and switch commands, including two CPU torchrun processes and ten measured iterations per rank for full and sparse copy. A locally initialized one-layer tied GPT-2 (hidden size 8) produced identical selected CPU logprobs after A→B and a separate full B load. Real teacher compressibility, native codec execution and production serving logprobs await experiment resources.

### Synthetic CUDA transfer and cached decode

Run these from the experiment directory. The transfer probe only needs CUDA Torch. The cached-decode probe builds a two-layer eager BF16 Qwen2 with random tied weights and a 128-token vocabulary. Both run offline.

```bash
for n in 1 2; do
  NCCL_DEBUG=WARN OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node="$n" bench_synthetic_shard.py
done
OMP_NUM_THREADS=1 USE_TF=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python verify_synthetic_kv.py
```

The first probe splits a 4096 × 8192 BF16 projection by output row. Each synthetic teacher changes one word every 167 or 179 words. Full copy and two successive sparse XORs read resident pageable host buffers and alternate A/B in the same order. The sparse path uploads int64 indices and int16 masks. After six warmups, each of the 20 measured switches includes host submission, H2D, apply and device synchronization. The barrier, state verification and scoring are outside that interval. The table gives the p50 and p95 of the slowest rank per switch, in milliseconds, from one H20 run with Torch 2.4.1 and CUDA 12.4.

| Ranks | Method | H2D bytes across ranks | p50 ms | p95 ms |
|---:|---|---:|---:|---:|
| 1 | Full | 67,108,864 | 6.5612 | 6.7689 |
| 1 | Two sparse XORs | 3,883,800 | 0.4034 | 0.4368 |
| 2 | Full | 67,108,864 | 3.0154 | 3.4153 |
| 2 | Two sparse XORs | 3,883,820 | 0.2392 | 0.3083 |

On both topologies, switching A→B→A preserved the live address, exact weight bits and selected logprobs compared with independent full copies. Each rank generates a seeded shard of the specified shape, so the one- and two-rank runs use different synthetic values. The selected sparsity accounts for the transfer reduction. This probe measures Torch tensor operations; VERL admission, vLLM cache reset, checkpoint I/O, codecs and training overhead require separate end-to-end measurements.

The second probe forces the same next token after a fixed prefix. On Transformers 4.47.1, each teacher's cached and uncached next-token logprob vectors matched in this fixture. After changing the live weights to B, reusing A's KV produced a maximum absolute logprob difference of 0.313560 from an independently loaded B with a fresh prefix. Rebuilding the prefix with B reduced it to 0. The same-teacher measurements control for ordinary cached/uncached numerical differences. This exercises Transformers' explicit KV object; the vLLM server's cache-invalidation RPC still needs an engine-level run.
