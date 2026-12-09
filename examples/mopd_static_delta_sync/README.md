# Static teacher delta sync: standalone reference PoC

This directory is the first independent implementation of the
[MOPD delta hot-switching RFC](../../docs/rfc/mopd_static_delta_sync.md).
It is intentionally **CPU-only**: no trainer, serving engine, teacher scheduling,
or GPU/distributed transport dependencies.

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

From this directory:

```python
import numpy as np
from static_delta import AnchorDeltaStore, Replica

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

Requires Python 3.10+ and NumPy. No model download or GPU required.

```bash
python3 -m unittest discover -s examples/mopd_static_delta_sync -p 'test_*.py' -v
python3 examples/mopd_static_delta_sync/benchmark.py
```

### Verified results (2026-12-09)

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
demonstrates why the eventual switch planner needs a dense fallback. Timing
fields in the JSON are measurements of this CPU reference, including full-state
hashes; **they are not GPU or MOPD throughput results**.

## Explicit limitations / next milestones

- This is a reference implementation and correctness oracle, not a production
  wire protocol. It retains a full CPU anchor and performs CPU XOR/encoding.
- It has no vLLM runtime layout handling, device-side apply, distributed
  all-rank barrier, tiled codec streaming, shared storage or RDMA.
- A fenced replica recovers using the verified anchor + target patch. The
  eventual implementation must also be able to reload the original full
  checkpoint if its patch/anchor is unavailable or invalid. No dense fallback
  transfer or hot-pair cache is implemented in this reference.
- Next: measure compressibility on **real, verifiably homologous teacher
  checkpoints**, compare full/dense-compressed, direct sparse overwrite, and
  anchor-relative delta payloads. Afterwards, port the minimal apply path to
  PyTorch GPU, measure full H2D versus delta H2D + decode/apply on TP=1/2,
  and verify identical serving state/logprobs before touching teacher
  scheduling or #8610.
