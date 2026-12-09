# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Size study, verified rank-local switch, and hot-host-buffer microbenchmark."""

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import os
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from verl.experimental.teacher_weights.native_frames import CHUNK_BYTES
from verl.experimental.teacher_weights.static_delta import TensorPatch, TensorSpec
from verl.experimental.teacher_weights.switcher import WeightSwitcher
from verl.experimental.teacher_weights.torch_runtime import TorchRuntime

if __package__:
    from .checkpoints import load_triplet, raw
else:
    from checkpoints import load_triplet, raw


def size_study(states, cpu_codec="zlib1"):
    if cpu_codec == "zstd1":
        from zstandard import ZstdCompressor

        compress = ZstdCompressor(level=1).compress
    else:

        def compress(buffer):
            return zlib.compress(buffer, 1)

    totals = Counter()
    tensors = {}
    bitcount = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
    for name in states[0]:
        anchor, a, b = [raw(s[name]).reshape(-1) for s in states]
        row = {"full_B": b.nbytes, f"full_B_{cpu_codec}": len(compress(b))}
        for label, base, target in (("A", anchor, a), ("B", anchor, b), ("direct_AB", a, b)):
            delta = np.bitwise_xor(base, target)
            nnz = int(np.count_nonzero(delta))
            row[f"{label}_changed_words"] = nnz
            row[f"{label}_words"] = delta.size
            row[f"{label}_changed_bits"] = int(bitcount[delta.view(np.uint8)].sum())
            row[f"{label}_xor_{cpu_codec}"] = len(compress(delta))
            row[f"{label}_sparse_wire"] = nnz * ((4 if delta.size < 2**31 else 8) + delta.itemsize)
        for method in (f"xor_{cpu_codec}", "sparse_wire"):
            row[f"A_to_B_{method}"] = row[f"A_{method}"] + row[f"B_{method}"]
        tensors[name] = row
        totals.update(row)
    return {**totals, "tensors": tensors}


def single_rank(value):
    return [value]


def rank_exchange(world):
    if world == 1:
        return single_rank
    # Only readiness flags and benchmark JSON cross ranks. torchrun already
    # supplies a rendezvous store; no tensor collective is needed here.
    from torch.distributed.elastic.utils.store import synchronize

    store, rank, size = next(dist.rendezvous("env://"))
    sequence = itertools.count()

    def exchange(value):
        key = f"mopd/{os.environ.get('TORCHELASTIC_RESTART_COUNT', '0')}/{next(sequence)}/"
        replies = synchronize(store, json.dumps(value).encode(), rank, size, key)
        return [json.loads(reply) for reply in replies]

    return exchange


def verify_switch(states, device, rank, world, codec=None, exchange=single_rank):
    layout = f"tp{world}/r{rank}"
    live = {k: v.to(device, copy=True) for k, v in states[1].items()}
    pointers = {k: v.data_ptr() for k, v in live.items()}
    runtime = TorchRuntime(live, layout_id=layout, codecs=[codec] if codec else [])
    with tempfile.TemporaryDirectory() as directory:
        store = TorchRuntime(states[0], layout_id=layout).create_store(Path(directory) / "rank")
        encoder = codec.encode_patch if codec else None
        a, b = [
            TorchRuntime(s, layout_id=layout).register_teacher(store, label, encoder=encoder)
            for s, label in zip(states[1:], ("A", "B"), strict=True)
        ]
        full = {a: states[1], b: states[2]}

        def loader(v, name):
            return raw(full[v][name])

        switcher = WeightSwitcher(store, runtime, full_loader=loader)
        switcher.adopt_loaded(a)
        checks = []
        for target, mode in ((b, "delta"), (a, "delta"), (b, "full")):
            plan = switcher.prepare(target, mode=mode)
            try:
                switcher.restore(plan)
                if pointers != {k: v.data_ptr() for k, v in live.items()}:
                    raise RuntimeError("live storage address changed")
                error = None
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            errors = exchange(error)
            if any(errors):
                switcher.abort()
                raise RuntimeError(f"rank-local restore failed: {errors}")
            switcher.commit(plan)
            checks.append(
                dict(target=target.name, digest=target.digest, mode=mode, planned_bytes=plan.selected_wire_bytes)
            )
        return checks


class Trace:
    def __init__(self, device, profile):
        self.profile = profile
        self.cuda = device.type == "cuda"
        self.spans = defaultdict(list)
        self.transfer_bytes = 0

    @contextmanager
    def phase(self, name, transfer_bytes=0):
        self.transfer_bytes += transfer_bytes
        if not self.profile:
            yield
            return
        if self.cuda:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.spans[name].append((start, end))
        else:
            start = time.perf_counter_ns()
            yield
            self.spans[name].append((time.perf_counter_ns() - start) / 1e6)

    def times(self):
        return {k: sum(a.elapsed_time(b) for a, b in v) if self.cuda else sum(v) for k, v in self.spans.items()}


def packet(anchor, target, method, codec):
    spec = TensorSpec.of(target)
    words = spec.words(target)
    if method == "compressed-full":
        return codec.encode(words, spec, int(np.count_nonzero(words)))
    if codec:
        return codec.encode_patch(anchor, target)
    delta = np.bitwise_xor(spec.words(anchor), words)
    idx = np.flatnonzero(delta)
    if idx.size and int(idx[-1]) >= 2**32:
        raise ValueError("sparse format requires uint32 positions; export smaller tensors")
    data = idx.astype("<u4").tobytes() + delta[idx].tobytes()
    return TensorPatch(spec, "sparse" if idx.size else "zero", data, idx.size, hashlib.sha256(data).digest())


def run_benchmark(states, device, mode, codec, warmup, repeats, world, exchange=single_rank):
    full = mode in ("full", "compressed-full")
    sources = [states[2]] if full else states[1:]
    packets = (
        []
        if mode == "full"
        else [{k: packet(raw(states[0][k]), raw(v), mode, codec) for k, v in s.items()} for s in sources]
    )
    live = {k: v.to(device, copy=True) for k, v in states[1].items()}
    runtime = TorchRuntime(live, layout_id="microbenchmark", codecs=[codec] if codec else [])
    expected = TorchRuntime(states[2], layout_id="microbenchmark").digest()
    pointers = [t.data_ptr() for t in live.values()]
    rows = []
    for step in range(warmup + repeats + 1):
        for k, v in live.items():
            v.copy_(states[1][k])
        runtime.synchronize()
        if world > 1:
            exchange(None)
        profile = step == warmup + repeats
        trace = Trace(device, profile)
        runtime.trace = trace
        if trace.cuda:
            torch.cuda.reset_peak_memory_stats(device)
            base_allocated = torch.cuda.memory_allocated(device)
        begin = time.perf_counter_ns()
        if mode == "full":
            for name, value in states[2].items():
                with trace.phase("transfer", value.numel() * value.element_size()):
                    live[name].copy_(value, non_blocking=True)
        for name in live:
            for patches in packets:
                runtime.apply_payload(name, patches[name], xor=not full)
        runtime.synchronize()
        elapsed = (time.perf_counter_ns() - begin) / 1e6
        peak = torch.cuda.max_memory_allocated(device) - base_allocated if trace.cuda else None
        if runtime.digest() != expected or [t.data_ptr() for t in live.values()] != pointers:
            raise RuntimeError("bitwise or address verification failed")
        if profile:
            phase_ms = trace.times()
        elif step >= warmup:
            rows.append(
                dict(
                    wall_ms=elapsed,
                    torch_peak_temp_bytes=peak,
                    submitted_bytes=trace.transfer_bytes,
                    h2d_bytes=trace.transfer_bytes if trace.cuda else 0,
                )
            )
    sizes = [sum(p.nbytes for p in patches.values()) for patches in packets]
    if mode == "full":
        sizes = [sum(v.numel() * v.element_size() for v in states[2].values())]
    return dict(payload_bytes=sizes, samples=rows, profiled_phase_ms=phase_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("sizes", "verify", "bench"))
    for name in ("anchor", "a", "b"):
        parser.add_argument("--" + name, help="local safetensors file or directory; use {rank} for TP shards")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--mode", choices=("full", "sparse-xor", "compressed-full", "compressed-xor"), default="full")
    parser.add_argument("--codec", choices=("lz4", "zstd", "ans"))
    parser.add_argument("--cpu-codec", choices=("zlib1", "zstd1"), default="zlib1")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup >= 0 and repeats >= 1 required")
    if args.action == "bench" and (args.mode.startswith("compressed") != bool(args.codec)):
        parser.error("supply --codec exactly for compressed modes")
    if args.codec and (args.device != "cuda" or args.action == "sizes"):
        parser.error("nvCOMP requires verify/bench --device cuda")
    if args.action == "sizes" and args.device != "cpu":
        parser.error("sizes runs on CPU")
    rank, world = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1))
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{local_rank}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    exchange = rank_exchange(world)
    paths = [args.anchor, args.a, args.b]
    states = load_triplet(paths, rank, world, args.seed)
    codec = None
    if args.codec:
        from verl.experimental.teacher_weights.nvcomp_codec import NvcompCodec

        codec = NvcompCodec("nvcomp-" + args.codec, device)
    if args.action == "sizes":
        result = size_study(states, args.cpu_codec)
    elif args.action == "verify":
        result = verify_switch(states, device, rank, world, codec, exchange)
    else:
        result = run_benchmark(states, device, args.mode, codec, args.warmup, args.repeats, world, exchange)
    results = exchange(result)
    if rank == 0:
        report = dict(
            action=args.action,
            world_size=world,
            device=args.device,
            source="checkpoint" if any(paths) else "synthetic",
            seed=args.seed,
            torch=torch.__version__,
            cuda_build=torch.version.cuda,
            codec=args.codec,
            chunk_bytes=CHUNK_BYTES,
            mode=args.mode if args.action == "bench" else None,
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            ranks=results,
        )
        if codec:
            major = torch.version.cuda.split(".")[0]
            report["nvcomp"] = importlib.metadata.version("nvidia-nvcomp-cu" + major)
        if args.action == "bench":
            critical = [max(r["samples"][i]["wall_ms"] for r in results) for i in range(args.repeats)]
            report.update(
                warmup=args.warmup,
                repeats=args.repeats,
                max_rank_p50_ms=float(np.median(critical)),
                max_rank_p95_ms=float(np.percentile(critical, 95)),
            )
        print(json.dumps(report))


if __name__ == "__main__":
    main()
