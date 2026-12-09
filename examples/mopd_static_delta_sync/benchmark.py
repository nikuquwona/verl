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
"""Synthetic CPU scaling and payload benchmark, not model/GPU performance."""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np

from verl.experimental.teacher_weights.static_delta import AnchorDeltaStore, Replica


def run(words: int, teacher_counts: list[int], densities: list[float], switches: int, seed: int):
    results = []
    for density_index, density in enumerate(densities):
        rng = np.random.default_rng(seed + density_index)
        anchor = rng.integers(0, 65536, size=words, dtype=np.uint16)
        store = AnchorDeltaStore({"w": anchor})
        versions = []
        prep_ms = 0.0
        for count in teacher_counts:
            while len(versions) < count:
                target = anchor.copy()
                locations = rng.choice(words, size=max(1, int(words * density)), replace=False)
                target[locations] ^= rng.integers(1, 65536, size=len(locations), dtype=np.uint16)
                start = time.perf_counter()
                versions.append(store.register(f"teacher-{len(versions)}", {"w": target}))
                prep_ms += (time.perf_counter() - start) * 1000
            replica = Replica(store)
            replica.load(versions[0])
            durations = []
            patch_bytes = []
            for _ in range(switches):
                # Measure a real switch, excluding same-teacher no-ops.
                choices = [version for version in versions if version != replica.active]
                target = choices[int(rng.integers(len(choices)))]
                patch_bytes.append(
                    sum(p.nbytes for p in store.patches(replica.active).values())
                    + sum(p.nbytes for p in store.patches(target).values())
                )
                start = time.perf_counter()
                replica.switch(target)
                durations.append((time.perf_counter() - start) * 1000)
            stats = store.stats()
            results.append(
                {
                    "changed_word_density": density,
                    "teachers": count,
                    "full_tensor_bytes": anchor.nbytes,
                    "delta_entries": stats["teacher_versions"],
                    "anchor_bytes": stats["anchor_bytes"],
                    "stored_delta_bytes": stats["delta_bytes"],
                    "mean_two_delta_bytes": round(float(np.mean(patch_bytes)), 2),
                    "mean_two_delta_over_full": round(float(np.mean(patch_bytes)) / anchor.nbytes, 6),
                    "switches_not_smaller_than_full": sum(n >= anchor.nbytes for n in patch_bytes),
                    "codec_counts": stats["codec_counts"],
                    "cumulative_prepare_ms": round(prep_ms, 3),
                    "cpu_switch_p50_ms": round(float(np.percentile(durations, 50)), 4),
                    "cpu_switch_p95_ms": round(float(np.percentile(durations, 95)), 4),
                    "verified_switches": switches,
                }
            )
    return {
        "workload": "synthetic uniformly random uint16 bit changes; not real teacher checkpoints",
        "scope": "CPU reference, byte counts exclude metadata; timings include checksums and full-state digests",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "words": words,
        "switches_per_row": switches,
        "seed": seed,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--words", type=int, default=131072)
    parser.add_argument("--teachers", type=int, nargs="+", default=[2, 4, 8, 16, 40])
    parser.add_argument("--densities", type=float, nargs="+", default=[0.001, 0.01, 0.1, 0.5])
    parser.add_argument("--switches", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    if args.words < 1 or args.switches < 1 or min(args.teachers) < 2:
        parser.error("positive words/switches and at least two teachers required")
    if args.teachers != sorted(set(args.teachers)) or any(not 0 < d <= 1 for d in args.densities):
        parser.error("teacher counts must be increasing and densities in (0, 1]")
    print(json.dumps(run(args.words, args.teachers, args.densities, args.switches, args.seed), indent=2))
