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
"""Local safetensors and deterministic, deliberately tiny rank-local fixtures."""

import json
from pathlib import Path

import numpy as np
import torch

from verl.experimental.teacher_weights.torch_runtime import TorchRuntime, _words


def load_checkpoint(path):
    path = Path(path)
    if (path / "anchor.json").is_file():
        from verl.experimental.teacher_weights.file_store import FileDeltaStore

        snapshot = FileDeltaStore(path)
        state = {}
        for name in snapshot.specs:
            words = torch.from_numpy(snapshot.anchor_tensor(name).copy())
            dtype = getattr(torch, snapshot.logical_dtypes[name].removeprefix("torch."))
            state[name] = words.view(dtype)
        return state

    from safetensors import safe_open

    index = path / "model.safetensors.index.json"
    expected = None
    if path.is_file():
        files = [path]
    elif index.is_file():
        expected = json.loads(index.read_text())["weight_map"]
        files = sorted({path / name for name in expected.values()})
    else:
        files = sorted(path.glob("*.safetensors"))
    if not files:
        raise ValueError(f"no safetensors found at {path}")
    state = {}
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in state or (expected is not None and expected.get(key) != str(file.relative_to(path))):
                    raise ValueError(f"ambiguous tensor in {file}: {key}")
                state[key] = handle.get_tensor(key)
    if expected is not None and state.keys() != expected.keys():
        raise ValueError("checkpoint index does not match tensor names")
    return state


def load_triplet(paths, rank, world, seed):
    if all(p is None for p in paths):
        rng = np.random.default_rng(seed + rank)
        anchor = {
            "w": torch.from_numpy(rng.integers(-32768, 32768, (128, 128), dtype=np.int16)).view(torch.bfloat16),
            "scale": torch.ones(8, dtype=torch.float32),
        }
        teachers = []
        for n in (27, 111):
            state = {k: v.clone() for k, v in anchor.items()}
            idx = torch.from_numpy(rng.choice(anchor["w"].numel(), n, replace=False))
            _words(state["w"])[idx] ^= 13
            state["scale"][rank % 8] *= n
            teachers.append(state)
        states = [anchor, *teachers]
    else:
        if any(p is None for p in paths):
            raise ValueError("supply --anchor, --a and --b together")
        if world > 1 and any("{rank}" not in p for p in paths):
            raise ValueError("each TP input must name its pre-exported {rank} shard")
        states = [load_checkpoint(p.replace("{rank}", str(rank))) for p in paths]
    for state in states:
        TorchRuntime(state, layout_id=f"tp{world}/r{rank}")  # Validate compatible packed storage.
    for state in states[1:]:
        if state.keys() != states[0].keys():
            raise ValueError("teacher tensor names differ")
        for key, tensor in state.items():
            ref = states[0][key]
            if ref.shape != tensor.shape or ref.dtype != tensor.dtype:
                raise ValueError(f"logical dtype/shape mismatch for {key}")
    return states


def raw(tensor):
    return _words(tensor).numpy().view(np.dtype(f"u{tensor.element_size()}")).reshape(tuple(tensor.shape))
