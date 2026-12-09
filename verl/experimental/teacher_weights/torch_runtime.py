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
"""PyTorch CPU/CUDA runtime adapter for packed, rank-local live weights.

The integer reinterpretation preserves raw bits; sparse patches transfer
indices and words. zlib/zstd decode on CPU. Native frames cross the link
compressed and decode on the bound CUDA stream.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from verl.experimental.teacher_weights.file_store import FileDeltaStore
from verl.experimental.teacher_weights.native_frames import ALGORITHMS
from verl.experimental.teacher_weights.static_delta import TeacherVersion, TensorPatch, TensorSpec, state_digest

TorchState = Mapping[str, torch.Tensor]
_SIGNED_TORCH = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _words(tensor: torch.Tensor) -> torch.Tensor:
    """Flat *view* of device memory, not a conversion of the values."""
    if (
        tensor.layout != torch.strided
        or not tensor.is_contiguous()
        or tensor.is_quantized
        or tensor.is_complex()
        or tensor.element_size() not in _SIGNED_TORCH
    ):
        raise ValueError("expected contiguous, non-complex raw runtime tensor")
    return tensor.detach().reshape(-1).view(_SIGNED_TORCH[tensor.element_size()])


def _raw_spec(tensor: torch.Tensor) -> TensorSpec:
    _words(tensor)
    return TensorSpec(tuple(tensor.shape), np.dtype(f"u{tensor.element_size()}").str)


class _SnapshotView(Mapping[str, np.ndarray]):
    """Lazy per-tensor CPU snapshots; BF16/FP8 are represented as unsigned words."""

    def __init__(self, state: TorchState):
        self.state = state

    def __iter__(self):
        return iter(self.state)

    def __len__(self):
        return len(self.state)

    def __getitem__(self, name: str) -> np.ndarray:
        tensor = self.state[name]
        raw = _words(tensor).cpu().numpy().view(np.dtype(f"u{tensor.element_size()}"))
        return raw.reshape(tuple(tensor.shape)).copy()


class TorchRuntime:
    def __init__(self, state: TorchState, *, layout_id: str, codecs=(), trace=None):
        if not state or not layout_id:
            raise ValueError("named live tensors and layout ID required")
        self.state = dict(state)
        self.layout_id = layout_id
        self.codecs = {c.name: c for c in codecs}
        self.trace = trace
        self.device = next(iter(self.state.values())).device
        self._layout()

    def _layout(self) -> tuple[dict[str, TensorSpec], dict[str, str]]:
        specs, logical, spans = {}, {}, []
        for name, tensor in self.state.items():
            if not isinstance(tensor, torch.Tensor) or tensor.device != self.device:
                raise ValueError("one runtime rank must use one device")
            specs[name] = _raw_spec(tensor)
            logical[name] = str(tensor.dtype)
            if tensor.numel():
                spans.append((tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()))
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False)):
            raise ValueError("overlapping/tied live storage is unsupported")
        return specs, logical

    def validate_layout(self, store: FileDeltaStore) -> None:
        specs, logical = self._layout()
        if self.layout_id != store.layout_id or specs != dict(store.specs) or logical != dict(store.logical_dtypes):
            raise ValueError("runtime layout/TP-rank/dtype mismatch")

    def create_store(self, root: str | Path) -> FileDeltaStore:
        specs, logical = self._layout()
        # This small-model helper snapshots the anchor once. Larger models
        # can register file-backed raw tensor mappings directly in FileDeltaStore.
        state = {name: _SnapshotView(self.state)[name] for name in specs}
        return FileDeltaStore.create(root, state, layout_id=self.layout_id, logical_dtypes=logical)

    def register_teacher(
        self, store: FileDeltaStore, name: str, *, enable_zstd: bool = False, encoder=None
    ) -> TeacherVersion:
        self.validate_layout(store)
        state = {key: _SnapshotView(self.state)[key] for key in self.state}
        return store.register(name, state, enable_zstd=enable_zstd, encoder=encoder)

    def digest(self) -> str:
        return state_digest(_SnapshotView(self.state))

    def _phase(self, name, transfer_bytes=0):
        return self.trace.phase(name, transfer_bytes) if self.trace else nullcontext()

    def _upload(self, host):
        with self._phase("transfer", host.numel() * host.element_size()):
            return host.to(self.device, non_blocking=True)

    def xor_patch(self, name: str, patch: TensorPatch) -> None:
        self.apply_payload(name, patch, xor=True)

    @torch.no_grad()
    def apply_payload(self, name: str, patch: TensorPatch, *, xor: bool) -> None:
        tensor = self.state[name]
        if _raw_spec(tensor) != patch.spec:
            raise ValueError("live tensor does not match patch")
        words = _words(tensor)
        if patch.codec in ALGORITHMS:
            self.codecs[patch.codec].apply(words, patch, xor=xor, upload=self._upload, phase=self._phase)
            return
        with self._phase("decode"):
            indices, delta = patch.decode()
        if patch.codec == "zero":
            if not xor:
                with self._phase("apply"):
                    words.zero_()
            return
        host = torch.from_numpy(delta.view(np.dtype(f"i{delta.itemsize}")).copy())
        if not xor:
            if indices is not None:
                raise ValueError("full copy requires a dense payload")
            self._copy_host(words, host)
            return
        updates = self._upload(host)
        if indices is None:
            with self._phase("apply"):
                words.bitwise_xor_(updates)
            return
        # Transfer four-byte coordinates for small tensors; widen only on device.
        host_indices = indices.astype(np.int32 if words.numel() < 2**31 else np.int64)
        device_indices = self._upload(torch.from_numpy(host_indices))
        with self._phase("apply"):
            idx = device_indices.to(torch.int64)
            values = torch.bitwise_xor(words.index_select(0, idx), updates)
            words.index_copy_(0, idx, values)

    def _copy_host(self, dest, host):
        with self._phase("transfer", host.numel() * host.element_size()):
            dest.copy_(host, non_blocking=True)

    @torch.no_grad()
    def copy_tensor(self, name: str, value: np.ndarray) -> None:
        tensor = self.state[name]
        raw = _raw_spec(tensor).words(value)
        signed = raw.view(np.dtype(f"i{raw.itemsize}")).copy()
        self._copy_host(_words(tensor), torch.from_numpy(signed))

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
