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
"""Standalone CPU reference for immutable, anchor-relative teacher deltas.

This intentionally has no trainer, scheduler, vLLM or RDMA dependencies.
Tensors are contiguous native-endian NumPy arrays; BF16/FP8 bit patterns can
be represented as uint16/uint8 arrays. It is a correctness oracle, not a
production GPU codec or a distributed serving implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
import zlib
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

State = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: str

    @classmethod
    def of(cls, tensor: np.ndarray) -> TensorSpec:
        if not isinstance(tensor, np.ndarray):
            raise TypeError("expected a NumPy array")
        if (
            tensor.dtype.kind not in "bifu"
            or tensor.dtype.itemsize not in (1, 2, 4, 8)
            or not tensor.dtype.isnative
            or not tensor.flags.c_contiguous
        ):
            raise ValueError("expected contiguous native-endian numeric tensor")
        return cls(tensor.shape, tensor.dtype.str)

    @property
    def word_dtype(self) -> np.dtype:
        return np.dtype(f"u{np.dtype(self.dtype).itemsize}")

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def nbytes(self) -> int:
        return self.numel * self.word_dtype.itemsize

    def words(self, tensor: np.ndarray) -> np.ndarray:
        if self != TensorSpec.of(tensor):
            raise ValueError("tensor shape/dtype/layout mismatch")
        return tensor.reshape(-1).view(self.word_dtype)


@dataclass(frozen=True)
class TensorPatch:
    """Reversible XOR of a tensor against the anchor, in a lossless codec."""

    spec: TensorSpec
    codec: str
    payload: bytes
    nonzero_words: int
    checksum: bytes

    @classmethod
    def encode(cls, anchor: np.ndarray, target: np.ndarray, *, enable_zstd: bool = False) -> TensorPatch:
        spec = TensorSpec.of(anchor)
        delta = np.bitwise_xor(spec.words(anchor), spec.words(target))
        nnz = int(np.count_nonzero(delta))
        if nnz == 0:
            codec, payload = "zero", b""
        else:
            raw = delta.tobytes()
            candidates = [("raw", raw), ("zlib", zlib.compress(raw, level=1))]
            if enable_zstd:
                import zstandard

                candidates.append(("zstd", zstandard.ZstdCompressor(level=1).compress(raw)))
            # Avoid materializing an index list when even the raw dense stream
            # is smaller. Uint32 positions are local to this tensor.
            if delta.size <= 2**32 and nnz * (4 + delta.itemsize) < len(raw):
                idx = np.flatnonzero(delta)
                candidates.append(
                    ("sparse", idx.astype("<u4").tobytes() + delta[idx].tobytes())
                )
            codec, payload = min(candidates, key=lambda pair: len(pair[1]))
        return cls(spec, codec, payload, nnz, hashlib.sha256(payload).digest())

    @property
    def nbytes(self) -> int:
        return len(self.payload)

    def decode(self) -> tuple[np.ndarray | None, np.ndarray]:
        """Return optional sparse indices and exact XOR words, not target values."""
        if hashlib.sha256(self.payload).digest() != self.checksum:
            raise ValueError("patch checksum mismatch")
        dtype, size = self.spec.word_dtype, self.spec.numel
        if self.codec == "zero":
            if self.payload or self.nonzero_words:
                raise ValueError("invalid zero patch")
            return None, np.empty(0, dtype=dtype)
        if self.codec == "sparse":
            n = self.nonzero_words
            if not 0 < n <= size or len(self.payload) != n * (4 + dtype.itemsize):
                raise ValueError("invalid sparse payload length")
            idx = np.frombuffer(self.payload, dtype="<u4", count=n)
            if idx[-1] >= size or np.any(idx[1:] <= idx[:-1]):
                raise ValueError("invalid, duplicate or unsorted sparse positions")
            return idx, np.frombuffer(self.payload, dtype=dtype, offset=n * 4)
        if self.codec == "zlib":
            raw = zlib.decompress(self.payload)
        elif self.codec == "zstd":
            import zstandard

            raw = zstandard.ZstdDecompressor().decompress(self.payload, max_output_size=self.spec.nbytes)
        elif self.codec == "raw":
            raw = self.payload
        else:
            raise ValueError(f"unknown codec: {self.codec}")
        if len(raw) != self.spec.nbytes:
            raise ValueError("invalid dense XOR payload length")
        return None, np.frombuffer(raw, dtype=dtype)

    def apply_to(self, tensor: np.ndarray) -> None:
        """XOR in place; applying the same valid patch twice restores the input."""
        words = self.spec.words(tensor)
        if not words.flags.writeable:
            raise ValueError("target tensor is read-only")
        idx, delta = self.decode()
        if self.codec == "zero":
            return
        if idx is not None:
            words[idx] ^= delta
        else:
            np.bitwise_xor(words, delta, out=words)


def reject_overlapping_storage(state: State) -> None:
    """The reference has no alias-aware layout; reject tied/overlapping tensors."""
    spans = sorted(
        (tensor.ctypes.data, tensor.ctypes.data + tensor.nbytes)
        for tensor in state.values()
        if tensor.nbytes
    )
    if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
        raise ValueError("overlapping tensor storage is not supported")


def state_digest(state: State) -> str:
    """Content + layout identity, including exact NaN payloads and signed zeros."""
    h = hashlib.sha256()
    for name in sorted(state):
        array = state[name]
        spec = TensorSpec.of(array)
        metadata = json.dumps([name, spec.shape, spec.dtype], separators=(",", ":")).encode()
        h.update(len(metadata).to_bytes(8, "little"))
        h.update(metadata)
        h.update(memoryview(array.reshape(-1)).cast("B"))
    return h.hexdigest()


@dataclass(frozen=True)
class TeacherVersion:
    name: str
    digest: str


class AnchorDeltaStore:
    """One copied anchor and one immutable delta per registered teacher version."""

    def __init__(self, anchor: State):
        if not anchor or any(not isinstance(name, str) or not name for name in anchor):
            raise ValueError("state must contain named tensors")
        self._layout = {name: TensorSpec.of(tensor) for name, tensor in anchor.items()}
        reject_overlapping_storage(anchor)
        self._anchor = {name: tensor.copy() for name, tensor in anchor.items()}
        for tensor in self._anchor.values():
            tensor.setflags(write=False)
        self.anchor_digest = state_digest(self._anchor)
        self._deltas: dict[TeacherVersion, Mapping[str, TensorPatch]] = {}

    def register(self, name: str, state: State) -> TeacherVersion:
        if not isinstance(name, str) or not name:
            raise ValueError("teacher name must be nonempty")
        if set(state) != set(self._layout):
            raise ValueError("teacher tensor names do not match anchor")
        for tensor_name, tensor in state.items():
            if TensorSpec.of(tensor) != self._layout[tensor_name]:
                raise ValueError(f"layout mismatch: {tensor_name}")
        reject_overlapping_storage(state)
        key = TeacherVersion(name, state_digest(state))
        if key not in self._deltas:
            self._deltas[key] = MappingProxyType(
                {
                    tensor_name: TensorPatch.encode(anchor_tensor, state[tensor_name])
                    for tensor_name, anchor_tensor in self._anchor.items()
                }
            )
        return key

    def patches(self, version: TeacherVersion) -> Mapping[str, TensorPatch]:
        return self._deltas[version]

    def reconstruct(self, version: TeacherVersion) -> dict[str, np.ndarray]:
        patches = self.patches(version)
        state = {name: tensor.copy() for name, tensor in self._anchor.items()}
        for name, patch in patches.items():
            patch.apply_to(state[name])
        if state_digest(state) != version.digest:
            raise RuntimeError("target digest mismatch")
        return state

    def stats(self) -> dict:
        patches = [patch for entry in self._deltas.values() for patch in entry.values()]
        return {
            "teacher_versions": len(self._deltas),
            "anchor_bytes": sum(tensor.nbytes for tensor in self._anchor.values()),
            "delta_bytes": sum(patch.nbytes for patch in patches),
            "tensor_patches": len(patches),
            "codec_counts": dict(Counter(patch.codec for patch in patches)),
        }


class Replica:
    """An independently versioned live replica; a failed switch fences serving.

    CPU reference hashes the live state before and after each swap. Production
    should use a version lease/fence and an explicit debug verification mode;
    hashing every GPU tensor each switch would impose extra HBM traffic.
    """

    def __init__(self, store: AnchorDeltaStore):
        self.store = store
        self.active: TeacherVersion | None = None
        self._state: dict[str, np.ndarray] = {}

    @property
    def weights(self) -> State:
        if self.active is None:
            raise RuntimeError("replica is fenced or not loaded")
        return MappingProxyType(self._state)

    def load(self, target: TeacherVersion) -> None:
        """Cold load / recovery from the anchor and target's immutable patch."""
        self.active = None
        self._state = self.store.reconstruct(target)
        self.active = target

    def switch(self, target: TeacherVersion, *, expected_source: TeacherVersion | None = None) -> None:
        source = self.active
        if source is None:
            raise RuntimeError("replica is fenced; call load() first")
        if expected_source is not None and expected_source != source:
            raise ValueError("stale source version")
        source_patches = self.store.patches(source)
        target_patches = self.store.patches(target)
        # Fence before inspecting mutable live state; even a verification
        # exception must not leave an unverified model marked as serviceable.
        self.active = None
        if state_digest(self._state) != source.digest:
            raise RuntimeError("live source digest mismatch; replica fenced")
        if target == source:
            self.active = source
            return

        # W_A XOR D_A XOR D_B = W_B. No full anchor reload or pair table.
        # Deliberately do not publish target until all tensors have verified.
        for name, tensor in self._state.items():
            source_patches[name].apply_to(tensor)
            target_patches[name].apply_to(tensor)
        if state_digest(self._state) != target.digest:
            raise RuntimeError("target digest mismatch; replica fenced")
        self.active = target
