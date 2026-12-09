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
"""Immutable rank-local, disk-backed anchor/delta store.

A store is bound to a fixed layout/anchor, not a trainer or serving engine.
Readers load manifests and fetch one tensor payload at a time. The root
contains one anchor binary and one payload/manifest pair per teacher version.
Offline registration is single-writer; readers may call refresh() after
publication. No pickle, pairwise patch table, or model download is involved.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np
from verl.experimental.teacher_weights.native_frames import ALGORITHMS, header_bytes
from verl.experimental.teacher_weights.static_delta import State, TeacherVersion, TensorPatch, TensorSpec, reject_overlapping_storage, state_digest

_FORMAT = 1
_CODECS = {"zero", "raw", "sparse", "zlib", "zstd", *ALGORITHMS}


def _dump(path: Path, metadata: dict) -> None:
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(value: bytes | memoryview) -> str:
    return hashlib.sha256(value).hexdigest()


def _version_dir(version: TeacherVersion) -> str:
    return _sha(json.dumps([version.name, version.digest], ensure_ascii=False).encode())


def _spec(metadata: dict) -> TensorSpec:
    shape, dtype = tuple(metadata["shape"]), np.dtype(metadata["dtype"])
    if (
        any(not isinstance(dim, int) or dim < 0 for dim in shape)
        or dtype.kind not in "bifu"
        or not dtype.isnative
        or dtype.itemsize not in (1, 2, 4, 8)
    ):
        raise ValueError("unsupported tensor specification")
    return TensorSpec(shape, dtype.str)


@dataclass(frozen=True)
class PatchInfo:
    spec: TensorSpec
    codec: str
    offset: int
    nbytes: int
    nonzero_words: int
    checksum: bytes

    @property
    def wire_nbytes(self) -> int:
        """Bytes submitted to a CUDA device by the selected decoder."""
        if self.codec in ALGORITHMS:
            return self.nbytes - header_bytes(self.spec.nbytes)
        if self.codec == "zero":
            return 0
        if self.codec == "sparse":
            index_size = 4 if self.spec.numel < 2**31 else 8
            return self.nonzero_words * (index_size + self.spec.word_dtype.itemsize)
        return self.spec.nbytes


class FileDeltaStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        metadata = _load(self.root / "anchor.json")
        if metadata["format"] != _FORMAT or metadata["byteorder"] != sys.byteorder:
            raise ValueError("incompatible store format/byte order")
        self.layout_id: str = metadata["layout_id"]
        self.anchor_digest: str = metadata["anchor_digest"]
        self._anchor_info: dict[str, dict] = metadata["tensors"]
        self.specs = MappingProxyType({name: _spec(info) for name, info in self._anchor_info.items()})
        self.logical_dtypes = MappingProxyType(
            {name: info["logical_dtype"] for name, info in self._anchor_info.items()}
        )
        if not self.layout_id or not self.specs or any(not name for name in self.specs):
            raise ValueError("invalid anchor layout")
        offset = 0
        for name, info in self._anchor_info.items():
            if info["offset"] != offset or info["nbytes"] != self.specs[name].nbytes:
                raise ValueError("invalid anchor tensor offsets")
            offset += info["nbytes"]
        if (self.root / "anchor.bin").stat().st_size != offset:
            raise ValueError("anchor file length mismatch")
        self._full_bytes = offset
        self._teachers: dict[TeacherVersion, Mapping[str, PatchInfo]] = {}
        self.refresh()

    @classmethod
    def create(
        cls,
        root: str | Path,
        anchor: State,
        *,
        layout_id: str,
        logical_dtypes: Mapping[str, str] | None = None,
    ) -> FileDeltaStore:
        """Publish a new immutable anchor. Never overwrite an existing store."""
        root = Path(root)
        if root.exists():
            raise FileExistsError(root)
        if not layout_id or not anchor or any(not isinstance(name, str) or not name for name in anchor):
            raise ValueError("a layout ID and named anchor tensors are required")
        specs = {name: TensorSpec.of(tensor) for name, tensor in anchor.items()}
        reject_overlapping_storage(anchor)
        logical = (
            dict(logical_dtypes) if logical_dtypes is not None else {name: spec.dtype for name, spec in specs.items()}
        )
        if set(logical) != set(anchor) or any(not isinstance(x, str) or not x for x in logical.values()):
            raise ValueError("logical dtype metadata must match tensors")
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".anchor-", dir=root.parent) as staging:
            stage = Path(staging)
            info = {}
            with (stage / "anchor.bin").open("wb") as payload:
                for name, tensor in anchor.items():
                    spec = specs[name]
                    raw = memoryview(tensor.reshape(-1)).cast("B")
                    info[name] = {
                        "shape": spec.shape,
                        "dtype": spec.dtype,
                        "logical_dtype": logical[name],
                        "offset": payload.tell(),
                        "nbytes": spec.nbytes,
                        "sha256": _sha(raw),
                    }
                    payload.write(raw)
            (stage / "teachers").mkdir()
            _dump(
                stage / "anchor.json",
                {
                    "format": _FORMAT,
                    "byteorder": sys.byteorder,
                    "layout_id": layout_id,
                    "anchor_digest": state_digest(anchor),
                    "tensors": info,
                },
            )
            # Publish metadata and bytes together. Caller owns this store path.
            os.rename(stage, root)
        return cls(root)

    @property
    def full_bytes(self) -> int:
        return self._full_bytes

    @property
    def versions(self) -> tuple[TeacherVersion, ...]:
        return tuple(self._teachers)

    def _validate_state(self, state: State) -> None:
        if set(state) != set(self.specs):
            raise ValueError("teacher tensor names do not match anchor")
        for name, tensor in state.items():
            if TensorSpec.of(tensor) != self.specs[name]:
                raise ValueError(f"layout mismatch: {name}")
        reject_overlapping_storage(state)

    def anchor_tensor(self, name: str) -> np.ndarray:
        """Read one exact anchor tensor via read-only mapping, with integrity check."""
        info, spec = self._anchor_info[name], self.specs[name]
        if spec.nbytes:
            tensor = np.memmap(
                self.root / "anchor.bin", mode="r", dtype=spec.dtype, offset=info["offset"], shape=spec.shape
            )
        else:
            tensor = np.empty(spec.shape, dtype=spec.dtype)
            tensor.setflags(write=False)
        if _sha(memoryview(tensor.reshape(-1)).cast("B")) != info["sha256"]:
            raise ValueError(f"anchor checksum mismatch: {name}")
        return tensor

    def _read_teacher(self, directory: Path) -> tuple[TeacherVersion, Mapping[str, PatchInfo]]:
        metadata = _load(directory / "manifest.json")
        if (
            metadata["format"] != _FORMAT
            or metadata["layout_id"] != self.layout_id
            or metadata["anchor_digest"] != self.anchor_digest
        ):
            raise ValueError("teacher is bound to another store/layout")
        version = TeacherVersion(metadata["teacher"]["name"], metadata["teacher"]["digest"])
        if _version_dir(version) != directory.name:
            raise ValueError("teacher version directory mismatch")
        if set(metadata["patches"]) != set(self.specs):
            raise ValueError("teacher manifest names mismatch")
        entries, offset = {}, 0
        for name, item in metadata["patches"].items():
            spec = self.specs[name]
            codec, nbytes, nnz = item["codec"], item["nbytes"], item["nonzero_words"]
            if codec not in _CODECS or item["offset"] != offset or nbytes < 0 or not 0 <= nnz <= spec.numel:
                raise ValueError("invalid patch metadata")
            if codec == "zero" and (nbytes or nnz):
                raise ValueError("invalid zero patch metadata")
            if codec == "sparse" and (nnz == 0 or nbytes != nnz * (4 + spec.word_dtype.itemsize)):
                raise ValueError("invalid sparse patch metadata")
            if codec in ALGORITHMS and nbytes <= header_bytes(spec.nbytes):
                raise ValueError("empty native frame")
            if codec == "raw" and nbytes != spec.nbytes:
                raise ValueError("invalid raw patch metadata")
            checksum = bytes.fromhex(item["sha256"])
            if len(checksum) != 32:
                raise ValueError("invalid patch checksum")
            entries[name] = PatchInfo(spec, codec, offset, nbytes, nnz, checksum)
            offset += nbytes
        if (directory / "payload.bin").stat().st_size != offset:
            raise ValueError("teacher payload file length mismatch")
        return version, MappingProxyType(entries)

    def refresh(self) -> None:
        """Discover published immutable teacher versions; ignore staging directories."""
        versions = {}
        for directory in sorted((self.root / "teachers").iterdir()):
            if (
                not directory.is_dir()
                or len(directory.name) != 64
                or not all(c in "0123456789abcdef" for c in directory.name)
            ):
                continue
            version, entries = self._read_teacher(directory)
            versions[version] = entries
        self._teachers = versions

    def register(self, name: str, state: State, *, enable_zstd: bool = False, encoder=None) -> TeacherVersion:
        """Offline registration; read/map one anchor tensor and store one delta at a time."""
        if not isinstance(name, str) or not name:
            raise ValueError("teacher name must be nonempty")
        self._validate_state(state)
        version = TeacherVersion(name, state_digest(state))
        directory = self.root / "teachers" / _version_dir(version)
        if directory.exists():
            key, entries = self._read_teacher(directory)
            self._teachers[key] = entries
            return key

        with tempfile.TemporaryDirectory(prefix=".pending-", dir=directory.parent) as staging:
            stage = Path(staging)
            entries = {}
            with (stage / "payload.bin").open("wb") as payload:
                for tensor_name, target in state.items():
                    anchor = self.anchor_tensor(tensor_name)
                    patch = (
                        encoder(anchor, target)
                        if encoder is not None
                        else TensorPatch.encode(anchor, target, enable_zstd=enable_zstd)
                    )
                    entries[tensor_name] = {
                        "codec": patch.codec,
                        "offset": payload.tell(),
                        "nbytes": patch.nbytes,
                        "nonzero_words": patch.nonzero_words,
                        "sha256": patch.checksum.hex(),
                    }
                    payload.write(patch.payload)
            _dump(
                stage / "manifest.json",
                {
                    "format": _FORMAT,
                    "layout_id": self.layout_id,
                    "anchor_digest": self.anchor_digest,
                    "teacher": {"name": version.name, "digest": version.digest},
                    "patches": entries,
                },
            )
            os.rename(stage, directory)
        key, entries = self._read_teacher(directory)
        self._teachers[key] = entries
        return key

    def info(self, version: TeacherVersion) -> Mapping[str, PatchInfo]:
        return self._teachers[version]

    def patch(self, version: TeacherVersion, name: str) -> TensorPatch:
        info = self.info(version)[name]
        with (self.root / "teachers" / _version_dir(version) / "payload.bin").open("rb") as payload:
            payload.seek(info.offset)
            data = payload.read(info.nbytes)
        if len(data) != info.nbytes:
            raise ValueError("short patch read")
        return TensorPatch(info.spec, info.codec, data, info.nonzero_words, info.checksum)

    def reconstruct_tensor(self, version: TeacherVersion, name: str) -> np.ndarray:
        if self.info(version)[name].codec in ALGORITHMS:
            raise ValueError("supply an independent full_loader for nvCOMP targets")
        target = self.anchor_tensor(name).copy()
        self.patch(version, name).apply_to(target)
        return target

    def reconstruct(self, version: TeacherVersion) -> dict[str, np.ndarray]:
        """Convenience oracle; runtime may restore tensor by tensor instead."""
        state = {name: self.reconstruct_tensor(version, name) for name in self.specs}
        if state_digest(state) != version.digest:
            raise RuntimeError("target digest mismatch")
        return state
