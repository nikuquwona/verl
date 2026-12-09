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
"""Backend-independent, rank-local teacher switch protocol.

The serving controller owns request drain, KV invalidation and the all-rank
barrier. This data plane deliberately splits restore from publication so a
partially updated or failed replica cannot advertise a new teacher version.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Protocol

import numpy as np
from verl.experimental.teacher_weights.file_store import FileDeltaStore
from verl.experimental.teacher_weights.static_delta import TeacherVersion, TensorPatch


class Runtime(Protocol):
    def validate_layout(self, store: FileDeltaStore) -> None: ...
    def digest(self) -> str: ...
    def xor_patch(self, name: str, patch: TensorPatch) -> None: ...
    def copy_tensor(self, name: str, value: np.ndarray) -> None: ...
    def synchronize(self) -> None: ...


FullLoader = Callable[[TeacherVersion, str], np.ndarray]
SwitchMode = Literal["noop", "delta", "full"]


@dataclass(frozen=True)
class SwitchPlan:
    source: TeacherVersion | None
    target: TeacherVersion
    mode: SwitchMode
    full_bytes: int
    delta_disk_bytes: int
    delta_wire_bytes: int

    @property
    def selected_wire_bytes(self) -> int:
        if self.mode == "noop":
            return 0
        if self.mode == "delta":
            return self.delta_wire_bytes
        return self.full_bytes


class WeightSwitcher:
    """One switcher per runtime rank; serialized operations by the caller.

    verify=True is a correctness/debug path that reads the live tensor bytes.
    Use verify=False only when the engine exclusively owns and fences the
    active weight version. The optional full_loader supplies authoritative,
    already layout-compatible full tensors; otherwise reconstruct from the
    immutable anchor+deltas, tensor at a time.
    """

    def __init__(
        self,
        store: FileDeltaStore,
        runtime: Runtime,
        *,
        full_loader: FullLoader | None = None,
        verify: bool = True,
    ):
        runtime.validate_layout(store)
        self.store, self.runtime = store, runtime
        self.full_loader = full_loader if full_loader is not None else store.reconstruct_tensor
        self.verify = verify
        self._active: TeacherVersion | None = None
        self._pending: SwitchPlan | None = None
        self._restored = False

    @property
    def active(self) -> TeacherVersion | None:
        return self._active

    def _verify(self, version: TeacherVersion) -> None:
        if self.verify and self.runtime.digest() != version.digest:
            raise RuntimeError(f"live state does not match version {version.name!r}")

    def adopt_loaded(self, version: TeacherVersion) -> None:
        """Bind a known, fully loaded runtime state before switching."""
        if self._pending is not None:
            raise RuntimeError("switch already pending")
        self.store.info(version)
        self._active = None
        self.runtime.validate_layout(self.store)
        self.runtime.synchronize()
        self._verify(version)
        self._active = version

    def prepare(
        self,
        target: TeacherVersion,
        *,
        expected_source: TeacherVersion | None = None,
        mode: Literal["auto", "delta", "full"] = "auto",
    ) -> SwitchPlan:
        if self._pending is not None:
            raise RuntimeError("switch already pending")
        if mode not in ("auto", "delta", "full"):
            raise ValueError("unknown switch mode")
        source = self._active
        if expected_source is not None and expected_source != source:
            raise ValueError("stale source version")
        target_info = self.store.info(target)
        disk_bytes = wire_bytes = 0
        if source is not None and source != target:
            for info in (self.store.info(source), target_info):
                disk_bytes += sum(p.nbytes for p in info.values())
                wire_bytes += sum(p.wire_nbytes for p in info.values())
        if source is None:
            if mode == "delta":
                raise ValueError("delta requires a verified resident source")
            selected: SwitchMode = "full"
        elif source == target:
            selected = "full" if mode == "full" else "noop"
        elif mode == "full" or (mode == "auto" and wire_bytes >= self.store.full_bytes):
            selected = "full"
        else:
            selected = "delta"
        plan = SwitchPlan(source, target, selected, self.store.full_bytes, disk_bytes, wire_bytes)
        self._pending = plan
        return plan

    def restore(self, plan: SwitchPlan) -> None:
        """Fence, restore local tensors, synchronize; do not publish yet."""
        if plan is not self._pending or self._restored or plan.source != self._active:
            raise RuntimeError("invalid or stale switch plan")
        self._active = None
        try:
            self.runtime.validate_layout(self.store)
            self.runtime.synchronize()
            if plan.source is not None and plan.mode != "full":
                self._verify(plan.source)
            for name in self.store.specs:
                if plan.mode == "delta":
                    assert plan.source is not None
                    self.runtime.xor_patch(name, self.store.patch(plan.source, name))
                    self.runtime.xor_patch(name, self.store.patch(plan.target, name))
                elif plan.mode == "full":
                    self.runtime.copy_tensor(name, self.full_loader(plan.target, name))
            self.runtime.synchronize()
            self._verify(plan.target)
            self._restored = True
        except BaseException:
            self.abort()
            raise

    def commit(self, plan: SwitchPlan) -> None:
        """Call only after the controller confirms every rank and invalidates old KV."""
        if plan is not self._pending or not self._restored or self._active is not None:
            raise RuntimeError("cannot publish an unverified/unrestored switch")
        self._active = plan.target
        self._pending = None
        self._restored = False

    def abort(self) -> None:
        """Fence this rank, including when another rank or cache invalidation fails."""
        self._active = None
        self._pending = None
        self._restored = False
