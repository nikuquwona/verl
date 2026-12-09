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
"""Rank-local publication, recovery and Torch bit-pattern tests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from verl.experimental.teacher_weights.file_store import FileDeltaStore
from verl.experimental.teacher_weights.static_delta import state_digest
from verl.experimental.teacher_weights.switcher import WeightSwitcher

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ArrayRuntime:
    def __init__(self, state):
        self.state = state

    def validate_layout(self, store):
        if set(self.state) != set(store.specs):
            raise ValueError("layout mismatch")

    def digest(self):
        return state_digest(self.state)

    def xor_patch(self, name, delta):
        delta.apply_to(self.state[name])

    def copy_tensor(self, name, value):
        np.copyto(self.state[name], value)

    def synchronize(self):
        pass


class SwitchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        anchor = {"code": np.zeros(512, dtype=np.uint8), "scale": np.array(2, dtype=np.uint16)}
        self.store = FileDeltaStore.create(Path(directory.name) / "rank", anchor, layout_id="tp1-r0")
        self.runtime = ArrayRuntime(anchor)
        self.switcher = WeightSwitcher(self.store, self.runtime)
        self.versions = []
        for i in range(4):
            state = {k: v.copy() for k, v in anchor.items()}
            state["code"][i] = i
            state["scale"][...] += i
            self.versions.append(self.store.register(str(i), state))
        self.switcher.adopt_loaded(self.versions[0])

    def test_publication(self):
        for target in self.versions[1:] + self.versions[::-1]:
            plan = self.switcher.prepare(target)
            with self.assertRaises(RuntimeError):
                self.switcher.commit(plan)
            self.switcher.restore(plan)
            self.assertIsNone(self.switcher.active)
            self.switcher.commit(plan)
            self.assertEqual(self.runtime.digest(), target.digest)
        with self.assertRaises(ValueError):
            self.switcher.prepare(self.versions[1], expected_source=self.versions[2])
        self.assertEqual(FileDeltaStore(self.store.root).info(self.versions[2]), self.store.info(self.versions[2]))

    def test_partial_failure_and_independent_full_recovery(self):
        target = self.versions[2]
        full = self.store.reconstruct(target)
        self.switcher.full_loader = lambda version, name: full[name]
        plan = self.switcher.prepare(target, mode="delta")
        original = self.store.patch

        def fail(version, name):
            if name == "scale":
                raise ValueError("unreadable patch")
            return original(version, name)

        with patch.object(self.store, "patch", side_effect=fail):
            with self.assertRaisesRegex(ValueError, "unreadable"):
                self.switcher.restore(plan)
            self.assertIsNone(self.switcher.active)
            self.assertEqual(self.runtime.state["code"][2], 2)
            with self.assertRaises(RuntimeError):
                self.switcher.commit(plan)
            recovery = self.switcher.prepare(target)
            self.assertEqual(recovery.mode, "full")
            self.switcher.restore(recovery)
            self.switcher.commit(recovery)
        self.assertEqual(self.switcher.active, target)

    def test_dense_wire_cost_selects_full(self):
        # Repetitive dense XOR compresses on disk but the CPU decoder uploads all words.
        versions = [
            self.store.register(str(i), {"code": np.full(512, i, np.uint8), "scale": np.array(i, np.uint16)})
            for i in (3, 4)
        ]
        cold = self.switcher.prepare(versions[0], mode="full")
        self.switcher.restore(cold)
        self.switcher.commit(cold)
        plan = self.switcher.prepare(versions[1])
        self.assertLess(plan.delta_disk_bytes, plan.full_bytes)
        self.assertGreaterEqual(plan.delta_wire_bytes, plan.full_bytes)
        self.assertEqual(plan.mode, "full")
        self.switcher.restore(plan)
        self.switcher.commit(plan)

    def test_stale_live_bytes_and_peer_abort(self):
        self.runtime.state["scale"][...] = 9
        with self.assertRaises(RuntimeError):
            self.switcher.restore(self.switcher.prepare(self.versions[1], mode="delta"))
        plan = self.switcher.prepare(self.versions[1])
        self.switcher.restore(plan)
        self.switcher.abort()
        with self.assertRaises(RuntimeError):
            self.switcher.commit(plan)
        self.assertIsNone(self.switcher.active)


@unittest.skipIf(torch is None, "requires torch")
class TorchTests(unittest.TestCase):
    def test_float_bits_in_place(self):
        from verl.experimental.teacher_weights.torch_runtime import TorchRuntime

        bits = torch.tensor([0, -2147483648, 0x7FC01234], dtype=torch.int32)
        live = bits.clone().view(torch.float32)
        runtime = TorchRuntime({"w": live}, layout_id="TP1/r0")
        ptr = live.data_ptr()
        with tempfile.TemporaryDirectory() as temp:
            store = runtime.create_store(Path(temp) / "rank")
            a = runtime.register_teacher(store, "a")
            live.view(torch.int32).bitwise_xor_(0x123)
            b = runtime.register_teacher(store, "b")
            switcher = WeightSwitcher(store, runtime)
            switcher.adopt_loaded(b)
            plan = switcher.prepare(a, mode="delta")
            switcher.restore(plan)
            switcher.commit(plan)
            self.assertTrue(torch.equal(bits, live.view(torch.int32)))
            self.assertEqual(live.data_ptr(), ptr)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                TorchRuntime({"w": live.view(torch.int32)}, layout_id="TP1/r0").validate_layout(store)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                TorchRuntime({"w": live}, layout_id="TP2/r0").validate_layout(store)

    def test_canonical_tied_parameter(self):
        from verl.experimental.teacher_weights.torch_runtime import TorchRuntime

        model = torch.nn.Module()
        model.emb = torch.nn.Embedding(4, 2)
        model.head = torch.nn.Linear(2, 4, bias=False)
        model.head.weight = model.emb.weight
        with self.assertRaisesRegex(ValueError, "overlapping"):
            TorchRuntime(model.state_dict(), layout_id="rank")
        with self.assertRaisesRegex(ValueError, "contiguous"):
            TorchRuntime({"transposed": model.emb.weight.T}, layout_id="rank")
        runtime = TorchRuntime(dict(model.named_parameters(remove_duplicate=True)), layout_id="rank")
        with tempfile.TemporaryDirectory() as temp:
            store = runtime.create_store(Path(temp) / "rank")
            a = runtime.register_teacher(store, "a")
            with torch.no_grad():
                model.emb.weight.zero_()
            b = runtime.register_teacher(store, "b")
            sw = WeightSwitcher(store, runtime)
            sw.adopt_loaded(b)
            p = sw.prepare(a, mode="delta")
            sw.restore(p)
            sw.commit(p)
            self.assertEqual(model.emb.weight.data_ptr(), model.head.weight.data_ptr())
            self.assertEqual(runtime.digest(), a.digest)
