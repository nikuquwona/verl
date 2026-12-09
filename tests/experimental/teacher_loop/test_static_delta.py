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
"""CPU-only bit-exact tests for the standalone patch primitive."""

import dataclasses
import unittest
from unittest.mock import patch

import numpy as np

from verl.experimental.teacher_weights.static_delta import AnchorDeltaStore, Replica, TensorPatch, state_digest


class StaticDeltaTests(unittest.TestCase):
    def assert_state_bits_equal(self, lhs, rhs):
        self.assertEqual(set(lhs), set(rhs))
        for name in lhs:
            self.assertEqual(lhs[name].dtype, rhs[name].dtype, name)
            self.assertEqual(lhs[name].shape, rhs[name].shape, name)
            self.assertEqual(lhs[name].tobytes(), rhs[name].tobytes(), name)

    def test_all_codecs_are_reversible(self):
        rng = np.random.default_rng(41)
        zero = np.zeros(8192, dtype=np.uint16)
        sparse = rng.integers(0, 65536, size=8192, dtype=np.uint16)
        sparse[1:] = 0
        # Random sparse positions/values make the index encoding competitive.
        sparse_random = zero.copy()
        idx = rng.choice(len(zero), size=500, replace=False)
        sparse_random[idx] = rng.integers(1, 65536, size=len(idx), dtype=np.uint16)
        cases = [zero, sparse, sparse_random, np.full_like(zero, 0x1234),
                 rng.integers(0, 65536, size=8192, dtype=np.uint16)]
        codecs = set()
        for target in cases:
            delta = TensorPatch.encode(zero, target)
            codecs.add(delta.codec)
            live = zero.copy()
            delta.apply_to(live)
            self.assertEqual(live.tobytes(), target.tobytes())
            delta.apply_to(live)
            self.assertEqual(live.tobytes(), zero.tobytes())
        self.assertIn("zero", codecs)
        self.assertIn("sparse", codecs)
        self.assertIn("zlib", codecs)
        self.assertIn("raw", codecs)

    def test_special_bit_patterns_and_codes_scales(self):
        anchor = {"bf16_bits": np.array([0x0000, 0x8000, 0x7FC1, 0x7F80], dtype=np.uint16),
                  "fp8_codes": np.array([0, 127, 255, 3], dtype=np.uint8),
                  "scale": np.array([0x3F800000, 0x7FC00003], dtype=np.uint32).view(np.float32)}
        target = {"bf16_bits": np.array([0x8000, 0x0000, 0x7FC2, 0xFF80], dtype=np.uint16),
                  "fp8_codes": np.array([0, 5, 255, 4], dtype=np.uint8),
                  "scale": np.array([0x40000000, 0x7FC00004], dtype=np.uint32).view(np.float32)}
        store = AnchorDeltaStore(anchor)
        a, b = store.register("a", anchor), store.register("b", target)
        replica = Replica(store)
        replica.load(a)
        replica.switch(b)
        self.assert_state_bits_equal(replica.weights, target)
        replica.switch(a)
        self.assert_state_bits_equal(replica.weights, anchor)

    def test_40_teachers_and_independent_replicas(self):
        rng = np.random.default_rng(123)
        anchor = {"w": rng.integers(0, 65536, size=(32, 64), dtype=np.uint16)}
        store = AnchorDeltaStore(anchor)
        versions, refs = [], []
        for i in range(40):
            t = {"w": anchor["w"].copy()}
            places = rng.choice(t["w"].size, size=17, replace=False)
            t["w"].reshape(-1)[places] ^= rng.integers(1, 65536, size=17, dtype=np.uint16)
            versions.append(store.register(f"teacher-{i}", t))
            refs.append(t)
        self.assertEqual(store.stats()["teacher_versions"], 40)
        self.assertEqual(store.stats()["tensor_patches"], 40)
        replicas = [Replica(store) for _ in range(3)]
        for i, replica in enumerate(replicas):
            replica.load(versions[i])
        for _ in range(300):
            slot, target = int(rng.integers(3)), int(rng.integers(40))
            other = [r.active for r in replicas]
            replica = replicas[slot]
            replica.switch(versions[target], expected_source=other[slot])
            self.assert_state_bits_equal(replica.weights, refs[target])
            for i, r in enumerate(replicas):
                if i != slot:
                    self.assertEqual(r.active, other[i])

    def test_version_update_and_mutation_after_register(self):
        anchor = {"w": np.zeros(8, dtype=np.uint16)}
        store = AnchorDeltaStore(anchor)
        teacher = {"w": np.arange(8, dtype=np.uint16)}
        old = store.register("teacher", teacher)
        old_bytes = teacher["w"].tobytes()
        teacher["w"][0] = 99
        new = store.register("teacher", teacher)
        self.assertNotEqual(old, new)
        self.assertEqual(store.stats()["teacher_versions"], 2)
        replica = Replica(store)
        replica.load(old)
        self.assertEqual(replica.weights["w"].tobytes(), old_bytes)
        with self.assertRaisesRegex(ValueError, "stale source"):
            replica.switch(new, expected_source=new)
        self.assertEqual(replica.active, old)
        replica.switch(new, expected_source=old)
        self.assert_state_bits_equal(replica.weights, teacher)

    def test_layout_mismatch_is_rejected(self):
        store = AnchorDeltaStore({"w": np.zeros((2, 3), dtype=np.uint16)})
        for state in ({"other": np.zeros((2, 3), dtype=np.uint16)},
                      {"w": np.zeros((3, 2), dtype=np.uint16)},
                      {"w": np.zeros((2, 3), dtype=np.float32)},
                      {"w": np.zeros((2, 6), dtype=np.uint16)[:, ::2]}):
            with self.assertRaises(ValueError):
                store.register("bad", state)
        self.assertEqual(store.stats()["teacher_versions"], 0)

    def test_aliasing_is_rejected_and_same_teacher_is_a_noop(self):
        shared = np.zeros(8, dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            AnchorDeltaStore({"a": shared, "b": shared})
        store = AnchorDeltaStore({"a": shared.copy(), "b": shared.copy()})
        with self.assertRaisesRegex(ValueError, "overlapping"):
            store.register("bad", {"a": shared, "b": shared})
        state = {"a": shared.copy(), "b": shared.copy()}
        key = store.register("same", state)
        replica = Replica(store)
        replica.load(key)
        before = replica.weights["a"].ctypes.data
        replica.switch(key)
        self.assertEqual(before, replica.weights["a"].ctypes.data)
        self.assertEqual(replica.active, key)

    def test_bad_checksum_and_unknown_target(self):
        a, b = np.zeros(8, dtype=np.uint16), np.arange(8, dtype=np.uint16)
        p = TensorPatch.encode(a, b)
        broken = dataclasses.replace(p, payload=p.payload + b"x")
        with self.assertRaisesRegex(ValueError, "checksum"):
            broken.apply_to(a.copy())
        store = AnchorDeltaStore({"w": a})
        k = store.register("a", {"w": a})
        replica = Replica(store)
        replica.load(k)
        with self.assertRaises(KeyError):
            replica.switch(dataclasses.replace(k, name="unknown"))
        self.assertEqual(replica.active, k)
        self.assertEqual(state_digest(replica.weights), k.digest)

    def test_garbled_source_is_fenced_and_recovers(self):
        anchor = {"w": np.zeros(16, dtype=np.uint16)}
        store = AnchorDeltaStore(anchor)
        a = store.register("a", {"w": np.arange(16, dtype=np.uint16)})
        b = store.register("b", anchor)
        replica = Replica(store)
        replica.load(a)
        replica.weights["w"][0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "source digest mismatch"):
            replica.switch(b)
        self.assertIsNone(replica.active)
        with self.assertRaisesRegex(RuntimeError, "fenced"):
            _ = replica.weights
        replica.load(b)
        self.assert_state_bits_equal(replica.weights, anchor)

    def test_partial_switch_failure_fences_replica(self):
        store = AnchorDeltaStore({"w": np.zeros(16, dtype=np.uint16)})
        a = store.register("a", {"w": np.arange(16, dtype=np.uint16)})
        b = store.register("b", {"w": np.full(16, 7, dtype=np.uint16)})
        replica = Replica(store)
        replica.load(a)
        original = TensorPatch.apply_to
        calls = 0

        def interrupt(p, tensor):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("interrupted")
            original(p, tensor)

        with patch.object(TensorPatch, "apply_to", interrupt):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                replica.switch(b)
        self.assertIsNone(replica.active)
        with self.assertRaisesRegex(RuntimeError, "fenced"):
            replica.switch(b)
        replica.load(b)
        self.assertEqual(state_digest(replica.weights), b.digest)

    def test_empty_and_scalar_tensors(self):
        a = {"empty": np.empty(0, dtype=np.uint8), "scalar": np.array(0, dtype=np.int32)}
        b = {"empty": np.empty(0, dtype=np.uint8), "scalar": np.array(-1, dtype=np.int32)}
        store = AnchorDeltaStore(a)
        ka, kb = store.register("a", a), store.register("b", b)
        replica = Replica(store)
        replica.load(ka)
        replica.switch(kb)
        self.assert_state_bits_equal(replica.weights, b)


if __name__ == "__main__":
    unittest.main()
