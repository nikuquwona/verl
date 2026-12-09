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
"""Tiny file inputs, host framing, transfer accounting and optional device smoke test."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verl.experimental.teacher_weights.file_store import PatchInfo
from verl.experimental.teacher_weights.native_frames import CHUNK_BYTES, frames, header_bytes, pack_frame
from verl.experimental.teacher_weights.static_delta import TensorSpec

try:
    import torch
except ModuleNotFoundError:
    torch = None


class FrameTests(unittest.TestCase):
    def test_headers_stay_on_host(self):
        data = pack_frame(b"abc") + pack_frame(b"de")
        size = CHUNK_BYTES + 1
        self.assertEqual([(n, bytes(v)) for n, v in frames(data, size)], [(CHUNK_BYTES, b"abc"), (1, b"de")])
        info = PatchInfo(TensorSpec((size,), "|u1"), "nvcomp-lz4", 0, len(data), 1, hashlib.sha256(data).digest())
        self.assertEqual(info.wire_nbytes, 5)
        self.assertEqual(header_bytes(size), 8)
        for malformed in (data[:-1], data + b"x", b"", pack_frame(b"")):
            with self.assertRaises(ValueError):
                list(frames(malformed, size))


@unittest.skipIf(torch is None, "requires torch")
class ExperimentTests(unittest.TestCase):
    def test_transfer_accounting(self):
        from examples.mopd_static_delta_sync.checkpoints import load_triplet
        from examples.mopd_static_delta_sync.measure import run_benchmark, size_study, verify_switch

        states = load_triplet([None] * 3, 0, 1, 17)
        sizes = size_study(states)
        checks = verify_switch(states, torch.device("cpu"), 0, 1)
        self.assertEqual([x["mode"] for x in checks], ["delta", "delta", "full"])
        for method, field in (("full", "full_B"), ("sparse-xor", "A_to_B_sparse_wire")):
            row = run_benchmark(states, torch.device("cpu"), method, None, 0, 1, 1)["samples"][0]
            self.assertEqual(row["submitted_bytes"], sizes[field])
            self.assertEqual(row["h2d_bytes"], 0)

    @unittest.skipUnless(importlib.util.find_spec("safetensors"), "requires safetensors")
    def test_sharded_safetensors(self):
        from safetensors.torch import save_file

        from examples.mopd_static_delta_sync.checkpoints import load_triplet
        from examples.mopd_static_delta_sync.measure import verify_switch

        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for i in range(3):
                root = Path(temp) / str(i)
                root.mkdir()
                mapping = {"code": "x.safetensors", "scale": "y.safetensors"}
                for name, filename in mapping.items():
                    value = torch.tensor([i], dtype=torch.bfloat16 if name == "scale" else torch.int8)
                    save_file({name: value}, str(root / filename))
                (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
                paths.append(str(root))
            states = load_triplet(paths, 0, 1, 17)
            self.assertEqual(len(verify_switch(states, torch.device("cpu"), 0, 1)), 3)
            with self.assertRaisesRegex(ValueError, "rank"):
                load_triplet(paths, 0, 2, 17)
            save_file({"code": torch.tensor([0], dtype=torch.uint8)}, str(root / "x.safetensors"))
            with self.assertRaisesRegex(ValueError, "dtype/shape"):
                load_triplet(paths, 0, 1, 17)

    def test_packed_snapshot_benchmark_inputs(self):
        from examples.mopd_static_delta_sync.checkpoints import load_triplet
        from verl.experimental.teacher_weights.torch_runtime import TorchRuntime

        states = load_triplet([None] * 3, 1, 2, 17)
        with tempfile.TemporaryDirectory() as temp:
            paths = [str(Path(temp) / "rank{rank}" / key) for key in ("anchor", "A", "B")]
            for path, state in zip(paths, states, strict=True):
                TorchRuntime(state, layout_id="tp2/r1").create_store(path.format(rank=1))
            for expected, actual in zip(states, load_triplet(paths, 1, 2, 17), strict=True):
                for name in expected:
                    self.assertEqual(actual[name].dtype, expected[name].dtype)
                    self.assertTrue(torch.equal(actual[name].view(torch.uint8), expected[name].view(torch.uint8)))

    def test_decode_adapter_calls_with_precomputed_config(self):
        from verl.experimental.teacher_weights.nvcomp_codec import NvcompCodec
        from verl.experimental.teacher_weights.static_delta import TensorPatch

        # Exercise the transfer/decode/apply plumbing on CPU with an identity frame.
        # The separate CUDA test covers the actual NVIDIA codec.
        adapter = object.__new__(NvcompCodec)
        adapter.name = "nvcomp-lz4"
        adapter.configs = {}
        from unittest.mock import Mock

        adapter.stream = Mock(device=torch.device("cpu"))
        adapter.codec = Mock()

        def decode(source, *, out, decompression_config):
            self.assertIs(decompression_config, adapter.codec.decompression_config.return_value)
            out.copy_(source)

        adapter.codec.decode.side_effect = decode
        data = pack_frame(bytes([1, 2, 3]))
        packet = TensorPatch(TensorSpec((3,), "|u1"), adapter.name, data, 3, hashlib.sha256(data).digest())
        dest = torch.zeros(3, dtype=torch.uint8)
        uploaded = []

        def upload(host):
            uploaded.append(host.numel())
            return host

        with patch.object(adapter, "_array", side_effect=lambda t: t):
            for expected in ([1, 2, 3], [0, 0, 0]):
                adapter.apply(dest, packet, xor=True, upload=upload)
                self.assertEqual(dest.tolist(), expected)
        self.assertEqual(uploaded, [3, 3])
        adapter.codec.decompression_config.assert_called_once()

    def test_nvcomp_cuda_round_trip(self):
        if not torch.cuda.is_available():
            self.skipTest("requires CUDA GPU")
        try:
            importlib.import_module("nvidia.nvcomp")
        except ImportError:
            self.skipTest("requires NVIDIA nvCOMP Python")
        from examples.mopd_static_delta_sync.checkpoints import load_triplet
        from examples.mopd_static_delta_sync.measure import run_benchmark, verify_switch
        from verl.experimental.teacher_weights.nvcomp_codec import NvcompCodec

        device = torch.device("cuda", torch.cuda.current_device())
        states = load_triplet([None] * 3, 0, 1, 17)
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            for algorithm in ("lz4", "zstd", "ans"):
                adapter = NvcompCodec("nvcomp-" + algorithm, device)
                verify_switch(states, device, 0, 1, adapter)
                for mode in ("compressed-full", "compressed-xor"):
                    r = run_benchmark(states, device, mode, adapter, 1, 1, 1)
                    self.assertGreater(r["samples"][0]["h2d_bytes"], 0)
                    self.assertGreater(sum(r["payload_bytes"]), r["samples"][0]["h2d_bytes"])
