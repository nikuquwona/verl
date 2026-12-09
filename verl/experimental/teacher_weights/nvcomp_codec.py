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
"""Optional NVIDIA Python codec. One instance per CUDA device/stream and algorithm."""

import hashlib
from contextlib import nullcontext

import numpy as np
import torch
from verl.experimental.teacher_weights.native_frames import ALGORITHMS, CHUNK_BYTES, frames, pack_frame
from verl.experimental.teacher_weights.static_delta import TensorPatch, TensorSpec


class NvcompCodec:
    def __init__(self, name, device):
        from nvidia import nvcomp

        self.name = name
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("nvCOMP requires CUDA")
        self.stream = torch.cuda.current_stream(self.device)
        self.nvcomp = nvcomp
        self.codec = nvcomp.Codec(
            algorithm=ALGORITHMS[name],
            bitstream_kind=nvcomp.BitstreamKind.NVCOMP_NATIVE,
            device_id=self.stream.device.index,
            cuda_stream=self.stream.cuda_stream,
        )
        if not hasattr(self.codec, "decompression_config"):
            raise RuntimeError("nvCOMP Python >= 5.3 with reusable decompression configs required")
        self.configs = {}

    def _array(self, tensor):
        if torch.cuda.current_stream(self.device) != self.stream:
            raise RuntimeError("nvCOMP and Torch must share the bound stream")
        return self.nvcomp.as_array(tensor, cuda_stream=self.stream.cuda_stream)

    def encode(self, words, spec, nnz):
        raw = memoryview(words.reshape(-1)).cast("B")
        payload = bytearray()
        for start in range(0, len(raw), CHUNK_BYTES):
            host = torch.frombuffer(bytearray(raw[start : start + CHUNK_BYTES]), dtype=torch.uint8)
            source = host.to(self.device)
            encoded = self.codec.encode(self._array(source))
            frame = bytes(encoded.cpu())
            if len(frame) != encoded.buffer_size:
                raise ValueError("nvCOMP returned an inconsistent logical frame size")
            payload.extend(pack_frame(frame))
        data = bytes(payload)
        return TensorPatch(spec, self.name, data, nnz, hashlib.sha256(data).digest())

    def encode_patch(self, anchor, target):
        spec = TensorSpec.of(anchor)
        words = np.bitwise_xor(spec.words(anchor), spec.words(target))
        nnz = int(np.count_nonzero(words))
        if not nnz:
            return TensorPatch(spec, "zero", b"", 0, hashlib.sha256(b"").digest())
        return self.encode(words, spec, nnz)

    def apply(self, dest, patch, *, xor, upload, phase=lambda _: nullcontext()):
        """Both buffers are allocator-aligned. Only the live destination is sliced."""
        if self.name != patch.codec or dest.device != self.stream.device:
            raise ValueError("nvCOMP codec/device mismatch")
        if hashlib.sha256(patch.payload).digest() != patch.checksum:
            raise ValueError("compressed patch checksum mismatch")
        dest = dest.reshape(-1).view(torch.uint8)
        if dest.numel() != patch.spec.nbytes:
            raise ValueError("decoded shape mismatch")
        offset = 0
        for size, frame in frames(patch.payload, dest.numel()):
            src = upload(torch.frombuffer(bytearray(frame), dtype=torch.uint8))
            with phase("decode"):
                wrapped = self._array(src)
                if size not in self.configs:
                    # Cold path parses a device header and synchronizes once per decoded size.
                    self.configs[size] = self.codec.decompression_config(wrapped)
                scratch = torch.empty(size, dtype=torch.uint8, device=dest.device)
                self.codec.decode(wrapped, out=scratch, decompression_config=self.configs[size])
            with phase("apply"):
                chunk = dest[offset : offset + size]
                if xor:
                    chunk.bitwise_xor_(scratch)
                else:
                    chunk.copy_(scratch)
            offset += size
