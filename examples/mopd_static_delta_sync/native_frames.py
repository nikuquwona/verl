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
"""Host container for independently decodable NVCOMP_NATIVE frames."""

import struct

CHUNK_BYTES = 4 << 20
_LENGTH = struct.Struct("<I")
ALGORITHMS = {"nvcomp-lz4": "LZ4", "nvcomp-zstd": "Zstd", "nvcomp-ans": "ANS"}


def header_bytes(raw_bytes):
    return _LENGTH.size * ((raw_bytes + CHUNK_BYTES - 1) // CHUNK_BYTES)


def pack_frame(frame):
    return _LENGTH.pack(len(frame)) + frame


def frames(payload, raw_bytes):
    """Yield (uncompressed bytes, frame). Length prefixes stay on the host."""
    view = memoryview(payload)
    pos = 0
    for start in range(0, raw_bytes, CHUNK_BYTES):
        if pos + _LENGTH.size > len(view):
            raise ValueError("missing compressed frame length")
        (size,) = _LENGTH.unpack_from(view, pos)
        pos += _LENGTH.size
        if size == 0 or pos + size > len(view):
            raise ValueError("invalid compressed frame length")
        yield min(CHUNK_BYTES, raw_bytes - start), view[pos : pos + size]
        pos += size
    if pos != len(view):
        raise ValueError("trailing compressed payload")
