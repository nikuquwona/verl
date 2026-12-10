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
"""Time full and two sparse transfers on synthetic row-sharded BF16 weights."""

import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F


def main():
    rank = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["WORLD_SIZE"])
    if size not in (1, 2):
        raise ValueError("Use torchrun with one or two local GPU workers")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    torch.manual_seed(1700 + rank)
    shape = (4096 // size, 8192)
    anchor = torch.randn(shape, dtype=torch.bfloat16)
    base = anchor.view(torch.int16).flatten()
    states = []
    patches = []
    for start, step, word in [(7, 167, 4), (13, 179, 8)]:
        idx = torch.arange(start, base.numel(), step, dtype=torch.int64)
        val = torch.full((idx.numel(),), word, dtype=torch.int16)
        target = anchor.clone()
        t = target.view(torch.int16).flatten()
        t[idx] = t[idx] ^ val
        states.append(target)
        patches.append((idx, val))
    live = states[0].to("cuda")
    words = live.view(torch.int16).flatten()
    ptr = live.data_ptr()

    def sparse(source, dest):
        for index, mask in (patches[source], patches[dest]):
            i = index.to("cuda", non_blocking=True)
            v = mask.to("cuda", non_blocking=True)
            words.index_copy_(0, i, torch.bitwise_xor(words.index_select(0, i), v))

    torch.manual_seed(3)
    tokens = torch.randn(4, shape[1], dtype=torch.bfloat16).cuda()

    def score(weights):
        shard = F.linear(tokens, weights).float()
        pieces = [torch.empty_like(shard) for _ in range(size)]
        dist.all_gather(pieces, shard)
        return torch.cat(pieces, dim=1).log_softmax(-1)[:, [2, 7, 11, 19]]

    with torch.inference_mode():
        refs = [score(s.cuda()) for s in states]
        for source, dest in ((0, 1), (1, 0)):
            sparse(source, dest)
            assert torch.equal(words.cpu(), states[dest].view(torch.int16).flatten())
            assert live.data_ptr() == ptr and torch.equal(score(live), refs[dest])
        if rank == 0:
            print(
                "synthetic row-sharded projection",
                size,
                "rank(s); bitwise, addresses, selected logprobs passed; A/B max difference",
                float((refs[0] - refs[1]).abs().max()),
            )
        for mode in ("full", "sparse_xor"):
            # Same resident pageable host source, target and order for both paths.
            live.copy_(states[0])
            samples = []
            for rep in range(26):
                source = rep % 2
                dest = 1 - source
                dist.barrier()
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == "full":
                    live.copy_(states[dest], non_blocking=True)
                else:
                    sparse(source, dest)
                torch.cuda.synchronize()
                if rep >= 6:
                    samples.append((time.perf_counter() - start) * 1e3)
            slow = torch.tensor(samples, dtype=torch.float64, device="cuda")
            dist.all_reduce(slow, op=dist.ReduceOp.MAX)
            submitted = (
                base.numel() * 2
                if mode == "full"
                else sum(i.numel() * i.element_size() + v.numel() * v.element_size() for i, v in patches)
            )
            if rank == 0:
                print(
                    mode,
                    "rank_count",
                    size,
                    "total_submitted_H2D",
                    submitted * size,
                    "slowest_rank_wall_ms_p50",
                    round(slow.quantile(0.5).item(), 4),
                    "p95",
                    round(slow.quantile(0.95).item(), 4),
                )
            assert live.data_ptr() == ptr and torch.equal(words.cpu(), states[0].view(torch.int16).flatten())
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
