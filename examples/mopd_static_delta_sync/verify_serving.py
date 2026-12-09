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
"""Compare fixed-token VERL teacher scores to independent resident vLLM loads."""

import argparse
import asyncio
from pathlib import Path

import ray
import torch
from omegaconf import OmegaConf

from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager
from verl.experimental.teacher_loop.teacher_model import MultiTeacherModelManager
from verl.single_controller.ray.base import RayResourcePool
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="one-replica on-demand training config printed with --cfg job")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--resident", metavar="TEACHER_KEY", help="independently load one target checkpoint")
    mode.add_argument("--compare", nargs="+", metavar="SCORES", type=Path, help="resident reference files")
    parser.add_argument("--output", type=Path, help="write the resident reference here")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    d = cfg.distillation
    teachers = {t.key: t for k, t in d.teacher_models.items() if k != "teacher_model"}
    tp = d.teacher_models.teacher_model.inference.tensor_model_parallel_size
    if d.teacher_serving != "on_demand" or d.nnodes != 1 or d.n_gpus_per_node != tp or len(teachers) < 2:
        parser.error("use the one-node on-demand recipe with one shared TP1/TP2 replica and at least two teachers")
    if args.compare and not d.teacher_weight_swap.get("verify_on_switch", True):
        parser.error("--compare requires distillation.teacher_weight_swap.verify_on_switch=true")
    if args.resident:
        if args.resident not in teachers or not args.output:
            parser.error("--resident requires a configured routing key and --output")
        d.teacher_models.teacher_model.model_path = teachers[args.resident].model_path
        d.teacher_models = {"teacher_model": d.teacher_models.teacher_model}
        d.teacher_serving = "resident"
        del d.teacher_weight_swap
        keys = [args.resident]
    else:
        references = [torch.load(path, weights_only=True) for path in args.compare]
        refs = {ref["key"]: ref for ref in references}
        if set(refs) != set(teachers) or any(ref["tokens"] != args.tokens for ref in refs.values()):
            parser.error("supply a resident reference for each teacher with the same token sequence")
        keys = [*teachers, next(iter(teachers))]

    ray.init(address="local", runtime_env=get_ppo_ray_runtime_env(cfg))
    try:
        pool = RayResourcePool([tp], max_colocate_count=3)
        manager = MultiTeacherModelManager(cfg, pool)
        scoring = AsyncTeacherLLMServerManager(cfg, manager.get_client())

        async def check():
            for key in keys:
                ids, probs = await scoring.compute_teacher_logprobs_single(args.tokens, routing_key=key)
                if args.resident:
                    torch.save({"key": key, "tokens": args.tokens, "ids": ids, "logprobs": probs}, args.output)
                else:
                    torch.testing.assert_close(ids, refs[key]["ids"], rtol=0, atol=0)
                    torch.testing.assert_close(probs, refs[key]["logprobs"], rtol=0, atol=args.atol)
                    print(f"{key}: matched {len(args.tokens)} fixed tokens at atol={args.atol}")

        asyncio.run(check())
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
