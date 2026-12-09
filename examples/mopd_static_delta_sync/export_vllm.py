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
"""Export one local checkpoint using vLLM's native model loader on each TP rank."""

import argparse

from verl.experimental.teacher_weights.native_frames import ALGORITHMS
from verl.experimental.teacher_weights.vllm import checkpoint_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--anchor", required=True)
    parser.add_argument("--model", help="teacher checkpoint; omit to export the anchor first")
    parser.add_argument("--tp", choices=(1, 2), type=int, default=1)
    parser.add_argument("--codec", choices=("auto", *ALGORITHMS), default="auto")
    args = parser.parse_args()
    from vllm import LLM

    anchor, layout = checkpoint_identity(args.anchor)
    model = args.model or args.anchor
    checkpoint, teacher_layout = checkpoint_identity(model) if args.model else (anchor, layout)
    if layout != teacher_layout:
        raise ValueError("Anchor and teacher configuration/tokenizer differ")
    engine = LLM(
        model=model,
        dtype="bfloat16",
        enforce_eager=True,
        load_format="safetensors",
        tensor_parallel_size=args.tp,
        distributed_executor_backend="mp",
        max_model_len=64,
        worker_extension_cls="verl.experimental.teacher_weights.vllm.TeacherWeightWorker",
    )
    print(engine.collective_rpc("export_teacher_weights", args=(args.cache_dir, anchor, checkpoint, args.codec)))


if __name__ == "__main__":
    main()
