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
"""TP1 eager CausalLM check against a separately loaded local target."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from verl.experimental.teacher_weights.switcher import WeightSwitcher
from verl.experimental.teacher_weights.torch_runtime import TorchRuntime


def runtime(model):
    persistent = model.state_dict().keys()
    tensors = dict(model.named_parameters(remove_duplicate=True))
    tensors.update((k, v) for k, v in model.named_buffers(remove_duplicate=True) if k in persistent)
    return TorchRuntime(tensors, layout_id="hf-eager/tp1")


def config(model):
    values = model.config.to_dict()
    for key in ("_name_or_path", "_commit_hash", "transformers_version"):
        values.pop(key, None)
    return values


@torch.inference_mode()
def verify(anchor_path, a_path, b_path, device, token_ids):
    from transformers import AutoModelForCausalLM

    def load(path):
        return AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype="auto",
            attn_implementation="eager",
        ).eval()

    if len(token_ids) < 2:
        raise ValueError("supply at least two token IDs from the shared vocabulary")
    tokens = torch.tensor([token_ids], device=device)

    def logprobs(model):
        logits = model(tokens, use_cache=False).logits[:, :-1].float()
        return logits.log_softmax(-1).gather(-1, tokens[:, 1:, None]).flatten().cpu()

    with tempfile.TemporaryDirectory() as temp:
        anchor = load(anchor_path)
        model_config = config(anchor)
        store = runtime(anchor).create_store(Path(temp) / "rank")
        del anchor
        target = load(b_path)
        if config(target) != model_config:
            raise ValueError("anchor/B model configurations differ")
        b = runtime(target).register_teacher(store, "B")
        expected = logprobs(target.to(device))
        del target
        live = load(a_path)
        if config(live) != model_config:
            raise ValueError("anchor/A model configurations differ")
        a = runtime(live).register_teacher(store, "A")
        adapter = runtime(live.to(device))
        addresses = {k: v.data_ptr() for k, v in adapter.state.items()}
        switcher = WeightSwitcher(store, adapter)
        switcher.adopt_loaded(a)
        plan = switcher.prepare(b, mode="delta")
        switcher.restore(plan)
        switcher.commit(plan)
        actual = logprobs(live)
        if addresses != {k: v.data_ptr() for k, v in adapter.state.items()}:
            raise RuntimeError("live parameter address changed")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        return dict(
            target=b.digest,
            tokens=token_ids,
            selected_logprobs=actual.tolist(),
            max_abs_error=(actual - expected).abs().max().item(),
            device=str(device),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("anchor", "a", "b"):
        parser.add_argument("--" + label, required=True, help="local Transformers config and safetensors directory")
    parser.add_argument("--tokens", required=True, nargs="+", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(json.dumps(verify(args.anchor, args.a, args.b, args.device, args.tokens)))
