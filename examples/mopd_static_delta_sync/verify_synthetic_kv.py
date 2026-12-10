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
"""Compare retained and rebuilt prefix KV to an independent synthetic Qwen2 target."""

from copy import deepcopy

import torch
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM


def main():
    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "eager"
    prefix = torch.tensor([[1, 9, 17, 21, 11, 27]], device="cuda")
    token = torch.tensor([[2]], device="cuda")
    with torch.inference_mode():
        a = Qwen2ForCausalLM(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
        b, live = deepcopy(a), deepcopy(a)
        for p in b.parameters():
            p.view(torch.int16).flatten()[::7].bitwise_xor_(-32768)

        def prefix_cache(model):
            return model(prefix, use_cache=True, past_key_values=DynamicCache()).past_key_values

        def score(model, kv):
            return model(token, use_cache=True, past_key_values=kv).logits[:, -1].float().log_softmax(-1)

        def max_abs_diff(x, y):
            return float((x - y).abs().max())

        for name, m in (("A", a), ("B", b)):
            uncached = m(torch.cat((prefix, token), dim=1), use_cache=False).logits[:, -1].float().log_softmax(-1)
            print(name, "same-teacher cached vs uncached", max_abs_diff(score(m, prefix_cache(m)), uncached))
        old = prefix_cache(live)
        ref = score(b, prefix_cache(b))
        for x, y in zip(live.parameters(), b.parameters(), strict=True):
            w = x.view(torch.int16)
            w.bitwise_xor_(w ^ y.view(torch.int16))
        stale, fresh = score(live, old), score(live, prefix_cache(live))
        assert not torch.equal(ref, stale) and torch.equal(ref, fresh)
        print(
            "B independent cached baseline: retained A KV",
            max_abs_diff(stale, ref),
            "rebuilt B KV",
            max_abs_diff(fresh, ref),
        )


if __name__ == "__main__":
    main()
