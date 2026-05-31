# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""CPU tests for the reasoning-parser adapter layer.

A fake engine parser is injected so these run without vLLM/SGLang installed.
"""

import pytest

from verl.experimental.agent_loop.reasoning_parser import (
    ReasoningParser,
    SglangReasoningParser,
    VllmReasoningParser,
)


class _FakeVllmParser:
    """Mimics vLLM: extract_reasoning_content(text, request) -> (reasoning, content)."""

    def __init__(self, method_name="extract_reasoning_content", behavior="split"):
        self.last_request = None
        self.behavior = behavior
        setattr(self, method_name, self._impl)

    def _impl(self, text, request):
        self.last_request = request
        if self.behavior == "raise":
            raise RuntimeError("boom")
        if self.behavior == "content_none":
            return "reasoning", None
        reasoning, _, content = text.partition("</think>")
        return reasoning, content


class _FakeSglangParser:
    """Mimics SGLang: parse_non_stream(text) -> (reasoning, content)."""

    def parse_non_stream(self, text):
        reasoning, _, content = text.partition("</think>")
        return reasoning, content


def _vllm(fake, model_type="qwen3"):
    parser = VllmReasoningParser(tokenizer=None, model_type=model_type)
    parser._engine_parser = fake  # inject, bypassing the real vLLM build
    return parser


# --- vLLM adapter ---


def test_vllm_strips_reasoning_block():
    assert _vllm(_FakeVllmParser()).extract_content("<think>secret</think>\nanswer") == "\nanswer"


def test_vllm_resolves_renamed_method():
    # vLLM v0.12.0 renamed extract_reasoning_content -> extract_reasoning.
    assert _vllm(_FakeVllmParser(method_name="extract_reasoning")).extract_content("<think>x</think>done") == "done"


def test_vllm_passes_request_shim():
    fake = _FakeVllmParser()
    _vllm(fake).extract_content("<think>x</think>done")
    assert hasattr(fake.last_request, "chat_template_kwargs")


def test_vllm_content_none_returns_empty():
    assert _vllm(_FakeVllmParser(behavior="content_none")).extract_content("all reasoning") == ""


def test_vllm_fails_open_on_engine_error():
    text = "<think>x</think>done"
    assert _vllm(_FakeVllmParser(behavior="raise")).extract_content(text) == text


# --- SGLang adapter ---


def test_sglang_strips_reasoning_block():
    parser = SglangReasoningParser(tokenizer=None, model_type="deepseek-r1")
    parser._engine_parser = _FakeSglangParser()
    assert parser.extract_content("<think>secret</think>\nanswer") == "\nanswer"


# --- routing: HF model_type -> engine parser, auto-derived ---


def test_routes_to_vllm_adapter(monkeypatch):
    fake = _FakeVllmParser()
    monkeypatch.setattr(VllmReasoningParser, "_build_engine_parser", lambda self: fake)
    parser = ReasoningParser.get_reasoning_parser(None, "vllm", "qwen3")
    assert isinstance(parser, VllmReasoningParser)
    assert parser.extract_content("<think>x</think>done") == "done"


def test_routes_to_sglang_adapter(monkeypatch):
    monkeypatch.setattr(SglangReasoningParser, "_build_engine_parser", lambda self: _FakeSglangParser())
    parser = ReasoningParser.get_reasoning_parser(None, "sglang", "deepseek_r1")
    assert isinstance(parser, SglangReasoningParser)
    assert parser.extract_content("<think>x</think>done") == "done"


def test_unsupported_engine_returns_none():
    assert ReasoningParser.get_reasoning_parser(None, "trtllm", "qwen3") is None


def test_non_reasoning_model_returns_none(monkeypatch):
    # Engine has no parser for this model_type -> graceful None, no stripping.
    def _raise(self):
        raise ValueError("unknown model_type")

    monkeypatch.setattr(VllmReasoningParser, "_build_engine_parser", _raise)
    assert ReasoningParser.get_reasoning_parser(None, "vllm", "llama") is None


# --- ToolParser integration: think-block tool calls must not be extracted ---


class _FakeTokenizer:
    def __init__(self, text):
        self.text = text

    def decode(self, ids, skip_special_tokens=True):
        return self.text


_RESPONSE = (
    '<think>maybe <tool_call>{"name": "inner", "arguments": {}}</tool_call></think>\n'
    '<tool_call>{"name": "search", "arguments": {"q": "x"}}</tool_call>'
)


@pytest.mark.asyncio
async def test_hermes_without_reasoning_parser_extracts_think_block_call():
    from verl.experimental.agent_loop.tool_parser import HermesToolParser

    _, calls = await HermesToolParser(_FakeTokenizer(_RESPONSE)).extract_tool_calls([0])
    assert sorted(c.name for c in calls) == ["inner", "search"]


@pytest.mark.asyncio
async def test_hermes_with_reasoning_parser_skips_think_block_call():
    from verl.experimental.agent_loop.tool_parser import HermesToolParser

    parser = HermesToolParser(_FakeTokenizer(_RESPONSE))
    parser.reasoning_parser = _vllm(_FakeVllmParser())
    _, calls = await parser.extract_tool_calls([0])
    assert [c.name for c in calls] == ["search"]


# --- vLLM-gated integration: exercise the real engine parser when installed ---


def test_real_vllm_reasoning_parser():
    pytest.importorskip("vllm")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    parser = ReasoningParser.get_reasoning_parser(tokenizer, "vllm", "qwen3")
    out = parser.extract_content("<think>let me reason</think>\nFinal answer.")
    assert "let me reason" not in out
    assert "Final answer." in out
