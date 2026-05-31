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
"""Route the model's HF ``model_type`` to the rollout engine's own reasoning parser.

A thin adapter over vLLM (``vllm.reasoning``) / SGLang
(``sglang.srt.parser.reasoning_parser``) that strips the reasoning block before
tool parsing, so tool-call patterns emitted inside it are not parsed as real
tool calls. Auto-derived from the model, no config: the engine's
registry is the source of truth, and ``get_reasoning_parser`` returns None when
it has no parser for the model_type (non-reasoning model / unsupported engine).
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class ReasoningParser(ABC):
    _registry: dict[str, type[ReasoningParser]] = {}

    def __init__(self, tokenizer, model_type: str) -> None:
        self.tokenizer = tokenizer
        self.model_type = model_type
        self._engine_parser = None
        self._warned = False

    def extract_content(self, text: str) -> str:
        try:
            return self._extract(text)
        except Exception as e:  # noqa: BLE001 - fail open to keep training alive
            if not self._warned:
                logger.warning("reasoning parser %r failed (%s); skipping stripping", self.model_type, e)
                self._warned = True
            return text

    @abstractmethod
    def _extract(self, text: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def _build_engine_parser(self):
        raise NotImplementedError

    def _candidate_names(self) -> list[str]:
        # vLLM keys parsers with "_" (deepseek_r1), SGLang with "-" (deepseek-r1).
        names = [self.model_type, self.model_type.replace("-", "_"), self.model_type.replace("_", "-")]
        return list(dict.fromkeys(names))

    @classmethod
    def get_reasoning_parser(cls, tokenizer, backend: str, model_type: str) -> ReasoningParser | None:
        adapter_cls = cls._registry.get(backend)
        if adapter_cls is None:
            return None
        adapter = adapter_cls(tokenizer, model_type)
        try:
            adapter._engine_parser = adapter._build_engine_parser()
        except Exception as e:  # noqa: BLE001
            logger.info("no %s reasoning parser for model_type=%r (%s); skipping", backend, model_type, e)
            return None
        return adapter

    @classmethod
    def register(cls, backend: str):
        def decorator(subclass: type[ReasoningParser]) -> type[ReasoningParser]:
            cls._registry[backend] = subclass
            return subclass

        return decorator


@ReasoningParser.register("vllm")
class VllmReasoningParser(ReasoningParser):
    def _build_engine_parser(self):
        from vllm.reasoning import ReasoningParserManager

        last = None
        for name in self._candidate_names():
            try:
                return ReasoningParserManager.get_reasoning_parser(name)(self.tokenizer)
            except Exception as e:  # noqa: BLE001
                last = e
        raise last

    def _extract(self, text: str) -> str:
        parser = self._engine_parser
        # extract_reasoning_content was renamed extract_reasoning in vLLM v0.12.0 (no alias).
        method = getattr(parser, "extract_reasoning_content", None) or parser.extract_reasoning
        _, content = method(text, _RequestShim())
        return content or ""


@ReasoningParser.register("sglang")
class SglangReasoningParser(ReasoningParser):
    def _build_engine_parser(self):
        from sglang.srt.parser.reasoning_parser import ReasoningParser as SglangParser

        last = None
        for name in self._candidate_names():
            try:
                return SglangParser(model_type=name)
            except Exception as e:  # noqa: BLE001
                last = e
        raise last

    def _extract(self, text: str) -> str:
        _, content = self._engine_parser.parse_non_stream(text)
        return content or ""


class _RequestShim:
    # vLLM reasoning parsers read only request.chat_template_kwargs.
    chat_template_kwargs = None
