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
"""Teacher-keyed vLLM serving on the dedicated distillation pool."""

import asyncio
import logging

from starlette.responses import Response

from verl.experimental.teacher_weights.vllm import TeacherWeightWorker
from verl.workers.rollout.vllm.utils.vllm_utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm.vllm_async_server import vLLMHttpServer

logger = logging.getLogger(__name__)


class TeacherMonitoringMiddleware:
    """Only keyed Ray calls can score. Keep HTTP health and metrics available."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        elif scope["type"] == "http" and (
            scope["method"] not in ("GET", "HEAD") or scope["path"].rstrip("/") not in ("/health", "/metrics")
        ):
            await Response(status_code=404)(scope, receive, send)
        else:
            await self.app(scope, receive, send)


class SharedTeacherServer(vLLMHttpServer):
    http_middleware = TeacherMonitoringMiddleware

    async def initialize_teachers(self, cache_dir, anchor, teachers, codec, backend, verify_on_switch):
        await self.collective_rpc("init_teacher_weights", args=(cache_dir, anchor, teachers, codec, verify_on_switch))
        self.teachers = set(teachers)
        self.backend = backend
        self.active_teacher = None
        self.teacher_fenced = False
        self.teacher_admission = asyncio.Lock()
        self.inflight_teacher_requests = 0
        self.teacher_idle = asyncio.Event()
        self.teacher_idle.set()

    async def generate(self, *, teacher_key, **kwargs):
        if teacher_key not in self.teachers:
            raise KeyError(teacher_key)
        if any(kwargs.get(key) for key in ("image_data", "video_data", "audio_data", "mm_processor_kwargs")):
            raise ValueError("Shared Qwen2 teachers accept only text prompts")
        async with self.teacher_admission:
            if self.teacher_fenced:
                raise RuntimeError("Teacher replica is fenced after a failed switch")
            if self.active_teacher != teacher_key:
                # Hold admission while outstanding scores finish. Requests for
                # the same published teacher normally run concurrently.
                await self.teacher_idle.wait()
                await self._switch_teacher(teacher_key)
            self.inflight_teacher_requests += 1
            self.teacher_idle.clear()
        try:
            return await super().generate(**kwargs)
        finally:
            self.inflight_teacher_requests -= 1
            if not self.inflight_teacher_requests:
                self.teacher_idle.set()

    async def _switch_teacher(self, key):
        self.teacher_fenced = True
        await self.wait_for_requests_to_drain()
        await self.abort_all_requests(reset_prefix_cache=False)
        modes = ("auto", "full") if self.backend == "static_delta" else ("full",)
        for mode in modes:
            # Only retry after a complete collective response. A transport
            # failure or cancellation leaves admission fenced for this replica.
            errors = await self.collective_rpc("restore_teacher_weights", args=(key, mode))
            if any(errors):
                failure = f"Teacher rank restore failed: {errors}"
            elif not await self.engine.reset_prefix_cache(reset_connector=True):
                failure = "vLLM could not invalidate the previous teacher's prefix cache"
            else:
                await self.collective_rpc("commit_teacher_weights")
                break
            await self.collective_rpc("abort_teacher_weights")
            if mode == "full":
                raise RuntimeError(failure)
            logger.warning("%s; retrying teacher %r from its full snapshot", failure, key)
        await self.resume_generation()
        self.active_teacher = key
        self.teacher_fenced = False

    def _get_worker_extension_cls(self):
        return "verl.workers.rollout.vllm.teacher_server.SharedTeacherWorker"


class SharedTeacherWorker(vLLMColocateWorkerExtension, TeacherWeightWorker):
    """Standard rollout hooks plus teacher-only collective RPCs."""
