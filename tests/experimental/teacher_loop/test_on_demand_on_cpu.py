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
"""Exercise the training request path with CPU live shards and local Ray/vLLM doubles."""

import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.errors import InstantiationException
from omegaconf import OmegaConf
from safetensors.torch import save_file

from verl.experimental.teacher_loop.teacher_manager import AsyncTeacherLLMServerManager
from verl.experimental.teacher_loop.teacher_model import MultiTeacherModelManager
from verl.experimental.teacher_weights.torch_runtime import TorchRuntime
from verl.experimental.teacher_weights.vllm import TeacherWeightWorker, checkpoint_identity
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.rollout.llm_server import LLMServerClient


def config(tmp_path):
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "verl/trainer/config"), version_base=None
    ):
        cfg = compose(
            config_name="ppo_trainer",
            overrides=[
                "actor_rollout_ref.rollout.name=vllm",
                "distillation.enabled=true",
                "distillation.nnodes=1",
                "distillation.n_gpus_per_node=2",
                "distillation.teacher_serving=on_demand",
                "distillation.teacher_weight_swap.backend=static_delta",
                f"distillation.teacher_weight_swap.anchor={tmp_path}/base",
                f"distillation.teacher_weight_swap.cache_dir={tmp_path}/cache",
                *[
                    entry
                    for key in ("A", "B")
                    for entry in (
                        f"+distillation.teacher_models.{key}.key={key}",
                        f"+distillation.teacher_models.{key}.model_path={tmp_path}/{key}",
                        f"+distillation.teacher_models.{key}.inference="
                        + "${distillation.teacher_models.teacher_model.inference}",
                    )
                ],
            ],
        )
    return cfg


def test_training_configuration(tmp_path):
    cfg = config(tmp_path)
    assert omega_conf_to_dataclass(cfg.distillation).teacher_weight_swap.backend == "static_delta"
    assert omega_conf_to_dataclass(cfg.distillation).teacher_weight_swap.verify_on_switch is True
    for field, value in [
        ("n_gpus_per_node", 3),
        ("teacher_serving", "bad"),
        ("teacher_models.teacher_model.inference.quantization.linear", "fp8"),
        ("teacher_models.teacher_model.inference.enforce_eager", False),
        ("teacher_models.teacher_model.inference.data_parallel_size", 2),
        ("teacher_models.A.num_replicas", 1),
        ("teacher_weight_swap.backend", "unknown"),
    ]:
        bad = OmegaConf.create(OmegaConf.to_container(cfg))
        OmegaConf.update(bad.distillation, field, value, force_add=True)
        with pytest.raises(InstantiationException):
            omega_conf_to_dataclass(bad.distillation)
    with initialize_config_dir(
        config_dir=str(Path(__file__).resolve().parents[3] / "verl/trainer/config"), version_base=None
    ):
        default = compose(config_name="ppo_trainer")
    assert omega_conf_to_dataclass(default.distillation).teacher_serving == "resident"
    cfg.distillation.teacher_serving = "resident"
    cfg.distillation.teacher_weight_swap = OmegaConf.create(
        OmegaConf.to_container(default.distillation.teacher_weight_swap)
    )
    for key in ("A", "B"):
        OmegaConf.update(cfg.distillation.teacher_models[key], "num_replicas", 1, force_add=True)
    cfg.distillation.n_gpus_per_node = 4
    with (
        patch("verl.experimental.teacher_loop.teacher_model.TeacherModelManager") as factory,
        patch("verl.experimental.teacher_loop.teacher_model.split_resource_pool", return_value=["p0", "p1"]) as split,
    ):
        manager = MultiTeacherModelManager(cfg, SimpleNamespace(world_size=4))
        split.assert_called_once_with(manager.resource_pool, split_size=[2, 2])
        assert factory.call_count == 2
        assert all(type(client) is LLMServerClient for client in manager.get_client().values())


class CPUEngineServer:
    async def collective_rpc(self, method, args=()):
        self.events.append((method, args))
        return [getattr(rank, method)(*args) for rank in self.workers]

    async def wait_for_requests_to_drain(self):
        self.events.append("drain")

    async def abort_all_requests(self, **kwargs):
        self.events.append("pause")

    async def resume_generation(self):
        self.events.append("resume")

    async def generate(self, **kwargs):
        before = [w.live[0].item() for w in self.workers]
        if self.hold:
            self.started.set()
            await self.hold.wait()
        assert before == [w.live[0].item() for w in self.workers]
        assert before[0] == before[1] - 10
        tokens = kwargs["prompt_ids"]
        return SimpleNamespace(
            extra_fields={"prompt_ids": [[n] for n in tokens], "prompt_logprobs": [[before[0]] for _ in tokens]}
        )


@pytest.fixture
def fleet(tmp_path, request):
    # Import the production server subclass against a CPU-only base actor.
    prefix = "verl.workers.rollout.vllm."
    modules = {
        prefix + "vllm_async_server": SimpleNamespace(vLLMHttpServer=CPUEngineServer),
        prefix + "utils.vllm_utils": SimpleNamespace(vLLMColocateWorkerExtension=type("Colocated", (), {})),
    }
    with patch.dict(sys.modules, modules):
        server_class = importlib.import_module(prefix + "teacher_server").SharedTeacherServer
    server = server_class()
    server.workers, server.events, server.hold = [], [], None
    server.engine = SimpleNamespace(reset_prefix_cache=AsyncMock(return_value=True))
    identities = {}
    for n, key in enumerate(("base", "A", "B")):
        p = tmp_path / key
        p.mkdir()
        (p / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}))
        (p / "tokenizer.json").write_text("{}")
        save_file({"w": torch.tensor([n])}, str(p / "model.safetensors"))
        identities[key] = checkpoint_identity(p)[0]
    for rank in range(2):
        worker = TeacherWeightWorker()
        worker.live = torch.zeros(4096, dtype=torch.bfloat16)
        runtime = TorchRuntime({"w": worker.live}, layout_id=f"tp2/r{rank}")
        worker._teacher_runtime = Mock(return_value=(runtime, tmp_path / f"cache/r{rank}"))
        for n, key in enumerate(("base", "A", "B")):
            worker.live[0] = n + rank * 10
            worker.export_teacher_weights(str(tmp_path / "cache"), identities["base"], identities[key], "auto")
        server.workers.append(worker)
    handle = SimpleNamespace(
        initialize_teachers=SimpleNamespace(remote=server.initialize_teachers),
        generate=SimpleNamespace(remote=server.generate),
    )
    router = SimpleNamespace(
        require_acquire_fields=SimpleNamespace(remote=AsyncMock(return_value=[])),
        require_release_fields=SimpleNamespace(remote=AsyncMock(return_value=[])),
        acquire_server=SimpleNamespace(remote=AsyncMock(return_value=("r0", handle))),
        release_server=SimpleNamespace(remote=Mock()),
    )
    cfg = config(tmp_path)
    if hasattr(request, "param"):
        cfg.distillation.teacher_weight_swap.verify_on_switch = request.param
    from verl.experimental.teacher_loop import teacher_model

    replica = SimpleNamespace(init_colocated=AsyncMock(), _server_handle=handle, _server_address="r0")
    pool = SimpleNamespace(world_size=2, start_bundle_index=0)
    with (
        patch.dict(sys.modules, {prefix + "teacher_server": SimpleNamespace(SharedTeacherServer=server_class)}),
        patch.object(teacher_model, "get_rollout_replica_class", return_value=Mock(return_value=replica)) as rollout,
        patch.object(teacher_model, "split_resource_pool", return_value=[pool]) as split,
        patch("ray.remote", return_value="shared_actor") as remote,
        patch("verl.workers.rollout.router.get_router_handle", return_value=router),
    ):
        manager = MultiTeacherModelManager(cfg, pool)
        rollout.assert_called_once_with("vllm")
        split.assert_called_once_with(pool, split_size=2)
        remote.assert_called_once_with(server_class)
        assert replica.server_class == "shared_actor"
        replica.init_colocated.assert_awaited_once_with(pool)
        assert manager.teacher_model_managers["A"] is manager.teacher_model_managers["B"]
        template = manager.teacher_model_managers["A"].teacher_model_config
        assert template.num_replicas == 1 and template.model_path == str(tmp_path / "base")
    return server, AsyncTeacherLLMServerManager(cfg, manager.get_client())


@pytest.mark.asyncio
async def test_scoring_leases_and_full_recovery(fleet):
    server, teacher = fleet

    async def score(key):
        _, values = await teacher.compute_teacher_logprobs_single([2, 4], routing_key=key)
        return values.flatten().tolist()

    assert await score("A") == [1, 1]
    server.started, server.hold = asyncio.Event(), asyncio.Event()
    ongoing = asyncio.create_task(score("A"))
    await server.started.wait()
    another_a = asyncio.create_task(score("A"))
    await asyncio.sleep(0)
    assert server.inflight_teacher_requests == 2
    pending = asyncio.create_task(score("B"))
    await asyncio.sleep(0)
    assert not pending.done() and server.active_teacher == "A"
    server.hold.set()
    assert await asyncio.gather(ongoing, another_a) == [[1, 1], [1, 1]]
    assert await pending == [2, 2]
    # First rank finishes its delta, second rank fails. Both re-load A from full snapshots.
    switcher = server.workers[1]._teacher_switcher
    server.events.clear()
    with patch.object(switcher.store, "patch", side_effect=ValueError("bad checksum")):
        assert await score("A") == [1, 1]
    assert server.events == [
        "drain",
        "pause",
        ("restore_teacher_weights", ("A", "auto")),
        ("abort_teacher_weights", ()),
        ("restore_teacher_weights", ("A", "full")),
        ("commit_teacher_weights", ()),
        "resume",
    ]
    assert all(w._teacher_switcher.active == w._teacher_versions["A"] for w in server.workers)


@pytest.mark.parametrize("fleet", [True, False], indirect=True)
@pytest.mark.asyncio
async def test_switch_digest_reads(fleet):
    server, teacher = fleet
    verify = teacher.distillation_config.teacher_weight_swap.verify_on_switch
    ranks = len(server.workers)
    with patch.object(TorchRuntime, "digest", autospec=True, side_effect=TorchRuntime.digest) as digest:
        await teacher.compute_teacher_logprobs_single([1], routing_key="A")  # cold full
        assert digest.call_count == (ranks if verify else 0)
        digest.reset_mock()
        _, scores = await teacher.compute_teacher_logprobs_single([1], routing_key="B")  # two XORs
        assert scores.item() == 2
        assert digest.call_count == (2 * ranks if verify else 0)


@pytest.mark.asyncio
async def test_cache_failure_keeps_every_rank_fenced(fleet):
    server, teacher = fleet
    server.engine.reset_prefix_cache.return_value = False
    with pytest.raises(RuntimeError, match="prefix cache"):
        await teacher.compute_teacher_logprobs_single([1], routing_key="B")
    assert "resume" not in server.events and not server.active_teacher
    assert all(w._teacher_switcher.active is None for w in server.workers)
    with pytest.raises(RuntimeError, match="fenced"):
        await teacher.compute_teacher_logprobs_single([1], routing_key="A")


@pytest.mark.asyncio
async def test_full_backend_and_lost_rank_response(fleet):
    server, teacher = fleet
    server.backend = "full"
    await teacher.compute_teacher_logprobs_single([1], routing_key="A")
    assert ("restore_teacher_weights", ("A", "full")) in server.events
    with patch.object(server, "collective_rpc", side_effect=TimeoutError) as rpc:
        with pytest.raises(TimeoutError):
            await teacher.compute_teacher_logprobs_single([1], routing_key="B")
        rpc.assert_awaited_once_with("restore_teacher_weights", args=("B", "full"))
    with pytest.raises(RuntimeError, match="fenced"):
        await teacher.compute_teacher_logprobs_single([1], routing_key="A")


@pytest.mark.asyncio
async def test_shared_server_only_exposes_monitoring(fleet):
    server, _ = fleet
    app, send = AsyncMock(), AsyncMock()
    middleware = server.http_middleware(app)
    for path in ("/health", "/metrics/"):
        await middleware({"type": "http", "method": "GET", "path": path}, None, send)
    assert app.await_count == 2
    await middleware({"type": "http", "method": "POST", "path": "/v1/completions"}, None, send)
    assert send.await_args_list[0].args[0]["status"] == 404
    await middleware({"type": "websocket"}, None, send)
    assert send.await_args.args[0]["type"] == "websocket.close"
    assert app.await_count == 2
