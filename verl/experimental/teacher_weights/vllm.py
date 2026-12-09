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
"""Export and restore the actual vLLM worker's packed, tensor-parallel weights."""

import hashlib
import json
from pathlib import Path

import torch

from .file_store import FileDeltaStore
from .native_frames import ALGORITHMS
from .static_delta import TeacherVersion
from .switcher import WeightSwitcher
from .torch_runtime import TorchRuntime


def checkpoint_identity(path):
    """Bind a cache to local immutable checkpoint contents and inference semantics."""
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if (
        config.get("architectures") != ["Qwen2ForCausalLM"]
        or config.get("model_type") != "qwen2"
        or config.get("quantization_config")
        or (path / "adapter_config.json").exists()
    ):
        raise ValueError(f"On-demand teachers require a full dense Qwen2ForCausalLM checkpoint: {path}")
    for key in ("_name_or_path", "transformers_version"):
        config.pop(key, None)
    layout = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "merges.txt",
        "vocab.json",
    ):
        file = path / name
        if file.exists():
            layout.update(name.encode())
            layout.update(hashlib.sha256(file.read_bytes()).digest())
    if not (path / "tokenizer.json").is_file():
        raise ValueError(f"Missing Qwen2 tokenizer.json in {path}")
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise ValueError(f"No local safetensors weights in {path}")
    identity = layout.copy()
    index = path / "model.safetensors.index.json"
    if index.is_file():
        identity.update(hashlib.sha256(index.read_bytes()).digest())
    for file in weights:
        identity.update(file.name.encode())
        with file.open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
            identity.update(digest.digest())
    return identity.hexdigest(), layout.hexdigest()


class TeacherWeightWorker:
    """vLLM worker extension methods, called collectively on every TP rank."""

    def export_teacher_weights(self, cache_dir, anchor, checkpoint, codec):
        runtime, root = self._teacher_runtime(cache_dir, anchor, codec)
        if checkpoint == anchor:
            if not (root / "deltas").exists():
                runtime.create_store(root / "deltas")
            full = store = FileDeltaStore(root / "deltas")
        else:
            store = FileDeltaStore(root / "deltas")
            runtime.validate_layout(store)
            full_path = root / checkpoint
            if not full_path.exists():
                runtime.create_store(full_path)
            full = FileDeltaStore(full_path)
        runtime.validate_layout(full)
        if runtime.digest() != full.anchor_digest:
            raise ValueError("Existing export differs from loaded vLLM weights; use a fresh cache directory")
        encoder = runtime.codecs[codec].encode_patch if codec in ALGORITHMS else None
        state = {name: full.anchor_tensor(name) for name in full.specs}
        version = store.register(checkpoint, state, encoder=encoder)
        if version.digest != full.anchor_digest:
            raise ValueError("Full snapshot and delta target differ")
        return {"snapshot": str(full.root), "digest": version.digest}

    def init_teacher_weights(self, cache_dir, anchor, teachers, codec, verify_on_switch):
        runtime, root = self._teacher_runtime(cache_dir, anchor, codec)
        store = FileDeltaStore(root / "deltas")
        full = {}
        self._teacher_versions = {}
        for key, checkpoint in teachers.items():
            snapshot = store if checkpoint == anchor else FileDeltaStore(root / checkpoint)
            runtime.validate_layout(snapshot)
            version = TeacherVersion(checkpoint, snapshot.anchor_digest)
            store.info(version)
            full[version] = snapshot
            self._teacher_versions[key] = version
        self._teacher_switcher = WeightSwitcher(
            store, runtime, full_loader=lambda version, name: full[version].anchor_tensor(name), verify=verify_on_switch
        )

    @torch.inference_mode()
    def restore_teacher_weights(self, key, mode):
        switcher = self._teacher_switcher
        try:
            if switcher.runtime.device.type == "cuda":
                torch.cuda.synchronize(switcher.runtime.device)
            self._teacher_plan = switcher.prepare(self._teacher_versions[key], mode=mode)
            switcher.restore(self._teacher_plan)
        except Exception as exc:
            # Return rank errors as data so the executor collects every reply
            # before the controller starts a full recovery.
            switcher.abort()
            return f"{type(exc).__name__}: {exc}"
        return None

    def commit_teacher_weights(self):
        self._teacher_switcher.commit(self._teacher_plan)

    def abort_teacher_weights(self):
        self._teacher_switcher.abort()

    def _teacher_runtime(self, cache_dir, anchor, codec):
        import vllm
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
        from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

        model = self.model_runner.model
        if not isinstance(model, Qwen2ForCausalLM) or model.quant_config is not None:
            raise ValueError("On-demand weight switching requires vLLM's native dense Qwen2 eager model")
        state = dict(model.named_parameters(remove_duplicate=True))
        if any(t.dtype != torch.bfloat16 or t.device.type != "cuda" for t in state.values()):
            raise ValueError("Expected dense BF16 weights on one CUDA device per rank")
        persistent = model.state_dict().keys()
        state.update((k, v) for k, v in model.named_buffers(remove_duplicate=True) if k in persistent)
        tp, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
        device = next(iter(state.values())).device
        capability = torch.cuda.get_device_capability(device)
        layout = f"qwen2/{anchor}/vllm-{vllm.__version__}/sm{capability}/tp{tp}/r{rank}"
        codecs = []
        if codec in ALGORITHMS:
            from .nvcomp_codec import NvcompCodec

            codecs.append(NvcompCodec(codec, device))
        runtime = TorchRuntime(state, layout_id=layout, codecs=codecs)
        return runtime, Path(cache_dir) / anchor / codec / f"tp{tp}" / f"rank{rank}"
