# On-Policy Distillation

This trainer jointly trains a student model with policy-gradient on-policy rollouts and a distillation loss against a frozen teacher model served by a separate Ray cluster. Compared to pure SFT from teacher generations, on-policy distillation typically closes more of the teacher/student gap at the same compute budget.

## Canonical Scripts

| Script                          | Teachers | Modality   | Infer | Train    | Platform |
|---------------------------------|----------|------------|-------|----------|----------|
| `run_qwen3_8b_fsdp.sh`          | single   | text       | vLLM  | FSDP     | NVIDIA   |
| `run_qwen3_8b_megatron.sh`      | single   | text       | vLLM  | Megatron | NVIDIA   |
| `run_qwen3_vl_8b_fsdp.sh`       | single   | VL         | vLLM  | FSDP     | NVIDIA   |
| `run_qwen3_8b_mopd_fsdp.sh`     | multi    | text + VL  | vLLM  | FSDP     | NVIDIA   |

Override `STUDENT_MODEL` and `TEACHER_MODEL` via env vars to swap model pairs in
the single-teacher scripts. The MOPD script exposes per-teacher overrides.

## Key Flags

- `distillation.enabled=True`
- `distillation.teacher_models.teacher_model.model_path=<HF path>` (single-teacher)
- `+distillation.teacher_models.<name>.{key,model_path,num_replicas,inference.*}` (multi-teacher)
- `distillation.distillation_loss.loss_mode={k1, k3, forward_kl_topk, forward_kl_topk_tail, ...}`
- `distillation.distillation_loss.use_policy_gradient=True|False`
- `distillation.distillation_loss.topk=64`

## Shared Qwen2 teachers with static delta weights

Use this fork's `distillation.teacher_serving=on_demand` for frozen, dense Qwen2 BF16 text teachers with the same model configuration, tokenizer and generation settings. The teacher pool has one shared replica per TP group. Each request's `data_source` selects its teacher. The default `resident` mode continues to allocate replicas per teacher. The shared path supports eager native vLLM, TP1 or TP2 on one node per replica, and DP=PP=EP=1. Supply full local safetensors snapshots including tokenizer files. The student must produce token IDs compatible with the teachers.

Before reserving GPUs, check the local snapshots for compatibility. `checkpoint_identity` compares the parsed model config after removing only `_name_or_path` and `transformers_version`. It also hashes the filenames and exact bytes of the tokenizer and generation files it recognizes, including `tokenizer_config.json` and `generation_config.json`. Even a formatting or metadata difference in those files can reject two public descendants of the same base. Use compatible original snapshots; the exporter reports mismatches and does not rewrite metadata. [Compatibility check](../../verl/experimental/teacher_weights/vllm.py#L29)

Run the following from the repository root in this fork's vLLM/FSDP environment. Use the same environment, GPU architecture, TP and codec for export and serving. The lockfile pins vLLM 0.34.0. For example, install the fork with `uv sync --frozen --all-packages --extra vllm --extra fsdp` and activate `.venv` on the local host. Optional native compression also requires a matching CUDA nvCOMP wheel. Start with `auto` to exercise CPU codecs and Torch CUDA copies.

```bash
export ANCHOR=/models/Qwen2.5-0.5B-Instruct
export STUDENT="$ANCHOR" TEACHER_A=/models/math-a TEACHER_B=/models/math-b
export CACHE_DIR=/scratch/teacher-cache TEACHER_TP=1 SWAP_CODEC=auto
export TRAIN_FILE=/data/train.parquet VAL_FILE=/data/val.parquet
export KEY_A=openai/gsm8k KEY_B=lighteval/MATH
recipe=examples/on_policy_distillation_trainer/run_qwen2_mopd_weight_swap.sh
experiments=examples/mopd_static_delta_sync

# Compare compatibility fingerprints on CPU before exporting or reserving GPUs.
python - <<'PY'
import os
from verl.experimental.teacher_weights.vllm import checkpoint_identity
_, expected = checkpoint_identity(os.environ["ANCHOR"])
for key in ("TEACHER_A", "TEACHER_B"):
    if checkpoint_identity(os.environ[key])[1] != expected:
        raise SystemExit(f"{key} has different model, tokenizer or generation metadata")
PY

# Compose the exact one-step training config without starting Ray or loading weights.
verify=distillation.teacher_weight_swap.verify_on_switch
bash "$recipe" "$verify=true" --cfg job > delta.yaml
SWAP_BACKEND=full bash "$recipe" "$verify=true" --cfg job > full.yaml

# Export sequentially. vLLM packs/shards the actual parameters in each process.
opts=(--anchor "$ANCHOR" --cache-dir "$CACHE_DIR" --tp "$TEACHER_TP" --codec "$SWAP_CODEC")
python "$experiments/export_vllm.py" "${opts[@]}"
python "$experiments/export_vllm.py" "${opts[@]}" --model "$TEACHER_A"
python "$experiments/export_vllm.py" "${opts[@]}" --model "$TEACHER_B"

# One replica, fixed token IDs. Independently load A and B in fresh resident engines.
python "$experiments/verify_serving.py" delta.yaml --resident "$KEY_A" --output ref-a.pt
python "$experiments/verify_serving.py" delta.yaml --resident "$KEY_B" --output ref-b.pt
python "$experiments/verify_serving.py" full.yaml --compare ref-a.pt ref-b.pt
python "$experiments/verify_serving.py" delta.yaml --compare ref-a.pt ref-b.pt

# Time both backends with identical verification settings after the score comparisons pass.
SWAP_BACKEND=full bash "$recipe" "$verify=false"
SWAP_BACKEND=static_delta bash "$recipe" "$verify=false"
```

Provide at least four short chat examples per training batch. Include both teacher keys in the first batch, standard VERL text `prompt` message lists, and reward metadata appropriate for each `data_source`, including `reward_model.ground_truth`. A four-row train file with both keys makes the first comparison reproducible. The recipe uses FSDP, K1 distillation, 128 prompt tokens, 64 response tokens and separate student and teacher pools. For another dataset, set `KEY_A` and `KEY_B` to its routing values and configure its reward scorer if needed.

The fixed-token check uses one fresh local Ray cluster per invocation. It compares each teacher and a return to the first teacher with the independent references, using exact prompt token IDs and absolute logprob tolerance `1e-5` by default. Use the same `--tokens` for all four checks. This test needs only the teacher GPUs. A one-step TP1 training run needs one additional student GPU (two GPUs total); TP2 uses one student plus two teacher GPUs. For TP2, set `TEACHER_TP=2` before generating configs and exports, then repeat the checks. Use identical local paths on all participating hosts, with read access to source snapshots and the exported cache.

The worker retains one complete packed snapshot per target on disk for recovery as well as its anchor-relative patch. Budget for all local HF inputs, one extra full packed copy of the anchor and each teacher, plus up to one dense patch per teacher and temporary export space. For two 0.5B teachers, 16 GiB free **beyond the HF inputs**, 32 GiB host RAM, and BF16-capable GPUs with 24 GiB each are starting estimates. Allow at least three Ray CPU slots per GPU plus capacity for the trainer and control actors. On disk the cache is shared between colocated replicas. By default, full restore hashes the target and delta restore hashes the source and target, copying each live shard to the host. Keep this on for fixed-token comparisons. For performance runs disable it for both backends while the shared replica exclusively owns its weights. Payload checksums, layout and version checks, request fencing, synchronization, KV invalidation and all-rank commit still apply. This setting also skips the live target digest on full recovery. [Benchmark matrix and timing definitions](../mopd_static_delta_sync/README.md#reproduce-the-experiments)

The teacher and distillation configuration suites passed 54 tests with one CUDA/nvCOMP skip. They used CPU Torch shards and simulated Ray/vLLM execution. Rerun with `python -m pytest -q tests/experimental/teacher_loop tests/workers/config/test_distillation_config_on_cpu.py`. The GPU acceptance commands above still require real checkpoints and hardware. Before proposing changes upstream, review the diff and rerun the tests in the intended environment.
