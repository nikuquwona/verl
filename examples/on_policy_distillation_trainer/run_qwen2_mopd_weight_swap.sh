#!/usr/bin/env bash
# One FSDP student and a dedicated pool of shared dense Qwen2 teachers.
set -euo pipefail

: "${STUDENT:?local student checkpoint}" "${ANCHOR:?common Qwen2 anchor}"
: "${TEACHER_A:?first teacher checkpoint}" "${TEACHER_B:?second teacher checkpoint}"
: "${CACHE_DIR:?absolute path to exported vLLM weights}"
: "${TRAIN_FILE:?text parquet with both routing keys}" "${VAL_FILE:?validation parquet}"

tp=${TEACHER_TP:-1}
python -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
    data.train_files="$TRAIN_FILE" data.val_files="$VAL_FILE" data.train_batch_size=4 \
    data.max_prompt_length=128 data.max_response_length=64 \
    actor_rollout_ref.model.path="$STUDENT" actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.n=1 actor_rollout_ref.rollout.max_model_len=256 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    distillation.enabled=True distillation.teacher_serving=on_demand \
    distillation.teacher_weight_swap.backend="${SWAP_BACKEND:-static_delta}" \
    distillation.teacher_weight_swap.anchor="$ANCHOR" distillation.teacher_weight_swap.cache_dir="$CACHE_DIR" \
    distillation.teacher_weight_swap.codec="${SWAP_CODEC:-auto}" \
    distillation.nnodes=1 distillation.n_gpus_per_node="${TEACHER_GPUS:-$tp}" \
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size="$tp" \
    distillation.teacher_models.teacher_model.inference.max_model_len=256 \
    +distillation.teacher_models.a.key="${KEY_A:-openai/gsm8k}" +distillation.teacher_models.a.model_path="$TEACHER_A" \
    '+distillation.teacher_models.a.inference=${distillation.teacher_models.teacher_model.inference}' \
    +distillation.teacher_models.b.key="${KEY_B:-lighteval/MATH}" +distillation.teacher_models.b.model_path="$TEACHER_B" \
    '+distillation.teacher_models.b.inference=${distillation.teacher_models.teacher_model.inference}' \
    distillation.distillation_loss.loss_mode=k1 distillation.distillation_loss.use_policy_gradient=True \
    distillation.distillation_loss.use_task_rewards=False \
    trainer.n_gpus_per_node="${STUDENT_GPUS:-1}" trainer.nnodes=1 trainer.total_training_steps=1 \
    trainer.resume_mode=disable trainer.val_before_train=False trainer.test_freq=-1 trainer.save_freq=-1 trainer.logger='[console]' \
    ray_kwargs.ray_init.runtime_env.py_executable=null "$@"
