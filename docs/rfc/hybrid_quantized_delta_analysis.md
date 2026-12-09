# Hybrid Worker：量化后的 Delta Sync 可行性分析

**状态：** 源码调研，未实施、未运行 GPU benchmark。
**基线：** VERL upstream main @ 16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1（2026-12-09）。
**关联设计：** [MOPD 静态 Delta Hot-Switching RFC](mopd_static_delta_sync.md)。

## 1. 结论

用户的判断是对的：VERL Hybrid Worker 已具备 trainer-side rollout quantization，能在权重正式搬运前产生量化后的 checkpoint tensors。因此，不一定需要重新实现 quantizer，最自然的插入点是量化 export 之后、传输之前。

但生成的量化 export 并不等于推理 GPU 最终的 TP/EP、fused、kernel-packed 权重。并且普通 hybrid 训练通常释放旧 rollout 权重，delta 所依赖的正确 base 未必仍然存在。因此**可以做，不代表当前实现已支持，也不保证比 BF16 或量化后的 full sync 更快**。

## 2. 真实源码路径

```text
Training engine (FSDP / Megatron / VeOmni)
         │ HF weight export / gather / layout conversion
         ▼
Canonical HF tensors
         │ trainer-side rollout quantizer
         ▼
Quantized checkpoint tensors + scales
         │ CUDA IPC / SHM / bucketed transfer
         ▼
Rollout model loader  (checkpoint layout)
         │ TP/EP partition, fuse, repack, post-process
         ▼
Live inference weights (runtime layout)
```

### 2.1 Hybrid control flow

[ActorRolloutRefWorker 初始化](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/engine_workers.py#L758-L767) 调用 `dispatch_rollout_weight_quantizer()` 并将 quantizer 设置到 training engine。

[Hybrid weight sync](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/engine_workers.py#L873-L928) 的核心顺序是恢复 rollout weights → `get_per_tensor_param()` → `rollout.update_weights()` → offload training model → 恢复 KV cache。

[V1 trainer 的 hybrid checkpoint manager](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/trainer/ppo/v1/trainer_base.py#L363-L371) 将普通 hybrid 的 backend 配置为 `naive`，native `vllm_ipc` 是例外。这与 disaggregated `separate_async` 使用的 checkpoint-engine 数据路径并不相同。Hybrid 共用 GPU 资源，不意味着 training model 与 rollout model 共享同一块物理权重存储。

### 2.2 每个 training engine 如何产生量化权重

| Training engine | 真实导出逻辑 |
|---|---|
| FSDP | [导出](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/engine/fsdp/transformer_impl.py#L1026-L1040)：DTensor `full_tensor()` all-gather，并处理 MoE unfuse；[量化 wrapper](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/engine/fsdp/transformer_impl.py#L955-L967)：在原 export 生成器之外再量化。 |
| Megatron | [Megatron-Bridge HF export](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/engine/megatron/transformer_impl.py#L1086-L1103) 后调用 quantizer。 |
| VeOmni | [converter/export + quantizer](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/engine/veomni/transformer_impl.py#L724-L771)；DeepSeek-V4 mixed FP8/FP4 路径可直接传递已转换表示。 |

[Quantizer](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/qat/compressed_tensors.py#L131-L170) 生成 FP8 weight + scale、MXFP8 weight + E8M0 scale、MXFP4 packed weight + scale；[NVFP4 gate/up](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/qat/compressed_tensors.py#L291-L343) 还涉及共享 global scale。

**关键区分：** 上述 export 是 HF/checkpoint 语义的量化 tensor，不是任意 runtime accelerator memory offset。比较的对象必须对应同一表示及精度，包含必要的 scales / metadata。

### 2.3 搬运与 serving layout 转换

- [vLLM rollout update](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/vllm/vllm_rollout.py#L238-L272)：异步 RPC + bucketed IPC/SHM。
- [Bucketed transfer](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/vllm/utils/bucketed_weight_transfer.py#L119-L165)：将 tensor 的内容复制到传输 buffer，IPC 不意味着这一过程没有 device memory traffic。
- [vLLM start_reload](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/vllm/utils/vllm_utils.py#L333-L338)：回到 checkpoint layout；[load_weights](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/vllm/utils/vllm_utils.py#L470-L485) 接收并映射；[finish_reload](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/vllm/utils/vllm_utils.py#L419-L437) 重新 post-process、刷新派生状态。
- [SGLang quantized refit](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/sglang/patch/quant_refit_patch.py#L77-L122) 也需要 staging 与 runtime Layout 恢复。

因此 quantized checkpoint delta 若要直接写 runtime tensors，需要明确的 layout mapping 或同 runtime layout 的 patch，而不能简单复用 checkpoint offset。

## 3. 为什么现在的 delta backend 不直接支持它

源码中有明确保护：[compressed_tensors.py](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/qat/compressed_tensors.py#L534-L539) 拒绝 `delta_sharded` / `vllm_sparse_nccl` 与 quantized rollout 的组合，因为 steady-state delta export 绕过 trainer-side rollout quantizer。

- Full sync 路径：`get_per_tensor_param()` → quantizer。
- Sharded delta 路径：`get_per_tensor_param_delta_shard()` → 比较 BF16 local shard。

[SGLang adapter](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/sglang/sglang_rollout.py#L269-L282) 区分 hybrid 的 full named tensors 与 standalone delta flush；当前拒绝 quantized refit + delta flush。VERL [delta roadmap](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/docs/advance/delta_weight_sync.md#L220-L221) 已提出 quantize-then-diff，另有 [#7676](https://github.com/verl-project/verl/pull/7676) 探索 DeepSeek-V4 FP8 code/scale 保真，当前未合并。

## 4. Hybrid 的关键额外约束：旧权重保留

| Weight lifecycle | 对 delta 的影响 |
|---|---|
| vLLM sleep level 2（普通 full sync 默认） | 释放旧 weights 无保留副本，不能只将 patch 应用于空 buffer；必须 dense seed 或改变生命周期。 |
| vLLM sleep level 1 | 权重保存到 CPU / wake 时恢复，可继续 diff，但恢复旧 base 可能引入全量 H2D。 |
| 旧权重始终留在 HBM | 可原地 patch，节省恢复操作；需要额外 HBM，可能与 Hybrid 的训练/推理时分复用目标冲突。 |
| SGLang release weights + KV | 同样要确认旧 base 是否保留；部分 adapter 模式可保留 base，普通路径不能假定。 |

对应源码：[V1 sync trainer](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/trainer/ppo/v1/trainer_sync.py#L31-L42)、[vLLM sleep level](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/vllm/vllm_async_server.py#L1653-L1686)、[SGLang release](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/workers/rollout/sglang/sglang_rollout.py#L232-L247)。

在 disaggregated rollout pool 中，模型通常保持自己的权重，不需要用同一 GPU 做训练；Hybrid 虽容易获得量化 export，却不一定拥有更有利的旧 base 存储生命周期。

## 5. 三个插入点

| 方案 | 可行性与优势 | 额外成本 / 局限 |
|---|---|---|
| **A. Quantized export 后、bucket 前 diff** | 工程最容易；复用现有 quantizer，比较相同 names/shapes/dtypes 的 code + scale，与全量量化 refit 语义一致。 | 已经做了全量 gather、quantize；需 snapshot/diff，接收侧仍需正确处理稀疏加载、loader/repack 和旧 base。 |
| **B. Shard-local quantize-then-diff** | 把 diff 下推至原 trainer shard，有机会减少全量 gather 及后续传输。 | Block 跨 rank、shared scale collective、HF mapping、quantized export contract；需要专门做 quantizer parity 与分片布局设计。 |
| **C. Runtime-layout delta** | 直接面对最终 rank-local packed tensors，有机会避开 reload/repack。 | 需同 layout 旧 base；处理 alias/tied tensor、scales、buffers、派生状态、版本及 cache fencing；backend-specific。 |

对动态 Hybrid，我建议先仅实现 A 做微基准，不能从“产生了推理权重”直接推导 B/C 已经存在。

对 MOPD，我更倾向 C 的静态版本：初始化时一次性获得每个 teacher 的实际 serving layout，然后预计算可逆 delta。这样不需要每次 trainer 更新重新 gather、量化或 diff；GPU 当前正持有被替换的 teacher base。前提是模型/布局兼容并冻结。

## 6. 性能与验证重点

设 sparse patch 的 index 字节数为 $b_i$，更新值字节数为 $b_v$，变化元素比例为 $\rho$，忽略 metadata：

$$
\frac{B_{\mathrm{sparse}}}{B_{\mathrm{full}}}
= \frac{(b_i+b_v)\rho}{b_v}.
$$

对 BF16 的 int32 index + 2-byte value，单份 patch 的字节临界变化率是 $1/3$；对 FP8 的 int32 index + 1-byte code，是 $1/5$。FP4 若以 packed byte 为 patch 单位需要按 packed byte 统计，否则不能直接套用 FP8 的密度。这些只是 wire bytes break-even，不是 latency break-even，且 scale 需要单独计入。

量化可能提高 codes 不变比例；但共享 scale 的变化也可能使一个 block 中许多 codes 重编码。因此要同时测 code 与 scale 变化，而非仅看 BF16 sparsity。

动态 Hybrid 的公平对照应同模型、dtype、TP/EP 和 sleep 策略，并分别测量：

1. trainer export / gather / quantize 耗时；
2. snapshot、diff、encode + IPC/H2D 传输耗时及 bytes；
3. apply、reload/repack 耗时及峰值显存；
4. sleep/wake 旧 base 的恢复时间与整体 `update_weights` p50/p95；
5. 完整 runtime state 和固定输入 teacher/actor logprob 对正常全量更新的等价性。

VERL 文档的 [单节点 NVLink 0.6B 对照](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/docs/advance/delta_weight_sync.md#L165-L175) 中，动态 BF16 delta 为 0.59s，对 full NCCL 的 0.61s 接近无收益。这是 disaggregated 测试，不能作为 Hybrid 实测，只说明快链路 + 小模型中不能忽略 delta 自身的开销。

**结论：** Hybrid 已经提供量化 export 的基础能力，但动态量化 delta 仍需要匹配的消费者及旧 base 生命周期设计。MOPD 的静态 checkpoint 集合更适合首先验证预计算、最终 layout 中的无损 delta，动态 Hybrid 可作为独立后续方向。
