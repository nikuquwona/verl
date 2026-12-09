# RFC（讨论稿 v0.1）：Precomputed Delta-Based Teacher Hot-Switching for MOPD

**状态：** Design proposal / 尚未实施与性能验证
**目标仓库：** verl-project/verl
**基线：** upstream main @ `16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1`（2026-12-09）

## 1. Motivation

MOPD（Multi-Teacher On-Policy Distillation）中，多个领域 teacher 为 student rollout 的不同轨迹提供 logprobs 或 hidden states。Teacher 本身在蒸馏阶段是冻结的。

当前 VERL 的 MOPD 将 GPU pool 按 teacher 划分，每个 teacher 持有独立的推理实例。这在 teacher 数量大、各领域流量不均匀时，会造成 GPU 利用率与显存开销问题。

已有 teacher offload / shared-serving 方案尝试复用 GPU，但仍需在切换时加载整份目标权重。对 BF16 的 N 参数模型，即每次切换搬运约 2N bytes。即使权重已预加载到 CPU 内存、无需读盘，H2D/跨节点通信仍可能成为瓶颈。

**本 RFC 的关注点是降低 teacher 切换搬运的字节数，而不是再做一种 teacher offload 或 scheduler。**

MiniMax Forge V2.0 的 Delta-Based Expert Hot-Switching 提供了直接参考：同源领域专家的差异提前编码并压缩，切换时从分布式内存通过 RDMA 拉取 delta，在 accelerator 恢复目标模型。其报告中压缩后大小为完整 checkpoint 的 1%–10%，但这是 Forge 的实测结果，不能直接假设适用于 VERL 或任意 teacher checkpoint。

## 2. Key insight

普通 RL 权重同步的两份模型权重持续变化；MOPD 的 teacher 集合通常在当前蒸馏阶段已经确定、保持固定。

| | Dynamic RL delta sync | Static teacher delta hot-swap |
|---|---|---|
| Source / target | 相邻训练版本，持续变化 | 两个已确定的 teacher |
| Diff | 每次同步实时计算 | 可以在服务启动前离线计算 |
| Layout | Trainer 与 serving 不同 | 直接按目标 serving replica 布局预处理 |
| Optimizer | 可能要 snapshot / dirty tracking | 无需改 optimizer 或 trainer |
| Reuse | 每个 delta 通常只消费于某一版本切换 | 重复 A→B→A，可重复使用同一 patch |

已加载 teacher A，目标是切换到 B。若已知 A 与 B 的实际 serving 权重：

```text
        离线 / 初始化阶段                 在线切换阶段
Teacher A ─┐                               GPU: A
           ├─ 相同 serving layout ─→ Patch(A→B) ─→ 恢复 B
Teacher B ─┘          预计算并缓存           只传 patch
```

**核心不变量：** 对允许的 dtype/layout/model state，应用 patch 后的目标权重应与同一环境下正常全量加载 B 的权重逐 bit 一致。因此不引入额外的量化或数值近似，也不改 OPD loss、数据路由或教师选择语义。

同源并不保证高度稀疏。两个独立训练后的 teacher 与 RL 中相邻 step 的差异分布不同。因此第一步是用真实 checkpoint 确认压缩潜力，而不是预设 Forge 的收益一定能复现。

## 3. Scope and non-goals

### Phase 1 scope

- 同一 base 的全参数微调 teacher，冻结版本。
- 单机、vLLM、BF16、同架构和 tokenizer，固定 TP 拓扑及相同运行时权重布局。先 TP=1，再 TP=2。
- 一个 teacher replica 至多承载一个 active teacher；支持 A→B→A 的原地切换。
- 预计算 delta，缓存于本机 CPU memory / 磁盘缓存；首次加载及不适合 delta 的切换保留正常 dense load。
- 最初验证不依赖尚未合并的 shared-teacher PR；manager 集成待社区确定复用路径。

### Non-goals

- 修改 optimizer、student weight sync、训练算法或 teacher routing。
- 取代 teacher offload；也不要求重新设计 teacher scheduler。
- 第一版不实现 Mooncake/RDMA、多机调度、FP8/FP4、动态 EP、架构不同的 teacher、近似 delta 或 LoRA。
- 不追求 teacher 全部权重常驻 HBM，也不将单机 H2D 测试等同于跨机 RDMA 性能。

## 4. Proposed design

将 shared teacher pool 的切换逻辑拆成控制面与数据面：

```text
 Teacher scheduler
     │ select target teacher, drain ongoing requests
     ▼
 Teacher replica (active = A, version = hash_A)
     │
     ▼
 TeacherWeightSwitcher
     ├─ FullWeightLoader        (existing fallback)
     └─ StaticDeltaLoader
           ├─ DeltaStore        (CPU memory / local cache)
           └─ ApplyPatch        (live rank-local tensors)
     │
     ▼
 Verify all ranks + invalidate old prefix/KV cache
     │ commit active = B
     ▼
 Resume teacher scoring
```

### 4.1 Offline patch preparation

对每个兼容的 teacher 和目标 replica 的 TP rank，使用与正常 serving 加载相同的加载、布局转换及 dtype，得到该 rank 的实际权重表示。对 source 与 target 逐 tensor 比较其字节。

最小 PoC 实现以下对照：

- **Dense copy**：完整目标 tensor，作为同一缓存介质上的强 baseline 与 fallback。
- **Sparse overwrite（lossless）**：将两份 BF16 tensor 看作 uint16 bit pattern，提取变化位置及目标的原始 BF16 bytes。切换时在原 tensor 上覆盖，以精确恢复目标值。
- **XOR + lossless compression（候选）**：比较两份权重的原始 bits，编码 XOR stream，评估压缩率与解码开销；由测量结果决定是否在第一版实现 GPU 解码。

不采用低精度数值减法再加回的方案。即便量化后的权重看起来差异很小，数学加法的 rounding 也可能导致多次切换产生漂移。

无压缩的 int32 index + BF16 value 格式，其 payload 比例约为 3ρ（ρ 为发生 bitwise 变化的元素比例，忽略 meta）。当 ρ ≥ 1/3 时直接 dense copy 在字节数上已经更优。实际切换还需考虑 scatter、解码、staging 与 GPU 内存带宽，因此 fallback 阈值应由 benchmark 决定，不硬编码 1/3 作为性能阈值。

### 4.2 Layout and precision

首选在初始化阶段将 checkpoint 转换为确定的 rank-local serving layout，随后在同一布局中生成 patch。在线不需要从 Megatron/FSDP 坐标重新 reshard 到 vLLM。这也是静态 teacher 与动态 RL 的重要区别。

patch metadata 至少包含：

- source / target checkpoint identity、固定版本；
- tensor name、shape、stride、dtype，及必要的 layout fingerprint；
- backend/version、TP layout、rank；
- codec、payload length、完整性 checksum。

处理或显式拒绝 tied weights、overlapping storage、非标准 buffer 等情况。布局不完全兼容时走重新全量加载，不能盲目按 offset 覆盖。验证对象是 live model state（weights 与必要 buffers），不仅是传输消息 checksum。

**关于量化：** 第一版只做 BF16。未来量化版本应先得到完整的 serving code + scale 表示，再对其做 delta；不能假定 BF16 未变化意味着 FP8/FP4 code 或 scale 未变化。量化本身的精度损失与 delta 所增加的损失应分别定义。

### 4.3 Online switching protocol

1. 控制面选出目标 B，停止向当前 replica 派发 A 的新请求，等待在途评分完成。
2. 校验该 replica 所有 ranks 的当前 teacher version、patch 身份及 layout。
3. 从缓存读取对应的 patch，通过 PCIe H2D（未来可替换为 RDMA）传至各 GPU；按 bucket 解码 / 原地 apply，避免额外全 model GPU buffer。
4. 确保所有 rank 的更新完成；清理旧 teacher 的 prefix/KV cache 及其他依赖权重的缓存。
5. 只有在全 rank 成功后才切换 active teacher 标记，并重新开放 scoring。任何中途失败都使 replica 进入不可服务状态，必须全量恢复或重建，不能继续使用可能混有 A、B 的 tensor。

首次 cold load、source version 不匹配、teacher 变更、layout 变更、全部权重已从 HBM 释放时，走 dense load。静态 delta 依赖正在 GPU 上的正确 base，而不是仅凭 teacher ID 猜测 base。

### 4.4 Storage strategy

第一阶段只测试 2–3 个 teacher，允许 pairwise patch：

- K 个 teacher，最多 O(K²) pair；热切换一次只消费一份 patch。
- 简单直观、查询成本低，适合测量 A→B 的真实 delta 收益。

若有几十个 teacher，下一阶段考虑相对于固定 anchor teacher R 的可逆 XOR delta：

```text
D_A = bits(A) XOR bits(R)
D_B = bits(B) XOR bits(R)
bits(B) = bits(A) XOR D_A XOR D_B
```

可将相对 delta 缓存规模降到 O(K)，代价是每次切换可能读取 / apply 两份 patch。可以进一步对热门 teacher pair 缓存直接 patch。若使用 sparse overwrite 而不是 XOR，则必须另外保存撤销值或设计可逆 patch，不可直接做上述 XOR composition。

第一版保留磁盘上的 dense checkpoints 作为恢复源，不承诺同时删除所有 full checkpoint 或重复的 CPU cache。

### 4.5 Suggested API (illustrative)

最终接口需与 community 当前 shared fleet / reload 设计一致。建议将策略设计成可选项，默认保持原行为：

```yaml
distillation:
  enabled: true
  # 仅在兼容的 shared teacher execution mode 下启用
  teacher_weight_swap:
    backend: full     # full | static_delta
    codec: sparse_overwrite
    cache_dir: /path/to/teacher_cache
```

不要把 delta 强耦合到调度策略。现有 `delta_sharded` 的 bitwise diff / sparse encode / apply 语义可以作为参考或复用的小模块；其 trainer-side snapshot、rank-0 gather 与 NCCL broadcast 不适合直接移植到静态 teacher 的数据路径。

## 5. Integration with existing VERL work

| Work | 与此 RFC 的关系 |
|---|---|
| [#6051 Multi-Teacher OPD](https://github.com/verl-project/verl/pull/6051)，merged | 当前独立 teacher pool；需某种 shared execution 才能发挥权重切换价值。 |
| [#6974 delta_sharded](https://github.com/verl-project/verl/pull/6974)，merged | 动态 RL sparse diff；复用可用的编码概念，不引入其 snapshot/gather state machine。 |
| [#7307 shared GPU group](https://github.com/verl-project/verl/pull/7307)，open | 多实例 CPU offload / sleep-wake；对照 GPU 复用，不是预计算 delta。 |
| [#8610 on-demand teacher fleet](https://github.com/verl-project/verl/pull/8610)，open | 最直接的集成候选：预处理后的 rank-local mmap cache 与 `apply_shard_to_models` 是全量 copy；可将 swap data plane 插拔化。 |
| [#6705 shared teacher hidden-state RFC](https://github.com/verl-project/verl/issues/6705) / [#8827](https://github.com/verl-project/verl/pull/8827)，open | compatible teacher pool 分组与 reload，不改变其 teacher-signal 传输方式。 |
| [#7058 fused-node MOPD](https://github.com/verl-project/verl/pull/7058)，open | teacher/student 训练卡共享，解决的是资源复用。 |
| [#8694 LoRA teachers](https://github.com/verl-project/verl/pull/8694)，closed unmerged | 同 base 的 adapter route，适用于 LoRA teacher，不要求全参 teacher 差异可低秩表达。 |

备注：这些 open PR 未合并，不先把某一个大 PR 的实现作为唯一依赖。优先提出一个独立的静态 patch 原语及小规模验证，之后与维护者讨论如何复用已有 shared-teacher 生命周期。

## 6. Evaluation plan

先建立是否值得做的证据，再写复杂调度代码。

### Experiment A: checkpoint compressibility（无需 GPU）

- 从一个小型公开 base 出发，例如 Qwen2.5-0.5B 或 1.5B。挑选至少两份可核实确实从同一 checkpoint 初始化的全参 fine-tune teacher；如果没有合适公开 checkpoint，再做两条小规模独立微调训练，保存不同训练阶段。
- synthetic sparse perturbation 仅用于单元测试和速度上限，不能作为真实 teacher 稀疏率的主要证据。
- 分别测 A→B、B→C、C→A、base→teacher：
  - per-tensor / layer 的 bitwise changed ratio；
  - sparse overwrite、完整权重压缩、XOR 压缩后的 bytes；
  - delta 预处理耗时与总缓存占用。
- 若真实 checkpoint 接近不可压缩或实际性能无优势，先调整 codec / representation 或停止推进；不把同源当成充分条件。

### Experiment B: correctness & single-replica microbenchmark

- TP=1 BF16 小模型，基线为相同 GPU/缓存介质、相同 live layout 的 full H2D overwrite。另记录 checkpoint cold reload，但不混入基线。
- 多次循环 A→B→C→A，检查每个目标 tensor bytewise 相等；固定输入、batch 和执行设置，比较 teacher logprob 与 dense-loaded target。观察序列多次切换后是否有 drift。
- 检查 empty delta、dense fallback、错误 base version、错误 layout、切换中断后恢复。
- 分开记录 transport bytes、H2D、decode/apply、cache invalidation 与完整 switch p50/p95，额外记录 GPU / host memory。
- 比较小模型上 full copy 与 sparse overhead；必要时增加模型尺寸或限速但单独标注实验设置。

### Experiment C: multi-rank & MOPD integration

- TP=2 同一模型，确认每 rank patch 对应正确 local layout，所有 rank 一致提交 target version；后续再评估 PP/EP。
- 在固定 teacher routing、固定 fleet size、相同数据和请求序列下比较 dense swap 与 static delta swap。
- 指标：teacher switch 次数、切换耗时、评分吞吐、GPU idle time、student step time、teacher signal 正确性。要比较同 GPU 数，不能把资源复用的收益错误归因于 delta。
- 如果条件允许，最后比较真实小规模 MOPD run。第一阶段不承诺特定倍数加速。

## 7. Milestones / open questions

1. **M0（先讨论）**：是否同意将静态 delta 作为独立的 weight-switch data plane，而不是与 scheduler 一起重做？
2. **M1（CPU 实验）**：真实同源 teacher 的可压缩性是否足够？重点比较 sparse overwrite vs XOR compression vs dense compression。
3. **M2（GPU PoC）**：BF16 TP=1/2，同 layout 原地恢复、故障恢复与公平性能对比。
4. **M3（社区集成）**：优先讨论 #8610 等已有方案的复用边界，确定 config / lifecycle 接口，再提交最小 PR。
5. **Future**：量化 code+scale delta、anchor/热门 pair cache、分布式缓存 + RDMA、异步 prefetch、cost-aware scheduler。

### 我们需要先决定的两件事

- **第一阶段是否先把 sparse overwrite 当作 baseline，而把 XOR lossless 编码作为待测候选？** 我的建议是先测两类，不在数据出来前决定哪种格式是主方案。
- **我们是仅做独立 patch PoC，还是基于 #8610 的未合并分支完整迭代？** 我的建议是独立 PoC 优先，测试承载、格式与精度假设，再与 #8610 作者/maintainer 协调集成，避免重复实现 scheduler。

## References

- [MiniMax Forge V2.0 — Delta-Based Expert Hot-Switching](https://www.minimax.io/blog/forge-v2)
- [VERL delta weight sync design (pinned source)](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/docs/advance/delta_weight_sync.md)
- [VERL MOPD teacher manager (pinned source)](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/experimental/teacher_loop/teacher_model.py)
- [#7060 Delta-Sharded tracking issue](https://github.com/verl-project/verl/issues/7060)
- [#7676 FP8 delta fidelity (open)](https://github.com/verl-project/verl/pull/7676)
- [#8610 on-demand teacher fleet — PR and files](https://github.com/verl-project/verl/pull/8610/files)
- [#6705 Shared Teacher Pool RFC](https://github.com/verl-project/verl/issues/6705)

*讨论稿，不表示上游已接受 RFC，也不表示本文方案已运行或验证。*
