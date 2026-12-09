# RFC（讨论稿 v0.4）：Scalable Precomputed Delta-Based Teacher Hot-Switching for MOPD

**状态：** 本 fork 已将静态 delta 接入 VERL 的 MOPD 训练评分路径，支持可选的共享 vLLM teacher replica。CPU 回归已通过。真实模型、Ray/vLLM GPU 评分与训练性能待验证。
**实现分支：** [nikuquwona/verl · mopd-static-delta-sync](https://github.com/nikuquwona/verl/tree/mopd-static-delta-sync)
**基线：** upstream main @ `16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1`（2026-12-09）

## 1. Motivation

MOPD（Multi-Teacher On-Policy Distillation）中，多个领域 teacher 为 student rollout 的不同轨迹提供 logprobs 或 hidden states。Teacher 本身在蒸馏阶段是冻结的。

默认 resident 模式将 teacher GPU pool 按 teacher 划分，每个 teacher 持有独立的推理实例。这在 teacher 数量大、各领域流量不均匀时，会造成 GPU 利用率与显存开销问题。

已有 teacher offload / shared-serving 方案尝试复用 GPU，但仍需在切换时加载整份目标权重。对 BF16 的 $N$ 参数模型，每次全量切换搬运约 $2N$ bytes。即使权重已预加载到 CPU 内存、无需读盘，H2D/跨节点通信仍可能成为瓶颈。

**本 RFC 的关注点是降低 teacher 切换搬运的字节数，而不是再做一种 teacher offload 或 scheduler。**

### Related Work

- **Hugging Face TRL — dynamic RL delta sync.** [技术博客](https://huggingface.co/blog/delta-weight-sync)（2026-05-27）及 [TRL #5417](https://github.com/huggingface/trl/pull/5417)：在 optimizer step 前后比较 BF16 权重，将变化位置及最新值编码成 sparse safetensors，通过 HF Storage Bucket 发布给 vLLM；原始实现接收侧保留 CPU snapshot，重建完整 tensor 后加载。后续 [#5937](https://github.com/huggingface/trl/pull/5937) 尝试从 AdamW optimizer state 反推前一 step 权重并采用 vLLM 原生 sparse transfer，以减少 snapshot，但有限精度下不保证严格无损，并依赖单 optimizer step / sync 与周期性 full anchor。两个 PR 均已关闭、未合并（截至 2026-12-09），因此引用为公开实验与设计探索，不视为 TRL 已发布能力。
- **VERL — sharded dynamic delta sync.** 已于 2026-07-16 合并的 [#6974](https://github.com/verl-project/verl/pull/6974) 实现 `delta_sharded`：每个 trainer rank 维护本地 shard snapshot，按实际 BF16 bits 做 diff，将变化的 (index, value) 转换到 HF 坐标，稀疏 gather 到 rank 0，再通过 NCCL 发送给 SGLang。随后支持 vLLM 等路径。此方案证明动态 RL 中 snapshot/diff 与 sparse refit 可在 VERL 中解耦，但仍面向不断变化的 trainer→rollout 权重版本。
- **MiniMax Forge V2.0 — MOPD expert hot-switching.** [Checkpoint Service and MOPD Expert Hot-Switching](https://www.minimax.io/blog/forge-v2) 是本 RFC 的直接参考。其同源专家之间的权重差异提前编码压缩并存入分布式内存，切换时 RDMA 拉取 delta，在 accelerator 恢复权重。报告称 40+ 领域专家使用该设计，压缩后 delta 约为完整 checkpoint 的 1%–10%，3T 模型切换低于 10s。具体 codec、anchor/teacher-pair 存储策略未在报告披露，这些数字也不直接适用于 VERL 或任意 teacher checkpoint。

- **Model delta compression / serving prior art.** [ZipLLM / BitX (NSDI 2026), §4.2](https://arxiv.org/html/2505.06252v3) 对齐 base 与 fine-tune tensor，按 bit XOR，再用 Zstd 等无损 codec 压缩；即使大部分 word 有变化，仍可利用未变化的 bit。其 54.1% 是 3,048 个模型的组合存储去重与压缩结果，不是 teacher swap 传输或 GPU latency。[FM-Delta (NeurIPS 2024)](https://proceedings.nips.cc/paper_files/paper/2024/hash/7b75a7339dfb256ee4b4bec028a6890b-Abstract-Conference.html) 以整数映射和熵编码实现同源模型的无损 delta 存储。[DeltaZip (EuroSys 2025)](https://arxiv.org/abs/2312.05215) 则面向多全参微调模型 serving，通过剪枝、量化和 base/delta 分离计算实现有损压缩与服务复用。

- **ULPack — reference-conditioned lossless compression.** [ULPack v2（§3.2、Table 2）](https://arxiv.org/html/2610.14184v2) 在有序整数域编码 residual，并利用 reference weight 的 exponent 作为熵解码上下文。其三组 BF16 OLMo-2 1B RLVR 相邻训练 checkpoint 的 mean delta/payload 为 4.46%，FM-Delta 为 6.36%，XOR+Zstd-19 为 8.51%（不计 anchor）。这不是跨领域冻结 teacher 的测量。与独立可解码的 XOR mask 不同，ULPack 原方案解码 $R$-relative patch 依赖 $R$ 的 exponent；只有当前 teacher $A$ 在显存时，不能直接解码目标 patch 而不重建或额外保存 reference 上下文。因此本 RFC 先保留可组合的 XOR 数据面，再以实际切换延迟和字节数评估其他 codec。

**本 RFC 的目标：** 将已有的静态模型 delta 与 VERL 动态权重传输思想应用于 MOPD，提供可寻址、跨 replica 复用、存储随 teacher 数量线性增长的 delta 数据面。Anchor-relative / XOR 压缩本身并非新发明；关注的是固定 serving layout 中的无损原地 teacher 切换、版本与故障语义，以及在 VERL 的实际 switch latency/throughput 收益。无需实时计算训练权重差，也不要求每个 teacher 独占推理实例。

## 2. Key insight

普通 RL 权重同步的两份模型权重持续变化；MOPD 的 teacher 集合通常在当前蒸馏阶段已经确定、保持固定。

| | Dynamic RL delta sync | Static teacher delta hot-swap |
|---|---|---|
| Source / target | 相邻训练版本，持续变化 | 两个已确定的 teacher |
| Diff | 每次同步实时计算 | 可以在服务启动前离线计算 |
| Layout | Trainer 与 serving 不同 | 直接按目标 serving replica 布局预处理 |
| Optimizer | 可能要 snapshot / dirty tracking | 无需改 optimizer 或 trainer |
| Reuse | 每个 delta 通常只消费于某一版本切换 | 重复 A→B→A，可重复使用同一 patch |

设有 $K$ 个同源、兼容的 teacher（$T_1,\ldots,T_K$），以共同 base checkpoint 或固定 reference teacher $R$ 为 anchor。每个 teacher 只计算一份相对 anchor 的可逆 delta，不为每种有向切换单独存储。

先回顾一次 A→B 切换的直观模型（这里的 pair patch 是逻辑上的差分，可由 anchor delta 组合得到）：

```text
        离线 / 初始化阶段                 在线切换阶段
Teacher A ─┐                               GPU: A
           ├─ 相同 serving layout ─→ Patch(A→B) ─→ 恢复 B
Teacher B ─┘          预计算并缓存           只传 patch
```

扩展到多个 teacher / replica，共享不可变 delta storage：

```text
                     Offline / initialization
                          Anchor R
                  ┌──────────┼──────────┐
                D₁          D₂         … Dₖ
                  └──────────┼──────────┘
                    shared DeltaStore
                     /      |       \
                Replica 0 Replica 1 Replica n
                  T₁→T₄    T₂→T₈    Tₖ→T₃
                    each requests only needed deltas
```

![Figure 1: Scalable teacher hot-switching](assets/mopd-delta-architecture.svg)

*Figure 1. 离线只为每个 teacher 生成一份相对 anchor 的 delta，各 replica 根据自己的 active teacher 版本拉取对应的 rank-local shard。*

A→B 是任意一次切换的局部表示，不是系统只能管理两个 teacher。该设计不依赖全局固定切换序列，也不为每个 replica 复制全部 teacher 缓存。

**核心不变量：** 对允许的 dtype/layout/model state，应用 patch 后的目标权重应与同一环境下正常全量加载 B 的权重逐 bit 一致。因此不引入额外的量化或数值近似，也不改 OPD loss、数据路由或教师选择语义。

同源并不保证高度稀疏。两个独立训练后的 teacher 与 RL 中相邻 step 的差异分布不同。因此第一步是用真实 checkpoint 确认压缩潜力，而不是预设 Forge 的收益一定能复现。

## 3. Scope and non-goals

### Phase 1 scope

- 同一 base 的全参数微调 teacher，冻结版本。
- 单机、vLLM、BF16、同架构和 tokenizer，固定 TP 拓扑及相同运行时权重布局。先 TP=1，再 TP=2。
- 支持任意数量 K 的兼容 teacher，由一个或多个 shared replicas 分担评分；每个 replica 保持独立 active teacher / version，可在任意 teacher 之间原地切换。
- 核心架构限制 $O(K)$ 个 anchor-relative delta，加一个共享 anchor；不存储 $O(K^2)$ 全部 pairwise patches。首版缓存于本机共享 CPU/mmap，不要求所有 teacher 数据同时驻留内存。
- 首次加载及同一兼容组内不适合 delta 的切换保留正常 dense load；不同兼容组由匹配的 replica/pool 服务，必要时重建 engine，不假设架构不同的 teacher 可原地 full overwrite。
- 本 fork 通过 MultiTeacherModelManager 复用现有 teacher pool、路由和评分调用，上游 shared-teacher PR 保持独立。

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
           ├─ TeacherRegistry   (group, anchor, teacher version)
           ├─ DeltaStore        (shared rank-local shards)
           ├─ SwitchPlanner     (compose two deltas / dense fallback)
           └─ ApplyPatch        (live rank-local tensors)
     │
     ▼
 Verify all ranks + invalidate old prefix/KV cache
     │ commit active = B
     ▼
 Resume teacher scoring
```

![Figure 2: Teacher weight-switch lifecycle](assets/mopd-delta-switch-lifecycle.svg)

*Figure 2. 控制面选择 teacher；数据面可选择 anchor delta、热门 pair cache 或 dense fallback。只有所有 rank 完成恢复并清理旧缓存后，才发布目标 teacher 版本。*

### 4.1 Offline patch preparation

将 teacher 按架构、dtype、运行时权重布局、TP topology 等兼容条件分组。每组选择一个固定 anchor R（优先可信的共同 base checkpoint，也可选组内 teacher）。对每个 teacher Tᵢ 和 TP rank，使用与正常 serving 加载相同的加载及布局转换，得到实际 rank-local 权重表示。

定义每个 teacher 的可逆差分（$\oplus$ 为对实际 serving 权重 bit pattern 的逐位 XOR）：

$$
D_i = \mathrm{bits}(W_i) \oplus \mathrm{bits}(W_R), \qquad i \in \{1,\ldots,K\}.
$$

逐 tensor 处理，固定 layout 中的 XOR 精确可逆。在运行时，GPU 已持有 $W_A$，目标 $W_B$ 满足：

$$
\begin{aligned}
\widehat{W}_B^{\mathrm{bits}}
 &= \mathrm{bits}(W_A) \oplus D_A \oplus D_B \\
 &= \mathrm{bits}(W_A)
    \oplus \mathrm{bits}(W_A)
    \oplus \mathrm{bits}(W_R)
    \oplus \mathrm{bits}(W_B)
    \oplus \mathrm{bits}(W_R) \\
 &= \mathrm{bits}(W_B).
\end{aligned}
$$

不需要先把完整 anchor 载入 GPU。可以先合并两个 delta 再 apply，也可以依次 apply，但必须在完整成功后才允许推理请求进入。

**Codec 仍是待测变量。** 最小 PoC 实现 / 测量以下对照：

- **Dense copy**：完整目标 tensor，作为同介质、同布局 baseline 与 fallback。
- **Sparse XOR（可逆、lossless）**：非零 XOR word 的 index + 原始 XOR bits，支持 anchor composition；BF16 可用 16-bit word，以 uint16 bit pattern 表示。
- **Compressed XOR stream（可逆、lossless）**：对 XOR stream 评估按块与通用无损压缩格式。可在 GPU 解码，具体 codec 由真实 checkpoint 的压缩率与 apply latency 决定。
- **Direct sparse overwrite（lossless）**：对 A→B 存变化位置及 B 的绝对值，用作单次切换的对照或热门 pair 加速缓存；它本身不可逆，不作为 $O(K)$ canonical store 的唯一形式。

不采用低精度数值减法再加回。数值 rounding 会使重复切换可能产生漂移。

令 $\rho$ 为 BF16 tensor 中非零 XOR word 所占比例，$N$ 为 tensor 元素数。无压缩 int32 index + 2-byte XOR word 的 sparse payload（忽略 metadata）与 dense payload 的比值为：

$$
\frac{B_{\mathrm{sparse}}}{B_{\mathrm{dense}}}
= \frac{(4+2)\rho N}{2N}
= 3\rho.
$$

单份 delta 在 $\rho \ge \frac{1}{3}$ 时已无字节数优势。设 $\mathcal{E}$ 为实际的无损编码，anchor 方案的一次切换需要的 payload 约为：

$$
B_{A\rightarrow B}
\approx |\mathcal{E}(D_A)| + |\mathcal{E}(D_B)|,
$$

其中 $|\cdot|$ 表示编码后的字节数（不计协议元数据与缓存命中）。不能用单份 delta 的压缩率直接推断 switch speedup。实际 fallback 选择还需要计入两份读取、解码、scatter、staging 与 GPU memory bandwidth，由 benchmark 驱动。

### 4.2 Layout and precision

首选在初始化阶段将 checkpoint 转换为确定的 rank-local serving layout，随后在同一布局中生成 patch。在线不需要从 Megatron/FSDP 坐标重新 reshard 到 vLLM。这也是静态 teacher 与动态 RL 的重要区别。

patch metadata 至少包含：

- anchor 与 teacher checkpoint identity、固定版本；switch plan 明确 source/target 版本及两份 delta 的 checksum；
- tensor name、shape、stride、dtype，及必要的 layout fingerprint；
- backend/version、TP layout、rank；
- codec、payload length、完整性 checksum。

处理或显式拒绝 tied weights、overlapping storage、非标准 buffer 等情况。布局不完全兼容时走重新全量加载，不能盲目按 offset 覆盖。验证对象是 live model state（weights 与必要 buffers），不仅是传输消息 checksum。

**关于量化：** 第一版只做 BF16。未来量化版本应先得到完整的 serving code + scale 表示，再对其做 delta；不能假定 BF16 未变化意味着 FP8/FP4 code 或 scale 未变化。量化本身的精度损失与 delta 所增加的损失应分别定义。VERL Hybrid Worker 已有 trainer-side quantizer，但其导出的 checkpoint layout 与 inference runtime packed layout 仍不同；详见独立的[源码分析](hybrid_quantized_delta_analysis.md)。静态 MOPD 可以在初始化阶段一次性生成精确的 rank-local serving representation，而不必改变动态 RL export 热路径。

### 4.3 Online switching protocol

1. 控制面选出目标 B，停止向当前 replica 派发 A 的新请求，等待在途评分完成。
2. 校验该 replica 所有 ranks 的当前 teacher version、compatibility group、anchor 与 layout。若目标与当前相同则跳过切换。
3. 规划 A→B 路径：默认读取 D_A 和 D_B 的 rank-local shard，按 bucket 通过 PCIe H2D 传输并可逆 apply；若存在有效 direct pair cache，可以用一份 patch；如果总开销预计超过 full copy，走 dense fallback。传输与解码可流水，避免全量 GPU staging buffer。未来 DeltaStore 可从分布式 DRAM 通过 RDMA 提供 shard。
4. 确保所有 rank 的更新完成；清理旧 teacher 的 prefix/KV cache 及其他依赖权重的缓存。
5. 只有在全 rank 成功后才切换 active teacher 标记，并重新开放 scoring。任何中途失败都使 replica 进入不可服务状态，必须全量恢复或重建，不能继续使用可能混有 A、B 的 tensor。

首次 cold load、source version 不匹配、目标 checkpoint 更新且 patch 缓存失效、layout 变更、全部权重已从 HBM 释放时，走兼容的 dense load 或重建。静态 delta 依赖正在 GPU 上的正确 base，而不是仅凭 teacher ID 猜测 base。

### 4.4 Storage strategy

多 teacher 才是目标使用场景，因此从第一版 registry / store contract 就避免 quadratic pair explosion。

| Storage scheme | $K$ 个 teacher 的 canonical cache | 单次 A→B | 适用场景 |
|---|---|---|---|
| Full checkpoints | K 份 full weights | 1 份 full weights | baseline / fallback |
| All pairwise patches | $K(K-1)$ 份有向 patch（可逆也有 $K(K-1)/2$ pair） | 1 份 patch | 仅小规模 oracle 对照，不作为架构 |
| **Shared anchor + reversible deltas** | 1 份 anchor + $K$ 份 delta（$O(K)$） | 最多 2 份 delta | 默认架构 |
| Anchor + bounded direct-pair cache | $O(K)$ + 固定字节预算 | 热门 pair 1 份 patch | 后续优化 |

例如 $K=40$ 个 teacher 的有向 all-pair 方案可能需要 $40\times39=1560$ 份 patch，而 anchor-relative 仅需最多 $40$ 份。忽略 metadata 与有界热门 pair cache，canonical store 的实际字节数为：

$$
B_{\mathrm{store}}
= B_R + \sum_{i=1}^{K}|\mathcal{E}(D_i)|,
$$

其中 $B_R$ 是共享 anchor 大小。$O(K)$ 是 delta 数量的复杂度；若差异不可压缩，实际字节数仍可能接近 $K$ 份完整模型。不能以此替代真实容量测量。

DeltaStore 以 `(compatibility_group, anchor_version, teacher_version, rank, layout)` 寻址，共享缓存同一份 immutable patch，而非每 replica 复制一套 teacher 数据。第一版为 node-local CPU/mmap；长期设计允许按 rank shard 分布式存放、在本地有界缓存热门数据，并预取下一个 teacher 的 shard。新增或更新 teacher 时只生成该 teacher 的 anchor-relative delta，旧版本因 manifest 变更失效，不重新计算所有 pair。

热切换可按压缩后大小与测得的解码成本，在两份 anchor delta、已缓存直接 pair delta、全量加载之间选择。可逆使用 XOR；若选择 sparse overwrite 必须附带恢复 anchor 的原始值或采用其他可逆表达。全量 checkpoints 仍保留在持久存储用于 cold load / fallback；没有要求 K 份 full weights 也常驻 CPU。

### 4.5 本 fork 的训练配置

训练入口使用以下 Hydra 配置；默认值为 `teacher_serving: resident`。同一共享调度路径可以选择 full 或 static_delta。

```yaml
distillation:
  enabled: true
  teacher_serving: on_demand
  teacher_weight_swap:
    backend: full     # full | static_delta
    codec: auto      # auto | nvcomp-lz4 | nvcomp-zstd | nvcomp-ans
    verify_on_switch: true  # 固定 token 验收开启；性能对照两边均设 false
    anchor: /path/to/shared_base
    cache_dir: /path/to/teacher_cache
```

不要把 delta 强耦合到调度策略。现有 `delta_sharded` 的 bitwise diff / sparse encode / apply 语义可以作为参考或复用的小模块；其 trainer-side snapshot、rank-0 gather 与 NCCL broadcast 不适合直接移植到静态 teacher 的数据路径。

### 4.6 协议示意

三个核心抽象保持独立：`DeltaStore` 持久化不可变 anchor delta；`Codec` 负责无损编码/解码与实际传输字节预算；`WeightSwitcher` 只管理 live tensors 和 active 版本，不负责调度。

```python
# Offline: per compatible serving layout / rank
store = DeltaStore(anchor, layout)
for teacher in teachers:
    for tensor in teacher:
        delta = bits(tensor) ^ bits(anchor[tensor.name])
        store.put(teacher.version, tensor.name, encode(delta))
```

```python
# Online: per replica / rank (raw bits, not floating-point arithmetic)
def restore(replica, target):
    source = replica.active_teacher
    if source == target:
        return
    replica.fence()
    if source is None or transfer_bytes(source, target) >= full_bytes:
        load_full(target)
    else:
        for tensor in replica.weights:
            live = bits(tensor)       # view of live storage
            live ^= get_delta(source, tensor)
            live ^= get_delta(target, tensor)
```

`transfer_bytes` 指实际数据路径字节数而非压缩文件大小：如果在 CPU 解压，需计入展开、转 sparse 等之后真正 H2D 的数据；如果在 GPU 解压，则可以传 compressed buffer。先以简单可测的路径实现，再用实测决定 codec 与 fallback 策略。

```python
# Controller: serialize switches, keep requests fenced until commit
plans = prepare_all_ranks(target)
drain_requests()
try:
    restore_all_ranks(plans)
    wait_all_ranks()
    invalidate_kv_cache()
    commit_teacher_version(target)
except Exception:
    fence_all_ranks()
    recover_full(target)  # restore and verify all ranks before any resume
```

这里描述 serving 控制面的调用顺序。下方 Implementation progress 链接到已提交的 rank-local 数据面。控制面需要保证 source / target 版本、layout/anchor identity 与 checksum 一致；未就绪的 replica 不发布新版本。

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

- 从一个小型公开 base 出发，例如 Qwen2.5-0.5B 或 1.5B。挑选至少三份、最好 4–8 份可核实同源的全参 fine-tune teacher；如果没有合适公开 checkpoint，再做多条小规模独立微调训练，保存不同阶段。
- synthetic sparse perturbation 仅用于单元测试、规模扩展（例如模拟 K=16/40）和速度上限，不作为真实 teacher 稀疏率的主要证据。
- 对每个 teacher 测 anchor-relative delta，并抽样 pairwise switch 作为对照：
  - per-tensor / layer 的 XOR nonzero-word ratio 及 bit-level Hamming distance；
  - sparse XOR、XOR+Zstd（BitX baseline）、full+Zstd；直接 pair XOR+Zstd 和 sparse overwrite 作为对照。区分 disk/cache bytes、H2D bytes 与解码成本；
  - 逐 teacher 新增的预处理耗时及增量缓存占用；
  - 实际 A→B 读两份 compressed delta 的总 bytes（与直接 pair 与 full 对照）；
  - K=2/4/8/16/40 时 registry / metadata、缓存字节与冷/热切换压力。证明实现没有构建 K² pair 表。
- 若真实 checkpoint 接近不可压缩或实际性能无优势，先调整 codec / representation 或停止推进；不把同源当成充分条件。

### Experiment B: correctness & replica microbenchmark

- TP=1 BF16 小模型，基线为相同 GPU/缓存介质、相同 live layout 的 full H2D overwrite。另记录 checkpoint cold reload，但不混入基线。
- 随机生成多 teacher 切换序列（包括例如 A→C→B→D→A、重复同 teacher、冷 teacher、跨 replica 并发），检查每个目标 tensor bytewise 相等；固定输入、batch 和执行设置比较 teacher logprob 与 dense-loaded target。多轮随机切换验证无 drift。
- 加入 teacher 或更新其版本时只重算该 teacher 的 delta；已有 teacher 与其他 replica 的缓存不受影响。
- 检查 empty delta、dense fallback、错误 base version、错误 layout、切换中断后恢复。
- 分开记录 transport bytes、H2D、decode/apply、cache invalidation 与完整 switch p50/p95，额外记录 GPU / host memory。
- 比较小模型上 full copy 与 sparse overhead；必要时增加模型尺寸或限速但单独标注实验设置。

### Experiment C: multi-rank & MOPD integration

- TP=2 同一模型，确认每 rank patch 对应正确 local layout，所有 rank 一致提交 target version；后续再评估 PP/EP。
- 在固定 teacher routing、固定 fleet size、相同数据和请求序列下比较 dense swap 与 static delta swap；teacher count K 应显著大于 active replica 数量，测试均匀与 skewed 路由（例如 K=8/16/40 的逻辑规模，真实小模型数量按资源决定），分别衡量缓存冷启动和稳定运行。
- 指标：teacher switch 次数、切换耗时、评分吞吐、GPU idle time、student step time、teacher signal 正确性。要比较同 GPU 数，不能把资源复用的收益错误归因于 delta。
- 如果条件允许，最后比较真实小规模 MOPD run。第一阶段不承诺特定倍数加速。

## 7. Milestones / open questions

1. **M0（已确认）**：静态 delta 作为独立的 weight-switch data plane；采用 anchor-relative 可逆表示，先独立 PoC，不依赖 #8610。
2. **M1（CPU 实验）**：真实多 teacher 的 anchor-relative 可压缩性、双 delta 的切换字节成本与 K 线性扩展，比较 sparse XOR / XOR compression / dense compression。
3. **M2（GPU PoC）**：BF16 TP=1/2、任意 teacher 切换、独立 replica version、原地恢复与故障恢复，做公平性能对比。
4. **M3（社区集成）**：优先讨论 #8610 等已有方案的复用边界，确定共享 registry/store 与 config/lifecycle 接口。上游讨论另行决定。
5. **Future**：有界热门 pair cache、量化 code+scale delta、分布式缓存 + RDMA、异步 prefetch、cost-aware scheduler。

### 已确认的设计决策（2026-12-09）

- **Canonical store：anchor-relative 可逆 delta。** 支持大量 teacher 是起始设计约束，而非后续功能。实际 codec 通过真实 checkpoint 与微基准决定，direct pair patch 仅作为对照或有界优化。
- **独立 patch PoC：不依赖 #8610。** 先将核心 representation、codec、registry、version 校验与任意 teacher 切换做得简单、可独立测试。本 fork 将已经独立验证的数据面接入训练时的 teacher scorer 和 vLLM server。每个共享 replica 在请求边界处理切换；#8610 的训练轮次调度和全量 mmap 搬运可作为后续对接点。
- **阶段顺序：** CPU bit-exact reference → 少量真实同源 checkpoint 的压缩实验 → TP=1/2 GPU PoC → 社区集成。避免把 synthetic sparsity 测试或 CPU timings 宣称为模型或 GPU 性能结果。

## Implementation progress

- **实际训练调用链。** `main_ppo` 的 [trainer](../../verl/trainer/ppo/v1/trainer_base.py) 初始化 [MultiTeacherModelManager](../../verl/experimental/teacher_loop/teacher_model.py)。on-demand 模式把已配置的 teacher key 映射到同一个 router，共享 replica 数等于 teacher pool GPU 数除以 TP。每个样本继续由 [teacher scorer](../../verl/experimental/teacher_loop/teacher_manager.py) 提供 prompt logprobs。训练 loss 和 student 权重同步沿用原路径。
- **切换边界。** [SharedTeacherServer.generate](../../verl/workers/rollout/vllm/teacher_server.py) 允许同版本请求并发。新版本等待旧评分完成，暂停接单，经 collective RPC 让[各 TP rank](../../verl/experimental/teacher_weights/vllm.py)恢复权重。所有 rank 返回成功、KV 清理成功并 commit 后才放行新请求。rank 报告局部失败时，对所有 rank 作废当前版本，从独立的 packed full 快照恢复；collective 通信结果不确定或全量恢复失败时，replica 拒绝继续评分，需要重建。
- **生成可用缓存。** [export_vllm.py](../../examples/mopd_static_delta_sync/export_vllm.py) 让原生 vLLM loader 分别加载 anchor 和每个冻结 checkpoint，再从每个真实 TP rank 导出 packed live tensors。训练时按输入内容标识选择版本，校验引擎版本、设备架构、TP/rank、张量名、shape 和 dtype。默认额外回读 live 权重校验 bits；性能实验在 full 与 static_delta 两边都关闭这项回读。磁盘预算包含每个 teacher 的独立全量快照。
- **可执行的数据面。** [WeightSwitcher](../../verl/experimental/teacher_weights/switcher.py) 管理版本、fence 和独立 full loader，[FileDeltaStore](../../verl/experimental/teacher_weights/file_store.py) 保存不可变的 rank-local anchor 和每个版本的 patch。[TorchRuntime](../../verl/experimental/teacher_weights/torch_runtime.py) 在现有张量上按位更新。调度器和在线请求生命周期仍由 serving engine 负责。
- **Codec 与传输。** CPU 解压、sparse index/value 和可选 [nvCOMP adapter](../../verl/experimental/teacher_weights/nvcomp_codec.py) 各自计算实际传入设备的字节数。GPU adapter 面向 LZ4、Zstd、ANS，传送独立 native frame，在同一 Torch stream 分块解压，按解码长度缓存配置。真实 GPU 上需要逐个验证。
- **已验证。** 54 项 CPU 测试通过。回归覆盖 resident 配置与路由、共享 replica 的实际 manager/client/server 方法、两个模拟 rank、混合并发评分、全量恢复、KV 拒绝和通信异常。Torch 使用 CPU 张量，Ray 远程句柄和 vLLM engine 使用替身。CUDA/nvCOMP 测试因缺少 GPU 跳过。原 NumPy 基准再次完成 1,200 次切换。临时 safetensors 与两个 CPU rank 跑通同一验证入口。随机初始化的微型 tied GPT-2 在固定 token 序列上，切换后的选定 logprob 与独立全量加载 B 的最大绝对差为 0。
- **资源交接。** [实验命令和环境要求](../../examples/mopd_static_delta_sync/README.md#reproduce-the-experiments) 覆盖 CPU 可压缩性、TP1 bitwise/logprob、相同主存介质的 full / compressed full / sparse XOR / compressed XOR 对照，以及 TP2 rank-local 校验。[训练 recipe 与验收命令](../../examples/on_policy_distillation_trainer/README.md#shared-qwen2-teachers-with-static-delta-weights) 包含离线导出、固定 token 的 resident/full/static_delta 评分对照和单步训练。最少需要一份 base、两份同源 Qwen2 全参 teacher、两个路由 key 的文本数据。单独验证 teacher 评分需要 TP1 一卡或 TP2 两卡；训练再加一张 student 卡。真实模型收益待测量。

## References

- [ZipLLM / BitX, NSDI 2026, §4.2](https://arxiv.org/html/2505.06252v3) · [implementation](https://github.com/ds2-lab/ZipLLM)
- [FM-Delta, NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/7b75a7339dfb256ee4b4bec028a6890b-Abstract-Conference.html)
- [DeltaZip, EuroSys 2025](https://arxiv.org/abs/2312.05215)
- [ULPack v2 — Reference-Conditioned Lossless Compression of Checkpoint Trajectories](https://arxiv.org/html/2610.14184v2)
- [MiniMax Forge V2.0 — Delta-Based Expert Hot-Switching](https://www.minimax.io/blog/forge-v2)
- [Hugging Face: Shipping a Trillion Parameters With a Hub Bucket — Delta Weight Sync in TRL](https://huggingface.co/blog/delta-weight-sync)
- [TRL #5417 — initial Xet buckets experiment](https://github.com/huggingface/trl/pull/5417)
- [TRL #5937 — follow-up AdamW inversion / native sparse transfer experiment](https://github.com/huggingface/trl/pull/5937)
- [VERL #6974 — merged sharded delta weight sync](https://github.com/verl-project/verl/pull/6974)
- [VERL delta weight sync design (pinned source)](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/docs/advance/delta_weight_sync.md)
- [VERL MOPD teacher manager (pinned source)](https://github.com/verl-project/verl/blob/16b9826e7b43bb1fad86ab958ff0d1ee1c387ee1/verl/experimental/teacher_loop/teacher_model.py)
- [#7060 Delta-Sharded tracking issue](https://github.com/verl-project/verl/issues/7060)
- [#7676 FP8 delta fidelity (open)](https://github.com/verl-project/verl/pull/7676)
- [#8610 on-demand teacher fleet — PR and files](https://github.com/verl-project/verl/pull/8610/files)
- [#6705 Shared Teacher Pool RFC](https://github.com/verl-project/verl/issues/6705)

*Fork 实现已接入 MOPD 评分，真实 teacher 与 GPU 实验待运行。*
