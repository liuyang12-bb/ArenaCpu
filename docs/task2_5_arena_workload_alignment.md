# Task 2.5 Arena 数据语义与 AP 对齐

[长窗口验证](task2_5_long_window_validation.md) · [CPU 需求](task2_5_cpu_demand_analysis.md) · [内存映射](task2_5_memory_mapping.md) · [可行性决定](task2_5_feasibility_decision.md)

## 证据和版本

审计从 Task 2 提交 [`a5660cb`](https://github.com/liuyang12-bb/ArenaCpu/commit/a5660cbf2806dcff3cfc07cbb6950e5bb29001ed) 分出。分支起点干净，Task 1 文件与 `main` 一致，Task 2 的 329 个配置和 1,645 次原始记录均通过原校验。官方 Git 检出为 [`ae-eurosys` `87b09e9`](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a)，与 [EuroSys Artifact](https://zenodo.org/records/18870526) 的发布分支对应。未改动两阶段的原始数据和 Arena 源码。

文中 `measured` 标记本机测量数据，`derived` 标记可复算指标、结构或代码审查。官方 Alpa timing 使用具体来源标签。Arena profiler 模型输出为 `estimated`，从 96 像素代理负载跨场景推算的 CPU/RAM 情景为 `illustrative`。

## Wide-ResNet 的实际输入与数据来源（derived）

| 要点 | Arena 官方代码 | 与 Task 2 的关系 |
| --- | --- | --- |
| 输入尺寸 | [`jax/configs.py:13–65`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/configs.py#L13-L65) 对 500M、1B、2B、4B、6.8B 和 13B 均设 `image_size=224`，传给 [`jax/train.py:128–136`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/train.py#L128-L136)。 | Arena 的模型输入空间分辨率是 224×224 RGB。Task 2 的输出是 96×96，空间元素数相差约 5.44 倍。这项比值不能直接缩放 JPEG 解码或 CPU 时间。 |
| layout 和 dtype | [`WideResNetTrainer.train:373–411`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/trainer/wide_resnet_trainer.py#L373-L411) 构建 int32 全 1 的 NHWC `(B,224,224,3)` 和 int32 标签。Flax [`WideResNet.__call__`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/model/wide_resnet.py#L101-L138) 的卷积和归一化使用模型 `dtype`，上述模型配置为 float32。[`preprocess.py:109–120`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/preprocess.py#L109-L120) 是同形状的 profiler dummy 输入。 | Task 2 执行真 JPEG 解码并生成 float32 NCHW，还执行 resize、crop、flip 和 Normalize。 |
| 数据集、预处理和缓存 | [`DataLoader.__call__:67–107`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/loader/data_loader.py#L67-L107) 对 `none` 返回空。CIFAR-10、Torchvision、`NumpyLoader`、pin memory 和 worker 配置在注释中。[`train.py:36–39`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/train.py#L36-L39) 与 [`preprocess.py:48–53`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/preprocess.py#L48-L53) 默认 `none`。没有启用 JPEG 或真实图像预处理。 | 96×96 Imagenette 只可标记为 **representative JPEG pipeline**。Arena artifact 未公开一条可逐项对齐的实际 224×224 训练预处理路径。 |
| 迭代语义 | [`benchmark_training_executable:224–298`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/benchmark_parallel_utils.py#L224-L298) 设置 `use_dataset=False`，反复用传入的初始化批次，执行训练步并同步。启用 driver timing 也不会启用文件读取。 | 标量时间可以包含设备与运行时开销。它未测真实的 JPEG 生产吞吐、loader 等待或 CPU 排队。 |

## Batch 划分、放置和数据读权

- **Global batch。** `B` 是每个优化迭代的全局样本数。[`runtime_profiler.py:1890–1898`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1890-L1898) 强制 `B % M == 0`，其中 `M` 是 microbatch 数。每个 global microbatch 有 `B/M` 个样本。显式 DP 路径把 batch 维强制映射到第一个 mesh 维（[`wide_resnet_trainer.py:271–298`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/trainer/wide_resnet_trainer.py#L271-L298)）。均匀分片时每个逻辑 DP replica 负责 `B/D` 个样本位置/迭代、`B/(M×D)` 个样本位置/microbatch。估计路径也依 stage DP 取 `MICRO_BATCH_SIZE`（[`runtime_profiler.py:1158–1166`](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/runtime_profiler.py#L1158-L1166)）。对具体计划仍需查可整除性与实际输入分片。
- **AP 对 GPU 输入分片有影响。** Manual/Pipeshard 允许每 stage 选不同层区间、物理与逻辑 mesh、sharding hints；AutoStage 搜索这些组合。TP 可让多个 GPU 分享同一批样本的计算、PP 转发激活并可能需要把标签送到消费 loss 的阶段。DP replica 数或输入消费者位置改变，并不能推出 Host JPEG reader 数。不能把总 GPU 数、估计三元组里的 DP 或总 stage 数直接用作 loader 数。
- **每节点和每 Rank 的读取责任。** [运行文档](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/README.md#L245-L274) 在 head 启动训练入口，trainer 构建 dummy 批交给 Alpa；各节点使用 Ray worker 跑 GPU mesh。原路径没有每 Rank JPEG loader、`DistributedSampler`、读取 Rank–节点表或按节点分布的样本统计。因此没有证据确认“只有第一 stage 读文件”这样的规则。图像是前向输入，标签用于 loss，具体的 driver→mesh placement 与文件读取所有权属于不同问题。
- **每节点供给责任。** 只有已知每个节点的唯一输入份额 `f_h`、数据复制行为和读取工作，才能用 `Thr_GPU × f_h` 估算每节点的样本供给。全 DP 均匀放置且每个节点读取自己的份额时，才有 `f_h = local_DP / D`。集中读取时可能由单个输入节点承担全部供给。同一卡数可落到不同节点，也可有一个不同的 AP，因此不能按卡数平均推断每节点数据需求。
- **预取和共享。** 固定 dummy 批的重复传入、编译结果和用于搜索的 profiling 缓存都是可查到的机制。它们不提供 JPEG loader 的 prefetch、共享内存或跨进程数据重用证据。独立 Alpa 库虽有 [数据加载器实现](https://github.com/alpa-projects/alpa/blob/main/alpa/data_loader.py)，未在此 artifact 的 Wide-ResNet 执行链找到启用这些 loader 的调用。

## 性能、并行度和计划的边界（derived）

| 类别 | 核对结果 |
| --- | --- |
| A. Optimal scalar | 原 `database/prof_database.pkl` 为 9,417 B，SHA-256 `1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88`，Git blob `2d17b49e83d7425e7605142b372fb67d6ba3f845`。其 `optimal` 分区等于官方 Alpa opt 日志。仅存一个标量，没有计划身份。两份 Task 1 CSV 及检查 JSON 均重新从固定官方文件验证。 |
| B. Estimate with degrees | 附库的 `(PP,DP,MP)` 是均匀并行度标签，保留重复三元组与列表下标。它不给每 stage 层划分、逐 stage mesh、实际部署或读取 Rank。额外的 ground-truth 文件也只有三元组和秒数，属于独立 GPU timing 来源。 |
| C. 完整计划及可关联的 timing | [tuning database](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/tuning_database/README.md) 有 20 个 Wide-ResNet Cell 键、156 个候选条目，包含层区间、各 stage DP/TP 和 microbatch 数，以及一条选定 Cell 的 stage 数。候选文件没有 iteration time 或既有 timing 行的稳定 ID。以 `1B / B256 / 2×2 A40 / M16` 为例，选中 2-stage Cell 仍有八个候选。不能把其中一个候选绑定到同布局的 `optimal` 标量。经验证的完整计划与 timing 关联为 **0**。 |

按[官方合并脚本](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/prof_log/parse_raw_data.py)的 model/layout 键核对，39 份 optimal 原始分片和 33 份 estimate 原始分片分别覆盖合并库的全部 83 和 183 个 Wide-ResNet 布局项。另有 15 份 estimate 顶层快照（48 个布局项），逐项等于合并库中的子集。这些重复来源不增加计时行数。额外文件、文件哈希和候选元数据见 [结构化 GPU 证据](../data/arena/task2_5_gpu_inventory.json)。`inspect_dp` 是把全局 B 除以目标卡数后在**一张卡**上检查的 OOM 诊断。它的 key 中的目标布局不能被当作执行了多卡，不能拿 `global B / t` 当作全局吞吐。

## GPT 对齐结论

- [Arena 论文 §5](https://arxiv.org/html/2403.16125#S5) 有 GPT-3 规格、图表和 GPT-2.6B 使用 Wikipedia 的实验。已提交的主库、合并 estimate、ground truth、tuning 和运行配置审计未找到可匹配的 GPT timing 行。另核对 [Zenodo 发布 ZIP](https://zenodo.org/records/18870526)，官方 MD5 校验通过，主库、estimate、optimal 日志与 tuning 文件的哈希和 Git 一致，名称含 GPT 的业务文件为模型和 trainer 源码。论文图不能提供与 CSV 同等的行级布局、数据与批语义。BERT 延续自己的模型标识。
- 核查了 [Aceso EuroSys Artifact](https://github.com/MachineLearningSystem/24Eurosys-Aceso/blob/EuroSys24AE/README.md#functionality-check-with-small-scale-experiments-4-hours) 的 GPT-3 1.3B profile 和端到端样例，及 [MLPerf 历史 GPT-3 配置](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc) 的 C4/2048 配置。也检查了 [Megatron-LM 的 GPT 扩展图表](https://cs.stanford.edu/~deepakn/assets/papers/megatron-sc21.pdf)。它们可作独立外部参照，当前没有可验证行同时满足本阶段要求的 job/布局身份、512/1024 有效 token 口径及相容输入语义。没有将论文图提取值或外部 throughput 填入 Arena 表。
- 继续保留 WikiText-103、GPT-2 BPE 的 Online 与 Preprocessed CPU-only 测量，单位 tokens/s。现有 GPT 数据 **未完成端到端对齐**。没有与 Wide-ResNet GPU samples/s 混算。
