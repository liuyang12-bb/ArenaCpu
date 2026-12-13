# Task 2.7 节点级 CPU 需求

CPU 基准为 measured，节点需求与容量比较为 derived，BERT/MoE 成本为 proxy，输入份额及容量为 assumption。 覆盖 2,000 轮全部 420 节点，即 840,000 节点·轮。核对卡数并保证每作业·节点·轮只出现一次。真实节点 CPU 容量和无法关联的 AP Plan 字段保留空值。

| 型号 / 节点卡数 | 节点数 |
| --- | --- |
| a10/2 | 160 |
| a100/4 | 80 |
| a40/2 | 160 |
| v100/16 | 20 |

| 模型 | 数据路径 | 单位 | CPU 秒/单位 | 每个 GPU 样本的有效单位 | 来源 |
| --- | --- | --- | --- | --- | --- |
| wide_resnet | full_size_imagenette_224_warm | images | 0.008115268 | 1 | measured_cpu_pipeline |
| bert | GPT_preprocessed_proxy | tokens | 0.000000154 | 1024 | proxy |
| moe | GPT_preprocessed_proxy | tokens | 0.000000154 | 1024 | proxy |

Wide-ResNet 的单个样本为一张图。所有 Wide-ResNet 作业共用 224×224 JPEG warm-cache 成本，采用 batch 256、PF2 的实测配置。Arena 全局 batch 到真实局部输入批次的映射未知。BERT 和 MoE 的合成批有 1,024 个位置，attention mask 全 1，因此用合成有效位置换算 token/s 后，使用 Task 2 GPT Preprocessed 成本代理。选择短窗测量的 1,024 长度采样点，与官方负载保持序列长度一致。Task 2.5 的长窗只有 512 长度，且观测到时窗和共置负载会影响吞吐。真实语料填充率和在线预处理成本缺失。[官方模型配置](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/crius_worker/jax/configs.py#L68-L201) · [合成批代码](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/jaxpr/preprocess.py#L123-L144)

**A 各节点独立读取**和 **B 节点内共享**均设参与节点等份供给，每个场景只计唯一的输入工作。同等读份额与单位成本意味着核心当量相同，本次没有为未知 Worker 或 Rank 复制引入额外 CPU 工作。**C 集中输入**将全部输入交给每作业所有参与节点中排序首位的节点，其他节点的输入份额为零。没有证据能把 GPU 数量转换为读取 Rank。网络传输及 Trainer CPU 不在模型内。

节点相加的是输入率乘以单位 CPU 成本。CPU 需求的单位为核当量，再除以 0.7、0.8 或 0.9，得到对应配额。GPU 侧使用 Arena 对已放置作业的原始 optimal 查询结果，即换卡开销折减前的训练稳态速率。它包括官方精确命中和原查询回退，表中分别标记。

| 作业模型 | 有需求映射的作业·轮 | 缺失映射的作业·轮 |
| --- | --- | --- |
| bert | 63186 | 0 |
| moe | 79805 | 0 |
| wide_resnet | 58603 | 0 |

| 官方 GPU 查询类别 | 作业·轮 |
| --- | --- |
| official_exact | 163105 |
| official_querier_fallback_or_infeasible | 38489 |

[节点 CSV（gzip）](../data/arena/node_round_cpu_demand.csv.gz) · [作业节点 CSV（gzip）](../data/arena/job_node_cpu_demand.csv.gz) · [作业成本映射](../data/arena/job_cpu_cost_mapping.csv) · [需求与拓扑图](../results/task2_7/figures/demand_distributions.png)
