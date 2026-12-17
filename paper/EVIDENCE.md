# 实验数据来源与补充证据

[论文资料首页](README.md) · [调度方法](METHOD.md) · [完整实验报告](../docs/task4_24_report.md)

## 一、哪些量来自观测，哪些量由模拟给定

| 对象 | 论文中的使用方式 | 可核对的材料 |
|---|---|---|
| GPU 性能 | Arena EuroSys 2026 分支的布局标量，主实验允许布局回退。AP 相对吞吐由同一布局内候选估计比换算 | [Arena 提交](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) · [GPU 表](../results/task3_3/oracle/gpu_rates.json) · [计划候选](../results/task4_8/catalog/strict_candidates.csv) · [覆盖率](../results/task4_8/catalog/coverage.csv) |
| 主机响应 | 从 Synergy 性能表抽取 CPU、缓存和吞吐的相对响应，归一化后迁移到实验中的作业类型 | [Synergy 上游](https://github.com/msr-fiddle/synergy) · [原表抽取](../data/arena/task2_8/synergy_profiles.json) · [响应模板](../data/arena/task2_9/host_profiles.json) |
| 加载器供给 | 图像管线使用 Imagenette v2 的 JPEG，文本使用 WikiText-103 测试语料及 GPT-2 词表。用本地测量代理主机供给 | [JPEG 清单](../data/cpu_benchmark/224x224/raw/jpeg_inventory.csv) · [文本清单](../data/cpu_benchmark/gpt/manifest.json) · [原标定](../results/task4_8d/measure/trials.jsonl) · [竞争实测](../docs/task4_24b.md) |
| 合成负载 | 时长从 Arena 轨迹 13,037 个校准样本的经验分布抽取。模型、卡数、主机标签、到达过程和加载预算由实验给定 | [生成器](../tools/task4_10_workload.py) · [W1](../results/task4_21c/inputs/w90-quad-250/) · [W2](../results/task4_13/confirm/w90-quad-125/) · [W3](../results/task4_13/confirm/w60-normal-250/) |
| Philly 驱动 | 从 117,325 条记录中筛出 75,984 条符合条件的记录，分八段各取中央 320 条。保留请求卡数、单次运行时长和相对提交时刻。W5 调整间隔，模型、设备和响应标签均为映射 | [署名与许可](../results/task4_20_source/ATTRIBUTION.md) · [脱敏窗口](../results/task4_20_source/) · [取窗](../tools/task4_20_source.py) · [映射](../tools/task4_20_trace.py) · [W4](../results/task4_20/inputs/raw250/) · [W5](../results/task4_20/inputs/norm250/) |
| 独立确认 | 62401–62408 为新的八个作业窗口，两档预算共用作业和初始等级 | [运行前方案](../results/task4_24d/protocol.json) · [全部输入](../results/task4_24d/inputs/) · [各窗口结果](../results/task4_24d/pairs.csv) |

这些数据支持给定模拟条件下的算法比较。CPU 竞争在本地实际测量，集群 JCT 由离线模拟得到。官方 GPU 标量、估计计划和本地 CPU 代理的证据等级应分开陈述。W1、W2 有较高图像作业占比，场景内复验不代表生产集群的普遍收益。

## 二、为什么并行计划可能改变读取成本

DeepSpeed 0.16.7 的普通流水线实现可在[首末段建立迭代器](https://github.com/deepspeedai/DeepSpeed/blob/v0.16.7/deepspeed/runtime/pipe/engine.py#L650-L655)，[取微批时](https://github.com/deepspeedai/DeepSpeed/blob/v0.16.7/deepspeed/runtime/pipe/engine.py#L883-L924)首段使用输入、末段使用目标。如果两个端点都遍历普通图像数据集，两个进程可能分别完成解码。自定义加载器也可以单独查标签或转发标签。此处是源码依据。

项目另做了 [PyTorch CPU/Gloo 双进程训练](../tools/task4_8d_training.py)。每种路径使用 64 个有效图像样本，检查损失、梯度和更新后的参数是否与单进程对照一致。

| 读取路径 | JPEG 解码次数 |
|---|---:|
| DP 两副本分片 | 64 |
| PP 末段单查标签或接收转发标签 | 64 |
| PP 两端各自加载完整样本 | 128 |
| TP 一个进程读取并广播 | 64 |
| TP 每秩各自加载 | 128 |

[训练汇总](../results/task4_8d/training/summary.json) · [逐步记录](../results/task4_8d/training/steps.jsonl) · [参考计算](../results/task4_8d/training/reference.json)。结果检验读取行为及计算一致性，不提供 GPU 加速比。CPU 竞争的 72 次实测与这里的训练检查分别统计。

## 三、论文附录可引用的敏感性实验

以下各表保留对应场景的完整行，包括不利结果。它们与主实验存在窗口复用或条件差异，表内比较即可，勿相加计算总样本数。

| 问题 | 结果与边界 | 数据 |
|---|---|---|
| 加载预算与 AP 收益 | 四卡、90% 图像作业。预算从 1、1/2、3/8、1/4 下降到 1/8 时，Joint 相对 Fixed 的平均 JCT 降幅依次为 0.16%、0.57%、2.43%、13.52%、16.58% | [预算扫描](../results/task4_21c/summary.csv) |
| 性能预测误差 | GPU、主机速率误差设为 ±30%，剩余量误差设为 ±50%。混合与四卡条件下，双方共享 GPU 误差时降幅为 23.99%、32.75%，以无误差 S0 为参照则为 21.87%、31.73%。S0 不使用额外的主机和剩余量预测 | [误差表](../results/task4_17/summary.csv)，行名 all3、quadAll |
| 规模与决策开销 | 混合负载 64–512 卡、每档四个窗口，平均 JCT 降幅为 26.43%–28.94%。单独的 1,024 卡测试只有两个窗口，双方计入调度耗时后降幅为 22.44% | [规模](../results/task4_19/comparisons.csv) · [开销](../results/task4_19/cost.csv) |
| 物理重配与 AP 切换成本 | 物理成本放大四倍并将 AP 切换收费下限设为 120 秒，按四个配对窗口重算，原时钟、调整时钟、混合与四卡分别下降 20.16%、20.79%、26.61%、34.21% | [同成本对照](../results/task4_20/matched.csv)，行名以 both 结尾 |
| 只使用直接布局标量 | 在 GPU 数据 D 组，Philly 原时钟和调整时钟下相对 S0 分别下降 25.19%、24.08%。AP 相对性能仍为估计。数据 D 组与 4.24D 的新窗口实验含义不同 | [直接布局表](../results/task4_21_stats/summary.csv) |

## 四、Synergy 对照的解释

正文采用 [SRTF-Tune 的异构适配](../tools/task4_22_srtf.py)，在相同模拟器中比较资源决策。[适配基线表](../results/task4_22_stats/summary.csv)中还保留 GPU 数据 D 组。该组四卡 WRN 的紧凑布局只能直接命中 A10 和 V100，因此固定卡数策略能用的机型变少。48.43% 的降幅包含资源弹性与表覆盖的共同影响。

[Synergy 官方事件模拟器的附加比较](../results/task4_23_stats/summary.csv)采用同构 128 张 V100，事件时钟、重配置条件均不同。对齐进度后的四卡 1/4 预算组平均 JCT 降低 6.53%，1/8 预算组增加 39.22%。这份表只用于区分两种比较条件。正文的 SRTF-Tune 数据不能标为官方模拟器的异构实验。
