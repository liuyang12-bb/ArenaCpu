# ArenaCpu 论文资料

**研究问题**　当不同并行计划对 CPU 数据供给的需求不同时，联合选择异构 GPU 放置、CPU 配额和并行计划，能否缩短整个集群的作业完成时间？

[完整实验报告](../docs/task4_24_report.md) · [调度方法与源码](METHOD.md) · [数据来源和敏感性实验](EVIDENCE.md) · [统计复算与模拟回放](../docs/task4_24_reproduction.md)

[下载论文资料 ZIP](https://github.com/liuyang12-bb/ArenaCpu/raw/refs/heads/main/paper/ArenaCpu-paper.zip) · [下载校验值](https://github.com/liuyang12-bb/ArenaCpu/blob/main/paper/SHA256SUMS) · [全量比较 CSV](../results/task4_24/effects.csv) · [分模型结果](../results/task4_24/models.csv)

## 写作时从哪里取数

| 论文章节 | 主要材料 | 建议引用的表或图 |
|---|---|---|
| 动机和方法 | [并行读取的证据](EVIDENCE.md) · [方法、公式和流程图](METHOD.md) | [两进程 CPU 训练](../results/task4_8d/training/summary.json) · [AP 候选](../results/task4_8/catalog/strict_candidates.csv) |
| 实验设置 | [负载、集群和基线](../docs/task4_24a.md) | [运行清单](../results/task4_24a/protocol.json) · [逐次输入来源](../results/task4_24a/sources.csv) |
| 主结果 | [五种负载 × 七种策略](../docs/task4_24a.md) | [绝对值](../results/task4_24a/arms.csv) · [降幅与区间](../results/task4_24a/summary.csv) · [矢量图](../results/task4_24/main.pdf) |
| CPU 竞争验证 | [单机实测](../docs/task4_24b.md) · [执行速率替换](../docs/task4_24_report.md) | [计时](../results/task4_24b/trial.csv) · [曲线补测](../results/task4_24b_response/summary.csv) · [矢量图](../results/task4_24/cpu.pdf) |
| 消融 | [逐项移除机制](../docs/task4_24c.md) | [21 组比较](../results/task4_24c/summary.csv) · [矢量图](../results/task4_24c/ablation.svg) |
| 新窗口验证 | [独立四卡混合负载](../docs/task4_24d.md) | [配对结果](../results/task4_24d/comparisons.csv) · [预算交互](../results/task4_24d/budget_contrast.csv) · [矢量图](../results/task4_24/confirm.pdf) |
| 附录 | [预测误差、集群规模、重配成本、直接布局](EVIDENCE.md) | [开销](../results/task4_19/cost.csv) · [CPU 预算](../results/task4_21c/summary.csv) |

## 核心结果

下表是**新窗口**中 Joint 的降幅，正值表示耗时缩短。90% 作业为 Wide-ResNet，所有作业请求四卡，允许策略在运行中按各自规则调整。两种加载预算采用相同作业，每种策略每档 2,560 条记录。

| 预算 | 对照 | 平均 JCT | P95 JCT | 累计排队 |
|---|---|---:|---:|---:|
| 1/4 | Arena S0 | 30.67% | 15.03% | 64.17% |
| 1/4 | SRTF-Tune | 18.58% | 42.80% | 78.53% |
| 1/4 | Fixed | 14.53% | 12.50% | 19.12% |
| 1/8 | Arena S0 | 33.73% | 19.89% | 59.94% |
| 1/8 | SRTF-Tune | 1.59% | 29.16% | 64.32% |
| 1/8 | Fixed | 18.03% | 20.97% | 22.64% |

![主实验平均 JCT、P95 和累计排队降幅](../results/task4_24/main.png)

**引用边界。** 上图使用原五组窗口，表格使用新窗口。SRTF-Tune 是 Synergy 在统一异构模拟器中的适配。Fixed 用于隔离根据主机供给选择并行计划的效果。四卡场景的 CPU 主动分配没有稳定的独立收益。Philly 驱动实验中，Joint 与 Sia-MIP 的平均 JCT 差异区间跨零。GPU 侧包含布局回退与 AP 相对速度估计，CPU 管线本地实测，集群指标来自离线模拟。

## 快速核验

解压后在含 `paper`、`tools` 和 `results` 的根目录执行下列命令，使用 Python 3.10 或更高版本，仅需标准库。

```console
python -B -X utf8 paper/verify_results.py
python -B -X utf8 tools/task4_24_freeze.py --check
```

[独立复算器](verify_results.py)从作业和计时记录重建统计结果。[单窗口回放](replay.py)可从新窗口验证矩阵中按策略、种子与预算重跑，依赖和命令见[复现说明](../docs/task4_24_reproduction.md)。

资料包按代码调用和证据来源筛选。保留原有编号以便追溯，程序依赖无需按编号依次执行。已排除历史迭代报告、场景筛选输出、试跑日志、虚拟环境和大体积逐轮调度日志。
