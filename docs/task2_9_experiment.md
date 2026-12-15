# Task 2.9 半合成性能与主机资源约束模拟

## 数据与性能模型

数据生成器读取版本化的 Arena 导出表、Task 2.8 的 Synergy 响应表和 Task 2.7 CPU 成本映射，分别记录 SHA-256。Arena 上游固定为 `87b09e9109158e351803a940ef089b75d581485a`，Synergy 固定为 `1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c`。完整来源和排除项见 [性能目录](../data/arena/task2_9/host_profiles.json)。

| 数据 | 处理 |
| --- | --- |
| Arena `optimal` | 保留 317 条迭代秒数大于 0 且不超过 300 秒的官方参考记录。主模拟继续调用 Arena 自己的性能查询和回退 |
| Arena 并行度估计 | 按完整模型键与原硬件布局键匹配。180 组匹配，169 组有至少两种并行度。排除有三元组歧义的整组后，保留 147 组共 922 条候选 |
| Synergy 模板 | ResNet50、ResNet18、ShuffleNet 的台阶响应各自归一到其表内最高吞吐。截去证据有限的 20.83 GB 列，检查每个轴上的单调性 |
| 原始作业管线 | 仅零注入对照采用 Task 2.7 的 JPEG CPU 成本和 BERT/MoE 预处理文本代理，以及 70% CPU 繁忙预算 |

[额外 Synergy 表审计](../data/arena/task2_9/synergy_supplemental.json)提供 AlexNet、MobileNet 和 DeepSpeech 的单卡归一化曲线，以及 ResNet18、ResNet50、ShuffleNet 单卡、双卡和四卡的源文件元数据。多卡文件的内存列数和部分零值与单卡表有差异，主实验只使用预先选定的三张单卡模板。

20%、50%、80% 指 Philly 窗口内被赋予两类敏感模板的作业比例。先按模型族、请求卡数和参考运行时长分层，再以固定种子在层内排序。不同混合比例使用同一顺序的前缀，敏感作业轮流赋予 ResNet18 和 ShuffleNet 模板。其余作业使用 ResNet50 模板。标签表示资源响应曲线形状。即使归一化响应达到 1，较低的参考数据供给仍可能限制较快的 GPU。重用的模板与 Arena 作业模型没有端到端测量对应关系。

每个作业的基准数据供给 K 取其请求 GPU 型号与布局吞吐的 1.10 倍。吞吐沿用 Arena 的查询与舍入，作业表同时记录参考布局与回退来源。若该请求不可用，选择同模型且卡数最近的官方有效配置。每节点局部上限是 K 乘本地卡数与初始请求卡数之比，再乘模板 F(c, r)。F 查每张本地卡平均分得的核数和 GB 两个轴，用不超过预算的最近表点。超过表上限使用最后一个有数据的档位并计数。多节点作业的可持续速率取各节点局部上限除以该节点输入比例的最小值，最后取 GPU 参考速度与数据供给的较小值。默认输入按本地卡数分片，另比较均匀分片和由节点名排序首节点集中供给。改变分片和缓存大小的效果是半合成假设。进程常驻内存或 OOM 不在本模型覆盖范围。

查询工具接收完整模型键、原布局键、固定参考布局、CPU、内存和模板。可选 PP/DP/MP 只访问候选表。为分析提供了以同组最快估计候选归一，再乘 `optimal` 绝对速率的派生值。所有派生条目带合成来源。三元组粒度和主表缺少计划 ID 的情况见 [数据库审计](prof_database_report.md)。主模拟使用官方标量，候选内的 AP 选择作为独立实验方向。

## 模拟口径

| 方法 | GPU 决策 | 主机执行 |
| --- | --- | --- |
| R | 官方 Crius | 原版进度累计和完成事件 |
| R 分段 | 官方 Crius | GPU 性能上限，分段推进，关闭执行开销以隔离计时语义 |
| Arena-Prop | 官方 Crius | 每作业按节点总卡数预留 CPU/RAM，未用卡的份额留空 |
| Arena-Share | 官方 Crius | 每节点剩余 CPU/RAM 按本轮在跑作业的本地卡数比例共享 |

四组使用相同拓扑与 Arena 300 秒调度节拍。执行器只替换实验进程内的进度入口，随后调用官方完成与资源释放路径。节点与 GPU 采用按创建顺序固定的模拟 ID，便于配对复算。每轮以实际速度乘运行时长递减剩余迭代数，保留分数。GPU 放置变更的开销按原版报告的调优公式从当轮可执行时间扣除，正常设置为每卡 10 秒，最多 40 秒，另加该版本设为零的 checkpoint 恢复开销。每个配对采用相同开销规则。原版将部分调优开销记入吞吐指标，原生进度更新另有时间债务路径。R 与 R 分段之差单列为执行口径对照。

Philly 使用前 240 个调度轮提交，之后继续推进已提交作业。所有主机预算为实验设定。主矩阵使用每卡 3 核或 6 核和 62.5 GB，每个非零混合比例用 3 个配对种子。零注入合并重复种子。补充组使用 6 核与 125 GB、较低或较高的 K 倍率、集中或均匀输入分片。默认混合组最多额外排空 30,000 轮，集中输入的额外排空上限为 60,000 轮，原始对照最多额外排空 4,000 轮。配对按相同作业 ID 比较，完整 JCT 统计要求该组全部作业完成。原始负载、初始请求和迭代数在各运行中一致。3 个种子的 t 区间只描述本窗口中随机贴标签的变化。

离线诊断取 6 核和 3 核各一组的固定放置快照，在提交窗口和排空阶段各从受限轮次中等间距选择最多 12 轮。候选分配从现有离散档位选取，同时满足节点 CPU、RAM 预算，保持每个作业的进度不低于节点共享对照。用混合整数规划计算 CPU 单独分配和 CPU/RAM 联合分配的归一化进度上界。另外检查同 GPU 型号单节点移动，以及同等卡数的替代 GPU 型号和布局。单节点移动对其他作业重新计算共享速率。GPU 型号和布局探针只统计目标作业的速度变化与空闲卡可行性。快照诊断忽略跨轮迁移代价和未来队列变化。

## 复跑

在仓库根目录执行。先准备 [Arena CPU-only 环境](environment_report.md)。官方 checkout 单独保留，也可通过 `--arena` 指向本仓库已初始化的子模块。

```powershell
$arena = '..\hetero-arena\repos\arena'
$python = '..\hetero-arena\.venv-arena\Scripts\python.exe'
$out = 'results/task2_9/work/reproduced'
& $python -B tools/task2_9_profiles.py
& $python -B tools/task2_9_external_audit.py --synergy '..\synergy-task28-source'
& $python -B tools/task2_9_query.py bert_1.3B_128 1_a100_1_n_2_d --reference-device 1_a100_1_n_2_d --template cpu_sensitive --cpu 6 --ram 62.5 --degrees 1 2 1
& $python -B -u tools/task2_9_experiment.py --arena $arena --out $out --workers 4
& $python -B tools/task2_9_analyze.py --arena $arena --runs $out --out "$out/diagnostics.json"
& $python -B -m unittest discover -s benchmark/tests -p test_task2_9.py -v
```

每次模拟保存作业表、逐轮 GPU 放置与实际速度、原生调度输出、汇总指标及代码和输入散列。用 `--select` 可按运行目录名前缀重跑部分配置。聚合指标可通过 `--summarize-only` 从原始记录重新计算。比较结果见 [实验报告](task2_9_report.md)。
