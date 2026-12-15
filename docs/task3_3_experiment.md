# Task 3.3 独立负载验证方法和复跑

[主要结果](task3_3_report.md) · [事前方案](task3_3_protocol.md) · [补充压力方案](task3_3_pressure_protocol.md) · [输入核验](../results/task3_3/inputs.json) · [Task 3.2 策略定义](task3_2_experiment.md)

## 哪些数据属于留出负载

使用本地 Arena EuroSys 2026 Artifact 的 ae-eurosys 分支，提交 87b09e9109158e351803a940ef089b75d581485a。原始仓库中的 traces/simulate_trace_philly.csv、simulate_trace_venus.csv 和 simulate_trace_pai.csv 分别对应模拟器原生选项 philly、helios 和 pai。simulate_trace.csv 与 Philly 文件相同，不重复计算。直接使用已发布 CSV，不重新运行上游的模型与工作量生成程序。

Philly 是在同一来源上做时间留出。Task 3.1 和 3.2 的开发段为第 0–1439 轮，Task 2.7 的原生基线已看到第 1999 轮。因此跳过完整的前 2,000 轮共 986 个作业，保留所有其后的提交。Helios 和 PAI 为不同来源的到达轨迹。三个留出集和排除段的原始 job_id 集合逐对求交为零。不同 CSV 会复用短别名，不能把 job_001 跨文件视为同一作业。每条轨迹从空集群开始，保留原生时间边界和空轮，未将开发段积压带入留出期。

| 原轨迹和轮次 | 预热 / 中间 / 背景作业 | 整批 | 请求 GPU 配置直接命中 / 官方回退 | 参考时长中位数 |
| --- | ---: | ---: | ---: | ---: |
| Philly [2000, 5716) | 100 / 550 / 302 | 952 | 920 / 32 | 87,181 秒 |
| Helios [0, 282) | 59 / 238 / 141 | 438 | 422 / 16 | 9,031 秒 |
| PAI [0, 327) | 15 / 106 / 4 | 125 | 119 / 6 | 4,744 秒 |

- 原始提交时刻由 Arena TraceManager 按 300 秒间隔、右端点包含的规则读入。首条提交为原点，后续提交落在 max(0, (相对秒数 − 1) // 300)，按文件顺序对轮号取累计最大值。PAI 的原 CSV 存在 9 处时间逆序，6 个作业因此迟 1–2 轮进入，全部保留。Philly 使用未切片首时刻加 2,000 × 300 秒初始化。作业计时从分配到的模拟轮开始。官方迭代数除以 5 后向下取整。
- [输入检查](../tools/task3_3_inputs.py)和[独立审计](../tools/task3_3_audit.py)从原始 CSV 核对每个作业的选择、到达轮、批量、迭代数、GPU 请求、参考配置与吞吐、模板和时钟。由于新窗口含上轮没有覆盖的 Wide-ResNet 2B 与 4B 的 1024 批量，使用官方 DatabaseQuerier 和 force_opt 重建 [GPU 速度表](../results/task3_3/oracle/run.json)。原有 760 条与 Task 3.0 逐项一致，新补 11 条有效记录，共 37 个模型批量键、771 条配置。表用于复核，调度器仍按原有代码访问 GPU 数据。原生回退估值不等于直接测量。
- 使用与 Task 3.2 相同的分段模拟器、1,280 张模拟 GPU、原始拓扑、物理卡位变化开销以及 300 秒推进间隔。所有作业都跟踪到完成，停止到达后继续排空，最多增加 250,000 轮。没有启用真实 GPU 运行时。Synergy 主机响应形状迁移到 Arena 的 BERT、MoE 和 Wide-ResNet 作业。主机内存只影响缓存响应。GPU 性能、响应标签和工作量来自模型化的输入，不能把独立提交轨迹解释成实际 GPU 集群的端到端测量。

## 冻结了什么

[单次入口](../tools/task3_3_run.py)在每次启动前对照上轮归档的清单，检查执行器、资源分配器、排名、保护与重试代码的 SHA-256。以原生加载器读取完整文件后切取到达区间，按真实文件写入散列。控制器、开销和供给参数不因负载改变。每卡预算为 3 或 6 核和 62.5 GB，按卡分片，50% 敏感标签，供给倍率 1.10，当前放置下分配后最低相对速度 80%。每次模拟为独立进程，固定 Python 哈希种子和 BLAS 线程数。

| 代码标识 | GPU 放置与升级排序 | 主机资源 | 排队干预 |
| --- | --- | --- | --- |
| share | 原 Crius | 按节点已用卡数共享 | 无新增干预 |
| host_rank | Task 3.1 的 Host-Rank | 共享 | 无新增干预 |
| retry_only | Host-Rank | 共享 | 等待时暂停扩卡，原接纳失败后尝试缩卡 |
| joint_retry | Host-Rank | 主动分配 CPU 与缓存 | 和 retry_only 同样的排队策略 |

- Share 是保留 Arena GPU 决策且计入相同主机执行约束的对照。相对 Host-Rank 检验整套新增机制，相对 Retry-only 检验相同排队干预下增加主动分配的效果。对照均重新跑，未借用上轮数值。
- 同一轨迹内的 3301–3305 五个种子只改变主机响应模板，作业、到达和工作量不变。以模型族、请求卡数、参考时长分层，响应标签预先生成。到达后的调度不读取未来的实际完成情况。三条轨迹各有两档预算、五个配对种子、四种策略，共 120 次。另有独立目录存放的 40 次加速到达实验。
- 保留 Task 3.2 的兼容保护。只在确认是 scheduler.py 第 835 行的已知空槽异常且已提交资源表未变时跳过未提交的可选换位。逐次保留 swap_events.json，在配对表标为 guarded。若遇其他错误，保留失败记录，不能用部分完成作业代替完整结果。

## 指标及不确定性

[配对分析](../tools/task3_3_analysis.py)要求相同条件下四种策略均完成，并检查每个作业的不可变字段。主要结果用所有提交的作业。辅助评价按相对轮号取 [n//4, n − n//4)，分别为 [929,2787)、[70,212)、[81,246)。每组依然接收全部预热和后续到达，再追踪这批中间作业直到完成。PAI 的最后一段只有 4 个新作业，其背景强度有限。两个评价集合有重叠，不合并作独立样本。

- JCT 为提交到完成的模拟秒数。P95 JCT 按单次运行作业的 JCT 从低到高取第 ceil(0.95N) 项。先在每个种子内计算分位数及其配对变化，再对种子平均。没有把五份重复作业拼接后求 P95。
- 排队为首次启动前和暂停后等待的总和。均值包括零等待作业。另报排队作业比例、只看有等待的作业、最大等待及 P95 等待。若基线为零，百分比留空。两者皆零记为平局，不计作缩短。
- 每个种子的缩短率为 100 × (对照 − 组合) / 对照，秒数差也以正值为改善。轨迹内每个标签种子等权，跨轨迹每条轨迹等权。跨轨迹均值不代表将所有作业混合后的统计值。严格三项胜出要求同一配对平均 JCT、P95 JCT 以及平均排队都降低。另列 JCT 两项降低且排队不恶化的配对数。
- 95% 描述区间在固定轨迹下对配对标签种子有放回重采样 5,000 次，跨轨迹同步抽同一组标签种子。随机数种子 3301，按最近秩取 2.5% 与 97.5% 分位点。仅有五套标签，区间只刻画标签敏感性，不代表对未来轨迹的置信范围。多种子胜率、跨负载方向和极端退化应共同阅读。
- [负载和敏感性检查](../tools/task3_3_load.py)从逐轮审计中计算提交期平均 GPU 分配率、满卡轮数、同机多作业占已使用节点·轮的比例。全程另报 CPU 份额变化次数、排队及重试活动。GPU 分配率表示占用槽位比例，无法等同于计算单元利用率。时间分解按统一停止提交时刻拆分系统内驻留时间。去尾检查在每对中按输入参考时长删除最长的 ceil(1% × N) 个相同作业。去尾只是稳健性检查，主要比较保留全部作业。

## 附加压力检查

[Helios 加速方案](task3_3_pressure_protocol.md)在首个标签种子的外部轨迹没有等待后追加。只改到达时间和相应的绝对截止时刻。相同作业的提交到截止时距、顺序、模板、工作量、原始 GPU 请求与预算不变。组合 4 个到达轮为一轮，共 71 轮。独立脚本对照原始 CSV 和同策略常规 Helios 的作业记录复核。加速回放的轮次是人工构造的，所有指标在 pressure 下单列，禁止计入主结果。

## 复跑

从 ArenaCpu-publish 目录运行。保留同级 hetero-arena 下的官方仓库与独立虚拟环境，以及项目中 Task 2.9 目录、Task 3.0 审计表和 Task 3.2 冻结清单。散列比较按本地文件字节执行，换行符差异也会触发检查。默认在新目录复跑，已有非空目录不能被覆盖。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
$out = "results/task3_3/work/replay"
& $py -B tools/task3_3_audit.py --build-oracle --oracle "$out/oracle"
& $py -B tools/task3_3_inputs.py --oracle "$out/oracle" --out $out
& $py -B tools/task3_3_matrix.py --list
& $py -B tools/task3_3_matrix.py --out "$out/runs" --workers 3
& $py -B tools/task3_3_audit.py --oracle "$out/oracle" --runs "$out/runs" --out $out
& $py -B tools/task3_3_analysis.py --runs "$out/runs" --out $out
& $py -B tools/task3_3_load.py --out $out
& $py -B tools/task3_3_plot.py --out $out
& $py -B tools/task3_3_pressure.py --out "$out/pressure/runs" --workers 3
& $py -B tools/task3_3_pressure_audit.py --oracle "$out/oracle" --original "$out/runs" --runs "$out/pressure/runs" --out "$out/pressure"
& $py -B tools/task3_3_analysis.py --runs "$out/pressure/runs" --out "$out/pressure"
& $py -B tools/task3_3_load.py --out $out --pressure
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_3*.py'
~~~

快速复核一个场景时，给矩阵和审计命令均增加 --cells pai_c6_s3301_joint_retry pai_c6_s3301_share pai_c6_s3301_host_rank pai_c6_s3301_retry_only。只对这个新目录运行分析命令，跳过要求完整矩阵的图表和负载汇总。按单元滚动审计全部完成后，审计入口支持 --merge 再查散列及完整性。
