# Task 3.8　复现、对照与核验

2026-12-14　[实验报告](task3_8_report.md) · [主方案](task3_8_protocol.md) · [补充方案](task3_8_validation_protocol.md)

## 依赖与输入

从 ArenaCpu-publish 运行，使用现有独立 Arena CPU 模拟环境（Python 3.10.10、SciPy 1.15.3、NumPy、Matplotlib 及中文字体）。LP 采用 SciPy 的 HiGHS 对偶单纯形，单进程内单线程。使用官方 ae-eurosys 的 87b09e9109158e351803a940ef089b75d581485a，数据库、离线速率和主机表的散列在[主清单](../results/task3_8/freeze.json)。无需 GPU、联网服务或新性能采样。

依赖 [Task 3.7 的归档](task3_7_reproduce.md)及其先前依赖，尤其是 inputs、runs、audit.json、headroom_runs.csv 和速率表。原始日志及派生输入保存在本机，未复制大型数据库。没有这些目录时，先按上游复现步骤完整重建。各版本散列检查区分换行、不同运行时间、压缩日志等差异。重新生成的对照可能具有不同散列，要在独立工作副本按顺序重新冻结，不能拿新日志搭配旧冻结清单。

## 在现有目录核对结果

以下只读核验会检查程序与输入版本、64 次历史对照、两批输入设计以及导出结果文件。使用 PowerShell，从项目目录执行。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task3_8_matrix.py --verify
& $py -B tools/task3_8_holdout.py verify
& $py -B -c "import sys;sys.path.insert(0,'tools');import task3_8_validation as v;print(v.verify(v.h.BASE))"
& $py -B -c "import sys;sys.path.insert(0,'tools');from task3_8_matrix import BASE,read_json,digest;d=read_json(BASE/'checks.json')['files'];assert all(digest(BASE/k)==v for k,v in d.items());print(len(d),'verified')"
& $py -B -m unittest discover -s benchmark/tests -p 'test_task3_8*.py'
& .\.venv-cpu-benchmark\Scripts\python.exe -B -m unittest discover -s benchmark/tests
~~~

完整 CPU 基准环境没有安装 SciPy。其中两份要求 SciPy 的测试模块在该环境自动跳过，已在 Arena 环境执行全部 Task 3.8 专项测试。两个环境继续隔离。

## 从头运行

在独立工作副本中保留已完成的上游实验和全部工具，使用新建的 results/task3_8 输出位置。下列命令假定该位置没有已有的 freeze.json、runs 或 holdout。请勿清除原实验目录。依次执行，任一步返回非零均应先排查。主回放、留出对照、留出新策略和复查均支持 --resume 跳过已有结果，完整性由审计核验。为方便保持冻结链，各分支默认读取项目相对路径。绘图和汇总应在模拟全部结束后执行。

~~~powershell
$py = "..\hetero-arena\.venv-arena\Scripts\python.exe"
& $py -B tools/task3_8_matrix.py
& $py -B tools/task3_8_run.py --workers 8
& $py -B tools/task3_8_audit.py --workers 4 --fresh
& $py -B tools/task3_8_analysis.py
& $py -B tools/task3_8_bound.py --workers 4

& $py -B tools/task3_8_holdout.py prepare
& $py -B tools/task3_8_holdout.py run --workers 5
& $py -B tools/task3_8_holdout.py audit --workers 5 --fresh
& $py -B tools/task3_8_validation.py --workers 6
& $py -B tools/task3_8_validate_results.py --fresh

& $py -B tools/task3_8_recheck.py --workers 7
& $py -B tools/task3_8_diagnostics.py
& $py -B tools/task3_8_plot.py
~~~

若仅希望重新计算旧归档的数字，可跳过所有生成和回放命令，按主审计、主分析、留出对照审计、留出新策略核验、复查加 --resume、诊断和绘图的顺序运行。重新审计会刷新对应的汇总和校验文件。

## 实现和边界

- [输入与配对](../tools/task3_8_matrix.py)检查 3.7 的工作负载、全部 64 组输入及选用对照的文件身份。主实验与复查使用窗口 3701–3708，[新窗口生成器](../tools/task3_8_holdout.py)使用原表中筛选后的第 3329–4608 条，核对与旧窗口、dummy 及三份早期正式模拟表的 ID 互斥。每种配比各自保持模型、作业量、到达时刻、卡型、硬件和响应标签的策略间一致。
- [GPU 布局和主机规划](../tools/task3_8_plan.py)只接收已到达作业与上轮布局，使用 1、2、4、8、16 卡可查询候选。每个作业最多选一项，先按型号分别约束卡、核和缓存总量，按松弛解排序后放到具体节点。评分以剩余工作量、模型最快单卡速度、年龄和重配损失计算，公式见主方案。实际执行只用最终整数放置。每个节点的 GPU、CPU 和缓存余额独立维护，允许不同作业共享一个节点。
- [事件回放](../tools/task3_8_run.py)从 CSV 重新构造作业，按输入行号命名，不将基线的完成时刻或未来作业传给决策器。按原有窗口边界计算到达轮，直接复用 [HostModel.limit 和 advance](../tools/task2_9_simulate.py)。任务耗时以整轮计，GPU 速率为 Arena 对相应布局的查询结果，主机响应按表中不超过实际配额的最大档，取二者较低值。跨节点时采用最慢节点约束。首次运行、恢复、换型、换卡数或换节点收费一次，配额变化免费。原始基线使用 Arena 的重配标志，同节点内设备序号调整等细节可能与新探针的判据不同。
- [补充回放](../tools/task3_8_validation.py)在各工作进程内临时重定向输入和规划器。Staged 先按标称每卡预算的主机预测选择 GPU，再按 [Task 3.2 动态规划](../tools/task3_2_allocate.py)最大化同节点作业相对均分的对数速率增益，保留每作业不低于均分速率 80% 的约束。只有节点上至少两个单节点作业时重新分配，不能提高目标时沿用按卡均分。Staged-CPU 锁定均分缓存。二者允许布局因先前完成情况不同而后续分化。
- [主审计](../tools/task3_8_audit.py)和[留出审计](../tools/task3_8_validate_results.py)重建到达、在场集合、每轮资源预算、布局合法性、计费、GPU 速率、主机供给、完成时刻及等待，核查静默轮配额不变和总迭代守恒。审计针对已执行的分配，不证明启发式装箱最优。原四组 [Staged 复查](../tools/task3_8_recheck.py)复用补充方案，单独保存。
- [配对分析](../tools/task3_8_analysis.py)先汇总同一设置中 8 个窗口的所有作业。以对照 JCT 之和为分母，P95 取最近秩。随机种子 3301，同步有放回抽取 8 个窗口共 5,000 次，区间为 2.5% 和 97.5% 分位点。平均排队含所有作业的初始等待和暂停等待，分母为零时不计算相对值。查看 CSV 时先选 scope=all，再检查 policy 和 control。各模型、请求宽度和主机标签是三种重叠分组。
- [单轮上界](../tools/task3_8_bound.py)使用 3.7 Preview 的每轮实录状态。每个运行作业必须选择总权重为 1 的配置组合。对每种卡型分别约束 GPU、CPU 和缓存总量，放宽整作业与同节点放置约束。保留原布局时沿用实录损失，变更时通常改收新卡数对应的单次损失，另列叠加损失。按各作业完成样本数除以其请求参考速率后求和，额外进度除以整批实际进度。对偶可行性和原对偶差逐轮验证。作用域仅为指定历史轨迹及记账规则。
- [独立指标复算](../tools/task3_8_diagnostics.py)从原始日志核对整批统计量及卡时，分解处于排队时的空卡与主机剩余配额。wait_with_idle 统计有空卡时的等待作业轮，idle_overlap 每轮取排队数和空卡数的较小值，unreserved_overlap 再限制到剩余至少 1 核和 62.5 GB 的空槽。这些指标忽略模型兼容性，不能当作一定能提前开始的作业数。[绘图工具](../tools/task3_8_plot.py)从汇总和逐窗 CSV 读数。
