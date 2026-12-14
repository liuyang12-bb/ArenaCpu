# Task 2.8 混合负载实验设计与复跑

本阶段验证三件事。小型视觉作业会不会带来可辨认的 CPU 或主机内存瓶颈，瓶颈在原始 Arena 放置中出现得是否足够频繁，固定 GPU 放置时主机资源重分配能恢复多少训练进度。[实验结果](task2_8_report.md)

## 输入与证据

| 数据 | 来源与用途 |
| --- | --- |
| Arena 基础作业 | 官方 `ae-eurosys` 提交 `87b09e9` 的 Philly trace、1,280 GPU 拓扑与原始 GPU 数据库 |
| ResNet18、ResNet50、ShuffleNet V2 | Synergy Artifact 提交 `1bb2bed` 的单卡 V100、batch 512 训练响应表。固定 `res18_1.py`、`res50_1.py`、`shufflenet_1.py`、`jobs/job.py` |
| 本机 loader | Task 2.7 的原尺寸 Imagenette JPEG 和 224×224 RGB 处理链。使用 Python/Pillow 的 CPU-only 独立加载器 |
| 节点主机资源 | 每卡 3、6、9、12、24 个核，每卡 62.5、93.75、125 GB 主机内存。每种配置乘以节点总卡数。实际 Arena 模拟节点没有 CPU 或主机内存容量字段 |

从 Synergy Python 源文件以 AST 读取矩阵和迭代时间，不执行其模型代码。部署脚本对应的 ShuffleNet 变体为 `shufflenet_v2_x0_5`。速度表以 3 核、62.5 GB 的训练速率归一化。以表中峰值乘以 `512 / 基准迭代秒数`，得到供资源充裕的外部训练参考。Synergy 的 optimistic profiling 使用缓存数据获得 CPU 敏感性，再结合应用缓存与存储带宽估计其余表项。表中 20.83 GB 的一列在这三个模型中都是 0.1，缺少逐点验证，主分析取 62.5 GB 及以上。93.75 GB 的单卡比例基线采用不超过它的已记录内存点。所有台阶均可由固定源文件复算。[Arena Artifact](https://github.com/sjtu-epcc/arena/tree/87b09e9109158e351803a940ef089b75d581485a) · [Synergy 论文 §3.1、§5.1](https://www.usenix.org/system/files/osdi22-mohan.pdf) · [Synergy 源码](https://github.com/msr-fiddle/synergy/tree/1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c/simulator/models) · [提取记录与 SHA-256](../data/arena/task2_8/synergy_profiles.json)

## 负载和 Arena 执行

- 原始对照及两个常规混合比例都使用 Philly 的同一段 240 轮窗口，共 20 小时模拟时间。混合组保留原任务和起止时间，从该窗口的提交时间中选点增加小任务。目标作业数占比分别为 20% 和 40%，新增模型数均衡，参考 GPU 运行时间随机打散为 0.5、2、6 小时。随机种子和每组实际增加量见清单。添加作业使总提供负载上升。组间对照用于检验瓶颈随负载的变化，资源分配收益在同组固定放置上比较。
- 144 作业的集中到达组沿同一 trace 的最早六个到达时刻增加作业。普通组初算显示整机 RAM 有余量后，另外加入 270 作业的高占用压力组，检验整机容量是否能成为限制。两组都是控制过的压力注入。使用原始 FCFS 运行五组，再以原始 Crius 运行 40% 混合组。
- 在独立 Python 进程构造官方 `Simulator`，仅切换本次 trace 目录，并把 V100、单节点、单 GPU 的三条外部参考表项写入进程内载入的查询表。新模型形状各只有一项，原版缺键查询无法用其他规模或布局填补。每个已放置新增作业须命中自己的表项，结论来自模拟本身和离线重放。GPU 类型/卡数迁移与原排队由官方策略处理。CPU/RAM 统计仅使用只读快照。
- 保存原版训练参考下的 JCT 和排队指标。离线重放复用其已运行作业与 GPU 放置，保持原完成时间线，因此表中归一化进度差异的单位是已分配 GPU·轮上的机会成本。[配置](../data/arena/task2_8/experiment.json) · [Trace 清单](../data/arena/task2_8/trace_manifest.json)

## 节点瓶颈与固定放置上界

给定节点总卡数 $N$，其中 $L$ 张用于原始作业，按每卡 $c$ 核和 $m$ GB 先预留原始作业的资源。新增作业可用 $(N-L)c$ 核和 $(N-L)m$ GB。先用每卡比例作为新增作业的起点，查找对应资源点及相对各自表内峰值的训练进度。原始作业在模型中取相对进度 1。复用 Task 2.7 的视觉实测成本与预处理文本代理，检查原作业按卡分摊后是否超过其最低比例 CPU 预留。真实 Trainer 开销与主机内存压力仍未知。[Task 2.7 原始作业成本](task2_7_node_cpu_demand.md)

报告同时给出节点和作业两个口径。逐节点比较所有新增作业同时达到各自表内峰值所需的 CPU 与内存和节点预算。逐作业以比例分配下低于自身峰值的 GPU·轮计为受影响。前者体现总预算不足，后者也可由分配不均引起。训练进度先对各自峰值归一化，再按已分配 GPU·轮汇总，避免相加不同模型的样本单位。

重放在每个已观察到的节点·轮内枚举已发布的 CPU、内存点，禁止任何新增作业低于它的比例分配速率，输出可实现的最高归一化进度。GPU 位置、作业集合、原作业预留均固定。CPU-only 对照冻结每个作业的内存点，联合对照允许 CPU 和内存共同变化。再引入仅使用已占 GPU 对应资源的约束，估计结果对空闲卡对应主机资源的依赖。计算不跨轮继承动作，也不估算迁移、调配开销或因进度变化引起的新排队和完成事件。

此外逐轮比较该类别的活跃作业需求和全体 V100 节点的余量。若单台机器不足而合计有余量，说明资源分布影响了该维度的瓶颈。此检查逐资源执行。合计 CPU 或 RAM 充足只是一项必要条件，重新放置仍须同时满足两个本地预算、GPU 容量和作业约束。

主判断配置为 6 核/GPU、62.5 GB/GPU。进入调度算法研究的参考线沿用前序方案，按全部活跃节点·轮或全部获配 GPU·轮计算，不能替代统计显著性检验。CPU 供给不足节点·轮至少 5%，受到影响的 GPU·轮至少 10%，参考进度损失至少 5%，可恢复进度至少 5%。主要看常规混合组。若压力组出现瓶颈且常规组仍低于参考线，结论限定在压力条件。

## CPU-only 实测

从已校验的 Imagenette 训练集中随机抽两个互不重叠的 1,024 图子集，逐文件复核 SHA-256。每个独立 loader 用 2 Worker，队列每批 128 张 224×224 NHWC float32 图像。5 组配置各重复 3 次，固定种子随机排列每块的顺序，独立子进程预热至少 12 秒，正式测量至少 30 秒并排空在途批次。比较单 loader、两个 loader 共享 2 核、共享 4 核和分占 4 核，以及共享 4 核时把预取队列深度从 2 降至 1。主进程和所有 Worker 回读 CPU affinity。

共享环按实际独立分配的槽容量计量，一个队列的环大小为 `batch × 224 × 224 × 3 × 4 × prefetch` 字节。256 MiB 是演示队列空间的预算，只用于检查两种实测布局能否容纳。另采样进程树 RSS、私有提交和结束 USS，RSS 允许重复计入共享页，不能据此设置节点物理 RAM 限制。正式实验均有预热，OS 页全驻留未验证。本机 loader 时序用于检验共置和预取效应。Arena 离线重放直接使用 Synergy 的训练响应表，避免在该表上再次扣减本机 loader 的延迟。

## 复跑

在本分支根目录执行。先按 [Arena 环境报告](environment_report.md) 和 [CPU Benchmark 依赖锁](../benchmark/requirements.lock.txt) 准备分开的环境。本机用 Python 3.10.10 跑 Arena，用 Python 3.13 和 CPU Benchmark 环境处理数据、测量和做图。外部 Arena 检出可以通过 `--arena` 指定。Synergy 只读取资源表和许可证，无需安装其环境。

```powershell
git submodule update --init -- repos/arena
git clone https://github.com/msr-fiddle/synergy.git ../synergy-task28-source
git -C ../synergy-task28-source switch --detach 1bb2bed6edc9c5f953d0b7f0a40e4fdad053489c
$arena = 'repos/arena'
$sim = (Resolve-Path '.venv-arena/Scripts/python.exe').Path
$cpu = (Resolve-Path '.venv-cpu-benchmark/Scripts/python.exe').Path
$work = 'results/task2_8/work/reproduced'
$inputs = "$work/inputs"
& $cpu -B tools/task2_8_prepare.py --arena $arena --synergy ../synergy-task28-source --out $inputs
foreach ($scenario in @('original', 'mix20', 'mix40', 'burst', 'dense_burst')) {
    & $sim -B -u tools/task2_8_run_arena.py $scenario --policy fcfs --arena $arena --inputs $inputs --out "$work/fcfs/$scenario"
    if ($LASTEXITCODE -ne 0) { throw "Arena run failed for $scenario" }
}
& $sim -B -u tools/task2_8_run_arena.py mix40 --policy fcfs --arena $arena --inputs $inputs --without-observer --out "$work/fcfs/mix40_unobserved"
& $sim -B -u tools/task2_8_run_arena.py mix40 --policy crius --arena $arena --inputs $inputs --out "$work/crius/mix40"
& $cpu -B tools/task2_8_replay.py --inputs $inputs --runs $work
```

CPU 实测使用 Task 2.7 的 JPEG 原档和训练清单。按 [Task 2.7 复跑命令](task2_7_reproduction_commands.md#224224-jpeg-基准)下载和准备后，可在模拟完成后单独运行。

```powershell
& $cpu -B tools/task2_8_loader.py plan --out "$work/cpu"
& $cpu -B -u tools/task2_8_loader.py run --out "$work/cpu"
& $cpu -B tools/task2_8_loader.py summarize --out "$work/cpu"
& $cpu -B tools/task2_8_figures.py --inputs $inputs --runs $work
& $cpu -B -m unittest discover -s benchmark/tests -v
```

模拟目录下保存 `run.json`、日志压缩文件、`node_catalog.json`、原生指标以及逐轮观察。主机约束扫描见 `host_replay.json`，本机计划、原始测量及配对汇总见 `cpu/`。公开运行记录以路径变量替代原绝对路径。Synergy 数据遵循其 MIT 许可证。[结果目录](../results/task2_8) · [许可证](../data/arena/task2_8/Synergy-LICENSE.txt)
