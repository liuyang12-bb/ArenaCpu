# Task 2.7 复跑命令

本阶段只观察 Arena 官方调度结果，并在离线分析中估算 CPU 需求。固定官方 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`。目录从本仓库根目录解析。Arena 和 CPU Benchmark 使用两个独立的 Python 环境。

## 原版 Crius 基线

按[环境报告](environment_report.md)准备 `repos/arena` 和 `.venv-arena`。现有 100 轮产物用于逐项校验，保留原路径。下面的命令需要一个尚未创建的 `results/arena_baseline/crius_2000_cpu` 目录，由启动器创建以防覆盖。

```powershell
$arenaPython = (Resolve-Path '.venv-arena/Scripts/python.exe').Path
$driverArgs = @('-B', '-u', 'tools/run_arena_baseline.py', 'crius', '--rounds', '2000', '--run-dir', 'results/arena_baseline/crius_2000_cpu')
$proc = Start-Process -FilePath $arenaPython -ArgumentList $driverArgs -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru
$proc.Id
```

如果 Arena 和其虚拟环境在外部目录，给启动器传入 `--arena <固定版本路径>` 并选择该虚拟环境的 Python。`run.json` 记录子进程命令和校验哈希。用 `tools/task2_7_monitor.ps1` 观察进程，参数见脚本文件头。运行中可检查共同前缀，进程正常退出后再做验收。

```powershell
& $arenaPython -B tools/task2_7_validate.py checkpoint
& $arenaPython -B tools/task2_7_validate.py original
```

## 224×224 JPEG 基准

使用 [Task 2 的固定依赖](../benchmark/requirements.lock.txt)创建 `.venv-cpu-benchmark`。从[官方发布地址](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz)下载 `imagenette2.tgz`，保存到 `data/cpu_benchmark/224x224/raw/source/imagenette2.tgz`。准备程序校验归档、生成清单，只解压训练 JPEG。原始图像与归档保留在本地，版本库只包含校验信息与测量数据。

```powershell
$cpuPython = (Resolve-Path '.venv-cpu-benchmark/Scripts/python.exe').Path
& $cpuPython -B tools/task2_7_jpeg.py prepare
& $cpuPython -B tools/task2_7_jpeg.py plan
& $cpuPython -B tools/task2_7_jpeg.py run
& $cpuPython -B tools/task2_7_jpeg.py summarize
& $arenaPython -B tools/task2_7_reports.py jpeg
```

已经测量的 `run_id` 会跳过。计划保持固定。完整复跑前从干净的独立实验目录重建计划，避免覆盖已提交的结果。冷缓存诊断另用 `tools/task2_7_cache_probe.py`，只有逐文件证据确实显示驱逐完成才能记录冷缓存测量。

## 节点观察与离线扫描

原版验收和 JPEG 测量结束后，用两个只读视角运行同一模拟。完整对照失败时，保留首次不一致的轮编号，停止节点需求汇总和瓶颈判定。

```powershell
& $arenaPython -B -u tools/run_arena_baseline.py crius --rounds 2000 --run-dir results/task2_7/crius_2000_ref --observe reference
& $arenaPython -B -u tools/run_arena_baseline.py crius --rounds 2000 --run-dir results/task2_7/crius_2000_instrumented --observe full
& $arenaPython -B tools/task2_7_validate.py compare
```

以下命令只在校验通过后执行。分析程序额外检查历史 100 轮共同前缀与 2,000 轮观察证明。

```powershell
& $arenaPython -B tools/task2_7_demand.py
& $arenaPython -B tools/task2_7_figures.py
& $arenaPython -B tools/task2_7_reports.py all
```

节点和作业节点 CSV 在公开版使用无损 gzip 压缩。解压后是全量逐轮 CSV。冷缓存指标、未能解析的 AP Plan、真实节点 CPU 容量和超出实测核数范围的曲线估计保持缺失。
