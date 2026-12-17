# 论文实验复算与单窗口回放

[论文资料首页](../paper/README.md) · [方法与实现](../paper/METHOD.md) · [输入来源](../paper/EVIDENCE.md)

## 一、用标准库复算论文的数值

下载精选资料包后，进入包含 `tools`、`results`、`paper` 的目录。使用 Python 3.10 或以上版本，无需 GPU、网络、第三方包或上游仓库。

```console
python -B -X utf8 paper/verify_results.py
python -B -X utf8 tools/task4_24_freeze.py --check
```

第一条命令检查 72 次 CPU 试验、288 条进程计时和 600 次去重回放对应的统计表。主实验 280 次、消融 168 次、新窗口 128 次、实测曲线补测 48 次，其中主实验与消融共享 24 次 Joint 回放。统计包含 69 组对照、132 行模型分解和 20 行预算差异。

以每窗 320 个作业的完成时钟为基础。每组 8 个窗口配对，P95 取 2,560 个作业的第 2,432 顺位。按整窗有放回重采样 5,000 次，随机种子 3301。若对照在某次重采样中无排队，百分比区间留空，绝对差见[区间表](../results/task4_24a/intervals.csv)。第二条命令检查[结果文件指纹](../results/task4_24/manifest.json)、代码版本、共享执行与跨策略配对关系。

## 二、重跑新窗口中的一次调度

[回放程序](../paper/replay.py)直接调用原策略。提供两种预算、八个种子和八种策略的 128 个组合。运行后与存档逐作业比对，成功时输出 `matched_jobs: 320` 和七项秒数指标。它在独立临时目录中运行，不覆盖论文数据。

原始模拟环境使用 Windows、Python 3.10.10 与 [CPU 依赖锁](../requirements.cpu-win.lock.txt)。建议单独创建虚拟环境。以下 PowerShell 命令在**仓库根目录**执行。

```powershell
py -3.10 -m venv .venv-paper
$sim = '.venv-paper/Scripts/python.exe'
& $sim -m pip install --only-binary=:all: -r requirements.cpu-win.lock.txt
git submodule update --init --recursive repos/arena
& $sim -B -X utf8 paper/replay.py --budget 250 --seed 62401 --arm Joint
& $sim -B -X utf8 paper/replay.py --budget 250 --seed 62401 --arm S0
& $sim -B -X utf8 paper/replay.py --budget 125 --seed 62401 --arm SRTF-Tune
```

若使用 ZIP，里面没有 Git 子模块。请将上述 `git submodule` 命令换成以下两条命令，或通过 `--arena` 指向已检出的同一提交。

```powershell
git clone https://github.com/sjtu-epcc/arena.git repos/arena
git -C repos/arena checkout --detach 87b09e9109158e351803a940ef089b75d581485a
```

| 选项 | 可用值 |
|---|---|
| `--budget` | 250 为每卡 1/4 核加载预算，125 为 1/8 |
| `--seed` | 62401 至 62408 |
| `--arm` | Joint、S0、Fixed、SRTF-Tune、Sia-MIP、Gavel-TP、AFS-L、AFS-Host |

Joint、S0、Fixed 使用上游源码和官方性能库。执行前校验 Git 提交、工作区与数据库 SHA-256。回放仅在新目录定向加载冻结输入。[启动参数](../paper/launcher.json)摘录了上游执行器兼容性检查实际引用的 19 项值。`supply=1.1` 是旧启动器的输入检查值，[B 组执行逻辑](../tools/task4_6_model.py#L111)在构造任务时使用 1.0。完整策略的实际供给由[预算模型](../tools/task4_10_policy.py)计算。

## 三、CPU 竞争实验与数据依赖

[CPU 报告](task4_24b.md)和[采集计划](../results/task4_24b/measure/plan.json)记录环境、数据摘要、运行顺序与完整命令。原测量使用独立的 Python 3.13.9、CPU PyTorch 2.9.1、torchvision 0.24.1、NumPy 2.2.6、Pillow 12.1.0、psutil 7.2.2 和 tiktoken 0.12.0。验证已存时钟无需重建此环境。重新测量需另备 Imagenette v2、WikiText-103、分词缓存及相应本地目录。原始图片、文本和环境没有打包。

[事前补测规则](../results/task4_24b_response/plan.json)仅检查 AugMix、在线分词和预分词的 4、8 进程条件。任一预测误差中位数超过 15% 就对原 W1、W2 追加实际执行速率替换，保留策略预测。已触发五项。补测的 [48 次运行](../results/task4_24b_response/runs.csv)和[作业时钟](../results/task4_24b_response/jobs.csv.gz)均可离线复算。

## 四、归档范围

主表可从作业级记录独立复算。新的验证窗口另支持单次调度回放。论文资料包未收录用于历史批量任务调度的全部中间清单和逐轮日志，不能直接在空环境运行所有旧编号的批量脚本或回查每个历史物理卡槽。附录的敏感性分析保留最终比较表及适用范围，不计入 600 次回放。第三方 trace 的衍生窗口保留 [CC BY 4.0 署名](../results/task4_20_source/ATTRIBUTION.md)。
