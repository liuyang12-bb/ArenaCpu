# 实验数据和复算范围

主报告对应 Task 4.5。代码、实验协议、各阶段汇总和重建主报告所需的输入与记录位于 Git 仓库。论文版报告中的复算说明记录的是研究进行时的本地分支。现有发布快照的代码见 [2d9437e](https://github.com/liuyang12-bb/ArenaCpu/commit/2d9437eae241323a192b922209b615b6f0a03027)，结果及冻结文件见 [de675ea](https://github.com/liuyang12-bb/ArenaCpu/commit/de675ea9e5eae7b8d118a845aae4db23991df154)。

## 复算主报告

使用 Python 3.10 或更高版本，在克隆后的仓库根目录运行下列命令。脚本仅需 Python 标准库和仓库中的记录。无需 GPU、训练图片和外部日志分包。脚本会重建报告目录中的派生数据，不改写模拟器和原始日志。

```powershell
python -B -X utf8 reports/paper/scripts/recompute.py
python -B -X utf8 reports/paper/scripts/evidence.py
python -B -X utf8 reports/paper/scripts/phase.py
```

发布前从 Git 快照独立核对了 8 个窗口、1,317 项统计记录。复算后的 [汇总表](../reports/paper/arena_resource_aware_results.csv)、[阶段分解](../reports/paper/phase.csv) 和 [未完成作业曲线](../reports/paper/unfinished.csv) 与报告原表逐字节一致。

重绘报告所需的字体和软件版本见 [复算说明](../reports/paper/reproduction.md)。从头生成完整模拟则需要 [Task 4.5 复现文档](../docs/task4_5_reproduce.md) 中列出的历史阶段输入及 Arena 制品。

## 额外归档

[archives.csv](archives.csv) 给出各个历史日志分包的文件名、大小、SHA-256 和文件数。[contents.csv](contents.csv) 可按原始路径反查分包及文件哈希。两张表是完整性索引，仓库源码下载包未包含这些额外 ZIP 文件。

逐轮回放、作业明细和运行日志按阶段分包，保留原始相对路径。归档排除了本地环境、下载的数据集、临时缓存、未完成的试跑和带本机用户路径的环境测试日志。输入和受冻结清单约束的文件保留原始字节，复算前不应统一转换换行符。
