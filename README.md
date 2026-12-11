# Arena CPU-only 复现与数据库审计

Task 1 使用 EuroSys 2026 官方 `ae-eurosys` 分支（`87b09e9109158e351803a940ef089b75d581485a`）。官方仓库保存在 `repos/arena/`，原始源码、trace 和数据库均未修改。实验基线从 Windows 中隐藏 GPU 运行。

## 从 GitHub 获取源码

仓库用 Git 子模块记录 Arena 官方提交。下载后，从仓库根目录检出这一固定版本：

```powershell
git clone https://github.com/liuyang12-bb/ArenaCpu.git
cd ArenaCpu
git submodule update --init -- repos/arena
```

只初始化外层 Arena 子模块即可。Arena 上游的嵌套 gitlink 缺少 URL 映射，Philly 模拟无需该数据。虚拟环境请按[环境报告](docs/environment_report.md)在本地创建。公开版运行清单和日志用 `${PROJECT_ROOT}`、`${USER_HOME}` 代替本机绝对路径，原始测试指标保持原样。

## 交付文档

| 文档 | 内容 |
| --- | --- |
| [环境报告](docs/environment_report.md) | 版本、许可证、子模块和 LFS、本机检查、独立环境和 Windows 启动兼容 |
| [性能数据库报告](docs/prof_database_report.md) | 结构、覆盖、缺失、来源、精确查询与计划身份限制 |
| [源码调用图](docs/arena_code_map.md) | Grid/Proxy Plan、数据库访问、GPU 放置和作业生命周期 |
| [模拟复现报告](docs/arena_reproduction.md) | 命令、配置、日志、结果、时长和重跑校验 |

`data/arena/` 保存解析后的 JSON、主库与估计 data CSV。`results/arena_baseline/` 保存模拟配置、运行清单、原始日志、`.npy` 指标及 [汇总](results/arena_baseline/summary.json)。没有重复存放原始 pickle。

## 快速使用

下列数据库工具只要求 Python 标准库，`--export` 把解析结果保存到 `data/arena/`。

```powershell
python -B tools/inspect_prof_database.py --export
python -B tools/query_prof_database.py wide_resnet_1B_256 a40 4 optimal
python -B tools/query_prof_database.py moe_2.4B_512 a100 2 1,2,1
python -B -m unittest discover -s tools -v
```

`optimal` 选择主文件中的类别，其具体 AP 计划未知。数字三元组选择独立 Arena 估计文件。查询采用全量模型配置键和精确硬件键，缺失配置没有默认回退。模拟复现入口见[复现报告](docs/arena_reproduction.md#运行方法)。

**结论 B。** 原版 Arena 和 FCFS 可用官方 Philly trace 进行 CPU-only 模拟。依赖隔离、Windows 导入顺序以及计划级和 GPT 数据缺口均已记录。未实现 CPU 数据管线 benchmark、混合性能模型、CPU/RAM 约束或新调度策略。
