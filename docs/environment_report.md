# Arena Task 1 环境报告

## 下载与版本

2026-12-10（UTC−05:00），按 [EuroSys ’26 Artifact README](https://github.com/sjtu-epcc/arena/tree/ae-eurosys#13-how-to-access) 执行 `git clone --recursive --branch ae-eurosys https://github.com/sjtu-epcc/arena.git hetero-arena/repos/arena`。首次在沙箱内因 GitHub DNS 解析失败，获准联网后相同克隆命令退出 0。`origin/HEAD` 与本地均指向 `ae-eurosys`，提交为 `87b09e9109158e351803a940ef089b75d581485a`，提交说明为 `Update Zenodo link`。作者提供的归档是 [Zenodo 18870526](https://zenodo.org/records/18870526)。许可证以仓库 [LICENSE](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/LICENSE) 为准，为 Apache-2.0。

递归克隆完成主仓库检出，但上游子模块元数据不一致。`git ls-tree -r HEAD` 的唯一 gitlink 是 `traces/elasticflow-traces`，指向 `277ed24d0e908c31a1c98145819e2e3853d8ac00`。它在 `.gitmodules` 中没有 URL 映射，目录为空，`git submodule status --recursive` 报 `fatal: no submodule mapping found in .gitmodules for path 'traces/elasticflow-traces'`。`.gitmodules` 声明的 `runtime/external/cupti_profiler` 已以普通文件纳入 Git，`runtime/external/habitat-cu116` 在该路径无条目，另有普通文件目录 `runtime/jaxpr/cpp/external/habitat-cu116`。本次直接读取主仓库已提交的 `traces/simulate_trace_philly.csv`，无需修补子模块映射。`git fsck --full --no-dangling` 无错误。Git LFS 3.7.1 已安装，`git lfs ls-files --all --long` 无条目，数据库未设置 `filter=lfs`，为普通 Git blob，工作树内容的 blob hash 与 HEAD 相同。

## 主机测量

| 项目 | 实测或探测结果 |
| --- | --- |
| 操作系统 | Windows 11 x64，10.0.26300（Python `platform` + Windows API） |
| CPU | AMD Ryzen 7 6800H with Radeon Graphics，8 物理核、16 逻辑处理器 |
| 主机内存 | OS 可见物理内存 14,702,026,752 bytes（13.69 GiB），采集瞬间可用 784,252,928 bytes（0.73 GiB），随系统负载变化 |
| 磁盘剩余 | 采集时 D: 92,476,112,896 bytes（86.13 GiB），C: 12,903,247,872 bytes（12.02 GiB） |
| Python | 系统 PATH 为 3.13.9，另找到 3.10.10 和 3.11.2；未找到 3.8。`py -0p` 未列出解释器，使用已知的 3.10.10 完整路径 |
| 环境隔离 | 未发现 PATH 上的 Conda 或 Docker。WSL 查询返回 `Wsl/E_ACCESSDENIED`，未验证已安装发行版；使用 `hetero-arena/.venv-arena`，`include-system-site-packages = false` |
| CUDA / GPU | `nvidia-smi` 实际发现 NVIDIA GeForce RTX 3060 Laptop GPU、6,144 MiB、驱动 546.30；报告驱动支持 CUDA 12.3。PATH 未找到 `nvcc`，未证实 CUDA Toolkit 已装。未安装 CUDA，运行将 `CUDA_VISIBLE_DEVICES` 设为 `-1` |

沙箱内 CIM 探测不可用。CPU 型号来自注册表，核心数和可见物理内存来自 `GetLogicalProcessorInformationEx` 与 `GlobalMemoryStatusEx`。没有复用其他项目的虚拟环境。

## 依赖选择与兼容处理

完整 Artifact 是 Linux、Conda、Python 3.8、CUDA 11.8 的 GPU 工作流，见 [官方 Dockerfile](https://github.com/sjtu-epcc/arena/blob/87b09e9109158e351803a940ef089b75d581485a/runtime/profile_cu118.Dockerfile)。Task 1 在现有 Windows 上采用 Python 3.10.10，保留 Artifact 明确固定的 `numpy==1.23.5`。没有用 Python 3.13 替换它。其余模拟相关依赖在 Dockerfile 未锁版本，本次选择有 Windows CPython 3.10 wheels 的版本并保存完整 [依赖锁](../requirements.cpu-win.lock.txt)。`pip check` 通过。

| 功能 | 依赖及边界 |
| --- | --- |
| 独立数据库解析和查询 | Python 标准库即可，测试了 Python 3.10.10。初检亦在 Python 3.13.9 反序列化成功 |
| 原始模拟器、CSV、数值计算 | NumPy 1.23.5、pandas 2.0.3、orjson 3.10.7 |
| 启动时导入绘图模块 | Matplotlib 3.8.4、statsmodels 0.14.2；非绘图运行仍会导入，使用 `Agg` |
| 启动时导入其他策略 | CVXPY 1.5.3。`GavelSched` 求解路径写死 `cp.CPLEX`，Sia 求解路径还有独立的求解器要求。本次只跑 Arena/Crius 和 FCFS，未验证优化器策略。当前 CVXPY 可见 CLARABEL、ECOS、ECOS_BB、OSQP、SCIPY、SCS |
| 真实 profiling、搜索、训练 | `runtime/jaxpr/runtime_profiler.py`、`runtime/crius_worker/` 等牵涉 Alpa、JAX/JAXLIB CUDA、Ray、CUPTI、NCCL 等。Dockerfile 的 `jaxlib==0.3.22+cuda113.cudnn820` 面向官方 CUDA 流程；这些包不属于已验证的离线模拟调用链，没有安装或替换 |

沙箱内首次 pip 解析因网络连接超时失败，随后获准从 PyPI 安装预编译 wheels。Windows 直接启动 `simulator.py` 在读数据库前以 `0xC0000005` 退出。两套 OSQP（1.1.3、0.6.7.post3）均复现，`OPENBLAS_NUM_THREADS=1` 也未修复。故障链为 `simulator.py` → `baselines/gavel_sched.py` → `cvxpy` → OSQP 原生初始化，见 [初始堆栈](../results/arena_baseline/import_diagnostics.log) 和 [版本调整后的堆栈](../results/arena_baseline/import_diagnostics_pinned.log)。最后保留已验证的 OSQP 0.6.7.post3，Windows 启动器在 Arena 导入 pandas 之前预加载 CVXPY，再用 `runpy` 运行同一个官方入口。未替换求解器或任何 Arena 符号。未进一步验证 DLL 冲突的底层原因，操作系统和包版本变化后可重新验证是否仍需预加载。
