# Task 2 实验设计

[实测报告](task2_benchmark_report.md) · [数据字典](task2_data_dictionary.md)

## 研究边界

本实验测量主机数据加载、预处理和批组装的输出速率、CPU 时间与主机内存。在 AMD Ryzen 7 6800H 上独立运行，全程不执行模型前向、反向或 GPU profiling。复用 Task 1 的 GPU 数据审计结论。Arena 原始代码、数据库、调度器和 Task 1 结果均保持原样。

## 数据与计算

| 场景 | 真实输入 | 定时操作、输出和计数 |
| --- | --- | --- |
| Wide-ResNet JPEG | [fastai Imagenette 160](https://github.com/fastai/imagenette) 训练集的 9,469 张 JPEG。压缩包 99,003,388 B。 | 本地打开→读取→Pillow JPEG 解码到 RGB→保长宽比、短边 112 像素的双线性 resize→随机 96×96 crop→概率 0.5 水平翻转→ImageNet mean/std 归一化→连续 CHW float32 张量→堆叠为 NCHW。输出计量为 images/s。 |
| GPT Online | [WikiText-103 raw test 固定快照](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet) 的 4,358 行，实际使用 2,891 条去除两端空白后非空的文本。Parquet 732,610 B。 | 读取索引对应的 UTF-8 文本→解码→用 [tiktoken GPT-2 BPE](https://github.com/openai/tiktoken/blob/main/tiktoken_ext/openai_public.py) 实时分词→文档末尾添加 EOT→按固定顺序分割和跨文档打包→写入 `(8, sequence_length)` int32。按产出的有效 tokens/s 和 sequences/s 计量。 |
| GPT Preprocessed | 同一语料、同一 GPT-2 tokenizer、同一文档顺序。预处理文件共 280,744 个 int32 ID，含 EOT。 | 读二进制 ID→切分和打包→组装同样的批。文件转换成本单独在数据准备阶段发生。 |

[Imagenette 清单](../data/cpu_benchmark/wide_resnet/manifest.json) 及 [WikiText 清单](../data/cpu_benchmark/gpt/manifest.json) 保存准确 URL、字节数、源文件 SHA-256，以及用于验证的派生 SHA-256。两份源归档的 SHA-256 分别为 `64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5` 和 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`。两份官方 GPT-2 编码文件也校验 SHA-256 并在准备阶段缓存。原始归档和可再生的输入没有入 Git。运行前在 D 盘检查可用空间，约 91.8 GB。

GPT 两种场景使用同一份文档长度和随机读取索引。Online 即便已知文档长度，每次命中文本仍会真正执行 BPE 并检查长度。切在批边界的文档可能多次编码。输出计数以每批实际交付的范围为准，独立记录重复参与编码的源 token 数。所有序列满长，允许跨文档，EOT 界定文档，语料末尾循环。该场景没有 padding、mask 构建、shuffle buffer、网络存储或训练消费端。图像 shuffle 固定，增强种子由样本逻辑位置确定。每次正式测量从同一逻辑起点出发，重复批次和有效产出均进入计数。

## 实验矩阵

| 控制量 | 取值 |
| --- | --- |
| 物理核亲和性 | 1、2、4、6、8 个物理核，每核只允许一个逻辑处理器 |
| SMT 扩展 | 12、16 个逻辑处理器，先包含全部八个物理核，再加入 SMT 同核线程 |
| Worker | 0、1、2、4、8，各进程共用同一 affinity mask |
| 图像 batch size | 32、64、128。有 Worker 时 prefetch 2 或 4，无 Worker 时记空值 |
| GPT | Online/Preprocessed 分开。序列长度 512 或 1,024，batch 恒为 8 条序列。有 Worker 时 prefetch 2，无 Worker 时记空值 |

图像 189 个配置，GPT 每个场景 70 个，共 329 个配置和 1,645 次计划测量。数据随机种子为 `20261211`，试验排序种子为 `41591`。先安排代表性配置，再扩展至完整网格。每个分组独立按重复轮次随机打乱，原始顺序见 [计划](../results/cpu_benchmark/plan.json)。同一时间仅执行一项正式测量。每次新建独立 Python 进程，Windows x64 用 `GetLogicalProcessorInformationEx` 检查 8 物理核、16 逻辑线程的分组。主进程和每个 Worker 都设置并回读 CPU affinity。用 `spawn` 和 Python 主入口保护。自实现 FIFO loader 的共享内存缓冲区每 Worker 容量等于 prefetch 配置，主进程按序消费已组装的张量。Worker 为 0 时主进程直接执行全部步骤。该实现使用 Pillow 和 NumPy，无 PyTorch DataLoader。

## 测量与复现

六个先导配置验证真实输出、预热和 Windows 子进程启动后，正式计划采用 **至少 0.75 s 预热、至少 1.5 s 测量**，每次至少输出 512 张图或 16,384 个 token，每个配置重复五次。根据用户允许的窗口调整，以覆盖全部网格。包含开始投递和收尾消费，最后一个批次可能延长窗口。进程启动、初始化、预热和退出排除在吞吐窗口之外。内存采样有开头、每 0.25 秒、结尾观测。类库内部线程上限为一。`warmup_seconds` 和 `measurement_seconds` 是请求值，实际值单独记录。短窗与 warm-cache 结果不能证明长时间持续性能，或推断冷盘读速。测量期间未安排其他 CPU 密集型实验。后台进程无法完全隔离，相关代理指标保留在原始数据。

正式 CPU 时间由主进程和全部常驻 Worker 的 `user + system` 边界差值求和。每阶段的累计墙时用于定位成本。多进程可同时执行，阶段累计值不能直接相加来替代端到端墙时。内存使用进程树 sampled RSS，以及 Windows private commit 和结束时 USS。RSS 汇总可能重复计算共享页。电源活动方案为 Balanced，未记录温度或动态频率。详细约定见[数据字典](task2_data_dictionary.md)。

在仓库根目录以 PowerShell 运行。正式实验使用 Windows 11 10.0.26300 和 CPython 3.13.9 独立虚拟环境。系统可见内存 14,702,026,752 B（约 13.69 GiB），计划生成时可用 2.42 GB。NumPy 2.2.6、Pillow 12.1.0、tiktoken 0.12.0、psutil 7.2.2、PyArrow 21.0.0、Matplotlib 3.10.8。PyTorch 与 torchvision 未安装，版本字段为空。`python` 应指向预定的 3.13 解释器。安装和首次准备需要访问依赖源与公开数据站点。

```powershell
python -m venv .venv-cpu-benchmark
$py = ".\.venv-cpu-benchmark\Scripts\python.exe"
& $py -m pip install -r benchmark/requirements.lock.txt
& $py -m pip check
& $py -B -m benchmark.prepare_data --download
& $py -B -m unittest discover -s benchmark/tests -v

& $py -B -m benchmark.common.runner plan results/cpu_benchmark/replay/plan.json
& $py -B -m benchmark.common.runner run results/cpu_benchmark/replay/plan.json
& $py -B -m benchmark.analysis.aggregate --results results/cpu_benchmark/replay --processed data/cpu_benchmark/replay
& $py -B -m benchmark.analysis.plot_cpu_scaling --summary data/cpu_benchmark/replay/summary.json --figures results/cpu_benchmark/replay/figures
& $py -B -m benchmark.analysis.compare_workers --summary data/cpu_benchmark/replay/summary.json --figures results/cpu_benchmark/replay/figures
& $py -B -m benchmark.analysis.memory_analysis --summary data/cpu_benchmark/replay/summary.json --figures results/cpu_benchmark/replay/figures
```

已有计划可重跑同一 `runner run` 命令续测，已成功的 run ID 会被跳过。不同主机或软件环境应生成新计划。要验证长窗口，给一个新目录的 `plan` 增加 `--warmup 30 --measurement 60`，再对该计划执行 `run`。针对少数配置做后续长窗验证时，保持输入、种子和所有配置相同，并单独归档实验。
