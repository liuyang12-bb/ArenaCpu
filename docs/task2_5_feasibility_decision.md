# Task 2.5 可行性决定

**选择 B。** 现有数据支持有边界的 CPU/GPU 量级分析和离线敏感性检查。要让模型具备可验证的 AP-aware 瓶颈预测能力，还需要对齐输入、补足计划与节点资源信息，并校准平台差异。未开始 Task 3。

| 决策问题 | 本阶段结论 | 证据级别 |
| --- | --- | --- |
| CPU 数据供给会限制部分 GPU/AP 配置吗 | 在现有 96 像素 JPEG 和暖缓存条件下，两组长窗供给均覆盖全部有效 Wide-ResNet GPU timing 的需求。真实作业是否受限仍未知。 | CPU 测量 `measured`，跨负载比较 `illustrative` |
| 哪些模型或 GPU 配置更可能先触及供给上限 | 同一 CPU 成本假设下，GPU samples/s 最高的行需求最高。它们也未超过已测 loader 能力。没有识别出实际被 CPU 限制的 GPU/AP 组合。 | `illustrative` |
| 高性能 GPU 是否更容易受限 | 在相同输入负载和 CPU 配额下，更高可消费吞吐意味着更高供给压力。不能仅按 GPU 产品型号下结论，batch、模型、放置和并行度也改变每迭代时间。 | 比例关系 `derived`，现实含义待校准 |
| GPU 数量是否改变 CPU 需求 | 有效 GPU 吞吐会随卡数和布局变化。总 CPU 需求随吞吐变化。节点需求还取决于输入份额和共享，不能按每卡固定 CPU 推导。 | 样本/s `derived`，节点配额 `illustrative` |
| CPU 约束会改变 Arena GPU 配置排序吗 | 在当前示意数据中未观察到 CPU 裁剪。因此没有支持排序翻转的证据。共同吞吐上限可产生并列，只有可验证的配置相关上限或可行性差异才可能翻转。 | `derived` 与 `illustrative` |
| 当前 Wide-ResNet CPU 工作负载是否精确匹配 | 不匹配。Arena 训练与 profiling 路径是 224×224 NHWC 合成输入，CPU Benchmark 是 96×96 float32 NCHW 真 JPEG 处理。 | 官方代码 `derived`，CPU 观测 `measured` |
| 主机内存能否制约节点可行性 | 单 loader 的 RSS、私有提交、结束 USS 和共享缓冲容量均有证据。缺少每节点 loader、读取 Rank、共享页归因和资源预算，无法确认实际节点失败或余量。 | 单进程树 `measured`，节点账目 `illustrative` |
| 当前数据足够进入 Hybrid Performance Model 吗 | 可用于明确标注假设的探索性校准和单元量级检查。不能拿这些数据做真实 AP/GPU 排序、节点 RAM 约束或 GPT 端到端结论。 | `illustrative` |

## 进入下一阶段前的校准建议

1. **定义目标输入。** 研究应先指定实际的 Wide-ResNet 224×224 样本来源、解码与变换、dtype/layout、局部批到全局步的关系。在相应批次、文件缓存与存储边界重测 CPU/RAM，并保留现有 96 像素曲线作参考。不能按像素数直接放大 CPU 成本。
2. **补足可关联的计划和读取部署。** 对每一行 GPU timing，取得可核验的计划 ID、每 stage 的层区间和 mesh、microbatch 数、输入分片和每节点 loader/worker 数。只有 `optimal` 标量或并行度三元组的行可继续做粗粒度统计。
3. **确定节点预算和共享口径。** 获取目标 GPU 节点的 CPU 实际可用配额、目标 OS/CPU 的成本校准、CPU 与 I/O 共置记录，以及按同一方法去重后的 RAM。GPU 显存、Ray 注册量和进程树 RSS 分别记录不同资源。
4. **GPT 单独管理。** 保留 Online 和 Preprocessed 的独立 CPU Benchmark。只有取得 GPU 数据的模型、layout/AP、序列长度/有效 token、批次、计时窗口和语料语义后，才评估 GPT 是否可接入。无需 BERT 替代，也不把它混入本次 Wide-ResNet 判断。

完整证据见[长窗口验证](task2_5_long_window_validation.md)、[数据语义对齐](task2_5_arena_workload_alignment.md)、[CPU 需求分析](task2_5_cpu_demand_analysis.md)和[内存映射](task2_5_memory_mapping.md)。Arena 源码、性能数据库、调度搜索空间、Task 1 和 Task 2 原始文件保持不变。
