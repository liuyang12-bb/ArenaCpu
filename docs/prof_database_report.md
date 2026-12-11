# Arena GPU 性能数据库审计

## 文件和结构

本报告以 `ae-eurosys` 的 `87b09e9109158e351803a940ef089b75d581485a` 为准。`repos/arena/database/prof_database.pkl` 存在，9,417 bytes，SHA-256 `1fa77d5df09f0d4201d496fd7ced21e28ca9e93bfa0dfa246bd07a0ddf4e3e88`。Git blob 与 `HEAD:database/prof_database.pkl` 的 `2d17b49e83d7425e7605142b372fb67d6ba3f845` 一致，非 LFS 指针。pickle 协议 4，`STOP` 位于最后一字节。扫描没有发现类或全局对象引用，只有字典、字符串、浮点数和协议维护指令。Python 3.10.10 与 3.13.9 均已读取，无需 NumPy 或官方训练栈。脚本固定这份官方 Artifact 中三份受信 pickle 的 SHA-256，并在反序列化前检查 opcode 与文件尾；不接收任意用户提供的 pickle 路径。

| 层级 | 实际类型和含义 | 例子 |
| --- | --- | --- |
| 根 | `dict[str, dict]`，唯一键 `optimal` | `db['optimal']` |
| 模型配置 | `dict[str, dict]`，键为 `{model_name}_{param_num}_{batch_size}` | `wide_resnet_1B_256` |
| 硬件配置 | `dict[str, float]`，键为 `{devices_name}_{hosts}_n_{devices_per_host}_d` | `2_a40_2_n_2_d` 表示 2 台节点各 2 张 A40 |
| 叶子 | Python `float`，端到端单次迭代时间，单位秒 | 上述样本为 `15.487151145935059` |

设备名中的 `2_a40` 保留为原始标签。在主库中该前缀数字与 `_n_` 前的节点数一致。GPU 总数以 `hosts × devices_per_host` 计算。一个模型配置可以有多条不同 GPU、数量或放置的记录。例 `wide_resnet_1B_256` 有 13 条，4 张 A100 分别有 `1_a100_1_n_4_d`（10.273365 s）和 `2_a100_2_n_2_d`（10.297954 s）。主库没有吞吐量字段，`db_querier.py` 用全局 batch size 除以秒数，单位样本/秒，Arena 查询舍入到三位小数。独立导出保持计算精度。该单位不会自动等同 tokens/s，也不能通过求和无损比较不同训练任务的计算量。

所有层级的键、按型号与数量的计数、典型记录、缺失键和 SHA-256 可查阅 [检查 JSON](../data/arena/prof_database_inspection.json)。[主库平铺 CSV](../data/arena/optimal_records.csv) 共 329 行记录。

## GPU 和模型覆盖

| GPU 键 | 1 张 | 2 张 | 4 张 | 8 张 | 16 张 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a100` | 5 | 16 | 38 | 18 | 0 |
| `v100` | 4 | 13 | 21 | 21 | 27 |
| `a40` | 9 | 34 | 27 | 24 | 18 |
| `a10` | 1 | 7 | 15 | 17 | 14 |

数字是原始记录数，包含哨兵值和相同 GPU 数的不同放置。

| 模型族 | 参数规模 | 全局 Batch Size | 模型配置 / 性能记录 |
| --- | --- | --- | --- |
| `wide_resnet` | 500M、1B、2B、4B、6.8B | 256、512、1024 | 15 / 83 |
| `bert` | 760M、1.3B、2.6B、6.7B、15B、39B | 128、256、512；39B 仅 128 | 16 / 108 |
| `moe` | 690M、1.3B、2.4B、10B、27B | 256、512、1024 | 15 / 138 |

主库含 Wide-ResNet，无 GPT 键。BERT 不应当作为 GPT 的替代数据。源码有 `runtime/crius_worker/jax/model/gpt_model.py` 等 GPT runtime 文件，论文也有 GPT 实验，但两者都不能证明此数据库含 GPT 吞吐量。

## 来源与缺失

- **主库归属。** `db['optimal']` 与 `runtime/jaxpr/prof_log/optimal/prof_database_opt.pkl` 反序列化后逐项相等。`database/gen_prof_database.py::_process_optimal()` 映射键并直接保存该类标量。Artifact 的 `--optimize_with_alpa` 路径由 `runtime/jaxpr/runtime_profiler.py::optimize_thr_with_alpa_enabled()` 搜索 AP、实际训练并返回迭代时间。因而主库可标记为官方提供的 Alpa 优选 AP 迭代时间分区。这个版本没有逐条实验日志 ID、计划、测量方法字段，无法独立追溯每条值的原始执行。`optimal` 指 Artifact 的类别，不能证明全局最优。
- **README 与文件内容差异。** [官方 README §2.3](https://github.com/sjtu-epcc/arena/tree/ae-eurosys#23-large-scale-simulated-scheduling-experiments) 描述了 Arena 估计、DP profiling 和 Alpa 搜索数据。实检主库只有 `optimal`，没有生成脚本所描述的 `all` 和计划叶子。不同来源分布在附带目录里。`database/dp_mem.json` 是 DP 显存数据，不是 CPU/RAM 数据，也不是 DP throughput。`runtime/jaxpr/prof_log/ground_truth/` 另有 3 个 Wide-ResNet 文件。本报告没有将它们合并到主库，也没有重跑任何 GPU profiling。
- **主库空洞。** 以 46 个实存模型键 × 23 个实存硬件键作明确的覆盖参照，共 1,058 个格点。729 个无键，11 个已存值为 `-1.0`，318 个为有限正值，其中 `wide_resnet_6.8B_512 / 4_a40_4_n_2_d` 为 357.230560 s，超过 Arena 300 s 模拟调度间隔。由 `query_db` 的时间过滤条件，它不能作为模拟器的有效命中；独立工具仍保留这条正值。覆盖参照用来量化稀疏性，无键不一定代表 OOM 或官方计划测量过该组合。主库没有 AP ID、stage 切分、DP/TP degree、microbatch 或分阶段耗时，也没有主机 CPU/RAM 数据。
- **附带估计数据。** `runtime/jaxpr/prof_log/estimate_all/prof_database_est.pkl` 是独立的 Arena 估计来源，有 54 个模型键、549 个 model/device 组合，包含 2,228 个带 `(PP, DP, MP)` 的条目（2,054 有限正值、174 条 `Inf/NaN`）和另外 120 个 `-1` 哨兵（8 个布局，每处 15 个）。有效及非有限计划记录覆盖 `a100/a40/a10`、1/2/4/8/16 卡，共 35 种并行度三元组。此文件也含 Wide-ResNet，无 GPT、V100。2,048 个不同的 `(model_key, device_key, degrees)` 中 180 个各对应两个条目。布局标签 `1_a100_2_n_2_d` 的名义前缀与数量字段不一致，导出和查询保留原键并用 `2_n_2_d` 计算 4 张，不自动并入 `2_a100_2_n_2_d`。详见 [估计 CSV](../data/arena/arena_estimate_records.csv) 和检查 JSON 中的布局、哨兵及计划清单。非有限数值在导出中为空，状态列保存 `inf`。

## 精确查询与索引

`query_performance(model_name, gpu_type, num_gpus, parallel_plan, *, device_key=None)` 使用完整模型键（包含规模和 batch）及小写 GPU 键。`parallel_plan='optimal'` 指向主库的分区，结果中的 `parallel_degrees` 为 `null`。输入三元组 `(PP, DP, MP)` 时仅从附带的估计数据查精确并行度。可再传 `device_key` 过滤放置。此接口按 `(完整模型键, GPU 型号, GPU 总数, 来源内的计划选择器)` 建索引，命中多条时全部返回，估计条目的 `list_index` 保留源文件位置。结果有 `found`、`not_found`、`unavailable` 三种状态。缺键不会用其他型号、布局、规模或计划回填，非有限和非正记录没有吞吐量。

```powershell
python -B tools/query_prof_database.py wide_resnet_1B_256 a40 4 optimal --device-key 2_a40_2_n_2_d
python -B tools/query_prof_database.py moe_2.4B_512 a100 2 1,2,1
python -B tools/query_prof_database.py gpt_1.3B_256 a40 4 optimal
```

第一条得 16.529831573781262 样本/秒，第二条得两条估计记录，第三条返回 `not_found`。四元组可以查询主库的 `optimal` 类别或附库中精确的并行度，但不能在两者之间反推关联，也无法唯一标识完整 AP 计划。若未来需要比较不同 stage 切分、stage mesh 或 microbatch，应为每个计划保留稳定 ID、具体布局、上述元数据和原始来源，再由 `(model_key, gpu_type, hosts, devices_per_host, plan_id)` 索引。`list_index` 只可作为当前固定文件中的行定位。
