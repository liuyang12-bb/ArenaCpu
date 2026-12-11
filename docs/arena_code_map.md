# Arena 源码与性能预测调用图

以下路径相对于 `repos/arena`，行号对应 `ae-eurosys` 提交 `87b09e9109158e351803a940ef089b75d581485a`。Arena 策略在 CLI 中保留 `crius` 名称。

## Grid 与 Proxy Plan

按 [论文 §3.2–3.4](https://arxiv.org/html/2403.16125) 定义，每个 Grid 固定作业 \(J_i\)、GPU 数 \(n\)、GPU 类型 \(m\) 和流水线 stage 数 \(s\)。Grid 内搜索层到 stage 的切分、stage 的 GPU 分配、stage 内并行方式。Artifact 把 Grid 称作 `Cell`，实现还携带节点数、每节点 GPU 数和模型设置，用于区别放置。该 CLI 只枚举 2 的幂作为 stage 数，论文的概念定义可以讨论更宽的空间。

| 路径与符号 | 输入 | 输出和下一步 |
| --- | --- | --- |
| `runtime/jaxpr/crius_cell_profile.py:34` `gen_cand_cell_prof_configs()` | `devices_name`、主机数、每机 GPU、模型规模、全局 batch、microbatch | 计算 `num_devices`；生成 `1,2,4,…,num_devices` 个 stage 的 `ProfileConfigs`（每种 stage 数一个 Cell）。`profile_one_cell()` 调 `profile_once(estimate_e2e=True)` |
| `runtime/jaxpr/runtime_profiler.py:1840` `estimate_one_cell()`、`:714` `load_model_and_generate_sharded_hlo()` | `InputConfigs`，stage 数、Cell 策略与剪枝参数 | 建立 `Cell`、`PipelinePlanner`，将模型转 Jaxpr，生成逻辑/物理 mesh 和 sharded HLO |
| `runtime/pipeline/planner.py:347,611,661,835,1178` `PipelinePlanner._alloc_layer_gpu_fracion()`、`cluster_layers_into_stages()`、`_auto_cluster_layers_into_stages()`、`_gen_auto_pipeline_plan()`、`_infer_min_intra_stage_comm_fixed_plan()` | 层 FLOPs、访存、设备规格、stage 数、可选 sharding | Roofline 估计负载，按负载分配 GPU 份额，枚举层切分并约束 GPU 数量，结合计算负载偏差、通信与显存限制筛选，写出 pipeline plan 和 stage shape hints |
| `runtime/cell/cell.py:228,310,448` `Cell.enum_parallel_plans()`、`_enum_parallel_plans_auto()`、`gen_pareto_plan_set_for_tuning()` | 候选 stage 切分、GPU 分配、逻辑 mesh、microbatch、planner hints | 论文以计算偏差和通信负载的 Pareto 前沿选 proxy。实现把 Pareto 候选写入 tuning database，`auto` 分支根据 hints 给选定切分构造一套 stage shapes，以 stage 内及附加通信成本贪心选择。`minimal` 和 `uniform` 是另两个枚举分支 |
| `runtime/jaxpr/runtime_profiler.py:1045,1560` `parse_hlo_and_profile_xla_ops()`、`constr_e2e_pipeline_iter_time()`；`runtime/jaxpr/crius_cell_profile.py:76,103` `profile_one_cell()`、`main()` | HLO 算子、分片、单设备实测或通信模型、microbatch | 对候选做分解 profiling 并组合迭代时间。`auto` 每个 Cell 只保留一个被 profile 的计划，遍历 Cell 选最小迭代时间，将 `selected_cell_num_stages` 写进 tuning database |
| `runtime/jaxpr/runtime_profiler.py:1723,1760` `measure_thr_with_alpa_enabled()` 和 `optimize_thr_with_alpa_enabled()` | 指定训练配置和设备 | 前者直接测量给定计划，后者搜索优化 AP 后测量。属于 GPU 运行路径 |
| `runtime/jaxpr/prof_log/parse_raw_data.py:25` `merge()`；`database/gen_prof_database.py:73,98` `_process_optimal()`、`_process_estimate()` | 各硬件、模型的离线日志或中间 pickle | 合并与整理性能记录。文档描述的完整结构有 `all`（以并行度为键）和 `optimal`（每个模型和硬件一个标量）。当前生成代码有调试 `exit(0)`，未运行或用其覆盖官方数据 |

Proxy plan 是同一 Grid 内对调度足够精确的候选。跨 Grid 的选择依靠候选性能。运行时还可用选定 stage 数和 Pareto hints 裁剪搜索。上表是 GPU 侧 planner/profiler 的源码路径。Philly 模拟只读取离线标量，既不调用这些函数生成 Grid，也不从 `optimal` 找回 Proxy Plan。

## 离线查询、调度和放置

| 路径与符号 | 主要输入 | 主要输出和调用关系 |
| --- | --- | --- |
| `db_querier.py:27,46,57,65,80` `QueryConfigs`、`ProfData`、`DatabaseQuerier` | 主机数、每机卡数、GPU 类型、模型族、参数量、全局 batch、`only_opt/only_dp/search_max` | 载入 `database/prof_database.pkl` 和 `database/dp_mem.json`。`ProfData` 可以带迭代/计算/通信耗时及并行度，不代表这些字段在主库有值 |
| `db_querier.py:87` `DatabaseQuerier.query_db()` | `QueryConfigs`、`force_opt` | 返回 `(is_feasible, throughput, prof_datas)`。先组装模型和硬件键，缺失时按顺序试同卡数的最佳放置，再试同放置的更大模型；`only_opt` 和 `search_max` 分支对相应回退使用 `0.9^迁移级数` 或 `1.8^模型规模步数`，`only_dp` 丢弃这两个缩放因子。吞吐量是 `round(batch_size / seconds, 3)`，正值且迭代时间不超过 300 s 才有效。非 Crius 等路径可结合 `dp_mem.json` 与 GPU 显存做 OOM 检查，`force_opt=True` 跳过该检查 |
| `db_querier.py:210–351` `query_db()` 三分支 | 同上 | `only_opt` 读标量，返回 `prof_datas=None`。`only_dp` 优先查 `all` 的 `(1,num_gpus,1)`；若主库只有 `optimal` 则回退到标量，其 DP 标签属于调用分支构造的描述，并非数据库实证。`search_max` 在有 `all` 时选最小有效时间并返回候选 `ProfData`；在本库的 `optimal` 只返回标量吞吐量和 `None` |
| `scheduler.py:149` `Scheduler._is_alloc_feasible()` | `Job`、GPU 类型、`locality`（如 `[2,2]`）、`force_opt` | 用 `len(locality)` 与 `locality[0]` 构造查询，输出性能/显存可行性的布尔值，可选 deadline 检查。节点上有没有可用卡由放置路径另行检查 |
| `scheduler.py:184` `Scheduler._get_delta_thr()` | 作业、候选与原 GPU 类型/数量/布局、查询模式 | 构造 QueryConfigs 查询新旧配置。无旧配置时返回新吞吐量，通常返回 `new_thr - prev_thr`。新配置不可行返回 `INFEASIBLE_THR=-1e9`；旧配置不可行时返回 `new_thr - INFEASIBLE_THR`。`query_with_opt=True` 单查当前 AP 部署吞吐量，不须传旧配置 |
| `scheduler.py:274` `Scheduler._get_iter_time()` | 模型 `family__size`、batch size、GPU、布局、`force_opt` | 查询后用 `round(batch_size / thr, 3)` 得到秒/迭代，失败为 `INFEASIBLE_ITER_TIME=1e9`。因两次舍入和回退缩放，结果与原 pickle 标量可能不同 |
| `scheduler.py:3116,3254,3362,3462` `Scheduler._fit_one_job()`、`_fit_new_jobs()`、`_optimize_running_jobs()`、`schedule()` | 新任务、待运行/已结束任务与 CRS 快照 | 做候选比较、迁移、缩放、GPU 类型切换等。`_get_delta_thr()` 用于比较收益，调度策略在此决定分配。`_place_job()` 与 CRS 应用路径处理落位 |
| `scheduler.py:471,1065,1351` `Scheduler._get_best_locality()`、`_is_sufficient()`、`_place_job()` | GPU 类型、节点容量、候选节点 ID、GPU 配额、CRS | 选择单节点优先的均匀布局，检查空闲/可复用槽位，写 CRS 的 `status` 和 `used_job_id`。普通作业要求节点数、每节点配额为 2 的幂，跨节点均匀。FCFS 使用自己的 `_place_with_best_locality()` 和 `_place_with_relaxed_locality()`（后者仅 `fcfs-r`）选择节点，其他策略也有各自放置入口 |
| `resources/resource_abs.py:22–158` `GPUStatus`、`GPU`、`Node`、`Resources`；`resources/resource_interface.py:13–61` `ResourceInterface` | `node_pool`、GPU 对象、放置后的 CRS | 无独立的 `Cluster` 类。`get_gtype_num_table()` 汇总资源，`get_crs_table()` 得 `{node_id: {gpu_id: {type,status,used_job_id}}}`，`apply_sched()` 更新 GPU 状态与 `Node.gpu_to_job_table`。`Scheduler._update_run_jobs()` 把结果写回作业 GPU quota/资源对象 |
| `baselines/` 中 `FCFSSched`、`ElasticFlowSched`、`GavelSched`、`SiaSched`、`GandivaSched` | 同一节点池、各自的目标与原始请求 | 策略复用 `Scheduler` 及数据库接口。`GavelSched._gen_thr_matrix()`、`SiaSched._gen_goodput_matrix()` 等直接调用 querier 或各自的模型，未来若要求通用 CPU 限制还需审计这些路径 |

## 到达、完成和输出

1. `Simulator.__init__()`（`simulator.py:43`）选择调度类，`_construct_cluster()`（`:166`）读取 `resources/sim_cluster_spec.json`，按 `resources/hardware_specs.py::NODE_CAPACITY` 合成虚拟 GPU 与节点。此处没有真实设备探测。
2. `_load_trace()`（`:213`）为 Philly 选择官方 CSV。`trace_manager.py:31` 的 `TraceManager.load_trace()` 按 300 s 调度区间分块，`Simulator._submit_jobs()`（`:245`）解析模型、建立 `Job/ResourceQuota`，应用迭代数 `// 5` 的官方模拟缩放后，交给 `Scheduler.submit_job()`（`scheduler.py:490`）进入新提交队列。
3. `_update_and_check_end()`（`scheduler.py:658`）每轮以 `_get_iter_time(..., force_opt=True)` 更新已运行任务。`job/job.py:249` 的 `Job.update_remained_iter_num()` 当前用累计执行时间 `exec_time // iter_time` 折算剩余量；配置变更后会用当次迭代时间折算累计时间，这是原始实现。完成后 `_end_job()` 移出运行队列，后续 `_optimize_running_jobs()` / `_release_resources_and_update_decision_queue()`（`:1260`）或各基线的对应路径回收空位、重启待运行任务。随后根据本轮新到达任务调度，更新时钟与统计。
4. `Scheduler._get_cluster_perf()`（`:345`）把各运行作业吞吐量按重调度与 checkpoint 开销折减后求和。`--enable_alpa` 设置 `CRIUS_FORCE_DEPLOY_WITH_AP`，使此处查询预存 `optimal` 性能，并没有调用 Alpa。`Simulator.simulate()`（`simulator.py:387`）循环调用策略 `schedule()`，由 `_update_and_store_sched_metrics()`（`:313`）写入每轮指标，退出时补写仍在运行或排队任务的排队计时。

本次的调用链可简化为 `Philly CSV → TraceManager → Simulator → Scheduler / FCFSSched → QueryConfigs → DatabaseQuerier → optimal 标量`，另一侧由 `Scheduler / FCFSSched → CRS → ResourceInterface.apply_sched → Node/GPU` 提交放置。GPU Grid/Proxy Plan 属于另一条 profiling/执行调用链。当前 `--sched_with_opt` 把离线最优分区用于 Crius 的候选评价，因此本次结果不可用来证明 Proxy Plan 生成或剪枝质量。

## 后续可考虑的接入位置

- GPU 原始数据读取保留在 `DatabaseQuerier.query_db()`。如需 AP-aware CPU 需求，先在独立数据层保留 batch、设备放置、计划 ID 和来源，再由调度层用这些键选择性能记录。当前 `ProfData` 的能力及 `optimal` 缺少计划身份应在设计阶段处理。
- 优先核对三个性能入口 `_get_delta_thr()`（候选收益和集群吞吐）、`_get_iter_time()`（模拟进度）、`_is_alloc_feasible()`（性能可行性）。三处需要共享一致的有效性能语义，且应检查直接调用 querier 的基线。将来若 CPU 配额在运行中可变，应再核查 `Job.update_remained_iter_num()` 的累计折算是否应按时段推进。
- 主机资源的数据结构和提交边界在 `Simulator._construct_cluster()`、`Node`、`ResourceQuota`、`ResourceInterface.get_crs_table()/apply_sched()`。每节点可行性需要覆盖 `_place_job()`、FCFS 等策略自己的 placement，以及释放/迁移/缩放路径。GPU 显存条目不能充当主机内存预算。

本阶段只列接入位置，未修改任何模型、资源向量或调度策略。
