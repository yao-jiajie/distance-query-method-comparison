# 法4：LSE采样场与在线查表

新增的采样场实现将固定环境的LSE函数提前写入2 mm网格。在线使用法3的SHUA三线性插值内核，返回全部候选球中的最小代理间隙，以及活跃球处的插值空间梯度。原解析DAG实现继续通过 `run_method_04.sh` 使用；新增入口为 `run_method_04_sampled.sh`。

机械臂仍使用同一1064球资产，其中1037球参与环境查询；固定环境仍为288块，标定运动学、自碰撞17组配对、8线程和单轮规则保持原约定。正式批量大小4096。环境安全函数为：

\[
\hat d_4=\min_i\{\hat f_{\mathrm{LSE}}(c_i)-r_i\},\qquad
\hat h_4=\hat d_4-0.010\ \mathrm m.
\]

此处 `hat` 表示网格插值。活跃球的梯度使用同一组8个角点的插值导数公式，按共享浮点内核计算，不归一化。它是分片三线性场的梯度，可能跨网格单元发生跳变；它不再是原解析LSE的光滑梯度，也不构造环境最近点。

## 建场与查询

建场阶段读取封存的整场LSE，保留原beta、算子偏置、子项重数与零场值额外偏置。8个外层线程按5 cm世界坐标区域集中求值，最多4个计划构建器并行，单线程内部不再开线程。默认先为20 cm父区域裁剪，再让5 cm子区域从父表达式继续裁剪；父区域最多覆盖4×4×4个子区域。边界处使用实际节点的紧包围盒，2 mm节点集合不变。

同一父区域只构建一次，各子任务共享不可变父表达式，最后一个子任务结束后释放；最多同时保留8个父区域。父表达式只用于继续裁剪，不额外编译求值内核。每个子区域计划保持到全部节点采样结束，父子任务不经过共享LRU或磁盘缓存。父区域先获总尾项预算的一半，子区域的新增误差只能使用减去父区域实际根误差后的余额。父区域未能缩减或超出计划容量时，子区域仍可从完整原表达式构建。

复杂的初始区域支持自适应细分，按原网格索引将各轴分为两个不重叠区间，最多两层，完整5 cm区域对应约2.5 cm、1.25 cm的子区域。仅在至少20,000个保留表达式节点、至少1024个网格点时尝试；子区域的“点数×保留节点数”总和须至少降低15%。该指标是工作量估计，不能保证墙钟收益。所有子计划从当前父计划继续精简，继承已经使用的尾项误差。被拒绝的探测时间也计入采样。

每线程的自适应探测计划驻留额度为32 MiB；超额时丢弃探测，继续使用原区域。正在构建的一个计划和叶计划编译临时副本另受单计划额度限制，不能把探测额度理解为整个线程的RSS。探测计划不编译；只为最终选定的叶区域编译，复制不可变计划以保护共享父计划。叶区域各负责原网格的一组不重叠索引，输出节点集合和世界坐标不变。

每批最多65,536节点，只有标量工作区，不分配全树梯度；每个父、子计划均受32 MiB额度约束。局部内核编译复用每个构建器的节点编号数组，避免逐计划创建哈希映射。各线程按x连续行写入临时FP32文件，不同时驻留完整输出网格与解析树。全部节点有限且文件同步完成后，计算文件哈希并发布 `field.json` 及其SHA-256封印；失败的 `.partial` 文件不可作为场加载。

区域内部默认用32点FP64批量内核：一次选择节点算子后处理8个四点AVX2向量，依次计算下一节点。保留单项的MAX为同值加0，单项MIN仍加原始子项数量对应的偏置；二项和三项直接选择极值与其余项，保留原加和顺序和指数截断阈值。不足32点时使用原四点／标量余数路径，非AVX2环境回退标量。

局部执行带默认重新合并裁剪后变得完全相同的公共子表达式（CSE）。完整结构键保留算子、原始／保留元数、按序子项、偏置常量和叶平面位模式。重复子项不合并，MIN常量不变。合并后重新计算槽位生存期；原父区域计划和误差上界保持不变。固定容量表／数组按节点数估算负载字节，超限或分配失败时使用原执行带。

默认还启用批内向量复用：对每条指令标注坐标依赖，在同一批次内对有效坐标位模式相同的四点向量只求值一次，再复制结果。忽略轴仍比较符号位，保留零系数乘坐标产生的符号零；非有限批次关闭复用。只增加每指令一个依赖字节和批内小表，不建立跨区域长期缓存。原四点／标量余数路径保持原计算。

可选 `sample_bulk_jit=true` 会在进程内生成x86-64原生调用序列，将局部指令串接到已编译的AVX2算子，无需逐区域运行外部C++编译器。当前门槛为一次局部计划累计至少4096点、至多65,536节点；最多8个活动内核、16 MiB活动代码，成功代码生成累计时间达到60秒后不再生成新内核。代码先写入再改为只读可执行，计划释放时归还活动额度，失败时使用批量解释器。它仍有算子函数调用与槽位读写，并非统一寄存器分配的全表达式编译器。该项默认关闭，32点批量与元数专化默认开启。原标量JIT开关 `query_jit` 与本项独立。

完整查询域复用法3封存场的 `origin_m`、`dims_xyz`、`resolution_m`，并采用共享内核实际使用的FP32坐标参数。尺寸573×737×472，共199,326,072节点，797,304,288字节，约0.743 GiB。只读取法3的网格元数据；不读取或复制TSDF距离样本。节点值为米制LSE函数近似值，无TSDF归一化或截断。默认启用相对原LSE变化至多0.05 mm的有界尾项近似；原硬极值分支、原MIN常量和子项重数保留，维持原0–2 mm硬代理平滑界。原封存场字节不修改。证明与浮点适用范围见[区域与尾项误差推导](../../docs/method_04_streaming_tail_bound_20261024.md)。

在线单独启动进程，只加载网格、同一球模型和SHUA核心，不加载原LSE大树。环境通道使用法3同源的SIMD三线性最小值查询及最近节点下界筛选，再对活跃球计算插值梯度。安全阈值不用于提前结束最小值查询。查询越界或非有限时记Unknown，不回退到原大树。

```bash
# 默认：整场LSE作为源，只采样5×5×5小网格并查询32个点，验证接口。
./run_method_04_sampled.sh

# 同一完整场来源、域起点处的32,768节点优化剖析，不是全量评估。
./run_method_04_sampled.sh --profile-grid 64 32 16

# 其他空间位置的小块剖析，偏移以法3查询域的网格索引计。
./run_method_04_sampled.sh --profile-grid 32 16 16 --profile-offset 250 300 200

# 软件回归检查，不做场景/FCL误差核验。
./run_method_04_sampled.sh --check

# 显式启动完整查询域的离线采样，可能耗时较长；不评估轨迹。
./run_method_04_sampled.sh --prepare-only

# 场准备完成后，用返回的field.json路径查询32个真实状态。
./run_method_04_sampled.sh --field /absolute/path/to/sampled_field/field.json

# 正式单轮评估必须显式指定已经建好的完整采样场。
./run_method_04_sampled.sh --field /absolute/path/to/sampled_field/field.json --all-states
```

`--all-states`不会隐式启动完整采样，小网格也不能用于正式全数据集评估。`--output`必须指定尚不存在的新目录；历史结果不覆盖。网格构建前检查字节上限1 GiB，进程组RSS采样停止阈值3 GiB，主机另留2 GiB可用内存余量。短验证180秒，完整采样及正式查询上限分别24小时；这些是停止阈值，不是完成时间承诺。代码不会因超限自动放粗网格或删几何。

`--profile-offset`仅用于小块剖析，尺寸加偏移必须处于原查询域内。独立小块的平移后原点仍按共享查询内核规则舍入到FP32，因此不能宣称它的所有坐标位模式等于原完整网格的子集；配对版本采用完全相同的小块坐标。完整建场的原点、节点集合和间距不变。

已有采样场也支持任意点接口。输入为little-endian FP32 `(N,3)`，输出为Float64 `(N,4)` 的 `f,df_dx,df_dy,df_dz`。点查询不扣球半径或10 mm常量，与状态查询的输出范围不同。原解析入口的点输入仍为Float64，不改格式。

```bash
./run_method_04_sampled.sh --field /absolute/path/to/sampled_field/field.json \
  --query-points /absolute/path/to/points.float32.bin
```

## 误差范围

设原解析LSE场为 `f`，硬代理为 `f_hard`，网格宽度为 `h`，原场Lipschitz常数 `L<=1`。当前beta约30113.3374 m⁻¹，原场理论界为：

\[
0\le f_{\mathrm{hard}}-f\le2\ \mathrm{mm}.
\]

对于原解析LSE的精确节点与精确三线性插值，凸权重与Lipschitz界给出：

\[
|I_h f-f|\le L\sqrt3h/2\approx1.7321\ \mathrm{mm}.
\]

尾项近似后的节点仍在原硬代理的单侧预算中；基于硬代理的全局Lipschitz界可以得到同样的硬代理减查表值区间，不能将跨区域近似场误认为全局光滑。相对原解析LSE的查表误差则另加实际根尾项界，默认至多0.05 mm。FP32节点存储的最大舍入差 `e_q` 在写节点时单独记录；它不包括LSE浮点求值本身的数值误差。因此理论范围按下面三项记录，而非声称总误差仍为0–2 mm：

| 项目 | 范围与记录 |
| --- | --- |
| 原解析平滑预算 | 2 mm，相对于原硬代理；保留硬极值和MIN常量后仍成立 |
| 相对原LSE的尾项变化 | 默认至多0.05 mm，记录实际根界 `analytic_approximation_error_bound_m` |
| 理想插值附加界 | 约±1.7321 mm |
| 节点存储舍入 | 每次建场记录的 `node_storage_error_bound_m` |
| 硬代理减采样场 | 理想范围约 `[-1.7321-e_q, 3.7321+e_q] mm` |
| 最终屏障常量 | 继续单独减10 mm，不包含到平滑或插值预算中 |

这些是理想算子/插值推导加节点存储舍入记录；尾项近似结构证明另见上述推导。解析LSE计算、浮点坐标定位和查表算术没有区间认证，报告不声称完整浮点误差已经被严格包住。也没有解析梯度与插值梯度的误差保证。硬代理不是欧氏距离，上述范围不能用于声称相对FCL的距离误差达标。

按用户约定，不运行FCL标定、场景独立误差核验或误差验收。软件夹具只检查程序公式、文件与接口。`error_validation_performed=false`，`distance_error_acceptance_passed=null`，执行完成和输出有限不代表误差验收通过。

## 计时

| 阶段 | 记录方式 |
| --- | --- |
| mesh转占据体素 | 本次复用封存占据和解析场，新增耗时为0；不重复计入历史构建成本 |
| 网格检查与区域任务分组 | `sampling_grid_preflight_seconds`；含父子区域任务元数据构建 |
| 解析源加载及查询器初始化 | `source_loading_seconds` |
| LSE网格采样 | `lse_grid_sampling_seconds`：含8线程工作区、块求值、节点FP32转换、写入与同步 |
| 表达式裁剪、内核编译及等待 | `query_acceleration_statistics`分别记录 `plan_reduction_worker_seconds_sum`、`plan_compact_worker_seconds_sum`、`plan_wait_worker_seconds_sum`；父表达式就绪等待另记于 `streaming_profile.parent_wait_worker_seconds_sum`。这些是采样内的线程累计子项，不可作为墙钟重复相加 |
| 批量求值、FP32转换及写入 | `streaming_profile`分别记录 `value_evaluation_worker_seconds_sum`、`node_packing_worker_seconds_sum`、`grid_write_worker_seconds_sum`；均为采样内部线程累计子项 |
| 可选批量原生代码生成 | `query_region_cache.bulk_jit_compile_seconds`记录成功代码生成的累计时间；包含在批量求值与采样墙钟内，不重复相加。编译数、实际查询点数、活动字节峰值及失败/跳过数分别记录 |
| 场发布 | `publication_seconds`：复制模型、哈希及封印等 |
| 本次前处理墙钟 | `total_preparation_seconds_this_run`，含来源哈希检查等；与上面子项不可重复相加 |
| 已建场复用校验 | `seal_validation_seconds`，不冒充本次采样成本 |
| 在线查询 | `query_wall_seconds`：单轮8线程派发、FK、两个查询通道、活跃球梯度和结果缓冲写入 |
| 查询初始化、预热、CSV输出 | 原生摘要分别记录，不计入在线查询墙钟 |

完整场现已完成采样，实测采样3922.914 s、建场总墙钟3929.563 s，峰值进程组RSS约1.46 GiB。该实测覆盖199,326,072节点，不用125节点小网格外推，也不把TSDF历史约9.94秒的全量查询成绩当成LSE查表的成绩。新增采样场已经完成963,979状态、8线程单轮查询，实测14.446668 s；建场成本与查询墙钟分别记录，原解析梯度与插值梯度的语义仍分开说明。

新增配置：`sample_scheduling=regions`、`sample_hierarchy_levels=1`、`sample_region_extent_m=0.05`、`sample_plan_builders=4`、`sample_chunk_points=65536`、`sample_tail_budget_m=0.00005`。`sample_hierarchy_levels`目前仅接受0或1；设0可比较原单层区域路径。将尾项预算设为0可使用区域调度的原LSE零权重剪枝路径；旧固定块比较需同时设置 `sample_scheduling=tiles`、`sample_hierarchy_levels=0` 和尾项预算0。小网格剖析最多65,536节点，不会改变完整场缓存或自动启动全量。

批量配置：`sample_bulk_points=32`（支持4、16、32）、`sample_specialized_ops=true`、`sample_bulk_jit=false`、`sample_bulk_jit_min_points=4096`、`sample_bulk_jit_max_nodes=65536`。`bulk_exp_vector_calls`和 `bulk_log_vector_calls`统计新批量部分的四点数学库调用次数，包含掩码通道，不等于独立非零项数量；旧余数路径不计入这两项。`retained_node_arity_counts`按区域统计叶、单项、二项、三项和更大元数的节点，不按查询点数加权。批量原生代码驻留额度与每个32 MiB计划额度分开监督，整体仍受3 GiB进程组RSS阈值控制。


后续裁剪配置：`sample_tail_retained_error=true`使用只沿保留引用传播的更紧根误差界。`sample_tail_budget_retries=0`默认关闭额外重试，本轮实测未显示明显收益；支持0至3次额外选择扫描，局部额度每次乘8，超过总根预算时恢复前次计划；区间数据不重算。选择扫描数、接受/拒绝次数、首轮和选定轮因额度不足保留的引用数分别记录。`tail_interval_overlaps`包含每个算子至少一个见证项，以及不可由现有区间证明分离的子项；它不是可安全删除项的数量。计数覆盖遍历的计划，可能包含最终不可达节点，不能解释成场景几何数量。

自适应配置：`sample_adaptive_levels=2`（0可关闭）、`sample_adaptive_min_nodes=20000`、`sample_adaptive_min_points=1024`、`sample_adaptive_cost_ratio=0.85`、`sample_adaptive_plan_bytes=33554432`。`streaming_profile.regions`仍为初始区域数；`sampled_leaf_regions`和`sampled_leaf_depth_counts`记录真正求值的叶区域。元数、尾项和完整内核区域统计按叶区域记录，不把被丢弃的探测计划计入；构建统计与耗时包含所有探测。探测数量、选中细分、被拒细分和内存拒绝分别记录。`sample_hierarchy_levels=0`只关闭20 cm父层，不关闭自适应细分；对照旧单层路径时还应设置 `sample_adaptive_levels=0`。

元数统计只覆盖具有显式保留节点的计划；完整原内核回退另计于 `full_kernel_regions`，不把空的计划节点列表解释为没有求值工作。


公共子表达式与批内复用配置为 `sample_common_subexpressions=true`、`sample_cse_max_nodes=250000`、`sample_cse_scratch_bytes=33554432`、`sample_coordinate_reuse=true`。两者可分别关闭。CSE临时空间估算不含既有计划／执行带，也不是整个进程RSS上界；依赖字节计入执行带与计划额度。CSE耗时已包含在 `plan_compact_worker_seconds_sum`与采样墙钟中，`streaming_profile.cse_worker_seconds_sum`只作子项说明。

`node_visits/edge_visits`记录实际数学计算；CSE省去的次数由 `cse_saved_node_visits`单列，批内向量复用由 `coordinate_reused_node_visits/edge_visits`单列。被复用的指令仍有读取和复制开销。区域元数统计仍为CSE前计划，`streaming_profile.cse_input_nodes/cse_output_nodes`是实际叶执行带的非点数加权合计。

后续新增 `sample_tail_shortcuts=true`：在符合最近舍入、渐进下溢条件的SSE2平台，省去结果已可确定的尾项exp、log1p和微小商除法；其他浮点模式回退原数学库。误差传播同时合并到拓扑选择扫描中，仍只沿保留引用传播、继承父误差并检查总根预算。`sample_tail_shortcuts=false`可关闭算术快捷路径，扫描合并保留。

`tail_exp_calls/tail_log1p_calls`与三个 `tail_*_shortcuts`字段记录规划的标量调用／省略数，含父计划、探测和重试；它们与求值阶段的四点数学库计数分开，不增加计时阶段。实现位于 `native/tail_bound_arithmetic.h` 与 `native/region_pruned_smooth_tree.cpp`。

2026-10-25已按用户要求清理旧运行记录并[从头重跑完整建场](../../reports/method_04_lse_sampled_preparation_8t_clean_20261025_103225/README.md)。当前缓存目录为 `lse_sampled_2mm_71bc403cc632`，原未完成文件已删除后重新创建；本轮只统计新增工作，不累计旧尝试时间。进度和阶段耗时均在本轮记录，不启动全轨迹查询或误差验收。

本轮已完成并通过封印、哈希和完整域复核，发布入口为 [field.json](../../artifacts/method_04/lse_sampled_2mm_71bc403cc632/field.json)。源加载2.701 s、采样3922.914 s、发布3.346 s，其他检查／调度约0.601 s，建场总计3929.563 s。封存占据和解析场复用，新增mesh转体素为0。完成记录见本轮报告；独立距离误差验收未执行。

[正式全量查询](../../reports/method_04_lse_sampled_formal_8t_1r_20261025_194646/README.md)已完成一轮8线程遍历：963,979状态，查询14.446668 s，入口总计32.020444 s，其中CSV输出10.872075 s。Unknown、无效函数梯度与无效自碰撞见证均为0，结果CSV行数与哈希复核通过。平均14.9865 µs/状态是并行摊销值，不是单线程延迟；场复用校验、初始化、预热与写出不计入查询墙钟，既有建场成本不重复累计。
