# 固定环境配置

2026-10-22 确认使用 [scene.json](scene.json) 指定的局部工台作为距离查询对比的固定环境。场景资源清单为 [fanuc_01_local/scene.json](../assets/scenes/fanuc_01_local/scene.json)，配置同时记录其 SHA-256，导出器会核对该快照。

固定环境定义为清单中 `static_collision_pieces` 的 **288 个源碰撞凸块的并集**，每块保持其 `scale` 和 `world_from_geometry`。后续方法使用同一套固定几何；体素、距离场等表示由该并集派生，转换参数和耗时另行记录。

| 固定环境组件 | 源碰撞凸块数 |
| --- | ---: |
| calibration_board_260525 | 12 |
| 东风产品01 | 4 |
| 小球 | 1 |
| 载台01 | 128 |
| 东风倍速链 | 31 |
| 东风外罩001 | 106 |
| duishe | 6 |
| 合计 | **288** |

这些凸块来自用户提供的 `docker_config.zip` 内已有的 `collision/*.STL`，由源 URDF 的 `<convex>` 元素引用。它们最初使用的生成算法尚未确认。本次只提取并选定已有资源，没有重新执行凸分解。

固定环境的世界位姿保持提取时的源配置：载台01的 `joint08 = 0 rad`，工件及其余静态组件保持原位。筛选中心 `(0, 0, 0.33)` m、半径 `1.31 m`；相交凸块完整保留。02号机械臂以源 HOME 姿态参与筛选，因位于范围之外没有纳入当前环境。几何范围和冻结姿态变化时，需要重新提取并更新配置。

01号机械臂 `2100853058689830912` 与光学模块 `2085287965436678144` 属于运动侧，工具随 `link6` 运动。运动侧原始碰撞模型共278块（机械臂22块、工具256块），以及用户提供的1064个球，均单独保留供后续方法选择；不计入固定环境的288块。

原始工台外形 mesh 保留作可视化参考，与已选定的碰撞凸块是两套几何。[离线 HTML](../visualizations/fanuc_01_local.html) 默认显示固定环境和运动侧原始外形，图层中可切换参考 mesh、运动侧凸块及球模型。

法1分为[1A原始凸块＋FCL](method_01_mora.json)和[1B提供的1064球＋FCL](method_01_mora_spheres.json)。两个实现共用场景、标定DH、基座/工具安装、12 mm环境间距、1 mm自碰撞间距和连杆配对过滤；球数与凸块数不同，因此启用的几何对数量分别记录。

1A已完成该固定环境下的全量评估，见[保留第1轮的正式结果](../reports/method_01_mora_formal_8t_3r_20261022_135603/README.md)。1B新增实现与结果单独存放，不覆盖或改标1A结果。正式比较固定8线程、1轮查询，初始化、预热与验证分开计时；方法配置的 `repeats` 固定为1。

[法2配置](method_02_esdf.json)使用法1B同1064球和288块固定凸体，以2 mm FP32环境场及SHUA球—球自碰撞查询实现。正式全量仍为8线程、批量4096、1轮，小样本批量4；安全阈值不变。距离场已构建，32状态验证通过，见[方法说明](../methods/method_02_esdf/README.md)。[冻结来源](method_02_esdf_sources.json)记录场域、缓存哈希和越界Unknown规则；正式全量查询已完成，但最终数值校验未通过，见[正式报告](../reports/method_02_esdf_formal_8t_1r_20261023_230550/README.md)。

[法3配置](method_03_tsdf.json)沿用相同输入、运动学和过滤，使用2 mm网格、200 mm截断距离、8个worker、1轮。正式TSDF从同一288凸体独立采样；共享法2采样仅用于明确标记的小规模验证。归一化场一次解码为米制值，解码与初始化单列；截断导致完整距离未知时记录Unknown。见[法3说明](../methods/method_03_tsdf/README.md)。

法3[75状态验证记录](../reports/method_03_tsdf_validation_final_20261023/README.md)：适配检查通过，无Unknown；FCL数值验收仍复现7个超预算状态和36个标签差异。[正式全量评估](../reports/method_03_tsdf_formal_8t_1r_20261023_234219/README.md)已完成独立建场及8线程、1轮查询；建场766.583 s、查询9.936 s，最终FCL数值验收未通过。

[法4配置](method_04_lse.json)与[采样配置](method_04_lse_sampled.json)采用同1064球、288块固定几何、标定运动学和17组自碰撞配对。当前占据及采样间距2 mm，解析平滑预算2 mm，最终屏障单独减10 mm，自碰撞门槛1 mm；8线程、1轮。输出为全局最小代理间隙、活跃球及其空间梯度，梯度不归一化。关闭FCL标定与独立距离误差验收，执行完成不表示误差达标。旧运行记录已清理，当前实现与运行入口见[法4说明](../methods/method_04_lse/README.md)。

法4采样场配置见 [method_04_lse_sampled.json](method_04_lse_sampled.json) 与[采样场说明](../methods/method_04_lse/SAMPLED_FIELD.md)。复用法3查询域元数据，但采样值独立来自封存LSE；2 mm平滑预算、2 mm采样间距与最终10 mm常量分别记录。

[法5有符号版本配置](method_05_bspline_signed.json)直接使用同288个原凸块，独立采样2 mm半格FP64控制值，不读取占据或其他方法的距离场。覆盖修正与统一平移为0，正距离控制值截断200 mm、负距离不截断；当前函数是距离近似，不继承旧下界保守性。新[场选择](method_05_bspline_signed_field.json)绑定独立场及重新扫描的筛选证书。入口`./run_method_05_signed.sh --prepare-only`、`--query-smoke`、`--all-states`；状态查询仍为8线程、1轮、批量4096，12/1 mm门槛不变。[重跑](../reports/method_05_bspline_signed_rerun_20261027/README.md)已完成，超2 mm状态降至与法2/3相同的7个，严格验收仍未通过。

以下法5段落记录历史无符号距离下界版本。[旧法5配置](method_05_bspline.json)用于占据距离B样条的建场及局部查询：h=2 mm、截断200 mm、FP64控制值、8worker、每路径1轮；复用法4封存的相同压缩占据，不复用LSE/ESDF/TSDF距离值。默认仅输出32³控制值、查询32点，最多65,536控制值。原生RSS停止阈值3 GiB，EDT工作区预算1.25 GiB；穷举参考路径每worker缓存131,072槽，默认状态查询只装载候选支持。公式、误差范围与历史计时见[方法说明](../methods/method_05_bspline/README.md)。

法5新增显式 `--build-profile`：较大局部范围仅建场，最多67,108,864个控制值，不执行点或轨迹查询；默认小规模入口限制不变。见[建场时间试跑](../reports/method_05_bspline_build_trial_20261025/README.md)。

`--prepare-only` 显式构建完整查询域，覆盖范围读取 `sample_domain_metadata` 并校验其固定SHA-256，采用法5原生半格控制点和四点支持。2026-10-25已建好202,464,000个控制值的完整场，入口总耗时17.287354 s，见[建场报告](../reports/method_05_bspline_preparation_8t_20261025_205638/README.md)。[当前场选择文件](method_05_bspline_field.json)记录场路径及元数据哈希，正式入口通过 `--all-states` 显式复用该场。

`--query-smoke --smoke-states 4096` 复用已发布场并选择每份CSV中间连续1024行，8线程、1轮、批次64，只计算活跃球空间梯度。已经完成[真实状态试跑](../reports/method_05_bspline_state_smoke_8t_1r_20261025_211006/README.md)：查询1.441849 s、Unknown为0、软件适配复核通过。试跑入口继续限制8～8192状态；正式全量须选择 `--all-states`。

[查询加速分析](../docs/method_05_bspline_query_acceleration_20261025.md)的最近控制值下界筛选、候选连续装载及四球SIMD已成为真实状态入口默认路径；加 `--reference-query` 可用原穷举路径。固定同4096状态、8线程1轮，查询从1.441849 s降到0.153924 s，平均完整求值5.68球，全部输出字段一致。新增一次性差分界扫描1.330198 s计入初始化；初始化＋查询1.491943 s，本次短试跑总耗时未降低。完整场未变，见[优化试跑报告](../reports/method_05_bspline_pruned_state_smoke_8t_1r_20261025/README.md)。

[下一阶段分析](../docs/method_05_bspline_next_acceleration_20261025.md)的前两项已实施：默认 `--coarse-mode simd` 预计算固定保护偏移并执行四球FP64粗筛；`scalar` 只采用预计算，`reference` 保留上一版筛选，`--reference-query` 则为完整穷举。同4096状态、8线程各1轮，预计算标量0.098781 s，四球0.064759 s，较上一版0.153924 s约快2.38倍，CSV逐字节一致。该轮差分界每次启动扫描1.236626 s，另计入初始化，见[历史优化报告](../reports/method_05_bspline_coarse_acceleration_20261025/README.md)。

2026-10-26新增[三轴合并与差分界封存复用](../reports/method_05_bspline_pipeline_cache_20261026/README.md)。同4096状态、8线程各1轮，重新扫描路径查询0.057855 s；默认复用路径初始化0.055163 s、查询0.042248 s，CSV均与原穷举逐字节一致。72项原生及12项Python检查通过。[场选择文件](method_05_bspline_field.json)新增 `query_bounds_certificate` 的路径和SHA-256，自动发布完整扫描结果；完整控制文件哈希校验仍执行，封存缺失或失配会重扫。`--rescan-bounds` 可强制重扫。复用时恢复及mmap预触达0.048799 s计入初始化，该次没有重新扫描控制值；这部分启动收益与查询提速分别记录。该轮未实施球簇/BVH或完整轨迹评估。

随后新增[候选索引与SIMD筛选](../reports/method_05_bspline_candidate_selection_20261026/README.md)，默认 `--selection-mode compact`：粗筛保留下界但不保存所有球的支持键，仅对完整求值球重算，候选按SIMD `lower<=U` 掩码及原输入顺序生成。`--selection-mode reference` 可恢复全部支持键和标量候选扫描；下界最小球仍使用原标量规则。同一程序、同4096状态、8线程各1轮，查询40.785→36.661 ms，减少10.11%，CSV逐字节一致；80项原生、12项Python检查通过。新增种子选择计时是粗筛的小计，候选筛选和包含键生成的支持装载另列。

正式入口 `./run_method_05.sh --all-states` 已接入原始963,979状态，8线程、1轮、批量4096；复用当前场及差分界，保留完整文件哈希校验。原生内存停止阈值3 GiB、超时600 s；CSV完整性检查逐行处理。输入、初始化/预触达、预热、行缓冲/线程准备、查询、写出和软件复核分别计时。80项原生及15项Python检查通过，启动前4096状态复核与原穷举CSV逐字节一致。

[法5正式全量评估](../reports/method_05_bspline_formal_8t_1r_20261026_103735/README.md)已完成：963,979状态、8线程1轮，查询12.213625 s（平均并行摊销12.6700 µs/状态），入口总耗时31.956840 s，原生峰值RSS1.700 GiB。Unknown、越界、截断及无效函数梯度/自碰撞见证均为0；流式核对全部输出行及哈希，8状态软件复核通过。本次建场和mesh转体素为0；未做mesh/FCL几何误差验收。

2026-10-26另行补做[法4/5距离误差验收](../reports/method_04_05_distance_acceptance_20261026/README.md)。各963,979状态与法1B保存FCL结果全量对照，另有143状态FCL复查、其中8状态穷举复核。环境最大绝对差分别58.300 mm、36.642 mm，超过2 mm预算的状态分别923,182、941,050；自碰撞最大差均0.084289 µm，通过5 µm预算。原配置和正式结果不改写，法4保留10 mm常量；统一12 mm标签另作诊断统计。上述正式运行当时未做验收的记录保留，当前结论以补充验收为准。
