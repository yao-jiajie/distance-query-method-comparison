# 法1：MORA / FCL 的两种实现

法1分为两种实现，分别保存配置和结果。两者都使用已确认的288块固定碰撞凸体、0 rad载台、相同标定运动学、关节输入和连杆过滤规则。

| 实现 | 运动侧 | 配置 |
| --- | --- | --- |
| 1A：原始凸块＋FCL | 机械臂22块、工具256块，共278块 | [method_01_mora.json](../../config/method_01_mora.json) |
| 1B：1064球＋FCL | 用户提供的机械臂720球、工具344球 | [method_01_mora_spheres.json](../../config/method_01_mora_spheres.json) |

1A保留现有正式结果。1B是新增实现，不覆盖1A，也不把1A的耗时标成球模型结果。球模型对原凸体的近似误差尚未测量；1A与1B可用于比较表示的影响，后续1B与同球模型ESDF可用于比较距离查询实现。

两种实现已通过[32状态、8线程验证](../../reports/method_01_variants_20261023/README.md)。后续[1B正式全量评估](../../reports/method_01b_spheres_fcl_formal_8t_1r_20261023_204607/README.md)已完成：963,979状态、8线程、1轮，查询1121.744 s；1A已有正式记录继续独立保留。

完整距离由C++适配层调用FCL，分别返回环境距离和自碰撞距离、最近对象对及世界坐标最近点。MORA原生 `DetectCollision` 接口只保留阈值内结果，因此仅作为1A的布尔模式和判定对照；1B不使用原凸体布尔标签作为球模型正确性的证明。完整距离计时不等同于PDF中原生批量布尔计时。

## 运行

在项目根目录执行：

```bash
./run_method_01.sh --implementation convex --validate --threads 8 --batch-size 4
./run_method_01.sh --implementation spheres --validate --threads 8 --batch-size 4
```

默认每份01号机械臂CSV均匀抽取8个状态、包含首尾，共32个状态，配置使用8个线程。输出目录带实现名和时间戳，避免混合或覆盖已有结果。`--validate` 运行解析几何自检、5个SHUA运动学参照状态，以及每份CSV一个状态的逐对穷举距离检查。1A额外对照原生安全标签；1B核对5个姿态下全部1064球的独立URDF球心参照，并将球—球距离与解析公式对照。

检查8线程及原生布尔模式：

```bash
./run_method_01.sh --validate --threads 8 --batch-size 4
./run_method_01.sh --implementation convex --validate --mode boolean --threads 8 --batch-size 4
```

小样本使用较小批量才能让多个worker都获得工作。正式默认批量为4096；线程数量限制为1至8。查询固定为1轮，`--repeats`仅接受1。保留初始化与预热，完成一次输入遍历后结束；性能对比采用该轮查询墙钟时间，不再计算多轮中位数。

完整963,979状态需要显式指定 `--all-states`。正式比较使用8线程、1轮：

```bash
./run_method_01.sh --implementation convex --all-states --threads 8
./run_method_01.sh --implementation spheres --all-states --threads 8
```

原始四个载台角度只保留为来源字段。上述命令仍在当前0 rad固定环境中查询，不能用PDF原场景的标签或计时作为此次结果。

## 依赖与配置

入口需要Python 3.10或更新版本的标准库，不依赖NumPy、pyMORA或SHUA Python包。原生部分使用C++17、CMake、Linux MORA 1.6.0.0 SDK及其FCL依赖。首次运行自动以Release构建，最多两个编译任务，产物放在 `build/method_01_mora/`。

两份配置保存SDK路径、依赖前缀、相同完整标定DH表、内部HOME、安全间距和默认线程数。1B额外冻结球URDF的路径及SHA-256，逐连杆核对球数。当前配置复用本机 `MicroiStream/build-deps/sdk-20261014/usr` 及它自带的 `usr/local/lib/libmicroi_ruckig.so`；外部SDK没有复制进项目。换机器时应更新这些显式路径。

CSV已经使用MORA内部关节角，直接输入，不再转换Fanuc示教器角。方法内部HOME是 `[0, -0.171, 0.052, 0, -0.27, 0]` rad。旧静态HTML展示的是源配置关节值的资源预览；方法实际运动学以输出的 `home_kinematics.json` 与 `sample_results.json` 为准。

## 距离定义与过滤

环境和自碰撞分别在响应规则启用的对象对中取FCL有符号距离最小值。默认安全间距为环境12 mm、自碰撞1 mm，分类为两通道距离均大于或等于各自间距。安全间距不参与原始距离的偏置。

配对通道按 `GetFullCollisionResponse` 的 `SameActiveRobot` 类别划分；不能仅根据响应结构里的 `self_collision` 标志判断，因为底座配对的该标志可能为false，但原生查询仍使用自碰撞间距。同一刚性连杆或工具内部不做自碰撞，机器人底座及相邻连杆的过滤由MORA决定。当前场景导出的启用配对为79,776个环境凸块对和4,958个自碰撞凸块对，后者覆盖17组连杆/工具配对。`model_inventory.json` 保存实际类型、组和配对清单，供其他方法统一口径。

上述凸块对数属于1A。1B在初始化时核对原凸体组内规则一致，将同一组规则应用于球，并检查启用的连杆组配对完全一致。27个底座球不查询环境，其余1037球查询288块固定凸体；底座仍参加启用的自碰撞配对。球心使用标定连杆位姿与经核对的碰撞坐标偏移，特别是link6的Y轴旋转，只组合一次。查询时1B仅更新球，不把原运动凸块注册到其FCL树。

1B的球—球查询使用FCL解析球体距离；接触或重叠时使用FCL解析接触深度，并由接触法向构造两侧球面点。这样避免FCL通用有符号GJK路径对球—球正距离的迭代误差。球—凸体继续使用GST_LIBCCD有符号距离。完全同心球的法向不唯一，最近点可能标记为无效。

FCL树用于宽相剪枝。出现负距离时，遍历界保持为一个微小正数，继续遍历所有包围盒重叠的候选，从而避免第一次穿透后漏掉更小的成对距离。返回值没有加这个遍历界偏置。与逐对穷举的距离比较容差为1 μm；该容差用于验证，不用于扩大安全阈值。

负值表示成对凸体的穿透距离，不声称它是整个组合体的精确穿透深度。最近点由FCL提供，并检查有限性及其间距与绝对距离的一致性；无法通过检查时保留距离并明确标记 `witness_valid=false`。等距对象可能有多个，允许最近对象标识在并列项中变化。

## 计时与输出

单个进程中创建固定数量的独立MORA场景与FCL查询上下文，线程池在各批次之间复用。没有Python线程与原生线程嵌套。其他BLAS/OpenMP线程预算固定为1。

| 指标 | 范围 |
| --- | --- |
| `input_validation_seconds` | 场景资源、配置和参考模型检查 |
| `input_preparation_seconds` | CSV校验、抽样或全量读取、关节二进制输入准备 |
| `input_binary_read_seconds` | 原生进程读取输入并分配结果缓冲区 |
| `scene_initialization_seconds` | MORA参考模型、所选查询几何、过滤规则、FCL树及worker创建；1B包含球绑定 |
| `warmup_seconds` | 每个worker的预热 |
| `query_wall_seconds` | 唯一正式查询轮次的墙钟：调度、关节与正运动学更新、AABB更新、宽相/窄相、归约及结果缓冲区写入；与 `query_rounds[0].wall_seconds` 相同 |
| `validation_seconds` | 运动学、冻结位姿、穷举距离复核；1A含原生标签，1B含球心及解析球对参照 |
| `output_write_seconds` | 模型/姿态检查信息及结果的序列化、写盘 |
| `peak_process_rss_bytes` | 原生进程的实测峰值常驻内存 |

`profile_worker_seconds_sum` 进一步记录关节/FK/AABB、环境距离、自碰撞距离三个阶段的worker时间累加值；它不是墙钟时间，也不是并行单状态延迟。布尔模式不测这三个内部阶段，字段为null。每批耗时除以状态数仅为平均摊销耗时，不能用作P99。

主要输出文件：

- `summary.json`：完成状态、各阶段时间、唯一查询轮耗时、内存、验证与来源哈希。
- `results.csv`：原始样本顺序的全局状态索引、安全标签、两通道距离、对象索引、最近点及有效标记。布尔模式的距离字段为空。
- `model_inventory.json`：对象索引到稳定ID、MORA类型和启用配对的映射。
- `request.json`：冻结的实际输入、线程参数，以及全局索引到来源CSV/原始行索引的对应关系。
- `batch_timings.json`：唯一查询轮各批的起始索引、点数、worker和耗时。
- `home_kinematics.json`、`sample_results.json`：实际MORA运动学、碰撞几何世界变换与代表性查询结果。

代码及输入哈希保存在摘要中。程序异常写入 `FAILED.json`，不会将未完成运行标记为成功。

初次实施验证见 [reports/method_01_mora_smoke_20261022](../../reports/method_01_mora_smoke_20261022/README.md)。更早的方案与源码分析见 [分析文档](../../docs/method_01_mora_analysis_20261022.md)。
