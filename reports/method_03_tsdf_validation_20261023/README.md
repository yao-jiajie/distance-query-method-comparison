# 法3实现与75状态验证

法3已实现，原生构建、5项Python测试及23项原生解析检查通过。75状态的TSDF适配检查通过；**FCL数值验收未通过**，复现了法2已有的7个超预算状态和36个标签差异。本次没有启动法3正式全量距离查询评估。

| 项目 | 本次结果 |
| --- | --- |
| 模型和固定环境 | 原始1064球、同288个FCL固定凸体；1037球查询环境 |
| 网格／截断距离 | 2 mm／200 mm，FP32归一化TSDF |
| 状态 | 32常规＋7个已知超预算＋36个已知标签差异，共75个唯一状态 |
| 查询配置 | 8个worker、批量4、1轮；短任务有7个worker完成批次，8个context均预热 |
| 安全／不安全／Unknown | 56／19／0 |
| 截断导致不完整的状态／无效参考点通道 | 0／0 |
| 与法2环境最大绝对差 | 1.86264514923e-09 m，约1.9 nm |
| 与法2自碰撞差／标签差异 | 0／0 |
| 与FCL环境最大绝对差 | 4.324374 mm，超过2 mm预算 |
| 与FCL自碰撞最大绝对差 | 0.048329 μm，低于5 μm预算 |
| 与FCL标签差异 | 36；23个FCL不安全、TSDF安全，13个相反 |
| 原生进程峰值RSS | 1.557 GiB |

[完整摘要](summary.json)、[原生解析检查](analytic_tests.json)、[本次75状态新FCL复核](validation.json)、[与法1B保存结果对照](comparison_to_method01b.json)、[与法2保存结果对照](comparison_to_method02.json)、[标签明细](label_mismatches.csv)、[距离差异](distance_discrepancies.csv)。新FCL复核也复现最大4.324 mm差异；不能仅据此确定误差来自场还是FCL实现。安全标签沿用12／1 mm间距，不直接等同于几何碰撞标签。

## 本次执行范围与计时

本次使用 `--reuse-esdf-samples`，读取法2已封存的同mesh欧氏距离节点，生成法3自己的归一化TSDF缓存。不是独立mesh建场性能评估；字段 `independent_end_to_end_field_seconds=null`。原采样首次成本952.858 s作为共享来源记录，未把本次裁剪时间当作完整建场成本。

| 时间项 | 秒 |
| --- | ---: |
| 本次采样来源校验 | 2.235 |
| TSDF归一化与截断写入 | 1.733 |
| TSDF flush | 1.395 |
| TSDF SHA-256 | 2.190 |
| 本次TSDF生成经过时间，含来源校验 | 7.581 |
| 初始化，包括一次共享米制解码 | 4.508 |
| 其中米制解码 | 0.927 |
| 75状态查询 | 0.001303729 |
| 75状态独立FCL复核，内部计时 | 2.698 |
| 与两份保存CSV对照 | 12.433 |
| runner经过时间 | 32.864 |

子阶段已包含在所属总时间内，不重复累加。75状态耗时仅作执行证据，不能与法1B／法2全量耗时计算加速比。准备步骤中的963,979状态范围扫描只执行FK／球心范围统计，没有全量距离查询。

场文件大小797,304,288字节，约0.743 GiB；归一化mmap和共享米制解码分别占一份场大小，不按worker复制。正饱和节点87,179,161个，负饱和节点0个；75个状态的获选单元均未饱和。未饱和节点的解码最大舍入差为7.45058059692e-09 m。新姿态越界或截断影响完整距离时仍返回Unknown。

## 状态字段与后续入口

`execution_complete=true`、`query_complete=true`、`implementation_checks_passed=true`。`numerical_acceptance_passed=false`、`complete=false`，因此命令以退出码2结束，并生成[validation_failure.json](validation_failure.json)；这是已完成流程的数值验收失败，不是中途崩溃。未修改安全阈值、FCL误差预算或法1／法2记录。

Python测试覆盖从mesh独立生成解析立方体TSDF、文件篡改拒绝、模型／截断参数变化拒绝、显式共享采样来源与成本标记、非法截断参数拒绝。原生23项检查包含8项TSDF检查及15项共享SHUA检查。大场独立建场入口已实现，但本次只在解析立方体上执行独立建场；完整工台的独立建场耗时尚未测量。

```bash
# 从同一288块mesh独立建场，完成后只做上述75状态验证
./run_method_03.sh

# 只准备独立场
./run_method_03.sh --prepare-only

# 正式全量入口，需要明确启动；8线程、批量4096、1轮
./run_method_03.sh --all-states
```

[实现说明](../../methods/method_03_tsdf/README.md)、[配置](../../config/method_03_tsdf.json)、[本次请求](request.json)、[运行日志](../method_03_tsdf_validation_20261023.launch.log)。
