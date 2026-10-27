# 法3最终实现验证

法3已实现并完成最终核对，使用2 mm网格、200 mm截断带、原始1064球、同288块固定环境和17组自碰撞配对。**75状态适配与输出完整性检查通过，FCL数值验收未通过。没有启动正式全量评估。**

| 项目 | 结果 |
| --- | --- |
| Python场与缓存测试 | 7项通过 |
| 原生解析检查 | 23项通过 |
| 状态组成 | 32个常规状态＋7个法2超预算状态＋36个法2标签差异状态 |
| 查询配置 | 8个worker、批量4、1轮；未运行单线程或三轮测试 |
| 安全／不安全／Unknown | 56／19／0 |
| 截断导致不完整／无效参考点通道 | 0／0 |
| 对法2环境距离最大差 | 1.86264514923e-09 m，约1.9 nm |
| 对法2自碰撞距离差／标签差异 | 0／0 |
| 对FCL环境距离最大差 | 4.324374 mm；7个状态超过2 mm预算 |
| 对FCL标签差异 | 36：23个FCL不安全、TSDF安全；13个相反 |
| 原生进程峰值RSS | 1.557 GiB |

[完整摘要](summary.json)、[75状态新FCL复核](validation.json)、[与法1B保存结果对照](comparison_to_method01b.json)、[与法2保存结果对照](comparison_to_method02.json)、[标签差异](label_mismatches.csv)、[距离差异](distance_discrepancies.csv)、[输出及来源核对](verification.json)。复现已有误差并不能仅凭对照判定哪侧正确；安全标签使用环境12 mm／自碰撞1 mm间距，不直接等于几何碰撞标签。未放宽阈值或数值预算。

## 本次执行范围

本次使用已封存的法2 mesh距离采样，生成法3自己的归一化TSDF文件，再进行原生查询。`sampling_mode=shared_esdf_samples_validation_only`，`independent_end_to_end_field_seconds=null`，因此不提供独立TSDF建场性能结论。初始场采样952.858 s属于既有来源成本，没有重复计入本次TSDF转换。

准备阶段全输入范围扫描仅统计FK与球心范围，不是963,979状态的全量距离查询。独立mesh到TSDF路线已在解析立方体上测试，完整工台的独立建场和正式全量查询尚未执行。

| 时间项 | 秒 |
| --- | ---: |
| 本次TSDF生成，含来源校验／归一化／flush／哈希 | 7.410 |
| 其中TSDF归一化 | 1.688 |
| 初始化，含共享米制解码 | 4.631 |
| 其中米制解码 | 1.089 |
| 本次75状态查询 | 0.001744930 |
| 本次75状态新FCL复核，原生内部计时 | 2.750 |
| 与两份历史CSV对照 | 12.505 |
| runner总经过时间 | 33.005 |

子阶段包含在所属总时间内，不重复累加。75状态查询计时只作运行证据，不与其他方法全量耗时计算速度比。文件为797,304,288字节，约0.743 GiB；另有一份所有worker共享的米制解码，解码计入初始化。

## 收尾修正

- 校验缓存的原点、网格间隔、尺寸及字节数与封存网格一致；拒绝可在文件哈希不变时改变坐标解释的元数据。
- 拒绝不能表示为正有限FP32的截断参数。
- 原生查询结束时先记录 `query_complete=true`、`validation_pending=true`、`complete=false`。所有检查结束后才更新最终验收状态，避免提前显示成功。

最终 `execution_complete=true`、`query_complete=true`、`validation_pending=false`、`implementation_checks_passed=true`；`numerical_acceptance_passed=false`、`complete=false`。命令以退出码2结束，[validation_failure.json](validation_failure.json)表示已完成流程的数值验收失败，未发生中途崩溃。原有法1和法2记录保留。

[实现说明](../../methods/method_03_tsdf/README.md)、[配置](../../config/method_03_tsdf.json)、[本次日志](../method_03_tsdf_validation_final_20261023.launch.log)。

```bash
# 只从同一mesh独立建立法3场，不查询全量状态
./run_method_03.sh --prepare-only

# 正式全量入口；本次未执行
./run_method_03.sh --all-states
```
