# 单轮规则验证

32状态、8线程、1轮的小样本验证通过，包含原生几何自检、FK参照、冻结位姿、MORA安全标签与穷举距离复核。

命令行与原生入口均在开始查询前拒绝多轮配置。现有全量报告及批次统计仅保留第1轮，逐状态CSV哈希未改变；没有重新运行全量数据。

见[规则检查](policy_checks.json)、[小样本结果](summary.json)及[日志](../method_01_mora_single_round_validation_20261023.launch.log)。
