# Distance Query Method Comparison

固定工台下五类距离查询方法的场景评估项目，包含C++查询实现、Python运行入口、机器人与工台资源、离散关节状态、评估摘要和离线可视化。

- [五种距离查询方法的对比报告](reports/five_methods_distance_query_comparison_20261026.md)
- [离线场景HTML](visualizations/fanuc_01_local.html)及[操作说明](visualizations/README.md)
- [构建依赖与数据恢复](docs/repository_setup.md)
- [上传范围及未纳入Git的数据清单](docs/repository_data.md)

## 场景与方法

运动侧为FANUC LR Mate 200iD/7L及光学模块；固定环境为288个URDF声明的碰撞凸块，载台固定为0 rad。输入为963,979个离散关节状态，不含时间戳或连续轨迹定义。

| 实现 | 运动表示及环境查询 | 配置 | 说明 |
| --- | --- | --- | --- |
| 法1A | 278凸块＋FCL | [凸块配置](config/method_01_mora.json) | [法1](methods/method_01_mora/README.md) |
| 法1B | 1064球＋FCL | [球模型配置](config/method_01_mora_spheres.json) | [法1](methods/method_01_mora/README.md) |
| 法2 | 同1064球＋ESDF | [配置](config/method_02_esdf.json) | [法2](methods/method_02_esdf/README.md) |
| 法3 | 同1064球＋TSDF | [配置](config/method_03_tsdf.json) | [法3](methods/method_03_tsdf/README.md) |
| 法4 | 同1064球＋采样LSE | [配置](config/method_04_lse_sampled.json) | [法4采样场](methods/method_04_lse/SAMPLED_FIELD.md) |
| 法5 | 同1064球＋有符号距离B样条 | [配置](config/method_05_bspline_signed.json) | [法5](methods/method_05_bspline/README.md) |

六个实现均完成8线程单轮查询。法2至法5的环境距离差尚未通过相对法1B的2 mm预算，自碰撞距离差在5 µm预算内。查询时间、误差及标签差异以对比报告为准，不解释为同精度性能排名。

## 查看场景

下载或克隆仓库后，用浏览器打开 `visualizations/fanuc_01_local.html`。它包含显示数据，无需Python服务；图层可切换工台外形、运动侧凸块及1064球。该页面显示HOME姿态，不执行距离查询。

## 运行准备

构建目标为Linux x86-64，原生查询使用AVX2/FMA。Python环境：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-method04.txt
```

C++构建还需要MORA SDK及其FCL依赖、CGAL 5.6.3等外部组件。冻结配置保留原测量主机路径，详细位置见[环境说明](docs/repository_setup.md)。本仓库不分发外部SDK、编译产物或完整距离场。

| 方法 | 入口 |
| --- | --- |
| 法1A／1B | `./run_method_01.sh --implementation convex`／`spheres` |
| 法2 | `./run_method_02.sh` |
| 法3 | `./run_method_03.sh` |
| 法4采样场 | `./run_method_04_sampled.sh` |
| 法5有符号距离B样条 | `./run_method_05_signed.sh` |

查询前需恢复或生成相应场文件及运行输入；`field.json`本身不含完整场数据。正式遍历使用各入口的 `--all-states`，请先核对依赖、数据和输出位置。其余参数用 `--help` 查看。`run_method_04.sh`和`run_method_05.sh`另保留解析LSE及占据下界B样条入口，不是对比报告中法4／法5的选定查询配置。

## 仓库内容

源码、第三方固定版本、输入资源、报告及参数／校验元数据随Git保存。大型场文件、逐行查询输出、重复状态二进制和原始ZIP留在原工作目录；[数据清单](docs/repository_payloads.json)记录路径、大小及SHA-256。未修改原始实验配置、输入或统计以适配上传。

本仓库按私有项目保存，包含公司GitLab来源的固定版本源码、实际工台数据及内嵌几何的HTML。第三方来源分别记录在 `thirdparty/*/source_manifest.json`，保留各源文件已有声明。
