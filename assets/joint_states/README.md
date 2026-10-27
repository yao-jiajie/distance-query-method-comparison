# 机械臂测试点位

原始文件：`dongfeng2_collision_all_points.zip`。文件 SHA-256 与用户提供的 SHUA Benchmark PDF 第6.1节记录一致：

```text
8494fda8723f72390ab304ba2d72de34be36e6cad8aa55a8eb56afb8e1b902b4
```

8份原始 CSV 与 `manifest.json`、`capture_stats.json` 按字节保存在 [`dongfeng2_collision_all_points/`](dongfeng2_collision_all_points/)。逐文件校验和、关节范围和主要输入列表见 [导入清单](dongfeng2_collision_all_points.manifest.json)。

01号机械臂 `2100853058689830912` 是活动臂，对应4份 CSV：

| 来源载台角度 / rad | 状态数 |
| --- | ---: |
| -3.140000000 | 264,331 |
| -1.569203673 | 242,825 |
| 0.001592654 | 184,844 |
| 1.572388980 | 271,979 |
| 合计 | **963,979** |

02号机械臂 `2100854484769968128` 的4份 CSV 共963,979行。逐行检查确认，全部关节状态均为同一个固定值：`[0, -0.17, 0.05, 0, -0.278, 0]` rad。两台机械臂共1,927,958行。

CSV 字段为 `index,j1,j2,j3,j4,j5,j6`。所有关节值有限，每份文件的索引均从0连续到最后一行，实际行数与原始清单及PDF一致。CSV 中没有碰撞标签、时间戳、速度、加速度或轨迹边界；这些是离散碰撞查询状态，不能恢复带真实时间的连续执行轨迹。

按照PDF第6.1节说明，CSV 已使用 MORA 内部关节角，单位为 rad，不再执行 Fanuc 示教器角到 MORA 内部角的转换。该约定来源于PDF，CSV文件自身没有编码关节约定。后续姿态显示与距离查询需保持相同的关节约定和运动学定义。

当前[固定环境配置](../../config/scene.json)的载台01保持 `0 rad`。原始点位没有恰好 `0 rad` 的来源分组，最近一组为 `0.0015926535897929917 rad`。导入只保存来源角度，不改变已确认的固定环境。复现PDF相应角度的碰撞结果，还需要对应角度的工台位姿；在当前0 rad环境中检查这些关节状态属于新的场景配置。

本次只导入和核对输入数据，未执行距离查询性能评估。需要重新导入时，在有 NumPy 的 Python 环境中于项目根目录运行：

```bash
python tools/import_joint_states.py /path/to/dongfeng2_collision_all_points.zip
```

原始ZIP未随Git分发；已提取输入及校验清单保留。详见[仓库数据说明](../../docs/repository_data.md)。
