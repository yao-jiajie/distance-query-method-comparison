# 构建依赖与数据恢复

克隆仓库即可阅读对比报告、检查输入资源，并直接用浏览器打开离线场景HTML。执行距离查询还需要外部构建依赖及未纳入Git的生成数据；元数据不是预建场的替代品。

## 依赖与平台

评估主机使用Linux x86-64、Python 3.10、C++17和AVX2/FMA。依赖按当前源码区分：

| 范围 | 外部依赖 |
| --- | --- |
| Python建场与数值处理 | `requirements-method02.txt`固定NumPy、SciPy和libigl；法3／4引用同一组依赖 |
| 法1／2／3及法4构建链 | MORA SDK及匹配的FCL、Eigen等依赖，SDK须导出 `MORA::MORA` CMake目标 |
| 法4及法5原生检查 | CGAL **5.6.3**、GMP、MPFR、Eigen；法4另需OpenSSL Crypto |
| 法5查询核心 | CMake、C++17编译器、Threads、nlohmann_json，以及仓库内固定SHUA源码 |
| 重新导出场景HTML | NumPy、SciPy、trimesh、`viser==1.1.1`；查看已有HTML不需这些依赖 |

SDK、CGAL安装目录及其他项目的构建产物不在本仓库中。保留的SHA-256和源码版本描述实际评估条件，不等于已在任意新机器验证安装。

## 路径与冻结配置

以下位置含原主机路径：

| 位置 | 作用 |
| --- | --- |
| `config/method_01_mora.json`、`config/method_01_mora_spheres.json` | `sdk_prefix`与`dependency_prefix`；法2／3／4也读取法1B配置中的依赖位置 |
| `config/method_04_lse.json`、`config/method_04_lse_sampled.json` | `cgal_dir`与`cgal_sysroot` |
| `methods/method_05_bspline/runner.py`的构建函数 | 使用相邻geometry-simplification-comparison项目中的CGAL与sysroot目录 |
| `reports/`内原生请求、来源及校验记录 | 当次实验的输入、可执行文件、场及输出绝对路径 |

项目尚无统一的跨主机路径覆盖接口。不要仅替换历史请求中的绝对路径并沿用“原实验已验证”的结论。新主机应安装对应依赖、按入口源码调整本地构建配置，并使用独立输出目录保存新运行；原测量配置及回执继续保留。

各方法的命令行支持情况不同，先运行对应入口的 `--help`。法1支持独立 `--config`；法2至法4仍有读取固定法1B配置的依赖路径，单独复制一个方法配置并不能覆盖所有路径。

## 未上传数据

[数据清单](repository_payloads.json)逐项记录原工作目录中未纳入Git的场载荷、状态二进制、逐行输出及源ZIP。可从原工作目录按相对路径复制，并按SHA-256核对；仓库没有配置远程数据下载地址。

- 法2／3需要节点距离载荷，法4采样查询需要采样场载荷，法5需要控制值载荷。
- 法4重新采样还需要解析场的 `program.bin` 及占据区域／位掩码；仅恢复采样场不能重新执行解析建场。
- 部分入口要求法1B正式目录下的 `states.float64.bin`。该文件可由法1入口从已保存CSV导出，但生成时要核对顺序、关节约定及哈希。
- 相对FCL的全量验收需要法1B及被验方法的逐行查询CSV。这些CSV不在Git中，须恢复或以独立输出重新生成。

原始ZIP与已提取输入重复，因此不纳入Git；ZIP文件名及校验值仍记录在输入清单中。场景资源、机器人模型和离散状态CSV已随仓库保存。

## 运行入口

主README列出对比报告使用的入口。`--prepare-only`用于建场，但不同方法的准备起点不同：法4采样入口需要解析场；法5有符号入口直接使用已保存的几何与模型描述。`--all-states`仅在依赖及完整载荷准备后执行。

运行时指定新的 `--output` 目录，避免覆盖已保存的正式摘要。法5准备入口也会更新其场选择配置；需要保留原选择时，先使用独立配置和选择文件。本文没有触发建场、正式查询或修改算法。
