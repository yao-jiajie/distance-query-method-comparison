# SHUA

**Sphere-based High-speed Unified Acceleration for Collision Checking**

SHUA 是基于球模型和 ESDF 的碰撞检测库。本仓库维护 C++ 核心、Python 绑定、正确性测试与 benchmark。运行库入口为 `CompileModel` / `QueryContext`；旧 `Fused` / `QuantizedFused` 已退出发布接口，冻结源码保存在 `archive/legacy-shua/`。

## 构建和测试

当前验证平台为 Windows x64、MSVC、AVX2/FMA，需 CMake 3.24+ 和 Python 3.10+。当前运行库只构建 CPU 核心，无需 CUDA Toolkit。

```powershell
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
python -m pip install -e .
$env:SHUA_TEST_DLL = "$PWD/build/Release/shua_core.dll"
python -m unittest discover -s tests -p 'test_*.py'
python examples/self_query.py build/Release/shua_core.dll
```

Python 运行库仅依赖 NumPy；DLL 可通过 `dll_path` 显式传入。MORA 与场景数据只供 benchmark 使用，不是库的运行依赖。

## 仓库结构

| 路径 | 职责 |
|---|---|
| `include/shua/`、`src/`、`cmake/` | 公共接口、实现和构建导出 |
| `bindings/python/shua/` | 通用 Python 包；模型、地图、查询、结果和 ABI 绑定分开维护 |
| `tests/`、`examples/` | 接口与数值正确性测试、使用示例 |
| `benchmarks/`、`adapters/mora/` | 当前性能与正确性比较、业务场景适配 |
| `scripts/` | benchmark 所需的场景、地图准备和构建工具 |
| `docs/`、`artifacts/shua-overview/` | 当前设计、用法、原理说明及配图 |
| `archive/` | 历史实验、冻结源码、审查与发布记录，保留原始字节 |
| `results/` | 新运行的输出，每次选择新目录 |
| `data/`、`packages/`、`vendor/` | 本地输入、依赖包和外部 checkout，不纳入 Git |

## 使用与验证入口

- [通用核心接口与配置](docs/collision-core-implementation.md)
- [库构建与 C++ 消费方式](docs/library.md)
- [代码架构与依赖边界](docs/architecture.md)
- [SHUA 原理](docs/shua-overview.md)
- [Benchmark 运行与资产准备](benchmarks/README.md)
- [归档索引与复现规则](archive/README.md)

正式最近邻验证使用 `benchmarks/validate_nearest.py`；首版通用核心比较使用 `benchmarks/core_benchmark.py`；优化前后与旧 V3 的比较使用 `benchmarks/compare_core_optimized.py`。阶段计时与 Python 输出开销分析分别使用 `benchmarks/profile_core.py` 和 `benchmarks/profile_core_publication.py`；旧 `shua_bench` 命令已移入归档。

本仓库验证离散点位。球模型相对 MORA 凸几何存在已记录的覆盖差异，性能或等价性测试通过不代表几何保守覆盖或连续碰撞检测保证。
