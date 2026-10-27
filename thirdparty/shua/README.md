# Pinned SHUA native CPU reference

Repository: `ssh://git@gitlab.svfactory.com:22222/chendaoming/shua.git`.
Commit: `19a85e6a377f04efaf030c0f1d1c469ace170db3`.

`src/` and `include/` preserve the upstream native implementation byte for byte. [source_manifest.json](source_manifest.json) lists hashes. `UPSTREAM_CMakeLists.txt` and `UPSTREAM_README.md` retain the original Windows/MSVC build description; `scripts/build_esdf.py` and `adapters/mora/core.py` are algorithm references.

The Linux/GCC wrapper is maintained in [Method02 CMake](../../methods/method_02_esdf/CMakeLists.txt). It builds only the CPU core, with AVX2/FMA and without fast-math. No Windows-only historical benchmark, CUDA implementation, input asset, map or archived result is copied or executed.

The adapter and current fixed scene belong to [Method02](../../methods/method_02_esdf/README.md). Query behavior on this host is validated with analytic cases and the independently loaded Method1B FCL model; upstream Windows timing numbers are not used as local measurements.
