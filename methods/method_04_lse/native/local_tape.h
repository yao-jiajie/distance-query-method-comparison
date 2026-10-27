#pragma once
#include <array>
#include <atomic>
#include <mutex>
#include <rokae_demo/halfspace_smooth_tree.hpp>
#include <string>

namespace rokae_demo::halfspace {
struct LocalTape {
  struct CseStatistics {
    std::size_t input_nodes=0,output_nodes=0,removed_nodes=0,scratch_estimate_bytes=0;
    double seconds=0;
    bool attempted=false,skipped=false;
  } cse;
  struct Instruction {
    int op = 0, destination = 0, begin = 0, count = 0, original_count = 0,
        leaf = -1;
    double zero_correction = 0;
  };
  struct Buffers {
    std::vector<double> scalar, batch;
    std::vector<ValueGradient> gradient;
    std::size_t bulk_points=0, bulk_jit_points=0, exp_groups=0, log_groups=0;
    std::size_t reused_node_visits=0,reused_edge_visits=0;
  };
  struct BulkBudget {
    std::mutex mutex;
    std::size_t resident_bytes=0,peak_bytes=0,active=0,peak_active=0,
      compiled=0,failures=0,skipped=0;
    std::size_t maximum_bytes=16*1024*1024, maximum_active=8;
    double seconds=0,maximum_seconds=60;
  };
  struct BulkNative;
  struct JitBudget {
    std::mutex mutex;
    std::size_t kernels = 0, bytes = 0, failures = 0;
    double seconds = 0;
    std::size_t maximum_kernels = 4, maximum_bytes = 8 * 1024 * 1024;
  };
  struct Native;
  double beta = 0;
  std::vector<Instruction> instructions;
  std::vector<int> children;
  std::vector<std::array<double, 4>> leaves;
  int root_slot = 0, slots = 0;
  bool simd = true, jit_enabled = true;
  std::size_t jit_min_calls = 512, jit_max_nodes = 2048;
  std::shared_ptr<JitBudget> jit_budget;
  // Offline only: the original scalar/four-point APIs keep their old kernel.
  unsigned bulk_width=32;
  bool bulk_specialized=true, bulk_jit=true;
  bool bulk_coordinate_reuse=false;
  std::vector<unsigned char> bulk_dependencies;
  std::size_t bulk_jit_min_points=4096,bulk_jit_max_nodes=65536;
  std::shared_ptr<BulkBudget> bulk_budget;
  mutable std::mutex bulk_mutex;
  mutable std::shared_ptr<BulkNative> bulk_native;
  mutable bool bulk_attempted=false;
  mutable std::atomic<std::size_t> bulk_calls{0};
  mutable std::mutex jit_mutex;
  mutable std::shared_ptr<Native> native;
  mutable std::atomic<std::size_t> calls{0}, simd_groups{0}, jit_calls{0};
  mutable bool jit_attempted = false;
  std::size_t bytes() const;
  // Construction only, before publishing or evaluating this immutable tape.
  // Exact structural equality preserves ordered inputs and MIN normalization.
  void eliminate_common_subexpressions(std::size_t maximum_nodes,std::size_t scratch_bytes);
  void prepare_bulk_dependencies();
  double value(const Vec3 &, Buffers &) const;
  ValueGradient gradient(const Vec3 &, Buffers &) const;
  void four(const std::array<Vec3, 4> &, std::array<double, 4> &,
            Buffers &) const;
  void maybe_compile() const;
  void bulk(const Vec3*,double*,std::size_t,Buffers&) const;
  std::shared_ptr<BulkNative> compile_bulk() const;
  static bool simd_available();
};
} // namespace rokae_demo::halfspace
