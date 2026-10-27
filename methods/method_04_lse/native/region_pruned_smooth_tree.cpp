#include <rokae_demo/query_interval_rounding.hpp>
#include <rokae_demo/region_pruned_smooth_tree.hpp>
#include "tail_bound_arithmetic.h"

#include <array>
#include <chrono>
#include <list>
#include <mutex>
#include <condition_variable>
#include <unordered_map>
#include <unordered_set>
#include <numeric>
#include <fstream>
#include <cstring>
#include <openssl/sha.h>
#include <unistd.h>

namespace rokae_demo::halfspace {
namespace {
constexpr double infinity = std::numeric_limits<double>::infinity();
double down(double value) { return query_detail::outward(value, false); }
double up(double value) { return query_detail::outward(value, true); }
struct Interval {
  double lower, upper;
};
using RegionKey = std::array<std::int64_t, 4>;
struct RegionHash {
  std::size_t operator()(const RegionKey &key) const {
    std::size_t hash = 0;
    for (const auto coordinate : key)
      hash ^= std::hash<std::int64_t>{}(coordinate) + std::size_t{0x9e3779b9} +
              (hash << 6) + (hash >> 2);
    return hash;
  }
};

bool queryRegion(const Vec3 &point, double size, RegionKey &key, Vec3 &lower,
                 Vec3 &upper) {
  key[3] = 0;
  const double coordinates[3]{point.x, point.y, point.z};
  double lo[3], hi[3];
  for (unsigned axis = 0; axis < 3; ++axis) {
    const long double index =
        std::floor(static_cast<long double>(coordinates[axis]) / size);
    // Leave room for index+1 and avoid an out-of-range integer conversion.
    if (!std::isfinite(index) ||
        index <= std::numeric_limits<std::int64_t>::min() ||
        index >= std::numeric_limits<std::int64_t>::max())
      return false;
    key[axis] = static_cast<std::int64_t>(index);
    lo[axis] = down(static_cast<double>(index * size));
    hi[axis] = up(static_cast<double>((index + 1) * size));
    if (!std::isfinite(lo[axis]) || !std::isfinite(hi[axis]) ||
        lo[axis] > coordinates[axis] || hi[axis] < coordinates[axis])
      return false;
  }
  lower = {lo[0], lo[1], lo[2]};
  upper = {hi[0], hi[1], hi[2]};
  return true;
}

Interval product(double coefficient, double lower, double upper) {
  return coefficient >= 0
             ? Interval{down(coefficient * lower), up(coefficient * upper)}
             : Interval{down(coefficient * upper), up(coefficient * lower)};
}
Interval add(Interval a, Interval b) {
  return {down(a.lower + b.lower), up(a.upper + b.upper)};
}
} // namespace

RegionPruningStatistics &
RegionPruningStatistics::operator+=(const RegionPruningStatistics &other) {
  queries += other.queries;
  full_node_visits += other.full_node_visits;
  node_visits += other.node_visits;
  edge_visits += other.edge_visits;
  cse_saved_node_visits+=other.cse_saved_node_visits;
  coordinate_reused_node_visits+=other.coordinate_reused_node_visits;
  coordinate_reused_edge_visits+=other.coordinate_reused_edge_visits;
  pruned_child_references += other.pruned_child_references;
  region_cache_hits += other.region_cache_hits;
  region_builds += other.region_builds;
  bounds_node_visits += other.bounds_node_visits;
  bounds_edge_visits += other.bounds_edge_visits;
  fallback_queries += other.fallback_queries;
  plan_lookups += other.plan_lookups;
  within_batch_plan_reuses += other.within_batch_plan_reuses;
  deferred_plan_queries += other.deferred_plan_queries;
  ancestor_plan_reuses += other.ancestor_plan_reuses;
  compact_queries += other.compact_queries;
  simd_groups += other.simd_groups;
  bulk_points+=other.bulk_points;bulk_jit_points+=other.bulk_jit_points;
  exp_groups+=other.exp_groups;log_groups+=other.log_groups;
  tail_selection_passes+=other.tail_selection_passes;
  tail_retry_accepts+=other.tail_retry_accepts;tail_retry_rejects+=other.tail_retry_rejects;
  tail_candidates+=other.tail_candidates;tail_interval_overlaps+=other.tail_interval_overlaps;
  tail_initial_budget_rejects+=other.tail_initial_budget_rejects;
  tail_selected_budget_rejects+=other.tail_selected_budget_rejects;
  tail_exp_calls+=other.tail_exp_calls;
  tail_exp_underflow_shortcuts+=other.tail_exp_underflow_shortcuts;
  tail_log1p_calls+=other.tail_log1p_calls;
  tail_log1p_identity_shortcuts+=other.tail_log1p_identity_shortcuts;
  tail_zero_quotient_shortcuts+=other.tail_zero_quotient_shortcuts;
  scalar_queries += other.scalar_queries;
  scalar_batches += other.scalar_batches;
  scalar_waves += other.scalar_waves;
  plan_build_seconds += other.plan_build_seconds;
  plan_build_wait_seconds += other.plan_build_wait_seconds;
  plan_reduction_seconds += other.plan_reduction_seconds;
  plan_compact_seconds += other.plan_compact_seconds;
  return *this;
}

struct RegionPrunedSmoothTree::Plan {
  struct Node {
    int id, begin, count;
    bool intact;
  };
  std::vector<Node> nodes;
  std::vector<int> children;
  std::size_t pruned_references = 0;
  std::size_t bounds_nodes = 0, bounds_edges = 0;
  double tail_error_bound_m=0;
  std::size_t tail_pruned_references=0;
  struct TailStatistics {
    std::size_t tail_selection_passes=0,tail_retry_accepts=0,tail_retry_rejects=0,
        tail_candidates=0,tail_interval_overlaps=0,tail_initial_budget_rejects=0,
        tail_selected_budget_rejects=0;
    std::size_t tail_exp_calls=0,tail_exp_underflow_shortcuts=0,
        tail_log1p_calls=0,tail_log1p_identity_shortcuts=0,tail_zero_quotient_shortcuts=0;
  } tail_statistics;
  bool fallback = false;
  bool full = false;
  bool deferred = false;
  bool hard_preserving = false;
  std::shared_ptr<LocalTape> tape;
  std::size_t bytes() const {
    return sizeof(*this) + nodes.capacity() * sizeof(Node) +
           children.capacity() * sizeof(int) + (tape ? tape->bytes() : 0);
  }
};

struct RegionPrunedSmoothTree::Scratch {
  std::vector<Interval> bounds;
  std::vector<std::uint32_t> reachable;
  // Only IDs present in the current plan are read. Each such ID is assigned
  // before compilation, so no full-array clearing or per-plan hash map is needed.
  std::vector<int> dense;
  std::vector<double> errors;
  std::uint32_t generation = 0;
  explicit Scratch(std::size_t n) : bounds(n), reachable(n), dense(n) {}
};

// Independent bounded scratch makes region compilation concurrent without
// duplicating the immutable field or the per-node correction tables.
struct RegionPrunedSmoothTree::Builders {
  struct Slot {std::unique_ptr<Scratch> scratch;bool busy=false;};
  std::mutex mutex;std::condition_variable available;
  std::vector<Slot> slots;
  std::size_t nodes,active=0,peak=0,bytes=0;
  Builders(unsigned limit,std::size_t n):slots(limit),nodes(n) {}
  std::size_t acquire(bool tail) {
    std::unique_lock<std::mutex> lock(mutex);
    available.wait(lock,[&]{return active<slots.size();});
    std::size_t i=0;while(slots[i].busy) ++i;
    auto& slot=slots[i];
    if(!slot.scratch) {
      slot.scratch=std::make_unique<Scratch>(nodes);
      bytes+=slot.scratch->bounds.capacity()*sizeof(Interval)+slot.scratch->reachable.capacity()*sizeof(uint32_t)+slot.scratch->dense.capacity()*sizeof(int);
    }
    if(tail && slot.scratch->errors.empty()) {
      slot.scratch->errors.resize(nodes);bytes+=slot.scratch->errors.capacity()*sizeof(double);
    }
    slot.busy=true;++active;peak=std::max(peak,active);return i;
  }
  void release(std::size_t i) {
    {std::lock_guard<std::mutex> lock(mutex);slots[i].busy=false;--active;}
    available.notify_one();
  }
};

struct RegionPrunedSmoothTree::Cache {
  struct Entry {
    RegionKey key;
    std::shared_ptr<const Plan> plan;
    std::size_t seen = 0;
  };
  const SmoothTree *field = nullptr;
  RegionPruningOptions options;
  bool matches(const SmoothTree *candidate,
               const RegionPruningOptions &settings) const {
    return field == candidate && options.cell_size == settings.cell_size &&
           options.cache_capacity == settings.cache_capacity &&
           options.cache_byte_budget == settings.cache_byte_budget &&
           options.max_plan_bytes == settings.max_plan_bytes &&
           options.hierarchy_levels == settings.hierarchy_levels &&
           options.min_region_queries == settings.min_region_queries &&
           options.compact == settings.compact &&
           options.simd == settings.simd && options.jit == settings.jit &&
           options.jit_min_calls == settings.jit_min_calls &&
           options.jit_max_nodes == settings.jit_max_nodes &&
           options.bulk_points==settings.bulk_points && options.bulk_specialized==settings.bulk_specialized &&
           options.bulk_jit==settings.bulk_jit && options.bulk_jit_min_points==settings.bulk_jit_min_points &&
           options.bulk_jit_max_nodes==settings.bulk_jit_max_nodes &&
           options.stream_cse==settings.stream_cse &&
           options.stream_tail_shortcuts==settings.stream_tail_shortcuts &&
           options.stream_coordinate_reuse==settings.stream_coordinate_reuse &&
           options.stream_cse_max_nodes==settings.stream_cse_max_nodes &&
           options.stream_cse_scratch_bytes==settings.stream_cse_scratch_bytes;
  }
  std::mutex mutex;
  std::mutex build_mutex;
  bool persistence_enabled=true, disk_scanned=false;
  std::size_t disk_bytes=0,disk_files=0,disk_hits=0,disk_misses=0,
      disk_writes=0,disk_rejections=0;
  std::size_t disk_initial_bytes=0,disk_initial_files=0;
  double disk_io_seconds=0;
  std::size_t resident_bytes = 0, peak_resident_bytes = 0, evictions = 0;
  std::size_t tape_bytes=0;
  std::list<Entry> entries;
  std::unordered_map<RegionKey, std::list<Entry>::iterator, RegionHash> lookup;
  void store(const RegionKey &key, const std::shared_ptr<const Plan> &plan,
             std::size_t seen = 0) {
    const auto old = lookup.find(key);
    if (old != lookup.end()) {
      resident_bytes -= old->second->plan->bytes() + sizeof(Entry) + 64;
      if(old->second->plan->tape) tape_bytes-=old->second->plan->tape->bytes();
      entries.erase(old->second);
      lookup.erase(old);
    }
    const auto charged = plan->bytes() + sizeof(Entry) + 64;
    if (charged > options.cache_byte_budget)
      return;
    while (!entries.empty() &&
           (entries.size() >= options.cache_capacity ||
            resident_bytes + charged > options.cache_byte_budget)) {
      resident_bytes -= entries.back().plan->bytes() + sizeof(Entry) + 64;
      if(entries.back().plan->tape) tape_bytes-=entries.back().plan->tape->bytes();
      lookup.erase(entries.back().key);
      entries.pop_back();
      ++evictions;
    }
    entries.push_front({key, plan, seen});
    lookup.emplace(key, entries.begin());
    resident_bytes += charged;
    if(plan->tape) tape_bytes+=plan->tape->bytes();
    peak_resident_bytes = std::max(peak_resident_bytes, resident_bytes);
  }
};

RegionPrunedSmoothTree::RegionPrunedSmoothTree(
    const SmoothTree &field, const RegionPruningOptions &options)
    : field_(&field), options_(options) {
  if (!std::isfinite(options.cell_size) || options.cell_size <= 0 ||
      options.cache_capacity == 0 || !options.cache_byte_budget ||
      !options.max_plan_bytes || options.hierarchy_levels > 4 ||
      options.stream_builders<1 || options.stream_builders>4 ||
      options.stream_tail_retries>3 ||
      !options.stream_cse_max_nodes || options.stream_cse_max_nodes>500000 ||
      !options.stream_cse_scratch_bytes || options.stream_cse_scratch_bytes>64*1024*1024 ||
      (options.bulk_points!=4 && options.bulk_points!=16 && options.bulk_points!=32) ||
      options.bulk_jit_max_nodes>65536 || !options.bulk_jit_min_points ||
      !options.min_region_queries || options.min_region_queries > 1000000)
    throw std::invalid_argument("Region pruning requires a positive finite "
                                "cell size and cache capacity");
  // Reuse the production predecoded kernel for every intact instruction.
  if (!field.predecodedKernelEnabled())
    throw std::invalid_argument(
        "Region pruning requires a predecoded smooth field");
  maximum_corrections_.reserve(field.nodeCount());
  subtree_corrections_.resize(field.nodeCount());
  subtree_depth_.resize(field.nodeCount());
  std::vector<double> gradient_bounds(field.nodeCount());
  for (std::size_t id = 0; id < field.nodeCount(); ++id) {
    const auto &node = field.program_->instructions_[id];
    maximum_corrections_.push_back(
        node.op == TreeOperator::LEAF
            ? 0.0
            : up(std::log1p(static_cast<double>(node.count - 1)) /
                 field.beta()));
    if (node.op == TreeOperator::LEAF) {
      const auto &normal = field.program_->planes_[node.leaf].normal;
      gradient_bounds[id] = std::max(
          {std::abs(normal.x), std::abs(normal.y), std::abs(normal.z)});
    } else {
      double bound = 0;
      for (int k = node.begin; k < node.begin + node.count; ++k)
        bound = std::max(bound, gradient_bounds[field.program_->children_[k]]);
      double correction = 0;
      for (int k = node.begin; k < node.begin + node.count; ++k) {
        correction = std::max(
            correction, subtree_corrections_[field.program_->children_[k]]);
        subtree_depth_[id] =
            std::max(subtree_depth_[id],
                     subtree_depth_[field.program_->children_[k]] + 1);
      }
      subtree_corrections_[id] = up(correction + maximum_corrections_[id]);
      // Do not hide a nonfinite gradient in the full kernel by skipping its
      // subtree. Guard unnormalized weighted sums and allow rounding growth.
      if (bound > std::numeric_limits<double>::max() /
                      (static_cast<double>(node.count) + 1))
        gradient_arithmetic_safe_ = false;
      gradient_bounds[id] =
          up(bound *
             (1 + 16 * std::numeric_limits<double>::epsilon() * node.count));
      if (!std::isfinite(gradient_bounds[id]))
        gradient_arithmetic_safe_ = false;
    }
  }
  shared_cache_ = std::make_shared<Cache>();
  shared_cache_->field = field_;
  shared_cache_->options = options_;
  if(!options_.persistent_directory.empty()) {
    try {
      if(std::filesystem::exists(options_.persistent_directory))
        for(const auto& entry:std::filesystem::directory_iterator(options_.persistent_directory))
          if(entry.is_regular_file() && entry.path().extension()==".plan") {
            shared_cache_->disk_bytes+=entry.file_size();++shared_cache_->disk_files;
          }
      shared_cache_->disk_initial_bytes=shared_cache_->disk_bytes;
      shared_cache_->disk_initial_files=shared_cache_->disk_files;
      shared_cache_->disk_scanned=true;
    } catch(const std::exception&) {++shared_cache_->disk_rejections;}
  }
  scratch_ = std::make_shared<Scratch>(field.nodeCount());
  builders_=std::make_shared<Builders>(options.stream_builders,field.nodeCount());
  jit_budget_ = std::make_shared<LocalTape::JitBudget>();
  bulk_budget_=std::make_shared<LocalTape::BulkBudget>();
  auto deferred = std::make_shared<Plan>();
  deferred->full = true;
  deferred->deferred = true;
  deferred_plan_ = deferred;
}

RegionPrunedSmoothTree::Workspace
RegionPrunedSmoothTree::makeWorkspace(std::size_t point_count) const {
  Workspace workspace;
  workspace.cache_ = shared_cache_;
  workspace.compact_workers_.resize(1);
  workspace.point_statistics_.resize(point_count);
  return workspace;
}

RegionPrunedSmoothTree::CacheStatistics
RegionPrunedSmoothTree::cacheStatistics() const {
  std::lock_guard<std::mutex> builder(shared_cache_->build_mutex);
  std::lock_guard<std::mutex> lock(shared_cache_->mutex);
  CacheStatistics stats;
  {
    std::lock_guard<std::mutex> lock(bulk_budget_->mutex);
    stats.bulk_jit_compiled=bulk_budget_->compiled;stats.bulk_jit_resident_bytes=bulk_budget_->resident_bytes;
    stats.bulk_jit_peak_bytes=bulk_budget_->peak_bytes;stats.bulk_jit_peak_active=bulk_budget_->peak_active;
    stats.bulk_jit_failures=bulk_budget_->failures;stats.bulk_jit_skipped=bulk_budget_->skipped;
    stats.bulk_jit_compile_seconds=bulk_budget_->seconds;
  }
  stats.disk_hits=shared_cache_->disk_hits;stats.disk_misses=shared_cache_->disk_misses;
  stats.disk_writes=shared_cache_->disk_writes;stats.disk_rejections=shared_cache_->disk_rejections;
  stats.disk_io_seconds=shared_cache_->disk_io_seconds;
  stats.disk_initial_bytes=shared_cache_->disk_initial_bytes;
  stats.disk_initial_files=shared_cache_->disk_initial_files;
  stats.resident_bytes = shared_cache_->resident_bytes;
  stats.peak_resident_bytes = shared_cache_->peak_resident_bytes;
  stats.compact_resident_bytes=shared_cache_->tape_bytes;
  stats.entries = shared_cache_->entries.size();
  stats.evictions = shared_cache_->evictions;
  for (const auto &e : shared_cache_->entries) {
    stats.deferred_entries += e.plan->deferred;
    if (e.plan->tape) {
      const auto &t = *e.plan->tape;
      ++stats.compact_plans;
      stats.compact_nodes += t.instructions.size();
      stats.compact_slots += t.slots;
      stats.simd_groups += t.simd_groups.load();
      stats.jit_calls += t.jit_calls.load();
    }
  }
  {
    std::lock_guard<std::mutex> lock(jit_budget_->mutex);
    stats.jit_kernels = jit_budget_->kernels;
    stats.jit_bytes = jit_budget_->bytes;
    stats.jit_failures = jit_budget_->failures;
    stats.jit_compile_seconds = jit_budget_->seconds;
  }
  return stats;
}
void RegionPrunedSmoothTree::clearCache() const {
  std::lock_guard<std::mutex> builder(shared_cache_->build_mutex);
  std::lock_guard<std::mutex> lock(shared_cache_->mutex);
  shared_cache_->entries.clear();
  shared_cache_->lookup.clear();
  shared_cache_->tape_bytes=0;
  shared_cache_->resident_bytes = shared_cache_->peak_resident_bytes =
      shared_cache_->evictions = 0;
}

void RegionPrunedSmoothTree::persistenceEnabled(bool enabled) const {
  std::lock_guard<std::mutex> lock(shared_cache_->build_mutex);
  shared_cache_->persistence_enabled=enabled;
}

namespace {
template<class T> void put(std::vector<char>& bytes,const T& value) {
  const auto* p=reinterpret_cast<const char*>(&value);bytes.insert(bytes.end(),p,p+sizeof(T));
}
template<class T> T take(const std::vector<char>& bytes,std::size_t& cursor) {
  if(cursor+sizeof(T)>bytes.size()-SHA256_DIGEST_LENGTH) throw std::runtime_error("Truncated plan");
  T value;std::memcpy(&value,bytes.data()+cursor,sizeof(T));cursor+=sizeof(T);return value;
}
std::filesystem::path planPath(const RegionPruningOptions& o,const RegionKey& key) {
  std::string name;
  for(auto v:key) name+=std::to_string(v)+"_";
  return std::filesystem::path(o.persistent_directory)/(name+".plan");
}
}

// Cache files are disposable. Field/implementation identity and SHA256 payload
// integrity are checked before any instruction is used; corruption rebuilds.
std::shared_ptr<RegionPrunedSmoothTree::Plan>
RegionPrunedSmoothTree::loadPlan(const RegionKey& key) const {
  auto& cache=*shared_cache_;
  if(!cache.persistence_enabled || options_.persistent_directory.empty()) return {};
  const auto started=std::chrono::steady_clock::now();
  std::shared_ptr<Plan> result;
  try {
    if(options_.persistent_identity.size()!=64) throw std::runtime_error("Invalid plan identity");
    const auto path=planPath(options_,key);
    if(!std::filesystem::exists(path)) {++cache.disk_misses;return {};}
    const auto length=std::filesystem::file_size(path);
    if(length<184 || length>options_.max_plan_bytes+1024) throw std::runtime_error("Invalid plan size");
    std::vector<char> bytes(length);std::ifstream file(path,std::ios::binary);
    if(!file.read(bytes.data(),bytes.size())) throw std::runtime_error("Plan read failed");
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size()-sizeof(digest),digest);
    if(std::memcmp(digest,bytes.data()+bytes.size()-sizeof(digest),sizeof(digest))) throw std::runtime_error("Plan digest mismatch");
    std::size_t cursor=0;
    if(take<uint64_t>(bytes,cursor)!=0x32504c414e45534cULL) throw std::runtime_error("Plan format mismatch");
    if(std::string(bytes.data()+cursor,64)!=options_.persistent_identity) throw std::runtime_error("Plan field identity mismatch");
    cursor+=64;
    if(take<double>(bytes,cursor)!=field_->beta() || take<double>(bytes,cursor)!=options_.cell_size) throw std::runtime_error("Plan parameters mismatch");
    for(auto v:key) if(take<int64_t>(bytes,cursor)!=v) throw std::runtime_error("Plan region mismatch");
    const auto flags=take<uint64_t>(bytes,cursor),nn=take<uint64_t>(bytes,cursor),ne=take<uint64_t>(bytes,cursor),pruned=take<uint64_t>(bytes,cursor);
    if(flags>2 || nn>field_->nodeCount() || ne>field_->program_->children_.size() ||
       cursor+nn*16+ne*4+SHA256_DIGEST_LENGTH!=bytes.size()) throw std::runtime_error("Plan counts mismatch");
    result=std::make_shared<Plan>();result->full=flags==1;result->fallback=flags==2;result->pruned_references=pruned;
    if(flags && (nn || ne)) throw std::runtime_error("Invalid full plan");
    result->nodes.reserve(nn);result->children.reserve(ne);
    int last=-1;std::size_t edge=0;
    std::vector<unsigned char> present(field_->nodeCount(),0);
    for(std::size_t i=0;i<nn;++i) {
      const int id=take<int32_t>(bytes,cursor),begin=take<int32_t>(bytes,cursor),count=take<int32_t>(bytes,cursor);
      const auto intact=take<uint32_t>(bytes,cursor);
      if(id<=last || std::size_t(id)>=field_->nodeCount() || begin<0 || std::size_t(begin)!=edge || count<0 ||
         count>field_->program_->instructions_[id].count || edge+count>ne || intact>1 ||
         bool(intact)!=(count==field_->program_->instructions_[id].count)) throw std::runtime_error("Invalid plan instruction");
      if(field_->program_->instructions_[id].op!=TreeOperator::LEAF && count==0) throw std::runtime_error("Empty plan operator");
      result->nodes.push_back({id,begin,count,bool(intact)});edge+=count;last=id;present[id]=1;
    }
    if(edge!=ne || (!flags && (nn==0 || last!=field_->program_->root_))) throw std::runtime_error("Invalid plan root");
    for(std::size_t i=0;i<ne;++i) result->children.push_back(take<int32_t>(bytes,cursor));
    for(const auto& n:result->nodes) {
      const auto& source=field_->program_->instructions_[n.id];int position=source.begin;
      for(int k=n.begin;k<n.begin+n.count;++k) {
        const auto child=result->children[k];
        if(child<0 || child>=n.id || !present[child]) throw std::runtime_error("Invalid plan child");
        while(position<source.begin+source.count && field_->program_->children_[position]!=child) ++position;
        if(position==source.begin+source.count) throw std::runtime_error("Plan order/multiplicity mismatch");
        ++position;
      }
    }
    ++cache.disk_hits;
  } catch(const std::exception&) {++cache.disk_rejections;result.reset();}
  cache.disk_io_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  return result;
}

void RegionPrunedSmoothTree::savePlan(const RegionKey& key,const Plan& plan) const {
  auto& cache=*shared_cache_;
  if(!cache.persistence_enabled || options_.persistent_directory.empty() || options_.persistent_identity.size()!=64 || plan.deferred) return;
  const auto started=std::chrono::steady_clock::now();
  try {
    const auto directory=std::filesystem::path(options_.persistent_directory);
    std::filesystem::create_directories(directory);
    if(!cache.disk_scanned) {
      for(const auto& entry:std::filesystem::directory_iterator(directory))
        if(entry.is_regular_file() && entry.path().extension()==".plan") {cache.disk_bytes+=entry.file_size();++cache.disk_files;}
      cache.disk_scanned=true;
    }
    std::vector<char> bytes;put<uint64_t>(bytes,0x32504c414e45534cULL);
    bytes.insert(bytes.end(),options_.persistent_identity.begin(),options_.persistent_identity.end());
    put(bytes,field_->beta());put(bytes,options_.cell_size);for(auto v:key) put(bytes,v);
    put<uint64_t>(bytes,plan.full?1:plan.fallback?2:0);
    put<uint64_t>(bytes,plan.nodes.size());put<uint64_t>(bytes,plan.children.size());put<uint64_t>(bytes,plan.pruned_references);
    for(const auto& n:plan.nodes) {put<int32_t>(bytes,n.id);put<int32_t>(bytes,n.begin);put<int32_t>(bytes,n.count);put<uint32_t>(bytes,n.intact);}
    for(auto v:plan.children) put<int32_t>(bytes,v);
    unsigned char digest[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size(),digest);
    bytes.insert(bytes.end(),reinterpret_cast<char*>(digest),reinterpret_cast<char*>(digest)+sizeof(digest));
    const auto path=planPath(options_,key);
    const auto old=std::filesystem::exists(path)?std::filesystem::file_size(path):0;
    if(cache.disk_bytes-old+bytes.size()>options_.persistent_byte_budget || (!old && cache.disk_files>=options_.cache_capacity)) return;
    auto temporary=path;temporary+=".tmp."+std::to_string(getpid());
    {std::ofstream file(temporary,std::ios::binary);file.exceptions(std::ios::failbit|std::ios::badbit);file.write(bytes.data(),bytes.size());}
    std::filesystem::rename(temporary,path);cache.disk_bytes=cache.disk_bytes-old+bytes.size();cache.disk_files+=old==0;++cache.disk_writes;
  } catch(const std::exception&) {++cache.disk_rejections;}
  cache.disk_io_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
}

std::shared_ptr<RegionPrunedSmoothTree::Plan> RegionPrunedSmoothTree::buildPlan(
    const Vec3 &lower, const Vec3 &upper,
    const std::shared_ptr<const Plan> &parent, Scratch* supplied_scratch,
    double tail_budget) const {
  auto& scratch=supplied_scratch?*supplied_scratch:*scratch_;
  const auto &program = *field_->program_;
  const bool subset = parent && !parent->fallback && !parent->full;
  const double inherited_tail=subset?parent->tail_error_bound_m:0.;
  if(inherited_tail>tail_budget)
    throw std::invalid_argument("Parent already exceeds total tail budget");
  const double remaining_tail=std::max(0.,down(tail_budget-inherited_tail));
  const auto source_count = subset ? parent->nodes.size() : field_->nodeCount();
  const auto &source_children = subset ? parent->children : program.children_;
  const auto source_node = [&](std::size_t row) -> Plan::Node {
    if (subset)
      return parent->nodes[row];
    const auto &n = program.instructions_[row];
    return {static_cast<int>(row), n.begin, n.count, true};
  };
  auto plan = std::make_shared<Plan>();
  auto &bounds = scratch.bounds;
  // q_hard is enclosed using only interval MIN/MAX selections, then the
  // analytic subtree LSE budget is added once. No repeated nextafter/add at
  // every internal hard operation. A parent's omitted child cannot win the
  // hard extremum when total smoothing weight <700 and the omission gap >750.
  const bool hard_enclosure = !subset || parent->hard_preserving || field_->errorWeight() < 700.;
  plan->hard_preserving=hard_enclosure;
  for (std::size_t row = 0; row < source_count; ++row) {
    const auto source = source_node(row);
    const auto id = source.id;
    const auto &node = program.instructions_[id];
    ++plan->bounds_nodes;
    plan->bounds_edges += source.count;
    if (node.op == TreeOperator::LEAF) {
      const auto &plane = program.planes_[node.leaf];
      auto bound = add(add(product(plane.normal.x, lower.x, upper.x),
                           product(plane.normal.y, lower.y, upper.y)),
                       product(plane.normal.z, lower.z, upper.z));
      bounds[id] = {down(bound.lower - plane.offset),
                    up(bound.upper - plane.offset)};
    } else {
      auto bound = bounds[source_children[source.begin]];
      for (int k = source.begin + 1; k < source.begin + source.count; ++k) {
        const auto child = bounds[source_children[k]];
        if (node.op == TreeOperator::MAX) {
          bound.lower = std::max(bound.lower, child.lower);
          bound.upper = std::max(bound.upper, child.upper);
        } else {
          bound.lower = std::min(bound.lower, child.lower);
          bound.upper = std::min(bound.upper, child.upper);
        }
      }
      // Pinned parents preserve the original hard extrema, even when they
      // omit nonzero tails. Keep the ORIGINAL smoothing envelope and arity.
      if (hard_enclosure)
        bounds[id] = bound;
      else {
        const auto margin =
            64 * std::numeric_limits<double>::epsilon() *
            (1 + std::max(std::abs(bound.lower), std::abs(bound.upper)) +
             maximum_corrections_[id]);
        bounds[id] = {down(bound.lower - margin),
                      up(up(bound.upper + maximum_corrections_[id]) + margin)};
      }
    }
    if (!std::isfinite(bounds[id].lower) || !std::isfinite(bounds[id].upper)) {
      plan->fallback = true;
      return plan;
    }
  }
  if (hard_enclosure)
    for (std::size_t row = 0; row < source_count; ++row) {
      const auto id = source_node(row).id;
      const auto bound = bounds[id];
      const auto margin =
          64 * std::numeric_limits<double>::epsilon() *
          (subtree_depth_[id] + 1) *
          (1 + std::max(std::abs(bound.lower), std::abs(bound.upper)) +
           subtree_corrections_[id]);
      bounds[id] = {down(bound.lower - margin),
                    up(up(bound.upper + subtree_corrections_[id]) + margin)};
      if (!std::isfinite(bounds[id].lower) ||
          !std::isfinite(bounds[id].upper)) {
        plan->fallback = true;
        return plan;
      }
    }
  std::vector<unsigned char> keep(source_children.size(), 1), accepted_keep;
  struct Selection {
    bool pruned=false;
    std::size_t tails=0,candidates=0,overlaps=0,rejected=0;
    double bound=0;
  };
  // Retry only reduced offline children. Bounds and the builder's scratch are
  // reused; a larger local allowance is never accepted without the root check.
  const unsigned retries=tail_budget>0 && subset?options_.stream_tail_retries:0;
  query_detail::TailBoundArithmetic tail_math(field_->beta(),options_.stream_tail_shortcuts);
  auto select=[&](double local_limit) {
    std::fill(keep.begin(),keep.end(),1);
    Selection result;
    std::vector<std::pair<double,int>> candidates;
    for (std::size_t row = 0; row < source_count; ++row) {
      const auto source = source_node(row);
      const auto &node = program.instructions_[source.id];
      if (node.op == TreeOperator::LEAF) {
        if(tail_budget>0) scratch.errors[source.id]=0;
        continue;
      }
      const bool is_max = node.op == TreeOperator::MAX;
      double witness = is_max ? -infinity : infinity;
      for (int k = source.begin; k < source.begin + source.count; ++k) {
        const auto bound = bounds[source_children[k]];
        witness = is_max ? std::max(witness, bound.lower) : std::min(witness, bound.upper);
      }
      candidates.clear();
      for (int k = source.begin; k < source.begin + source.count; ++k) {
        const auto bound = bounds[source_children[k]];
        const double gap=down(is_max?witness-bound.upper:bound.lower-witness);
        // Positive smooth-envelope separation also proves a hard loser.
        if(gap>0 && remaining_tail>0) candidates.emplace_back(gap,k);
        else if(gap>0 && down(field_->beta()*gap)>750.) {
          keep[k]=0;result.pruned=true;
        }
        if(gap<=0) ++result.overlaps;
      }
      result.candidates+=candidates.size();
      if(tail_budget>0) {
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.first>b.first;});
        double mass=0,error=0;
        for(const auto& candidate:candidates) {
          const double scaled_gap=down(field_->beta()*candidate.first);
          const double next=up(mass+tail_math.weight(scaled_gap));
          const double next_error=tail_math.error(next);
          if(next_error>local_limit) {++result.rejected;continue;}
          mass=next;error=next_error;keep[candidate.second]=0;result.pruned=true;
          result.tails+=scaled_gap<=750.;
        }
        // Nodes are topologically ordered. Each retained child's propagated
        // error is already final, so selection and propagation share one scan.
        // Deleted edges still do not propagate their subtree's error.
        double inherited=0;
        for(int k=source.begin;k<source.begin+source.count;++k)
          if(!options_.stream_retained_error || keep[k])
            inherited=std::max(inherited,scratch.errors[source_children[k]]);
        const double total=inherited+error;
        scratch.errors[source.id]=total>0?up(total):0;
      }
    }
    if(tail_budget>0) {
      // F_R(approx)-F_A(original) splits into a perturbation of RETAINED
      // inputs of F_R and the already-bounded omission F_R(original)-F_A.
      // Shared nodes propagate on each retained edge, using a maximum, not sum.
      const double additional=scratch.errors[program.root_];
      result.bound=additional>0?up(inherited_tail+additional):inherited_tail;
    }
    return result;
  };
  Selection accepted;
  const double base_limit=std::max(0.,down(remaining_tail/(subtree_depth_[program.root_]+1.)));
  for(unsigned attempt=0;attempt<=retries;++attempt) {
    const double limit=std::min(remaining_tail,down(std::ldexp(base_limit,3*attempt)));
    const auto candidate=select(limit);
    ++plan->tail_statistics.tail_selection_passes;
    if(!attempt) {
      plan->tail_statistics.tail_candidates=candidate.candidates;
      plan->tail_statistics.tail_interval_overlaps=candidate.overlaps;
      plan->tail_statistics.tail_initial_budget_rejects=candidate.rejected;
    }
    if(candidate.bound>tail_budget) {
      if(!attempt) throw std::runtime_error("Root tail budget exceeded");
      ++plan->tail_statistics.tail_retry_rejects;keep=std::move(accepted_keep);break;
    }
    accepted=candidate;
    if(attempt) ++plan->tail_statistics.tail_retry_accepts;
    if(attempt==retries || !candidate.rejected) break;
    accepted_keep=keep;
  }
  const bool any_pruned=accepted.pruned;
  plan->tail_statistics.tail_exp_calls=tail_math.exp_calls;
  plan->tail_statistics.tail_exp_underflow_shortcuts=tail_math.exp_underflow_shortcuts;
  plan->tail_statistics.tail_log1p_calls=tail_math.log1p_calls;
  plan->tail_statistics.tail_log1p_identity_shortcuts=tail_math.log1p_identity_shortcuts;
  plan->tail_statistics.tail_zero_quotient_shortcuts=tail_math.zero_quotient_shortcuts;
  plan->tail_error_bound_m=accepted.bound;
  plan->tail_pruned_references=accepted.tails;
  plan->tail_statistics.tail_selected_budget_rejects=accepted.rejected;
  if (!any_pruned && !subset) {
    plan->full = true;
    return plan;
  }
  auto &reachable = scratch.reachable;
  if (++scratch.generation == 0) {
    std::fill(reachable.begin(), reachable.end(), 0);
    ++scratch.generation;
  }
  const auto generation = scratch.generation;
  reachable[program.root_] = generation;
  for (std::size_t row = source_count; row-- > 0;) {
    const auto source = source_node(row);
    if (reachable[source.id] != generation)
      continue;
    for (int k = source.begin; k < source.begin + source.count; ++k)
      if (keep[k])
        reachable[source_children[k]] = generation;
  }
  std::size_t count_nodes = 0, count_edges = 0;
  for (std::size_t row = 0; row < source_count; ++row) {
    const auto source = source_node(row);
    if (reachable[source.id] != generation)
      continue;
    ++count_nodes;
    for (int k = source.begin; k < source.begin + source.count; ++k)
      count_edges += keep[k] != 0;
  }
  if (sizeof(Plan) + count_nodes * sizeof(Plan::Node) +
          count_edges * sizeof(int) >
      options_.max_plan_bytes) {
    plan->full = true;plan->tail_error_bound_m=0;plan->tail_pruned_references=0;
    return plan;
  }
  plan->nodes.reserve(count_nodes);
  plan->children.reserve(count_edges);
  for (std::size_t row = 0; row < source_count; ++row) {
    const auto source = source_node(row);
    if (reachable[source.id] != generation)
      continue;
    const int begin = plan->children.size();
    for (int k = source.begin; k < source.begin + source.count; ++k)
      if (keep[k])
        plan->children.push_back(source_children[k]);
    const int count = plan->children.size() - begin;
    const auto &original = program.instructions_[source.id];
    plan->pruned_references += original.count - count;
    plan->nodes.push_back({source.id, begin, count, count == original.count});
  }
  return plan;
}

void RegionPrunedSmoothTree::compactPlan(Plan &plan, Scratch* supplied_scratch) const {
  if (!options_.compact || plan.full || plan.fallback)
    return;
  std::size_t leaves=0;
  for(const auto& n:plan.nodes)
    leaves+=field_->program_->instructions_[n.id].op==TreeOperator::LEAF;
  // Reject oversized tapes before allocating the dense-ID map and liveness
  // scratch. Coarse plans now serve points too, but retain the same byte caps.
  const auto estimate=plan.bytes()+sizeof(LocalTape)+
      plan.nodes.size()*sizeof(LocalTape::Instruction)+
      plan.children.size()*sizeof(int)+leaves*sizeof(std::array<double,4>);
  if(estimate>options_.max_plan_bytes ||
     estimate+sizeof(Cache::Entry)+64>options_.cache_byte_budget) return;
  {
    std::lock_guard<std::mutex> lock(shared_cache_->mutex);
    const auto extra=estimate-plan.bytes(),budget=options_.cache_byte_budget/4;
    if(extra>budget || shared_cache_->tape_bytes>budget-extra) return;
  }
  auto tape = std::make_shared<LocalTape>();
  tape->beta = field_->beta();
  tape->simd = options_.simd;
  tape->jit_enabled = options_.jit;
  tape->jit_min_calls = options_.jit_min_calls;
  tape->jit_max_nodes = options_.jit_max_nodes;
  tape->jit_budget = jit_budget_;
  tape->bulk_width=options_.bulk_points;tape->bulk_specialized=options_.bulk_specialized;
  tape->bulk_jit=options_.bulk_jit;tape->bulk_jit_min_points=options_.bulk_jit_min_points;
  tape->bulk_jit_max_nodes=options_.bulk_jit_max_nodes;tape->bulk_budget=bulk_budget_;
  auto& dense=(supplied_scratch?*supplied_scratch:*scratch_).dense;
  for (std::size_t i = 0; i < plan.nodes.size(); ++i)
    dense[plan.nodes[i].id]=int(i);
  std::vector<int> last(plan.nodes.size()), slots(plan.nodes.size()), free;
  std::vector<bool> released(plan.nodes.size(), false);
  for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
    last[i] = std::max(last[i], int(i));
    const auto &n = plan.nodes[i];
    for (int k = n.begin; k < n.begin + n.count; ++k)
      last[dense[plan.children[k]]] = i;
  }
  tape->instructions.reserve(plan.nodes.size());
  tape->children.reserve(plan.children.size());
  tape->leaves.reserve(leaves);
  for (std::size_t i = 0; i < plan.nodes.size(); ++i) {
    const auto &source = plan.nodes[i];
    const auto &n = field_->program_->instructions_[source.id];
    LocalTape::Instruction op;
    op.op = int(n.op);
    op.original_count = n.count;
    op.begin = tape->children.size();
    op.count = source.count;
    if (free.empty())
      op.destination = tape->slots++;
    else {
      op.destination = free.back();
      free.pop_back();
    }
    slots[i] = op.destination;
    for (int k = source.begin; k < source.begin + source.count; ++k)
      tape->children.push_back(slots[dense[plan.children[k]]]);
    if (n.op == TreeOperator::LEAF) {
      op.leaf = tape->leaves.size();
      const auto &p = field_->program_->planes_[n.leaf];
      tape->leaves.push_back({p.normal.x, p.normal.y, p.normal.z, p.offset});
    } else
      op.zero_correction =
          n.op == TreeOperator::MIN
              ? std::log1p(double(n.count - 1)) / field_->beta()
              : 0.;
    tape->instructions.push_back(op);
    for (int k = source.begin; k < source.begin + source.count; ++k) {
      const auto child = dense[plan.children[k]];
      if (last[child] == int(i) && !released[child]) {
        free.push_back(slots[child]);
        released[child] = true;
      }
    }
  }
  tape->root_slot = slots.back();
  if(options_.stream_cse)
    tape->eliminate_common_subexpressions(options_.stream_cse_max_nodes,options_.stream_cse_scratch_bytes);
  tape->bulk_coordinate_reuse=options_.stream_coordinate_reuse;
  if(tape->bulk_coordinate_reuse)tape->prepare_bulk_dependencies();
  if (plan.bytes() + tape->bytes() <= options_.max_plan_bytes &&
      plan.bytes()+tape->bytes()+sizeof(Cache::Entry)+64<=options_.cache_byte_budget)
    plan.tape = std::move(tape);
}

ValueGradient RegionPrunedSmoothTree::evaluateImpl(
    const Vec3 &point, std::vector<ValueGradient> &values, Cache &cache,
    RegionPruningStatistics &stats, LocalTape::Buffers &compact) const {
  if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
      !std::isfinite(point.z))
    throw std::invalid_argument("Region query must be finite");
  stats = {};
  stats.queries = 1;
  stats.full_node_visits = field_->nodeCount();
  const auto fallback = [&] {
    ++stats.fallback_queries;
    stats.node_visits = field_->nodeCount();
    stats.edge_visits = field_->edgeCount();
    return field_->evaluateWithGradientTrusted(point, values);
  };
  if (!gradient_arithmetic_safe_)
    return fallback();
  RegionKey key{};
  Vec3 lower, upper;
  if (!queryRegion(point, options_.cell_size, key, lower, upper))
    return fallback();
  const auto plan = getPlan(key, lower, upper, cache, stats);
  if (plan->fallback)
    return fallback();
  if (plan->deferred)
    ++stats.deferred_plan_queries;
  if (plan->full) {
    stats.node_visits = field_->nodeCount();
    stats.edge_visits = field_->edgeCount();
    return field_->evaluateWithGradientTrusted(point, values);
  }
  stats.node_visits = plan->nodes.size();
  stats.edge_visits = plan->children.size();
  stats.pruned_child_references = plan->pruned_references;
  if (plan->tape) {
    ++stats.compact_queries;
    stats.cse_saved_node_visits=plan->nodes.size()-plan->tape->instructions.size();
    stats.node_visits=plan->tape->instructions.size();stats.edge_visits=plan->tape->children.size();
    return plan->tape->gradient(point, compact);
  }
  const auto &program = *field_->program_;
  for (const auto &instruction : plan->nodes) {
    if (instruction.intact) {
      field_->fastNodeValueGradient(instruction.id, point, values);
      continue;
    }
    const auto &node = program.instructions_[instruction.id];
    const bool is_max = node.op == TreeOperator::MAX;
    int chosen = instruction.begin;
    double anchor = values[plan->children[chosen]].value;
    for (int k = chosen + 1; k < instruction.begin + instruction.count; ++k) {
      const double value = values[plan->children[k]].value;
      if (is_max ? value > anchor : value < anchor) {
        anchor = value;
        chosen = k;
      }
    }
    auto gradient = values[plan->children[chosen]].gradient;
    double sum = 0;
    for (int k = instruction.begin; k < instruction.begin + instruction.count;
         ++k)
      if (k != chosen) {
        const auto &child = values[plan->children[k]];
        const double gap = is_max ? anchor - child.value : child.value - anchor;
        const double scaled_gap = field_->beta() * gap;
        const double weight = scaled_gap > 750.0 ? 0.0 : std::exp(-scaled_gap);
        sum += weight;
        gradient.x += weight * child.gradient.x;
        gradient.y += weight * child.gradient.y;
        gradient.z += weight * child.gradient.z;
      }
    // Keep ORIGINAL arity even when only one child survives (upper MIN is a
    // normalized mean). MAX duplicate occurrences likewise remain distinct.
    const double correction =
        sum==0 && field_->zero_corrections_.size()==field_->nodeCount()
            ? field_->zero_corrections_[instruction.id]
            : is_max && sum == 0
            ? 0.0
            : (is_max ? std::log1p(sum)
                      : std::log1p((node.count - 1 - sum) / (1 + sum))) /
                  field_->beta();
    gradient.x /= 1 + sum;
    gradient.y /= 1 + sum;
    gradient.z /= 1 + sum;
    values[instruction.id] = {anchor + correction, gradient};
  }
  const auto &result = values[program.root_];
  return {-result.value,
          {-result.gradient.x, -result.gradient.y, -result.gradient.z}};
}

ValueGradient
RegionPrunedSmoothTree::evaluateWithGradient(const Vec3 &point,
                                             std::vector<ValueGradient> &values,
                                             Workspace &workspace) const {
  if (values.size() != field_->nodeCount() || !workspace.cache_ ||
      !workspace.cache_->matches(field_, options_))
    throw std::invalid_argument("Wrong region pruning workspace");
  return evaluateImpl(point, values, *workspace.cache_, workspace.statistics,
                      workspace.compact_workers_[0]);
}

void RegionPrunedSmoothTree::evaluateWithGradientBatch(
    const std::vector<Vec3> &points, std::vector<ValueGradient> &values,
    GradientBatchWorkspace &batch, Workspace &workspace,
    bool dynamic_schedule) const {
  if (values.size() != points.size() || batch.workers_.empty() ||
      !batch.pool_ || batch.values_per_worker_ != field_->nodeCount() ||
      !workspace.cache_ || !workspace.cache_->matches(field_, options_))
    throw std::invalid_argument("Wrong region pruning batch workspace");
  workspace.point_statistics_.resize(points.size());
  workspace.compact_workers_.resize(batch.workers_.size());
  workspace.statistics = {};
  const auto range = [&](std::size_t worker, std::size_t begin,
                         std::size_t end) {
    for (auto i = begin; i < end; ++i)
      values[i] = evaluateImpl(
          points[i], batch.workers_[worker], *workspace.cache_,
          workspace.point_statistics_[i], workspace.compact_workers_[worker]);
  };
  if (dynamic_schedule)
    detail::evaluatePointBatchDynamic(points.size(), *batch.pool_, range);
  else
    detail::evaluatePointBatch(points.size(), *batch.pool_, range);
  for (const auto &stats : workspace.point_statistics_)
    workspace.statistics += stats;
}

struct RegionPrunedSmoothTree::ScalarBatch {
  struct Entry {
    RegionKey key;
    std::size_t index;
  };
  struct Group {
    std::size_t begin, end;
    std::shared_ptr<const Plan> plan;
  };
  std::vector<Entry> entries;
  std::vector<Group> groups;
  std::vector<Entry> reordered;
  std::vector<Group> merged;
  std::vector<std::size_t> group_order;
  std::vector<RegionPruningStatistics> workers;
  std::vector<LocalTape::Buffers> compact;
};

std::shared_ptr<const RegionPrunedSmoothTree::Plan>
RegionPrunedSmoothTree::getPlan(const std::array<std::int64_t, 4> &key,
                                const Vec3 &lower, const Vec3 &upper,
                                Cache &cache, RegionPruningStatistics &stats,
                                std::size_t demand) const {
  ++stats.plan_lookups;
  bool build=true, probe_disk=false;
  // A parent's retained references are valid over every contained child cell.
  // Reuse that plan while a cold fine cell accumulates demand, rather than
  // forcing all its early points through the complete graph.
  const auto parent_plan=[&]() -> std::shared_ptr<const Plan> {
    const Vec3 middle{lower.x+(upper.x-lower.x)/2,
                      lower.y+(upper.y-lower.y)/2,lower.z+(upper.z-lower.z)/2};
    for(unsigned level=unsigned(key[3])+1;level<=options_.hierarchy_levels;++level) {
      RegionKey parent;Vec3 lo,hi;
      if(!queryRegion(middle,std::ldexp(options_.cell_size,2*int(level)),parent,lo,hi) ||
          lo.x>lower.x || lo.y>lower.y || lo.z>lower.z ||
          hi.x<upper.x || hi.y<upper.y || hi.z<upper.z) continue;
      parent[3]=level;
      // Aggregate the demand of sibling fine cells, even when none reaches
      // its own promotion threshold. Recurse without holding either mutex.
      auto plan=getPlan(parent,lo,hi,cache,stats,demand);
      if(!plan->deferred && !plan->full && !plan->fallback)
        ++stats.ancestor_plan_reuses;
      return plan;
    }
    return deferred_plan_;
  };
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found = cache.lookup.find(key);
    if (found != cache.lookup.end()) {
      auto &entry = *found->second;
      cache.entries.splice(cache.entries.begin(), cache.entries, found->second);
      if (!entry.plan->deferred) {
        ++stats.region_cache_hits;
        return entry.plan;
      }
      entry.seen =
          std::min(options_.min_region_queries,
                   entry.seen + std::min(demand, options_.min_region_queries));
      if (entry.seen < options_.min_region_queries)
        build=false;
    } else if (demand < options_.min_region_queries) {
      cache.store(key, deferred_plan_, demand);
      build=false;
      probe_disk=cache.persistence_enabled && !options_.persistent_directory.empty();
    }
  }
  if(!build && !probe_disk) return parent_plan();
  const auto waiting = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> build_lock(cache.build_mutex);
  stats.plan_build_wait_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - waiting)
          .count();
  if(!build) {
    {std::lock_guard<std::mutex> lock(cache.mutex);
      const auto found=cache.lookup.find(key);
      if(found!=cache.lookup.end() && !found->second->plan->deferred) return found->second->plan;
    }
    auto saved=loadPlan(key);
    if(saved) {
      compactPlan(*saved);
      std::lock_guard<std::mutex> lock(cache.mutex);cache.store(key,saved);return saved;
    }
    build_lock.unlock();return parent_plan();
  }
  return getPlanLocked(key, lower, upper, cache, stats);
}

std::shared_ptr<const RegionPrunedSmoothTree::Plan>
RegionPrunedSmoothTree::getPlanLocked(const std::array<std::int64_t, 4> &key,
                                      const Vec3 &lower, const Vec3 &upper,
                                      Cache &cache,
                                      RegionPruningStatistics &stats) const {
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found = cache.lookup.find(key);
    if (found != cache.lookup.end() && !found->second->plan->deferred) {
      cache.entries.splice(cache.entries.begin(), cache.entries, found->second);
      ++stats.region_cache_hits;
      return found->second->plan;
    }
  }
  if(auto saved=loadPlan(key)) {
    compactPlan(*saved);
    std::lock_guard<std::mutex> lock(cache.mutex);cache.store(key,saved);return saved;
  }
  std::shared_ptr<const Plan> parent;
  if (key[3] < options_.hierarchy_levels) {
    RegionKey parent_key{};
    Vec3 parent_lower, parent_upper;
    const Vec3 middle{lower.x + (upper.x - lower.x) / 2,
                      lower.y + (upper.y - lower.y) / 2,
                      lower.z + (upper.z - lower.z) / 2};
    const auto size =
        std::ldexp(options_.cell_size, 2 * static_cast<int>(key[3] + 1));
    if (queryRegion(middle, size, parent_key, parent_lower, parent_upper) &&
        parent_lower.x <= lower.x && parent_lower.y <= lower.y &&
        parent_lower.z <= lower.z && parent_upper.x >= upper.x &&
        parent_upper.y >= upper.y && parent_upper.z >= upper.z) {
      parent_key[3] = key[3] + 1;
      parent =
          getPlanLocked(parent_key, parent_lower, parent_upper, cache, stats);
    }
  }
  const auto started = std::chrono::steady_clock::now();
  auto plan = buildPlan(lower, upper, parent);
  // Coarse plans serve cold descendants; compile them under the same byte cap.
  compactPlan(*plan);
  savePlan(key,*plan);
  ++stats.region_builds;
  stats.plan_build_seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  stats.bounds_node_visits += plan->bounds_nodes;
  stats.bounds_edge_visits += plan->bounds_edges;
  std::lock_guard<std::mutex> lock(cache.mutex);
  cache.store(key, plan);
  return plan;
}

double RegionPrunedSmoothTree::evaluateScalarPlan(
    const Vec3 &point, std::vector<double> &values, const Plan *plan,
    RegionPruningStatistics &stats, LocalTape::Buffers &compact) const {
  ++stats.queries;
  ++stats.scalar_queries;
  stats.full_node_visits += field_->nodeCount();
  if (!plan || plan->fallback) {
    ++stats.fallback_queries;
    stats.node_visits += field_->nodeCount();
    stats.edge_visits += field_->edgeCount();
    return field_->evaluate(point, values);
  }
  if (plan->deferred)
    ++stats.deferred_plan_queries;
  if (plan->full) {
    stats.node_visits += field_->nodeCount();
    stats.edge_visits += field_->edgeCount();
    return -field_->upperValueFastScalar(point, values);
  }
  stats.node_visits += plan->nodes.size();
  stats.edge_visits += plan->children.size();
  stats.pruned_child_references += plan->pruned_references;
  if (plan->tape) {
    ++stats.compact_queries;
    const auto saved=plan->nodes.size()-plan->tape->instructions.size();
    stats.cse_saved_node_visits+=saved;stats.node_visits-=saved;
    stats.edge_visits-=plan->children.size()-plan->tape->children.size();
    return plan->tape->value(point, compact);
  }
  const auto &program = *field_->program_;
  for (const auto &instruction : plan->nodes) {
    if (instruction.intact) {
      field_->fastNodeValueScalar(instruction.id, point, values);
      continue;
    }
    const auto &node = program.instructions_[instruction.id];
    const bool is_max = node.op == TreeOperator::MAX;
    int chosen = instruction.begin;
    double anchor = values[plan->children[chosen]];
    for (int k = chosen + 1; k < instruction.begin + instruction.count; ++k) {
      const auto value = values[plan->children[k]];
      if (is_max ? value > anchor : value < anchor) {
        anchor = value;
        chosen = k;
      }
    }
    double sum = 0;
    for (int k = instruction.begin; k < instruction.begin + instruction.count;
         ++k)
      if (k != chosen) {
        const auto child = values[plan->children[k]];
        const auto gap = is_max ? anchor - child : child - anchor;
        const auto scaled = field_->beta() * gap;
        sum += scaled > 750.0 ? 0.0 : std::exp(-scaled);
      }
    // Original arity, not the number of surviving references.
    const auto correction =
        sum==0 && field_->zero_corrections_.size()==field_->nodeCount()
            ? field_->zero_corrections_[instruction.id]
            : is_max && sum == 0
            ? 0.0
            : (is_max ? std::log1p(sum)
                      : std::log1p((node.count - 1 - sum) / (1 + sum))) /
                  field_->beta();
    values[instruction.id] = anchor + correction;
  }
  return -values[program.root_];
}

double RegionPrunedSmoothTree::evaluate(const Vec3 &point,
                                        std::vector<double> &values,
                                        Workspace &workspace) const {
  if (values.size() != field_->nodeCount() || !workspace.cache_ ||
      !workspace.cache_->matches(field_, options_))
    throw std::invalid_argument("Wrong scalar regional workspace");
  workspace.statistics = {};
  RegionKey key{};
  Vec3 lower, upper;
  const auto plan =
      queryRegion(point, options_.cell_size, key, lower, upper)
          ? getPlan(key, lower, upper, *workspace.cache_, workspace.statistics)
          : nullptr;
  return evaluateScalarPlan(point, values, plan.get(), workspace.statistics,
                            workspace.compact_workers_[0]);
}

void RegionPrunedSmoothTree::evaluateBatch(const std::vector<Vec3> &points,
                                           std::vector<double> &values,
                                           ValueBatchWorkspace &batch,
                                           Workspace &workspace) const {
  if (points.size() > 1000000 || values.size() != points.size() ||
      batch.workers_.empty() || !batch.pool_ ||
      batch.values_per_worker_ != field_->nodeCount() || !workspace.cache_ ||
      !workspace.cache_->matches(field_, options_))
    throw std::invalid_argument("Wrong scalar regional batch workspace");
  if (!workspace.scalar_batch_)
    workspace.scalar_batch_ = std::make_shared<ScalarBatch>();
  auto &buffers = *workspace.scalar_batch_;
  buffers.entries.resize(points.size());
  buffers.workers.assign(batch.workers_.size(), {});
  buffers.compact.resize(batch.workers_.size());
  workspace.statistics = {};
  workspace.statistics.scalar_batches = 1;
  const RegionKey invalid{std::numeric_limits<std::int64_t>::max(),
                          std::numeric_limits<std::int64_t>::max(),
                          std::numeric_limits<std::int64_t>::max()};
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto &p = points[i];
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      throw std::invalid_argument("Scalar regional query must be finite");
    auto &entry = buffers.entries[i];
    entry.index = i;
    Vec3 lower, upper;
    if (!queryRegion(p, options_.cell_size, entry.key, lower, upper))
      entry.key = invalid;
  }
  std::sort(buffers.entries.begin(), buffers.entries.end(),
            [](const auto &a, const auto &b) {
              return a.key < b.key || (a.key == b.key && a.index < b.index);
            });
  std::size_t cursor = 0;
  while (cursor < buffers.entries.size()) {
    buffers.groups.clear();
    buffers.merged.clear();
    const auto wave_begin = cursor;
    std::size_t active_bytes = 0;
    std::unordered_set<const Plan*> active_plans;
    while (cursor < buffers.entries.size() &&
           buffers.groups.size() <
               std::min<std::size_t>(options_.cache_capacity, 64) &&
           (buffers.groups.empty() ||
            active_bytes < options_.cache_byte_budget / 8)) {
      const auto begin = cursor;
      const auto key = buffers.entries[cursor].key;
      while (cursor < buffers.entries.size() &&
             buffers.entries[cursor].key == key)
        ++cursor;
      std::shared_ptr<const Plan> plan;
      if (key != invalid) {
        RegionKey checked_key{};
        Vec3 lower, upper;
        if (!queryRegion(points[buffers.entries[begin].index],
                         options_.cell_size, checked_key, lower, upper) ||
            checked_key != key)
          throw std::runtime_error(
              "Regional grouping changed during evaluation");
        plan = getPlan(key, lower, upper, *workspace.cache_,
                       workspace.statistics, cursor - begin);
        workspace.statistics.within_batch_plan_reuses += cursor - begin - 1;
      }
      buffers.groups.push_back({begin, cursor, std::move(plan)});
      if (buffers.groups.back().plan && active_plans.insert(buffers.groups.back().plan.get()).second)
        active_bytes += buffers.groups.back().plan->bytes();
    }
    // Different fine cells often resolve to the same coarse plan. Group by
    // the actual immutable plan, then restore values by their input indices.
    // This enables four-point SIMD even when each fine cell has only one point.
    buffers.group_order.resize(buffers.groups.size());
    std::iota(buffers.group_order.begin(),buffers.group_order.end(),0);
    std::stable_sort(buffers.group_order.begin(),buffers.group_order.end(),[&](auto a,auto b) {
      return std::less<const Plan*>{}(buffers.groups[a].plan.get(),buffers.groups[b].plan.get());
    });
    buffers.reordered.clear();buffers.merged.clear();
    for(auto i:buffers.group_order) {
      const auto& g=buffers.groups[i];
      if(buffers.merged.empty() || buffers.merged.back().plan.get()!=g.plan.get()) {
        const auto position=wave_begin+buffers.reordered.size();
        buffers.merged.push_back({position,position,g.plan});
      }
      buffers.reordered.insert(buffers.reordered.end(),buffers.entries.begin()+g.begin,buffers.entries.begin()+g.end);
      buffers.merged.back().end=wave_begin+buffers.reordered.size();
    }
    std::copy(buffers.reordered.begin(),buffers.reordered.end(),buffers.entries.begin()+wave_begin);
    buffers.groups.swap(buffers.merged);
    ++workspace.statistics.scalar_waves;
    const auto range = [&](std::size_t worker, std::size_t begin,
                           std::size_t end) {
      std::size_t position = wave_begin + begin;
      const auto stop = wave_begin + end;
      auto group = std::lower_bound(
          buffers.groups.begin(), buffers.groups.end(), position,
          [](const auto &g, std::size_t value) { return g.end <= value; });
      while (position < stop) {
        const auto finish = std::min(stop, group->end);
        if (group->plan && group->plan->tape) {
          const auto &tape = *group->plan->tape;
          while (position + 4 <= finish) {
            std::array<Vec3, 4> p;
            std::array<double, 4> v;
            for (int k = 0; k < 4; ++k)
              p[k] = points[buffers.entries[position + k].index];
            tape.four(p, v, buffers.compact[worker]);
            for (int k = 0; k < 4; ++k)
              values[buffers.entries[position + k].index] = v[k];
            auto &stats = buffers.workers[worker];
            stats.queries += 4;
            stats.scalar_queries += 4;
            stats.compact_queries += 4;
            stats.simd_groups += tape.simd && LocalTape::simd_available();
            stats.full_node_visits += 4 * field_->nodeCount();
            stats.node_visits += 4 * tape.instructions.size();
            stats.edge_visits += 4 * tape.children.size();
            stats.cse_saved_node_visits+=4*(group->plan->nodes.size()-tape.instructions.size());
            position += 4;
          }
        }
        for (; position < finish; ++position) {
          const auto index = buffers.entries[position].index;
          values[index] = evaluateScalarPlan(
              points[index], batch.workers_[worker], group->plan.get(),
              buffers.workers[worker], buffers.compact[worker]);
        }
        ++group;
      }
    };
    detail::evaluatePointBatch(cursor - wave_begin, *batch.pool_, range);
  }
  for (const auto &stats : buffers.workers)
    workspace.statistics += stats;
}
std::array<std::size_t,3> RegionPrunedSmoothTree::builderStatistics() const {
  std::lock_guard<std::mutex> lock(builders_->mutex);
  return {builders_->slots.size(),builders_->peak,builders_->bytes};
}
RegionPrunedSmoothTree::RegionSession RegionPrunedSmoothTree::prepareRegion(
    const Vec3& lower,const Vec3& upper,double tail_budget,const RegionSession* parent,bool compile) const {
  const double lo[3]={lower.x,lower.y,lower.z},hi[3]={upper.x,upper.y,upper.z};
  for(int d=0;d<3;++d) if(!std::isfinite(lo[d]) || !std::isfinite(hi[d]) || lo[d]>hi[d] ||
      std::max(std::abs(lo[d]),std::abs(hi[d]))>1e6) throw std::invalid_argument("Invalid offline region bounds");
  if(!std::isfinite(tail_budget) || tail_budget<0 || tail_budget>.001)
    throw std::invalid_argument("Invalid offline tail budget");
  if(parent && (parent->owner!=field_ || !parent->plan ||
      lower.x<parent->lower.x || lower.y<parent->lower.y || lower.z<parent->lower.z ||
      upper.x>parent->upper.x || upper.y>parent->upper.y || upper.z>parent->upper.z ||
      parent->tail_error_bound_m>tail_budget ||
      (!parent->plan->full && !parent->plan->fallback && !parent->plan->hard_preserving)))
    throw std::invalid_argument("Invalid parent region, containment or total budget");
  RegionSession session;session.owner=field_;session.lower=lower;session.upper=upper;
  const auto waiting=std::chrono::steady_clock::now();
  const auto slot=builders_->acquire(tail_budget>0);
  struct Guard {Builders* pool;std::size_t slot;~Guard(){pool->release(slot);}} guard{builders_.get(),slot};
  const auto start=std::chrono::steady_clock::now();
  const auto inherited=parent?parent->plan:std::shared_ptr<const Plan>{};
  auto plan=buildPlan(lower,upper,inherited,builders_->slots[slot].scratch.get(),tail_budget);
  const auto reduced=std::chrono::steady_clock::now();
  if(compile) compactPlan(*plan,builders_->slots[slot].scratch.get());
  const auto finished=std::chrono::steady_clock::now();
  session.construction.tail_selection_passes=plan->tail_statistics.tail_selection_passes;
  session.construction.tail_retry_accepts=plan->tail_statistics.tail_retry_accepts;
  session.construction.tail_retry_rejects=plan->tail_statistics.tail_retry_rejects;
  session.construction.tail_candidates=plan->tail_statistics.tail_candidates;
  session.construction.tail_interval_overlaps=plan->tail_statistics.tail_interval_overlaps;
  session.construction.tail_initial_budget_rejects=plan->tail_statistics.tail_initial_budget_rejects;
  session.construction.tail_selected_budget_rejects=plan->tail_statistics.tail_selected_budget_rejects;
  session.construction.tail_exp_calls=plan->tail_statistics.tail_exp_calls;
  session.construction.tail_exp_underflow_shortcuts=plan->tail_statistics.tail_exp_underflow_shortcuts;
  session.construction.tail_log1p_calls=plan->tail_statistics.tail_log1p_calls;
  session.construction.tail_log1p_identity_shortcuts=plan->tail_statistics.tail_log1p_identity_shortcuts;
  session.construction.tail_zero_quotient_shortcuts=plan->tail_statistics.tail_zero_quotient_shortcuts;
  session.construction.region_builds=1;
  session.construction.plan_build_wait_seconds=std::chrono::duration<double>(start-waiting).count();
  session.construction.plan_build_seconds=std::chrono::duration<double>(finished-start).count();
  session.construction.plan_reduction_seconds=std::chrono::duration<double>(reduced-start).count();
  session.construction.plan_compact_seconds=std::chrono::duration<double>(finished-reduced).count();
  session.construction.ancestor_plan_reuses=inherited && !inherited->full && !inherited->fallback;
  session.inherited_tail_error_bound_m=session.construction.ancestor_plan_reuses?inherited->tail_error_bound_m:0.;
  session.construction.bounds_node_visits=plan->bounds_nodes;
  session.construction.bounds_edge_visits=plan->bounds_edges;
  session.tail_error_bound_m=plan->tail_error_bound_m;session.bytes=plan->bytes();
  session.retained_nodes=plan->full||plan->fallback?field_->nodeCount():plan->nodes.size();
  session.tail_pruned_references=plan->tail_pruned_references;
  for(const auto& n:plan->nodes) {
    const auto op=field_->program_->instructions_[n.id].op;
    ++session.arities[op==TreeOperator::LEAF?0:std::min(4,n.count)];
  }
  session.compact=bool(plan->tape);
  session.evaluation_nodes=plan->tape?plan->tape->instructions.size():session.retained_nodes;
  session.evaluation_edges=plan->tape?plan->tape->children.size():
      (plan->full||plan->fallback?field_->edgeCount():plan->children.size());
  if(plan->tape)session.cse=plan->tape->cse;
  session.plan=std::move(plan);return session;
}
RegionPruningStatistics RegionPrunedSmoothTree::compileRegion(RegionSession& session) const {
  if(session.owner!=field_ || !session.plan) throw std::invalid_argument("Foreign region compilation");
  RegionPruningStatistics delta;
  if(session.plan->tape || session.plan->full || session.plan->fallback || !options_.compact) return delta;
  const auto waiting=std::chrono::steady_clock::now();
  const auto slot=builders_->acquire(false);
  struct Guard {Builders* pool;std::size_t slot;~Guard(){pool->release(slot);}} guard{builders_.get(),slot};
  const auto start=std::chrono::steady_clock::now();
  auto compiled=std::make_shared<Plan>(*session.plan);
  compactPlan(*compiled,builders_->slots[slot].scratch.get());
  const auto finished=std::chrono::steady_clock::now();
  delta.plan_build_wait_seconds=std::chrono::duration<double>(start-waiting).count();
  delta.plan_compact_seconds=delta.plan_build_seconds=std::chrono::duration<double>(finished-start).count();
  session.construction+=delta;session.compact=bool(compiled->tape);
  if(compiled->tape) {
    session.cse=compiled->tape->cse;session.evaluation_nodes=compiled->tape->instructions.size();
    session.evaluation_edges=compiled->tape->children.size();
  }
  session.bytes=compiled->bytes();session.plan=std::move(compiled);
  return delta;
}
void RegionPrunedSmoothTree::evaluateRegionBatch(const std::vector<Vec3>& points,
    std::vector<double>& values,ValueBatchWorkspace& batch,Workspace& work,
    const RegionSession& session) const {
  if(session.owner!=field_ || !session.plan || batch.workers_.size()!=1 ||
      values.size()!=points.size() || !work.cache_ || !work.cache_->matches(field_,options_))
    throw std::invalid_argument("Wrong offline region workspace");
  for(const auto& p:points)
    if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
       p.x<session.lower.x || p.x>session.upper.x || p.y<session.lower.y ||
       p.y>session.upper.y || p.z<session.lower.z || p.z>session.upper.z)
      throw std::invalid_argument("Point outside pinned offline region");
  work.statistics={};auto& stats=work.statistics;
  auto& compact=work.compact_workers_[0];const auto& plan=*session.plan;
  if(plan.tape) {
    const auto bp=compact.bulk_points,jp=compact.bulk_jit_points,ex=compact.exp_groups,lg=compact.log_groups,
        reused_nodes=compact.reused_node_visits,reused_edges=compact.reused_edge_visits;
    plan.tape->bulk(points.data(),values.data(),points.size(),compact);
    stats.bulk_points=compact.bulk_points-bp;stats.bulk_jit_points=compact.bulk_jit_points-jp;
    stats.exp_groups=compact.exp_groups-ex;stats.log_groups=compact.log_groups-lg;
    stats.queries=stats.scalar_queries=stats.compact_queries=points.size();
    stats.full_node_visits=points.size()*field_->nodeCount();stats.node_visits=points.size()*plan.tape->instructions.size();
    stats.edge_visits=points.size()*plan.tape->children.size();stats.scalar_batches=1;
    stats.cse_saved_node_visits=points.size()*(plan.nodes.size()-plan.tape->instructions.size());
    stats.coordinate_reused_node_visits=compact.reused_node_visits-reused_nodes;
    stats.coordinate_reused_edge_visits=compact.reused_edge_visits-reused_edges;
    stats.node_visits-=stats.coordinate_reused_node_visits;stats.edge_visits-=stats.coordinate_reused_edge_visits;
    stats.pruned_child_references=points.size()*plan.pruned_references;
    stats.simd_groups=plan.tape->simd && LocalTape::simd_available()?points.size()/4:0;
    stats.within_batch_plan_reuses=points.empty()?0:points.size()-1;return;
  }
  std::size_t i=0;
  for(;i<points.size();++i) values[i]=evaluateScalarPlan(points[i],batch.workers_[0],&plan,stats,compact);
  stats.scalar_batches=1;stats.within_batch_plan_reuses=points.empty()?0:points.size()-1;
}
} // namespace rokae_demo::halfspace
