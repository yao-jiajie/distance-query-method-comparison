#include <rokae_demo/region_pruned_smooth_tree.hpp>

#include <array>
#include <list>
#include <mutex>
#include <unordered_map>

namespace rokae_demo::halfspace
{
namespace
{
constexpr double infinity = std::numeric_limits<double>::infinity();
double down(double value) { return std::nextafter(value, -infinity); }
double up(double value) { return std::nextafter(value, infinity); }
struct Interval { double lower, upper; };
using RegionKey = std::array<std::int64_t, 3>;
struct RegionHash
{
  std::size_t operator()(const RegionKey& key) const
  {
    std::size_t hash = 0;
    for(const auto coordinate : key)
      hash ^= std::hash<std::int64_t>{}(coordinate) + std::size_t{0x9e3779b9}
              + (hash << 6) + (hash >> 2);
    return hash;
  }
};

bool queryRegion(const Vec3& point, double size, RegionKey& key,
                 Vec3& lower, Vec3& upper)
{
  const double coordinates[3]{point.x, point.y, point.z};
  double lo[3], hi[3];
  for(unsigned axis = 0; axis < 3; ++axis)
  {
    const long double index = std::floor(static_cast<long double>(coordinates[axis]) / size);
    // Leave room for index+1 and avoid an out-of-range integer conversion.
    if(!std::isfinite(index) || index <= std::numeric_limits<std::int64_t>::min() ||
       index >= std::numeric_limits<std::int64_t>::max()) return false;
    key[axis] = static_cast<std::int64_t>(index);
    lo[axis] = down(static_cast<double>(index * size));
    hi[axis] = up(static_cast<double>((index + 1) * size));
    if(!std::isfinite(lo[axis]) || !std::isfinite(hi[axis]) ||
       lo[axis] > coordinates[axis] || hi[axis] < coordinates[axis]) return false;
  }
  lower = {lo[0], lo[1], lo[2]}; upper = {hi[0], hi[1], hi[2]};
  return true;
}

Interval product(double coefficient, double lower, double upper)
{
  return coefficient >= 0 ? Interval{down(coefficient * lower), up(coefficient * upper)}
                          : Interval{down(coefficient * upper), up(coefficient * lower)};
}
Interval add(Interval a, Interval b)
{ return {down(a.lower + b.lower), up(a.upper + b.upper)}; }
} // namespace

RegionPruningStatistics& RegionPruningStatistics::operator+=(const RegionPruningStatistics& other)
{
  queries += other.queries; full_node_visits += other.full_node_visits;
  node_visits += other.node_visits; edge_visits += other.edge_visits;
  pruned_child_references += other.pruned_child_references;
  region_cache_hits += other.region_cache_hits; region_builds += other.region_builds;
  bounds_node_visits += other.bounds_node_visits; bounds_edge_visits += other.bounds_edge_visits;
  fallback_queries += other.fallback_queries;
  plan_lookups += other.plan_lookups;within_batch_plan_reuses += other.within_batch_plan_reuses;
  scalar_queries += other.scalar_queries;scalar_batches += other.scalar_batches;scalar_waves += other.scalar_waves;
  return *this;
}

struct RegionPrunedSmoothTree::Plan
{
  struct Node { int id, begin, count; bool intact; };
  std::vector<Node> nodes;
  std::vector<int> children;
  std::size_t pruned_references = 0;
  std::size_t bounds_nodes = 0, bounds_edges = 0;
  bool fallback = false;
  bool full = false;
};

struct RegionPrunedSmoothTree::Cache
{
  struct Entry { RegionKey key; std::shared_ptr<const Plan> plan; };
  const SmoothTree* field = nullptr;
  RegionPruningOptions options;
  bool matches(const SmoothTree* candidate, const RegionPruningOptions& settings) const
  { return field == candidate && options.cell_size == settings.cell_size && options.cache_capacity == settings.cache_capacity; }
  std::mutex mutex;
  std::list<Entry> entries;
  std::unordered_map<RegionKey, std::list<Entry>::iterator, RegionHash> lookup;
};

RegionPrunedSmoothTree::RegionPrunedSmoothTree(const SmoothTree& field,
                                               const RegionPruningOptions& options)
    : field_(&field), options_(options)
{
  if(!std::isfinite(options.cell_size) || options.cell_size <= 0 || options.cache_capacity == 0)
    throw std::invalid_argument("Region pruning requires a positive finite cell size and cache capacity");
  // Reuse the production predecoded kernel for every intact instruction.
  if(!field.predecodedKernelEnabled())
    throw std::invalid_argument("Region pruning requires a predecoded smooth field");
  maximum_corrections_.reserve(field.nodeCount());
  std::vector<double> gradient_bounds(field.nodeCount());
  for(std::size_t id = 0; id < field.nodeCount(); ++id)
  {
    const auto& node = field.program_->instructions_[id];
    maximum_corrections_.push_back(node.op == TreeOperator::LEAF ? 0.0
        : up(std::log1p(static_cast<double>(node.count - 1)) / field.beta()));
    if(node.op == TreeOperator::LEAF)
    {
      const auto& normal = field.program_->planes_[node.leaf].normal;
      gradient_bounds[id] = std::max({std::abs(normal.x), std::abs(normal.y), std::abs(normal.z)});
    }
    else
    {
      double bound = 0;
      for(int k = node.begin; k < node.begin + node.count; ++k)
        bound = std::max(bound, gradient_bounds[field.program_->children_[k]]);
      // Do not hide a nonfinite gradient in the full kernel by skipping its
      // subtree. Guard unnormalized weighted sums and allow rounding growth.
      if(bound > std::numeric_limits<double>::max() / (static_cast<double>(node.count) + 1))
        gradient_arithmetic_safe_ = false;
      gradient_bounds[id] = up(bound * (1 + 16 * std::numeric_limits<double>::epsilon() * node.count));
      if(!std::isfinite(gradient_bounds[id])) gradient_arithmetic_safe_ = false;
    }
  }
}

RegionPrunedSmoothTree::Workspace RegionPrunedSmoothTree::makeWorkspace(std::size_t point_count) const
{
  Workspace workspace;
  workspace.cache_ = std::make_shared<Cache>();
  workspace.cache_->field = field_; workspace.cache_->options = options_;
  workspace.point_statistics_.resize(point_count);
  return workspace;
}

std::shared_ptr<const RegionPrunedSmoothTree::Plan>
RegionPrunedSmoothTree::buildPlan(const Vec3& lower, const Vec3& upper) const
{
  const auto& program = *field_->program_;
  auto plan = std::make_shared<Plan>();
  std::vector<Interval> bounds(field_->nodeCount());
  // A cheap enclosure: both upper MIN and upper MAX are between the hard
  // extremum and that extremum + log(original arity)/beta. No query-point
  // subtree evaluation or per-region exp/log calls are needed.
  for(std::size_t id = 0; id < bounds.size(); ++id)
  {
    const auto& node = program.instructions_[id];
    ++plan->bounds_nodes; plan->bounds_edges += node.count;
    if(node.op == TreeOperator::LEAF)
    {
      const auto& plane = program.planes_[node.leaf];
      auto bound = add(add(product(plane.normal.x, lower.x, upper.x),
                           product(plane.normal.y, lower.y, upper.y)),
                       product(plane.normal.z, lower.z, upper.z));
      bounds[id] = {down(bound.lower - plane.offset), up(bound.upper - plane.offset)};
    }
    else
    {
      auto bound = bounds[program.children_[node.begin]];
      for(int k = node.begin + 1; k < node.begin + node.count; ++k)
      {
        const auto child = bounds[program.children_[k]];
        if(node.op == TreeOperator::MAX)
        { bound.lower = std::max(bound.lower, child.lower); bound.upper = std::max(bound.upper, child.upper); }
        else
        { bound.lower = std::min(bound.lower, child.lower); bound.upper = std::min(bound.upper, child.upper); }
      }
      const auto margin=64*std::numeric_limits<double>::epsilon()*(1+std::max(std::abs(bound.lower),std::abs(bound.upper))+maximum_corrections_[id]);
      bounds[id] = {down(bound.lower-margin), up(up(bound.upper + maximum_corrections_[id])+margin)};
    }
    // Overflow or an unusable enclosure takes the original full path. Do not
    // mask a full evaluator's nonfinite result by dropping an invalid branch.
    if(!std::isfinite(bounds[id].lower) || !std::isfinite(bounds[id].upper))
    { plan->fallback = true; return plan; }
  }

  std::vector<unsigned char> keep(program.children_.size(), 1), reachable(bounds.size(), 0);
  bool any_pruned = false;
  for(const auto& node : program.instructions_) if(node.op != TreeOperator::LEAF)
  {
    const bool is_max = node.op == TreeOperator::MAX;
    double witness = is_max ? -infinity : infinity;
    for(int k = node.begin; k < node.begin + node.count; ++k)
    {
      const auto bound = bounds[program.children_[k]];
      witness = is_max ? std::max(witness, bound.lower) : std::min(witness, bound.upper);
    }
    for(int k = node.begin; k < node.begin + node.count; ++k)
    {
      const auto bound = bounds[program.children_[k]];
      const double gap = down(is_max ? witness - bound.upper : bound.lower - witness);
      // Round the bound down; this must imply the original kernel's >750 test
      // for every point in this region, including closed cell boundaries.
      if(gap > 0 && down(field_->beta() * gap) > 750.0)
      { keep[k] = 0; any_pruned = true; }
    }
  }
  // A region with no eligible branch keeps only a tiny cache entry and calls
  // the original kernel; do not copy a full execution plan for every region.
  if(!any_pruned) { plan->full = true; return plan; }
  reachable[program.root_] = 1;
  for(std::size_t id = bounds.size(); id-- > 0;) if(reachable[id])
  {
    const auto& node = program.instructions_[id];
    for(int k = node.begin; k < node.begin + node.count; ++k)
      if(keep[k]) reachable[program.children_[k]] = 1;
  }
  for(std::size_t id = 0; id < bounds.size(); ++id) if(reachable[id])
  {
    const auto& node = program.instructions_[id];
    const int begin = static_cast<int>(plan->children.size());
    for(int k = node.begin; k < node.begin + node.count; ++k)
      if(keep[k]) plan->children.push_back(program.children_[k]);
    const int count = static_cast<int>(plan->children.size()) - begin;
    plan->pruned_references += node.count - count;
    plan->nodes.push_back({static_cast<int>(id), begin, count, count == node.count});
  }
  return plan;
}

ValueGradient RegionPrunedSmoothTree::evaluateImpl(const Vec3& point,
    std::vector<ValueGradient>& values, Cache& cache, RegionPruningStatistics& stats) const
{
  if(!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
    throw std::invalid_argument("Region query must be finite");
  stats = {}; stats.queries = 1; stats.full_node_visits = field_->nodeCount();
  const auto fallback = [&] {
    ++stats.fallback_queries;
    stats.node_visits = field_->nodeCount(); stats.edge_visits = field_->edgeCount();
    return field_->evaluateWithGradientTrusted(point, values);
  };
  if(!gradient_arithmetic_safe_) return fallback();
  RegionKey key{}; Vec3 lower, upper;
  if(!queryRegion(point, options_.cell_size, key, lower, upper)) return fallback();
  std::shared_ptr<const Plan> plan;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found = cache.lookup.find(key);
    if(found != cache.lookup.end())
    {
      plan = found->second->plan;
      cache.entries.splice(cache.entries.begin(), cache.entries, found->second);
      ++stats.region_cache_hits;
    }
  }
  if(!plan)
  {
    plan = buildPlan(lower, upper);
    ++stats.region_builds;
    stats.bounds_node_visits = plan->bounds_nodes; stats.bounds_edge_visits = plan->bounds_edges;
    std::lock_guard<std::mutex> lock(cache.mutex);
    // Other workers can build the same region concurrently. Keep one immutable
    // plan, but report the construction work actually paid by this worker.
    if(cache.lookup.find(key) == cache.lookup.end())
    {
      if(cache.entries.size() == options_.cache_capacity)
      { cache.lookup.erase(cache.entries.back().key); cache.entries.pop_back(); }
      cache.entries.push_front({key, plan});
      cache.lookup.emplace(key, cache.entries.begin());
    }
  }
  if(plan->fallback) return fallback();
  if(plan->full)
  {
    stats.node_visits = field_->nodeCount(); stats.edge_visits = field_->edgeCount();
    return field_->evaluateWithGradientTrusted(point, values);
  }
  stats.node_visits = plan->nodes.size(); stats.edge_visits = plan->children.size();
  stats.pruned_child_references = plan->pruned_references;
  const auto& program = *field_->program_;
  for(const auto& instruction : plan->nodes)
  {
    if(instruction.intact)
    { field_->fastNodeValueGradient(instruction.id, point, values); continue; }
    const auto& node = program.instructions_[instruction.id];
    const bool is_max = node.op == TreeOperator::MAX;
    int chosen = instruction.begin;
    double anchor = values[plan->children[chosen]].value;
    for(int k = chosen + 1; k < instruction.begin + instruction.count; ++k)
    {
      const double value = values[plan->children[k]].value;
      if(is_max ? value > anchor : value < anchor) { anchor = value; chosen = k; }
    }
    auto gradient = values[plan->children[chosen]].gradient;
    double sum = 0;
    for(int k = instruction.begin; k < instruction.begin + instruction.count; ++k) if(k != chosen)
    {
      const auto& child = values[plan->children[k]];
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
    const double correction = is_max && sum == 0 ? 0.0
        : (is_max ? std::log1p(sum) : std::log1p((node.count - 1 - sum) / (1 + sum))) / field_->beta();
    gradient.x /= 1 + sum; gradient.y /= 1 + sum; gradient.z /= 1 + sum;
    values[instruction.id] = {anchor + correction, gradient};
  }
  const auto& result = values[program.root_];
  return {-result.value, {-result.gradient.x, -result.gradient.y, -result.gradient.z}};
}

ValueGradient RegionPrunedSmoothTree::evaluateWithGradient(const Vec3& point,
    std::vector<ValueGradient>& values, Workspace& workspace) const
{
  if(values.size() != field_->nodeCount() || !workspace.cache_ || !workspace.cache_->matches(field_, options_))
    throw std::invalid_argument("Wrong region pruning workspace");
  return evaluateImpl(point, values, *workspace.cache_, workspace.statistics);
}

void RegionPrunedSmoothTree::evaluateWithGradientBatch(const std::vector<Vec3>& points,
    std::vector<ValueGradient>& values, GradientBatchWorkspace& batch,
    Workspace& workspace, bool dynamic_schedule) const
{
  if(values.size() != points.size() || batch.workers_.empty() || !batch.pool_ ||
     batch.values_per_worker_ != field_->nodeCount() || !workspace.cache_ || !workspace.cache_->matches(field_, options_))
    throw std::invalid_argument("Wrong region pruning batch workspace");
  workspace.point_statistics_.resize(points.size()); workspace.statistics = {};
  const auto range = [&](std::size_t worker, std::size_t begin, std::size_t end) {
    for(auto i = begin; i < end; ++i)
      values[i] = evaluateImpl(points[i], batch.workers_[worker], *workspace.cache_, workspace.point_statistics_[i]);
  };
  if(dynamic_schedule) detail::evaluatePointBatchDynamic(points.size(), *batch.pool_, range);
  else detail::evaluatePointBatch(points.size(), *batch.pool_, range);
  for(const auto& stats : workspace.point_statistics_) workspace.statistics += stats;
}

struct RegionPrunedSmoothTree::ScalarBatch
{
  struct Entry { RegionKey key;std::size_t index; };
  struct Group { std::size_t begin,end;std::shared_ptr<const Plan> plan; };
  std::vector<Entry> entries;
  std::vector<Group> groups;
  std::vector<RegionPruningStatistics> workers;
};

std::shared_ptr<const RegionPrunedSmoothTree::Plan> RegionPrunedSmoothTree::getPlan(
    const std::array<std::int64_t,3>& key,const Vec3& lower,const Vec3& upper,
    Cache& cache,RegionPruningStatistics& stats) const
{
  ++stats.plan_lookups;
  {
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found=cache.lookup.find(key);
    if(found!=cache.lookup.end()) {
      cache.entries.splice(cache.entries.begin(),cache.entries,found->second);
      ++stats.region_cache_hits;return found->second->plan;
    }
  }
  auto plan=buildPlan(lower,upper);++stats.region_builds;
  stats.bounds_node_visits+=plan->bounds_nodes;stats.bounds_edge_visits+=plan->bounds_edges;
  std::lock_guard<std::mutex> lock(cache.mutex);
  if(cache.lookup.find(key)==cache.lookup.end()) {
    if(cache.entries.size()==options_.cache_capacity) {
      cache.lookup.erase(cache.entries.back().key);cache.entries.pop_back();
    }
    cache.entries.push_front({key,plan});cache.lookup.emplace(key,cache.entries.begin());
  }
  return plan;
}

double RegionPrunedSmoothTree::evaluateScalarPlan(const Vec3& point,std::vector<double>& values,
    const Plan* plan,RegionPruningStatistics& stats) const
{
  ++stats.queries;++stats.scalar_queries;stats.full_node_visits+=field_->nodeCount();
  if(!plan || plan->fallback) {
    ++stats.fallback_queries;stats.node_visits+=field_->nodeCount();stats.edge_visits+=field_->edgeCount();
    return field_->evaluate(point,values);
  }
  if(plan->full) {
    stats.node_visits+=field_->nodeCount();stats.edge_visits+=field_->edgeCount();
    return -field_->upperValueFastScalar(point,values);
  }
  stats.node_visits+=plan->nodes.size();stats.edge_visits+=plan->children.size();
  stats.pruned_child_references+=plan->pruned_references;
  const auto& program=*field_->program_;
  for(const auto& instruction:plan->nodes) {
    if(instruction.intact) { field_->fastNodeValueScalar(instruction.id,point,values);continue; }
    const auto& node=program.instructions_[instruction.id];const bool is_max=node.op==TreeOperator::MAX;
    int chosen=instruction.begin;double anchor=values[plan->children[chosen]];
    for(int k=chosen+1;k<instruction.begin+instruction.count;++k) {
      const auto value=values[plan->children[k]];
      if(is_max ? value>anchor : value<anchor) { anchor=value;chosen=k; }
    }
    double sum=0;
    for(int k=instruction.begin;k<instruction.begin+instruction.count;++k)if(k!=chosen) {
      const auto child=values[plan->children[k]];const auto gap=is_max ? anchor-child : child-anchor;
      const auto scaled=field_->beta()*gap;sum+=scaled>750.0 ? 0.0 : std::exp(-scaled);
    }
    // Original arity, not the number of surviving references.
    const auto correction=is_max && sum==0 ? 0.0
      : (is_max ? std::log1p(sum) : std::log1p((node.count-1-sum)/(1+sum)))/field_->beta();
    values[instruction.id]=anchor+correction;
  }
  return -values[program.root_];
}

double RegionPrunedSmoothTree::evaluate(const Vec3& point,std::vector<double>& values,Workspace& workspace) const
{
  if(values.size()!=field_->nodeCount() || !workspace.cache_ || !workspace.cache_->matches(field_,options_))
    throw std::invalid_argument("Wrong scalar regional workspace");
  workspace.statistics={};RegionKey key{};Vec3 lower,upper;
  const auto plan=queryRegion(point,options_.cell_size,key,lower,upper)
    ? getPlan(key,lower,upper,*workspace.cache_,workspace.statistics) : nullptr;
  return evaluateScalarPlan(point,values,plan.get(),workspace.statistics);
}

void RegionPrunedSmoothTree::evaluateBatch(const std::vector<Vec3>& points,std::vector<double>& values,
    ValueBatchWorkspace& batch,Workspace& workspace) const
{
  if(points.size()>1000000 || values.size()!=points.size() || batch.workers_.empty() || !batch.pool_ ||
     batch.values_per_worker_!=field_->nodeCount() || !workspace.cache_ || !workspace.cache_->matches(field_,options_))
    throw std::invalid_argument("Wrong scalar regional batch workspace");
  if(!workspace.scalar_batch_)workspace.scalar_batch_=std::make_shared<ScalarBatch>();
  auto& buffers=*workspace.scalar_batch_;buffers.entries.resize(points.size());
  buffers.workers.assign(batch.workers_.size(),{});workspace.statistics={};workspace.statistics.scalar_batches=1;
  const RegionKey invalid{std::numeric_limits<std::int64_t>::max(),std::numeric_limits<std::int64_t>::max(),std::numeric_limits<std::int64_t>::max()};
  for(std::size_t i=0;i<points.size();++i) {
    const auto& p=points[i];if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      throw std::invalid_argument("Scalar regional query must be finite");
    auto& entry=buffers.entries[i];entry.index=i;Vec3 lower,upper;
    if(!queryRegion(p,options_.cell_size,entry.key,lower,upper))entry.key=invalid;
  }
  std::sort(buffers.entries.begin(),buffers.entries.end(),[](const auto& a,const auto& b) {
    return a.key<b.key || (a.key==b.key && a.index<b.index);
  });
  std::size_t cursor=0;
  while(cursor<buffers.entries.size()) {
    buffers.groups.clear();const auto wave_begin=cursor;
    while(cursor<buffers.entries.size() && buffers.groups.size()<options_.cache_capacity) {
      const auto begin=cursor;const auto key=buffers.entries[cursor].key;
      while(cursor<buffers.entries.size() && buffers.entries[cursor].key==key)++cursor;
      std::shared_ptr<const Plan> plan;
      if(key!=invalid) {
        RegionKey checked_key{};Vec3 lower,upper;
        if(!queryRegion(points[buffers.entries[begin].index],options_.cell_size,checked_key,lower,upper) || checked_key!=key)
          throw std::runtime_error("Regional grouping changed during evaluation");
        plan=getPlan(key,lower,upper,*workspace.cache_,workspace.statistics);
        workspace.statistics.within_batch_plan_reuses+=cursor-begin-1;
      }
      buffers.groups.push_back({begin,cursor,std::move(plan)});
    }
    ++workspace.statistics.scalar_waves;
    const auto range=[&](std::size_t worker,std::size_t begin,std::size_t end) {
      std::size_t position=wave_begin+begin;const auto stop=wave_begin+end;
      auto group=std::lower_bound(buffers.groups.begin(),buffers.groups.end(),position,
        [](const auto& g,std::size_t value) { return g.end<=value; });
      while(position<stop) {
        const auto finish=std::min(stop,group->end);
        for(;position<finish;++position) {
          const auto index=buffers.entries[position].index;
          values[index]=evaluateScalarPlan(points[index],batch.workers_[worker],group->plan.get(),buffers.workers[worker]);
        }
        ++group;
      }
    };
    detail::evaluatePointBatch(cursor-wave_begin,*batch.pool_,range);
  }
  for(const auto& stats:buffers.workers)workspace.statistics+=stats;
}
} // namespace rokae_demo::halfspace
