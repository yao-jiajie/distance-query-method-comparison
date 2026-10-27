#pragma once
#include <rokae_demo/halfspace_compiled_tree.hpp>
#include <cstdint>
#include <cstring>

namespace rokae_demo::halfspace
{
// Exact finite-coordinate keys: preserve signed zero and adjacent doubles.
// Hashes choose buckets; full bit equality decides reuse.
struct ValidationPointKey
{
  std::uint64_t bits[3]{};
  ValidationPointKey()=default;
  explicit ValidationPointKey(const Vec3& p)
  {
    static_assert(sizeof(double)==sizeof(std::uint64_t));
    if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      throw std::invalid_argument("Validation cache query must be finite");
    std::memcpy(&bits[0],&p.x,sizeof(double));
    std::memcpy(&bits[1],&p.y,sizeof(double));
    std::memcpy(&bits[2],&p.z,sizeof(double));
  }
  bool operator==(const ValidationPointKey& other) const
  { return bits[0]==other.bits[0] && bits[1]==other.bits[1] && bits[2]==other.bits[2]; }
};
struct ValidationPointHash
{
  std::size_t operator()(const ValidationPointKey& key) const
  {
    std::size_t hash=0;
    for(const auto bits:key.bits)
      hash^=std::hash<std::uint64_t>{}(bits)+std::size_t{0x9e3779b9}+(hash<<6)+(hash>>2);
    return hash;
  }
};

// Planner-thread-only exact cache. Four-way buckets use bounded preallocated
// storage; collisions cause recomputation, never approximate coordinate reuse.
// Readers copy a payload before any later insertion can replace its slot.
template<class Value> class BoundedValidationPointCache
{
  struct Entry { ValidationPointKey key; Value value{}; std::uint64_t stamp=0; };
  std::vector<Entry> entries_;
  std::size_t buckets_,size_=0,evictions_=0;
  std::uint64_t clock_=0;
  static std::uint64_t mix(std::uint64_t x)
  {
    x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);
    return x^(x>>31);
  }
  std::size_t begin(const ValidationPointKey& key) const
  { return static_cast<std::size_t>(mix(key.bits[0]^mix(key.bits[1]^mix(key.bits[2]))))%buckets_*4; }
public:
  explicit BoundedValidationPointCache(std::size_t capacity):buckets_((capacity+3)/4)
  {
    if(capacity<1 || capacity>1048576)throw std::invalid_argument("Bounded point-cache capacity must be 1..1048576");
    entries_.resize(capacity);
  }
  const Value* find(const ValidationPointKey& key) const
  {
    const auto first=begin(key),end=std::min(first+4,entries_.size());
    for(auto i=first;i<end;++i)if(entries_[i].stamp && entries_[i].key==key)return &entries_[i].value;
    return nullptr;
  }
  void put(const ValidationPointKey& key,const Value& value)
  {
    const auto first=begin(key),end=std::min(first+4,entries_.size());auto victim=first;
    for(auto i=first;i<end;++i)
    {
      if(entries_[i].stamp && entries_[i].key==key) { victim=i;break; }
      if(!entries_[i].stamp) { victim=i;break; }
      if(entries_[i].stamp<entries_[victim].stamp)victim=i;
    }
    auto& slot=entries_[victim];
    if(!slot.stamp)++size_;else if(!(slot.key==key))++evictions_;
    if(clock_==std::numeric_limits<std::uint64_t>::max())
    { for(auto& entry:entries_)if(entry.stamp)entry.stamp=1;clock_=1; }
    slot.key=key;slot.value=value;slot.stamp=++clock_;
  }
  std::size_t size() const { return size_; }
  std::size_t capacity() const { return entries_.size(); }
  std::size_t storageBytes() const { return entries_.capacity()*sizeof(Entry); }
  std::size_t evictions() const { return evictions_; }
};

// One validation run/worker only. Retain the immutable snapshot so identity
// cannot accidentally match a new program allocated at a recycled address.
// Only evaluation can populate this cache; callers cannot inject stale values.
class ValidationValueCache
{
  std::shared_ptr<const CompiledTree> program_;
  std::unordered_map<ValidationPointKey,double,ValidationPointHash> values_;
  std::size_t limit_,hits_=0,evaluations_=0;
  std::unique_ptr<BoundedValidationPointCache<double>> bounded_;
public:
  explicit ValidationValueCache(std::shared_ptr<const CompiledTree> program,std::size_t limit=200000,bool bounded=false)
    : program_(std::move(program)),limit_(limit)
  { if(!program_) throw std::invalid_argument("Validation cache requires a program");
    if(bounded)bounded_=std::make_unique<BoundedValidationPointCache<double>>(limit); }
  const CompiledTree& program() const { return *program_; }
  std::size_t size() const { return bounded_ ? bounded_->size() : values_.size(); }
  std::size_t boundedStorageBytes() const { return bounded_ ? bounded_->storageBytes() : 0; }
  std::size_t evictions() const { return bounded_ ? bounded_->evictions() : 0; }
  std::size_t hits() const { return hits_; }
  std::size_t evaluations() const { return evaluations_; }
  // Plan cache hits in input order. Workers evaluate only misses with private
  // workspaces; cache insertion and counters commit after every query succeeds.
  // The first limit_ unique coordinates are retained exactly as in evaluate().
  void evaluateBatch(const std::vector<Vec3>& points,std::vector<double>& output,
                     detail::BatchWorkerPool& pool,std::vector<std::vector<double>>& workspaces)
  {
    if(points.size()>4096 || output.size()!=points.size() || workspaces.size()!=pool.workerCount())
      throw std::invalid_argument("Invalid bounded validation batch");
    for(const auto& work:workspaces) if(work.size()!=program_->nodeCount())
      throw std::invalid_argument("Wrong validation workspace size");
    if(bounded_)
    {
      // Validate all coordinates before touching retention state. Evaluate all
      // misses before publication; failed batches commit no cache/counter data.
      std::vector<ValidationPointKey> keys;keys.reserve(points.size());
      for(const auto& point:points)keys.emplace_back(point);
      std::vector<Vec3> misses;std::vector<std::size_t> slots(points.size(),points.size());
      std::unordered_map<ValidationPointKey,std::size_t,ValidationPointHash> pending;
      std::size_t hits=0;
      for(std::size_t i=0;i<points.size();++i)
      {
        if(const auto* found=bounded_->find(keys[i])) { output[i]=*found;++hits;continue; }
        const auto found=pending.find(keys[i]);
        if(found!=pending.end()) { slots[i]=found->second;++hits;continue; }
        slots[i]=misses.size();pending.emplace(keys[i],slots[i]);misses.push_back(points[i]);
      }
      std::vector<double> values(misses.size());
      detail::evaluatePointBatch(misses.size(),pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
        for(auto i=begin;i<end;++i) {
          values[i]=program_->evaluate(misses[i],workspaces[worker]);
          if(!std::isfinite(values[i]))throw std::runtime_error("Nonfinite validation batch value");
        }
      });
      for(std::size_t i=0;i<points.size();++i) {
        if(slots[i]!=points.size())output[i]=values[slots[i]];
        bounded_->put(keys[i],output[i]);
      }
      hits_+=hits;evaluations_+=misses.size();return;
    }
    const auto absent=std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> slots(points.size(),absent);
    std::vector<Vec3> misses;
    std::vector<std::pair<ValidationPointKey,std::size_t>> inserts;
    std::unordered_map<ValidationPointKey,std::size_t,ValidationPointHash> pending;
    std::size_t hits=0;
    for(std::size_t i=0;i<points.size();++i)
    {
      const ValidationPointKey key(points[i]);const auto found=values_.find(key);
      if(found!=values_.end()) { output[i]=found->second;++hits;continue; }
      const auto planned=pending.find(key);
      if(planned!=pending.end()) { slots[i]=planned->second;++hits;continue; }
      slots[i]=misses.size();misses.push_back(points[i]);
      if(values_.size()+pending.size()<limit_)
      { pending.emplace(key,slots[i]);inserts.emplace_back(key,slots[i]); }
    }
    std::vector<double> values(misses.size());
    detail::evaluatePointBatch(misses.size(),pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
      for(auto i=begin;i<end;++i) {
        values[i]=program_->evaluate(misses[i],workspaces[worker]);
        if(!std::isfinite(values[i])) throw std::runtime_error("Nonfinite validation batch value");
      }
    });
    for(std::size_t i=0;i<points.size();++i)if(slots[i]!=absent)output[i]=values[slots[i]];
    for(const auto& entry:inserts)values_.emplace(entry.first,values[entry.second]);
    hits_+=hits;evaluations_+=misses.size();
  }
  double evaluate(const Vec3& point,std::vector<double>& workspace)
  {
    if(workspace.size()!=program_->nodeCount()) throw std::invalid_argument("Wrong validation workspace size");
    const ValidationPointKey key(point);
    if(bounded_)
    {
      if(const auto* found=bounded_->find(key)) {
        const auto value=*found;bounded_->put(key,value);++hits_;return value;
      }
      const auto value=program_->evaluate(point,workspace);++evaluations_;
      if(std::isfinite(value))bounded_->put(key,value);
      return value;
    }
    const auto found=values_.find(key);
    if(found!=values_.end()) { ++hits_; return found->second; }
    const auto value=program_->evaluate(point,workspace); ++evaluations_;
    // Failed/nonfinite queries must not become successful cache hits.
    if(std::isfinite(value) && values_.size()<limit_) values_.emplace(key,value);
    return value;
  }
};
} // namespace rokae_demo::halfspace
