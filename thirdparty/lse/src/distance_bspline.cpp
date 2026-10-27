#include <rokae_demo/distance_bspline.hpp>
#include <rokae_demo/halfspace_batch.hpp>
#include "distance_bspline_sample.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <chrono>
#include <cmath>
#include <deque>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace rokae_demo
{
namespace
{
using Key = VoxelIndex;
using ID = std::uint64_t;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start)
{ return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
struct Hash
{
  std::size_t operator()(const Key& key) const noexcept
  {
    std::uint64_t hash = 0x9e3779b97f4a7c15ULL;
    for(auto value : key)
    {
      auto x = static_cast<std::uint64_t>(value);
      x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
      hash ^= (x ^ (x >> 31)) + (hash << 6) + (hash >> 2);
    }
    return hash;
  }
};
template<class Function> void queryControlBatch(std::size_t count,halfspace::detail::BatchWorkerPool& pool,
    std::size_t threshold,DistanceBSplineQueryPreparation& stats,Function&& function)
{
  if(!count) return;
  if(pool.workerCount()==1 || count<=threshold)
  { stats.serial_control_tasks+=count; function(0,0,count); }
  else
  { stats.parallel_control_tasks+=count; halfspace::detail::evaluatePointBatch(count,pool,std::forward<Function>(function)); }
}
void validKey(const Key& key)
{
  for(auto value : key)
    if(value < -DistanceBSpline::maximum_abs_index || value > DistanceBSpline::maximum_abs_index)
      throw std::out_of_range("Distance B-spline key exceeds supported grid range");
}
Key checkedDistanceVoxelIndex(const VoxelPoint& point,double h,double inverse,double range)
{
  if(!(inverse>0)) return voxelIndex(point,h);
  const double xyz[3]{point.x(),point.y(),point.z()}; Key key{};
  for(int a=0; a<3; ++a)
  {
    const auto value=xyz[a];
    if(!std::isfinite(value) || std::abs(value)>range) return voxelIndex(point,h);
    // Reciprocal multiplication only proposes a cell. Acceptance uses exactly
    // the same rounded planes and half-open assignment as the canonical index.
    // Values below one cell avoid a potentially underflowing multiplication.
    if(std::abs(value)<h) key[a]=value<0 ? -1 : 0;
    else
    {
      const double guess=value*inverse;
      if(!std::isfinite(guess) || std::abs(guess)>DistanceBSpline::maximum_abs_index+2)
        return voxelIndex(point,h);
      key[a]=static_cast<std::int64_t>(std::floor(guess));
    }
    bool covered=false;
    for(int attempt=0; attempt<4; ++attempt)
    {
      const double low=static_cast<double>(key[a])*h,high=static_cast<double>(key[a]+1)*h;
      if(!std::isfinite(low) || !std::isfinite(high) || !(low<high)) return voxelIndex(point,h);
      if(value<low) --key[a];
      else if(value>=high) ++key[a];
      else { covered=true; break; }
    }
    if(!covered) return voxelIndex(point,h);
  }
  return key;
}
std::int64_t blockCoordinate(std::int64_t key)
{ return key/8 - (key < 0 && key%8 != 0); }
Key blockKey(const Key& key)
{ return {blockCoordinate(key[0]),blockCoordinate(key[1]),blockCoordinate(key[2])}; }
std::size_t slot(const Key& key,const Key& block)
{ return static_cast<std::size_t>((key[0]-8*block[0])*64 + (key[1]-8*block[1])*8 + key[2]-8*block[2]); }
std::uint64_t squared(const Key& a,const Key& b)
{
  std::uint64_t result=0;
  for(int axis=0; axis<3; ++axis)
  {
    const auto delta=a[axis]-b[axis];
    result+=static_cast<std::uint64_t>(delta*delta);
  }
  return result; // Three squared deltas <= 3*(2^31)^2 < UINT64_MAX.
}
std::uint64_t blockDistance(const Key& point,const Key& block)
{
  Key nearest=point;
  for(int a=0; a<3; ++a) nearest[a]=std::clamp(point[a],8*block[a],8*block[a]+7);
  return squared(point,nearest);
}
std::uint64_t blockDistance(const Key& low,const Key& high,const Key& block)
{
  std::uint64_t distance=0;
  for(int a=0; a<3; ++a)
  {
    const auto gap=std::max({8*block[a]-high[a],low[a]-(8*block[a]+7),std::int64_t{0}});
    distance+=static_cast<std::uint64_t>(gap*gap);
  }
  return distance;
}
struct Source { Key key; ID id; };

// Only the block directory is copied for a transaction. Published tile masks,
// compact IDs and bounds are immutable; unchanged tiles retain their storage.
class SourceDirectory
{
  using Masks=std::array<std::uint64_t,8>;
  struct Tile
  {
    Masks masks{};
    std::array<std::uint16_t,8> prefix{};
    std::vector<ID> ids;
    Key low{},high{};
    ID at(std::size_t index) const
    {
      const auto row=index/64,bit=index%64;
      const auto flag=std::uint64_t{1}<<bit;
      if(!(masks[row]&flag)) throw std::out_of_range("Missing distance source");
      return ids[prefix[row]+static_cast<std::size_t>(__builtin_popcountll(masks[row]&(flag-1)))];
    }
  };
  std::unordered_map<Key,std::shared_ptr<const Tile>,Hash> tiles_;
  Key low_{},high_{};
public:
  ID at(const Key& key) const
  {
    const auto position=blockKey(key);
    return tiles_.at(position)->at(slot(key,position));
  }
  bool contains(const Source& source) const
  {
    const auto position=blockKey(source.key);
    const auto found=tiles_.find(position);
    if(found==tiles_.end()) return false;
    const auto index=slot(source.key,position);
    return (found->second->masks[index/64]&(std::uint64_t{1}<<(index%64))) &&
           found->second->at(index)==source.id;
  }
  std::size_t blockCount() const noexcept { return tiles_.size(); }
  const Key& low() const noexcept { return low_; }
  const Key& high() const noexcept { return high_; }
  template<class Visitor> void visitBounds(Visitor&& visitor) const
  { for(const auto& item : tiles_) visitor(item.second->low,item.second->high); }
  void clear() noexcept { tiles_.clear(); low_={}; high_={}; }
  void swap(SourceDirectory& other) noexcept
  { tiles_.swap(other.tiles_); std::swap(low_,other.low_); std::swap(high_,other.high_); }
  SourceDirectory updated(const std::vector<Key>& added,const std::vector<Key>& removed,
                          ID& next_id,std::vector<ID>& removed_ids,DistanceBSplineUpdate& stats) const
  {
    struct Patch { std::vector<std::size_t> removed; std::vector<std::pair<std::size_t,ID>> added; };
    std::unordered_map<Key,Patch,Hash> patches;
    patches.reserve(std::min(added.size()+removed.size(),std::size_t{1024}));
    removed_ids.reserve(removed.size());
    for(const auto& key : removed)
    {
      removed_ids.push_back(at(key)); const auto position=blockKey(key);
      patches[position].removed.push_back(slot(key,position));
    }
    // Assign before grouping: new identities retain global key order, including
    // equal-distance tie decisions across tiles and after deleting/reinserting.
    for(const auto& key : added)
    {
      if(next_id==std::numeric_limits<ID>::max()) throw std::overflow_error("Distance source identity overflow");
      const auto position=blockKey(key);
      patches[position].added.emplace_back(slot(key,position),next_id++);
    }
    SourceDirectory next=*this;
    if(tiles_.empty()) next.tiles_.reserve(patches.size());
    for(const auto& [position,patch] : patches)
    {
      Masks masks{}; std::array<ID,512> ids{};
      const auto old=tiles_.find(position);
      if(old!=tiles_.end())
      {
        masks=old->second->masks; std::size_t rank=0;
        for(std::size_t row=0; row<8; ++row)
          for(auto bits=masks[row]; bits; bits&=bits-1)
            ids[row*64+static_cast<std::size_t>(__builtin_ctzll(bits))]=old->second->ids[rank++];
      }
      for(auto index : patch.removed) masks[index/64]&=~(std::uint64_t{1}<<(index%64));
      for(const auto& [index,id] : patch.added)
      { masks[index/64]|=std::uint64_t{1}<<(index%64); ids[index]=id; }
      auto tile=std::make_shared<Tile>(); tile->masks=masks;
      std::size_t count=0;
      for(std::size_t row=0; row<8; ++row)
      { tile->prefix[row]=static_cast<std::uint16_t>(count); count+=__builtin_popcountll(masks[row]); }
      if(!count) { next.tiles_.erase(position); continue; }
      tile->ids.reserve(count);
      for(std::size_t row=0; row<8; ++row)
        for(auto bits=masks[row]; bits; bits&=bits-1)
        {
          const auto bit=static_cast<std::size_t>(__builtin_ctzll(bits));
          const Key key{8*position[0]+static_cast<std::int64_t>(row),
                        8*position[1]+static_cast<std::int64_t>(bit/8),
                        8*position[2]+static_cast<std::int64_t>(bit%8)};
          if(tile->ids.empty()) tile->low=tile->high=key;
          else for(int a=0; a<3; ++a)
          { tile->low[a]=std::min(tile->low[a],key[a]); tile->high[a]=std::max(tile->high[a],key[a]); }
          tile->ids.push_back(ids[row*64+bit]);
        }
      next.tiles_.insert_or_assign(position,std::move(tile));
    }
    // Recompute from compact tile bounds, rather than scanning every source.
    bool first=true;
    for(const auto& [position,tile] : next.tiles_)
    {
      (void)position;
      if(first) { next.low_=tile->low; next.high_=tile->high; first=false; }
      else for(int a=0; a<3; ++a)
      { next.low_[a]=std::min(next.low_[a],tile->low[a]); next.high_[a]=std::max(next.high_[a],tile->high[a]); }
    }
    stats.source_blocks=next.blockCount(); stats.changed_source_blocks=patches.size();
    return next;
  }
};

class NearestIndex
{
  struct Node { Key low,high; std::size_t begin,end; int left=-1,right=-1; };
  std::vector<Source> sources_;
  std::vector<Node> nodes_;
  std::size_t leaf_size_;
  int root_=-1;
  int build(std::vector<Source>& sources,std::size_t begin,std::size_t end)
  {
    if(begin==end) return -1;
    Key low=sources[begin].key,high=low;
    for(std::size_t i=begin+1; i<end; ++i) for(int a=0; a<3; ++a)
    { low[a]=std::min(low[a],sources[i].key[a]); high[a]=std::max(high[a],sources[i].key[a]); }
    int axis=0;
    for(int a=1; a<3; ++a) if(high[a]-low[a] > high[axis]-low[axis]) axis=a;
    const int id=static_cast<int>(nodes_.size());
    nodes_.push_back({low,high,begin,end,-1,-1});
    if(end-begin<=leaf_size_) return id;
    const auto middle=begin+(end-begin)/2;
    std::nth_element(sources.begin()+begin,sources.begin()+middle,sources.begin()+end,
        [axis](const Source& a,const Source& b) {
          return a.key[axis]!=b.key[axis] ? a.key[axis]<b.key[axis] : a.key<b.key;
        });
    const int left=build(sources,begin,middle),right=build(sources,middle,end);
    nodes_[id].left=left; nodes_[id].right=right;
    return id;
  }
  static std::uint64_t boxDistance(const Key& point,const Node& node)
  {
    Key nearest=point;
    for(int a=0; a<3; ++a) nearest[a]=std::clamp(point[a],node.low[a],node.high[a]);
    return squared(point,nearest);
  }
  void search(int node_id,const Key& point,std::uint64_t& best,ID& owner,const std::vector<ID>& deleted) const
  {
    if(node_id<0) return;
    const auto& node=nodes_[node_id];
    if(boxDistance(point,node)>best) return;
    if(node.left<0)
    {
      for(std::size_t i=node.begin; i<node.end; ++i)
      {
        const auto& source=sources_[i];
        if(std::binary_search(deleted.begin(),deleted.end(),source.id)) continue;
        const auto distance=squared(point,source.key);
        if(distance<best || (distance==best && (!owner || source.id<owner)))
        { best=distance; owner=source.id; }
      }
      return;
    }
    int first=node.left,second=node.right;
    if(first<0 || (second>=0 && boxDistance(point,nodes_[second])<boxDistance(point,nodes_[first])))
      std::swap(first,second);
    search(first,point,best,owner,deleted); search(second,point,best,owner,deleted);
  }
  void searchSeeded(int node_id,const Key& point,std::uint64_t& best,const Source*& owner) const
  {
    if(node_id<0) return;
    const auto& node=nodes_[node_id];
    if(boxDistance(point,node)>best) return;
    if(node.left<0)
    {
      for(std::size_t i=node.begin; i<node.end; ++i)
      {
        const auto& source=sources_[i]; const auto distance=squared(point,source.key);
        if(distance<best || (distance==best && (!owner || source.id<owner->id)))
        { best=distance; owner=&source; }
      }
      return;
    }
    int first=node.left,second=node.right;
    if(first<0 || (second>=0 && boxDistance(point,nodes_[second])<boxDistance(point,nodes_[first])))
      std::swap(first,second);
    searchSeeded(first,point,best,owner); searchSeeded(second,point,best,owner);
  }
public:
  explicit NearestIndex(std::vector<Source> sources,std::size_t leaf=16)
      : sources_(std::move(sources)),leaf_size_(leaf)
  { nodes_.reserve(sources_.size()/leaf*4+1); root_=build(sources_,0,sources_.size()); }
  std::pair<std::uint64_t,ID> nearest(const Key& point,std::uint64_t limit,const std::vector<ID>& deleted={}) const
  { ID owner=0; search(root_,point,limit,owner,deleted); return {limit,owner}; }
  // The witness belongs to this immutable index and is private to a worker.
  // Its exact distance tightens the upper search bound; equal-bound nodes are
  // still visited so the global lowest-ID tie rule is retained.
  std::pair<std::uint64_t,ID> nearestSeeded(const Key& point,std::uint64_t limit,const Source*& witness) const
  {
    const Source* owner=nullptr;
    if(witness)
    {
      const auto distance=squared(point,witness->key);
      if(distance<=limit) { limit=distance; owner=witness; }
    }
    searchSeeded(root_,point,limit,owner); witness=owner;
    return {limit,owner ? owner->id : 0};
  }
  bool provenCap(const Key& point,std::uint64_t limit) const
  { return root_<0 || boxDistance(point,nodes_[root_])>limit; }
};

// Immutable base + bounded insertion buffer and deleted-ID filter. Each prepared
// state is independent; allocation/rebuild failure leaves the published index intact.
class QueryIndex
{
  std::shared_ptr<const NearestIndex> base_;
  std::vector<Source> added_;
  std::vector<ID> deleted_;
  ID base_max_id_=0;
  std::size_t base_size_=0;
  Key low_{},high_{};
public:
  QueryIndex(const std::vector<Key>& keys,const SourceDirectory& ids,
      const std::vector<Source>& added,const std::vector<ID>& removed,const QueryIndex* previous,
      const DistanceBSplineOptions& options,DistanceBSplineUpdate& stats)
  {
    low_=ids.low(); high_=ids.high();
    if(previous)
    {
      base_=previous->base_; base_max_id_=previous->base_max_id_; base_size_=previous->base_size_;
      deleted_=previous->deleted_;
      for(const auto& source : previous->added_)
        if(!std::binary_search(removed.begin(),removed.end(),source.id)) added_.push_back(source);
      for(ID id : removed) if(id<=base_max_id_) deleted_.push_back(id);
      std::sort(deleted_.begin(),deleted_.end());
      deleted_.erase(std::unique(deleted_.begin(),deleted_.end()),deleted_.end());
      added_.insert(added_.end(),added.begin(),added.end());
    }
    const auto threshold=std::min(options.max_index_delta_sources,std::max(std::size_t{8},base_size_/4));
    if(!base_ || added_.size()+deleted_.size()>threshold)
    {
      std::vector<Source> sources; sources.reserve(keys.size());
      for(const auto& key : keys) { const ID id=ids.at(key); sources.push_back({key,id}); base_max_id_=std::max(base_max_id_,id); }
      base_=std::make_shared<NearestIndex>(std::move(sources),options.nearest_leaf_size);
      base_size_=keys.size(); added_.clear(); deleted_.clear(); stats.index_build_sources=keys.size();
    }
    stats.index_pending_sources=added_.size()+deleted_.size();
  }
  std::pair<std::uint64_t,ID> nearest(const Key& key,std::uint64_t limit) const
  {
    auto best=base_->nearest(key,limit,deleted_);
    for(const auto& source : added_)
    {
      const auto q=squared(key,source.key);
      if(q<best.first || (q==best.first && (!best.second || source.id<best.second))) best={q,source.id};
    }
    return best;
  }
  bool provenCap(const Key& key,std::uint64_t limit) const
  {
    Key nearest=key;
    for(int a=0; a<3; ++a) nearest[a]=std::clamp(key[a],low_[a],high_[a]);
    return squared(key,nearest)>limit;
  }
};

struct CachedControl { double value; std::uint64_t squared_distance; ID owner; };
struct Delta
{
  std::uint64_t generation;
  std::vector<Source> added;
  std::vector<ID> removed;
};
struct DenseLayout
{
  Key low;
  std::array<std::size_t,3> shape;
  std::size_t cells;
};
std::optional<DenseLayout> denseLayout(const SourceDirectory& ids,std::int64_t extent,std::size_t limit)
{
  const auto& low=ids.low(); const auto& high=ids.high();
  DenseLayout layout{}; layout.cells=1;
  for(int a=0; a<3; ++a)
  {
    layout.low[a]=low[a]-extent;
    const auto size=static_cast<std::uint64_t>(high[a]-low[a]+2*extent+1);
    if(size>limit/layout.cells) return std::nullopt;
    layout.shape[a]=static_cast<std::size_t>(size); layout.cells*=layout.shape[a];
  }
  return layout;
}

// FH's separable lower envelope with integer breakpoints and nearest-source labels.
// Truncation after each pass is exact: subsequent squared terms are nonnegative.
class ExactEDT
{
  struct Cell { std::uint64_t distance; ID owner; };
  DenseLayout layout_;
  std::uint64_t limit_;
  std::vector<Cell> cells_;
  static std::int64_t floorDivide(std::int64_t n,std::int64_t d)
  { return n/d-(n<0 && n%d!=0); }
  std::size_t index(const Key& key) const
  { return (static_cast<std::size_t>(key[0]-layout_.low[0])*layout_.shape[1]+
            static_cast<std::size_t>(key[1]-layout_.low[1]))*layout_.shape[2]+
            static_cast<std::size_t>(key[2]-layout_.low[2]); }
public:
  ExactEDT(const DenseLayout& layout,const std::vector<Source>& sources,std::uint64_t limit,
           halfspace::detail::BatchWorkerPool& pool)
      : layout_(layout),limit_(limit),cells_(layout.cells,Cell{limit+1,0})
  {
    for(const auto& source : sources) cells_[index(source.key)]={0,source.id};
    const auto longest=*std::max_element(layout.shape.begin(),layout.shape.end());
    std::size_t stride=1;
    for(int axis=2; axis>=0; --axis)
    {
      const auto size=layout.shape[axis],width=size*stride;
      halfspace::detail::evaluatePointBatch(layout.cells/size,pool,[&](std::size_t,std::size_t first,std::size_t last) {
      std::vector<Cell> line(longest);
      std::vector<std::size_t> sites(longest);
      std::vector<std::int64_t> begins(longest);
      for(std::size_t line_id=first; line_id<last; ++line_id)
      {
        const auto outer=line_id/stride,inner=line_id%stride;
        const auto base=outer*width+inner;
        for(std::size_t x=0; x<size; ++x) line[x]=cells_[base+x*stride];
        std::size_t count=0;
        for(std::size_t q=0; q<size; ++q)
        {
          if(!line[q].owner) continue;
          std::int64_t begin=0;
          while(count)
          {
            const auto p=sites[count-1];
            const auto qi=static_cast<std::int64_t>(q),pi=static_cast<std::int64_t>(p);
            // Domain <= 2^31 and partial distances <= (2^30)^2: signed sums fit.
            const auto numerator=static_cast<std::int64_t>(line[q].distance)+qi*qi-
                                 (static_cast<std::int64_t>(line[p].distance)+pi*pi);
            const auto denominator=2*(qi-pi);
            begin=floorDivide(numerator,denominator)+1;
            if(line[q].owner<line[p].owner && numerator%denominator==0) --begin;
            if(begin>begins[count-1]) break;
            --count;
          }
          if(!count) begin=0;
          if(begin>=static_cast<std::int64_t>(size)) continue;
          sites[count]=q; begins[count++]=begin;
        }
        std::size_t site=0;
        for(std::size_t x=0; x<size; ++x)
        {
          Cell value{limit+1,0};
          if(count)
          {
            while(site+1<count && begins[site+1]<=static_cast<std::int64_t>(x)) ++site;
            const auto q=sites[site];
            const auto delta=static_cast<std::int64_t>(x)-static_cast<std::int64_t>(q);
            const auto distance=line[q].distance+static_cast<std::uint64_t>(delta*delta);
            if(distance<=limit) value={distance,line[q].owner};
          }
          cells_[base+x*stride]=value;
        }
      }
      }); // Each axis completes before the next; lines in one axis are disjoint.
      stride=width;
    }
  }
  std::pair<std::uint64_t,ID> nearest(const Key& key) const
  {
    for(int a=0; a<3; ++a)
      if(key[a]<layout_.low[a] || static_cast<std::uint64_t>(key[a]-layout_.low[a])>=layout_.shape[a]) return {limit_,0};
    const auto& cell=cells_[index(key)]; return {cell.distance,cell.owner};
  }
};
struct Control { double value; ID owner; };
struct Block
{
  std::array<Control,512> controls;
  std::vector<ID> owners;
  std::size_t active=0;
  explicit Block(double cap) { controls.fill({cap,0}); }
};
using Blocks=std::unordered_map<Key,std::shared_ptr<const Block>,Hash>;
using BlockSet=std::unordered_set<Key,Hash>;
using Dependencies=std::unordered_map<ID,std::shared_ptr<const BlockSet>>;

struct ReadBlock
{
  std::array<double,512> values;
  std::array<std::uint64_t,8> active{};
};
struct FullReadView
{
  std::vector<ReadBlock> blocks;
  Key low{},high{};
  std::array<std::size_t,3> shape{};
  std::vector<std::size_t> directory; // zero is a proved-cap block, otherwise index+1
  std::unordered_map<Key,std::size_t,Hash> sparse;
  const ReadBlock* find(const Key& key) const
  {
    std::size_t id=0;
    if(!directory.empty())
    {
      for(int a=0; a<3; ++a) if(key[a]<low[a] || key[a]>high[a]) return nullptr;
      id=directory[(static_cast<std::size_t>(key[0]-low[0])*shape[1]+
                    static_cast<std::size_t>(key[1]-low[1]))*shape[2]+static_cast<std::size_t>(key[2]-low[2])];
    }
    else
    {
      const auto found=sparse.find(key); if(found!=sparse.end()) id=found->second;
    }
    return id ? &blocks[id-1] : nullptr;
  }
};
std::shared_ptr<const FullReadView> makeFullReadView(const Blocks& source,double cap,std::size_t limit)
{
  auto view=std::make_shared<FullReadView>();
  if(source.empty()) return view;
  std::vector<std::pair<Key,const Block*>> ordered; ordered.reserve(source.size());
  for(const auto& item : source) ordered.emplace_back(item.first,item.second.get());
  std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b) { return a.first<b.first; });
  view->low=view->high=ordered.front().first;
  for(const auto& item : ordered) for(int a=0; a<3; ++a)
  { view->low[a]=std::min(view->low[a],item.first[a]); view->high[a]=std::max(view->high[a],item.first[a]); }
  std::size_t count=1; bool dense=limit>0;
  for(int a=0; a<3; ++a)
  {
    const auto size=static_cast<std::uint64_t>(view->high[a]-view->low[a]+1);
    if(!dense || size>limit/count) { dense=false; break; }
    view->shape[a]=static_cast<std::size_t>(size); count*=view->shape[a];
  }
  if(dense) view->directory.resize(count,0);
  else view->sparse.reserve(source.size());
  view->blocks.reserve(source.size());
  for(const auto& item : ordered)
  {
    view->blocks.emplace_back(); auto& block=view->blocks.back();
    for(std::size_t i=0; i<512; ++i)
    {
      block.values[i]=item.second->controls[i].value;
      if(block.values[i]!=cap) block.active[i/64]|=std::uint64_t{1}<<(i%64);
    }
    const auto id=view->blocks.size(); const auto& key=item.first;
    if(dense) view->directory[(static_cast<std::size_t>(key[0]-view->low[0])*view->shape[1]+
                              static_cast<std::size_t>(key[1]-view->low[1]))*view->shape[2]+
                              static_cast<std::size_t>(key[2]-view->low[2])]=id;
    else view->sparse.emplace(key,id);
  }
  return view;
}
using distance_detail::supportFirst;
void packFullStencil(const FullReadView& view,distance_detail::FullStencil& stencil,double cap)
{
  const auto& first=stencil.first;
  const Key low=blockKey(first),high=blockKey({first[0]+3,first[1]+3,first[2]+3});
  std::array<const ReadBlock*,8> blocks{};
  for(int x=0; x<=high[0]-low[0]; ++x) for(int y=0; y<=high[1]-low[1]; ++y) for(int z=0; z<=high[2]-low[2]; ++z)
    blocks[static_cast<std::size_t>(x*4+y*2+z)]=view.find({low[0]+x,low[1]+y,low[2]+z});
  std::size_t offset[3][4],part[3][4];
  for(int a=0; a<3; ++a) for(int i=0; i<4; ++i)
  {
    const auto key=first[a]+i,block=blockCoordinate(key);
    offset[a][i]=static_cast<std::size_t>(key-8*block);
    part[a][i]=static_cast<std::size_t>(block-low[a])*(a==0 ? 4 : a==1 ? 2 : 1);
  }
  stencil.active=0; stencil.values.fill(cap);
  for(unsigned i=0; i<4; ++i) for(unsigned j=0; j<4; ++j) for(unsigned k=0; k<4; ++k)
  {
    const auto* block=blocks[part[0][i]+part[1][j]+part[2][k]];
    const auto local=(offset[0][i]*8+offset[1][j])*8+offset[2][k];
    const auto slot=i*16+j*4+k;
    if(block && (block->active[local/64]&(std::uint64_t{1}<<(local%64))))
    { stencil.values[slot]=block->values[local]; stencil.active|=std::uint64_t{1}<<slot; }
  }
}

// Locate at most eight blocks, then read contiguous z segments and their bitmap
// bits together. Overlapping rows are copied from an owned old stencil, never
// from a buffer that is being overwritten.
std::size_t packFullStencilRows(const FullReadView& view,distance_detail::FullStencil& stencil,
    const Key& first,double cap,bool sliding)
{
  std::array<std::int64_t,3> delta{};
  std::size_t overlap=1;
  for(int a=0; a<3; ++a)
  {
    delta[a]=first[a]-stencil.first[a];
    overlap*=static_cast<std::size_t>(std::max(std::int64_t{0},4-std::abs(delta[a])));
  }
  if(!sliding) overlap=0;
  distance_detail::FullStencil old;
  if(overlap) old=stencil;
  stencil.first=first; stencil.active=0;
  const Key low=blockKey(first),high=blockKey({first[0]+3,first[1]+3,first[2]+3});
  std::array<const ReadBlock*,8> blocks{};
  for(int x=0; x<=high[0]-low[0]; ++x) for(int y=0; y<=high[1]-low[1]; ++y) for(int z=0; z<=high[2]-low[2]; ++z)
    blocks[static_cast<std::size_t>(x*4+y*2+z)]=view.find({low[0]+x,low[1]+y,low[2]+z});
  std::size_t offset[3][4],part[3][4];
  for(int a=0; a<3; ++a) for(int i=0; i<4; ++i)
  {
    const auto key=first[a]+i,block=blockCoordinate(key);
    offset[a][i]=static_cast<std::size_t>(key-8*block);
    part[a][i]=static_cast<std::size_t>(block-low[a])*(a==0 ? 4 : a==1 ? 2 : 1);
  }
  const auto read=[&](unsigned i,unsigned j,unsigned begin,unsigned end) {
    while(begin<end)
    {
      const auto count=std::min(std::size_t(end-begin),8-offset[2][begin]);
      const auto* block=blocks[part[0][i]+part[1][j]+part[2][begin]];
      const auto local=(offset[0][i]*8+offset[1][j])*8+offset[2][begin];
      const auto slot=i*16+j*4+begin;
      if(block)
      {
        const auto* src=block->values.data()+local; auto* dst=stencil.values.data()+slot;
        // Fixed four-element copies compile to loads/stores; a dynamic
        // std::copy_n here otherwise calls memmove for each tiny row segment.
        if(count==4) std::copy_n(src,4,dst);
        else { dst[0]=src[0]; if(count>1) dst[1]=src[1]; if(count>2) dst[2]=src[2]; }
        const auto bits=(block->active[local/64]>>(local%64))&((std::uint64_t{1}<<count)-1);
        stencil.active|=bits<<slot;
      }
      else
      {
        auto* dst=stencil.values.data()+slot;
        if(count==4) std::fill_n(dst,4,cap);
        else { dst[0]=cap; if(count>1) dst[1]=cap; if(count>2) dst[2]=cap; }
      }
      begin+=static_cast<unsigned>(count);
    }
  };
  for(unsigned i=0; i<4; ++i) for(unsigned j=0; j<4; ++j)
  {
    const auto oi=static_cast<std::int64_t>(i)+delta[0],oj=static_cast<std::int64_t>(j)+delta[1];
    if(!overlap || oi<0 || oi>=4 || oj<0 || oj>=4) { read(i,j,0,4); continue; }
    const auto begin=static_cast<unsigned>(std::max(std::int64_t{0},-delta[2]));
    const auto end=static_cast<unsigned>(std::min(std::int64_t{4},4-delta[2]));
    const auto old_slot=static_cast<unsigned>(oi*16+oj*4+begin+delta[2]),slot=i*16+j*4+begin;
    const auto* src=old.values.data()+old_slot; auto* dst=stencil.values.data()+slot;
    if(end-begin==4) std::copy_n(src,4,dst);
    else { dst[0]=src[0]; if(end-begin>1) dst[1]=src[1]; if(end-begin>2) dst[2]=src[2]; }
    stencil.active|=((old.active>>old_slot)&((std::uint64_t{1}<<(end-begin))-1))<<slot;
    read(i,j,0,begin); read(i,j,end,4);
  }
  return overlap;
}

using distance_detail::Weights;
using distance_detail::weights;

template<class Lookup> DistanceBSplineSample sampleControls(const Weights (&a)[3],double h,
    double cap,double correction,bool hessian,Lookup&& lookup)
{
  DistanceBSplineSample result; result.value_m=cap-correction;
  // Preserve the original control order and arithmetic for value and derivatives.
  for(unsigned i=0; i<4; ++i) for(unsigned j=0; j<4; ++j) for(unsigned k=0; k<4; ++k)
  {
    const unsigned index[3]{i,j,k}; const Key key{a[0].first+i,a[1].first+j,a[2].first+k};
    const double deficit=lookup(key,i*16+j*4+k)-cap;
    if(deficit==0) continue;
    const double w[3]{a[0].w[i],a[1].w[j],a[2].w[k]};
    result.value_m+=deficit*w[0]*w[1]*w[2];
    for(unsigned axis=0; axis<3; ++axis)
    {
      const unsigned b=(axis+1)%3,c=(axis+2)%3;
      result.gradient[axis]+=deficit*a[axis].d[index[axis]]*w[b]*w[c]/h;
      if(hessian) result.hessian_per_m(axis,axis)+=deficit*a[axis].dd[index[axis]]*w[b]*w[c]/h/h;
    }
    if(hessian) for(unsigned b=0; b<3; ++b) for(unsigned c=b+1; c<3; ++c)
    {
      const unsigned other=3-b-c;
      const double mixed=deficit*a[b].d[index[b]]*a[c].d[index[c]]*w[other]/h/h;
      result.hessian_per_m(b,c)+=mixed; result.hessian_per_m(c,b)+=mixed;
    }
  }
  if(!std::isfinite(result.value_m) || !result.gradient.allFinite() || !result.hessian_per_m.allFinite())
    throw std::overflow_error("Nonfinite distance B-spline result");
  return result;
}

DistanceBSplineSample sampleFullStencil(const Weights (&a)[3],double h,double cap,double correction,
    bool hessian,const distance_detail::FullStencil& stencil)
{
  DistanceBSplineSample result; result.value_m=cap-correction;
  // Ascending active slots are exactly the original i/j/k order. Only terms
  // whose original deficit is exactly zero are omitted.
  for(auto bits=stencil.active; bits; bits&=bits-1)
  {
    const auto slot=static_cast<unsigned>(__builtin_ctzll(bits));
    const unsigned i=slot/16,j=(slot/4)%4,k=slot%4,index[3]{i,j,k};
    const double deficit=stencil.values[slot]-cap;
    const double w[3]{a[0].w[i],a[1].w[j],a[2].w[k]};
    result.value_m+=deficit*w[0]*w[1]*w[2];
    for(unsigned axis=0; axis<3; ++axis)
    {
      const unsigned b=(axis+1)%3,c=(axis+2)%3;
      result.gradient[axis]+=deficit*a[axis].d[index[axis]]*w[b]*w[c]/h;
      if(hessian) result.hessian_per_m(axis,axis)+=deficit*a[axis].dd[index[axis]]*w[b]*w[c]/h/h;
    }
    if(hessian) for(unsigned b=0; b<3; ++b) for(unsigned c=b+1; c<3; ++c)
    {
      const unsigned other=3-b-c;
      const double mixed=deficit*a[b].d[index[b]]*a[c].d[index[c]]*w[other]/h/h;
      result.hessian_per_m(b,c)+=mixed; result.hessian_per_m(c,b)+=mixed;
    }
  }
  if(!std::isfinite(result.value_m) || !result.gradient.allFinite() || !result.hessian_per_m.allFinite())
    throw std::overflow_error("Nonfinite full prepared distance result");
  return result;
}

struct BitmapTile { Key position; std::array<std::uint64_t,8> masks{}; };
// Interleave local rows across sorted tiles to emit global lexicographic keys.
// Shared by raw snapshot voxelization and rolling query support unions.
std::vector<Key> emitBitmapKeys(std::vector<BitmapTile>& tiles,std::size_t distinct)
{
  std::sort(tiles.begin(),tiles.end(),[](const BitmapTile& a,const BitmapTile& b) { return a.position<b.position; });
  std::vector<Key> keys; keys.reserve(distinct);
  for(std::size_t xb=0,xe=0; xb<tiles.size(); xb=xe)
  {
    xe=xb+1; while(xe<tiles.size() && tiles[xe].position[0]==tiles[xb].position[0]) ++xe;
    for(int x=0; x<8; ++x) for(std::size_t yb=xb,ye=xb; yb<xe; yb=ye)
    {
      ye=yb+1; while(ye<xe && tiles[ye].position[1]==tiles[yb].position[1]) ++ye;
      for(int y=0; y<8; ++y) for(auto i=yb; i<ye; ++i)
      {
        auto bits=(tiles[i].masks[static_cast<std::size_t>(x)]>>(8*y))&255;
        while(bits)
        {
          const auto z=__builtin_ctzll(bits); bits&=bits-1;
          const auto& p=tiles[i].position; keys.push_back({8*p[0]+x,8*p[1]+y,8*p[2]+z});
        }
      }
    }
  }
  return keys;
}

// Union 4^3 supports in 8^3 tile bitmaps. Only the tile directory is sorted.
std::vector<Key> querySupportKeys(const std::vector<Key>& supports,std::size_t limit,std::size_t& tile_count)
{
  std::unordered_map<Key,std::size_t,Hash> directory;
  std::vector<BitmapTile> tiles;
  const auto estimate=std::min(supports.size()*2,limit);
  directory.reserve(estimate); tiles.reserve(estimate);
  std::size_t distinct=0;
  for(const auto& first : supports)
  {
    const auto low=blockKey(first),high=blockKey({first[0]+3,first[1]+3,first[2]+3});
    for(auto x=low[0]; x<=high[0]; ++x) for(auto y=low[1]; y<=high[1]; ++y) for(auto z=low[2]; z<=high[2]; ++z)
    {
      const Key position{x,y,z};
      const auto [entry,inserted]=directory.try_emplace(position,tiles.size());
      if(inserted) tiles.push_back({position,{}});
      auto& tile=tiles[entry->second];
      Key begin{},end{};
      for(int a=0; a<3; ++a)
      {
        begin[a]=std::max(first[a]-8*position[a],std::int64_t{0});
        end[a]=std::min(first[a]+3-8*position[a],std::int64_t{7});
      }
      const auto zbits=((std::uint64_t{1}<<(end[2]-begin[2]+1))-1)<<begin[2];
      for(auto i=begin[0]; i<=end[0]; ++i) for(auto j=begin[1]; j<=end[1]; ++j)
      {
        auto& mask=tile.masks[static_cast<std::size_t>(i)];
        const auto bits=zbits<<(8*j),added=bits&~mask;
        const auto count=static_cast<std::size_t>(__builtin_popcountll(added));
        if(count>limit-distinct) throw std::length_error("Distance query cache limit exceeded");
        distinct+=count; mask|=bits;
      }
    }
  }
  tile_count=tiles.size();
  return emitBitmapKeys(tiles,distinct);
}
} // namespace

std::vector<VoxelIndex> buildDistanceVoxelKeys(const std::vector<VoxelPoint>& points,double h)
{
  if(!std::isfinite(h) || h<=0) throw std::invalid_argument("Distance voxel size must be finite and positive");
  std::unordered_map<Key,std::size_t,Hash> directory;
  std::vector<BitmapTile> tiles;
  const auto estimate=std::min(points.size(),std::size_t{1024});
  directory.reserve(estimate); tiles.reserve(estimate);
  std::size_t distinct=0;
  const bool fast_grid=h>=std::numeric_limits<double>::min() &&
      h<=std::numeric_limits<double>::max()/(DistanceBSpline::maximum_abs_index+4);
  const double inverse=fast_grid ? 1/h : 0;
  const double range=fast_grid ? (DistanceBSpline::maximum_abs_index+2)*h : 0;
  for(const auto& point : points)
  {
    const auto key=checkedDistanceVoxelIndex(point,h,inverse,range); validKey(key);
    const double xyz[3]{point.x(),point.y(),point.z()};
    for(int a=0; a<3; ++a)
    {
      const double low=static_cast<double>(key[a])*h,high=static_cast<double>(key[a]+1)*h;
      if(!std::isfinite(low) || !std::isfinite(high) || !(low<high) || xyz[a]<low || xyz[a]>high)
        throw std::out_of_range("Raw point is not covered by its representable closed distance voxel");
    }
    const auto position=blockKey(key);
    const auto [entry,inserted]=directory.try_emplace(position,tiles.size());
    if(inserted) tiles.push_back({position,{}});
    const auto index=slot(key,position);
    auto& mask=tiles[entry->second].masks[index/64];
    const auto flag=std::uint64_t{1}<<(index%64);
    distinct+=!(mask&flag); mask|=flag;
  }
  return emitBitmapKeys(tiles,distinct);
}

struct DistanceBSplineQueryCache::Impl
{
  struct Tile { Key low{},high{}; std::vector<Key> keys; };
  std::shared_ptr<const int> identity;
  std::uint64_t generation=0;
  std::unordered_map<Key,CachedControl,Hash> controls;
  std::unordered_map<Key,Tile,Hash> tiles;
  std::vector<Key> supports;
  std::vector<Key> current_keys,previous_keys;
  std::vector<std::array<double,64>> stencils;
  std::size_t last_distinct=0,last_support_tiles=0;
  bool prepared=false;
  void clearControls() noexcept
  { controls.clear(); tiles.clear(); current_keys.clear(); previous_keys.clear(); stencils.clear(); }
  void insert(const Key& key,const CachedControl& value)
  {
    if(!controls.emplace(key,value).second) return;
    auto& tile=tiles[blockKey(key)];
    if(tile.keys.empty()) tile.low=tile.high=key;
    for(int a=0; a<3; ++a) { tile.low[a]=std::min(tile.low[a],key[a]); tile.high[a]=std::max(tile.high[a],key[a]); }
    tile.keys.push_back(key);
  }
  std::size_t erase(const Key& key)
  {
    if(!controls.erase(key)) return 0;
    auto found=tiles.find(blockKey(key)); auto& keys=found->second.keys;
    const auto item=std::find(keys.begin(),keys.end(),key);
    *item=keys.back(); keys.pop_back();
    if(keys.empty()) tiles.erase(found);
    // Existing bounds may retain an erased extreme, but remain a safe superset.
    return 1;
  }
};
DistanceBSplineQueryCache::DistanceBSplineQueryCache() : impl_(std::make_unique<Impl>()) {}
DistanceBSplineQueryCache::~DistanceBSplineQueryCache()=default;
DistanceBSplineQueryCache::DistanceBSplineQueryCache(DistanceBSplineQueryCache&&) noexcept=default;
DistanceBSplineQueryCache& DistanceBSplineQueryCache::operator=(DistanceBSplineQueryCache&&) noexcept=default;

struct DistanceBSplineFullQueryCache::Impl
{
  std::shared_ptr<const int> identity;
  std::uint64_t generation=0;
  std::shared_ptr<const FullReadView> view;
  std::vector<distance_detail::FullStencil> stencils;
  std::vector<distance_detail::FullStencil> history;
  std::vector<std::uint64_t> history_age;
  std::vector<std::size_t> simd_order;
  std::vector<unsigned char> population;
  std::uint64_t history_clock=0;
  bool prepared=false;
};
DistanceBSplineFullQueryCache::DistanceBSplineFullQueryCache() : impl_(std::make_unique<Impl>()) {}
DistanceBSplineFullQueryCache::~DistanceBSplineFullQueryCache()=default;
DistanceBSplineFullQueryCache::DistanceBSplineFullQueryCache(DistanceBSplineFullQueryCache&&) noexcept=default;
DistanceBSplineFullQueryCache& DistanceBSplineFullQueryCache::operator=(DistanceBSplineFullQueryCache&&) noexcept=default;

struct DistanceBSpline::Impl
{
  double h,cover,correction,guard;
  DistanceBSplineOptions options;
  std::int64_t extent;
  std::uint64_t squared_limit,generation=0,next_source_id=1;
  bool initialized=false;
  std::size_t active=0;
  std::vector<Key> occupied;
  SourceDirectory source_ids;
  Blocks blocks;
  Dependencies dependencies;
  std::vector<double> conversion_lut;
  std::unique_ptr<QueryIndex> query_index;
  std::deque<Delta> history;
  std::shared_ptr<halfspace::detail::BatchWorkerPool> pool;
  std::shared_ptr<const int> identity=std::make_shared<const int>(0);
  Impl(double size,const DistanceBSplineOptions& o,std::shared_ptr<halfspace::detail::BatchWorkerPool> workers={})
      : h(size),options(o),pool(std::move(workers))
  {
    if(!std::isfinite(h) || h<=0 || !std::isfinite(1/h/h) ||
       !std::isfinite(h*maximum_abs_index) || !std::isfinite(o.cap_m) || o.cap_m<=0 ||
       !o.max_blocks || !o.max_sources || o.max_sources>static_cast<std::size_t>(INT_MAX) ||
       !o.max_candidate_block_visits || o.max_control_work<512 || !o.max_query_cache_controls ||
       !o.workers || o.workers>64 || o.nearest_leaf_size<4 || o.nearest_leaf_size>256)
      throw std::invalid_argument("Invalid distance B-spline size, cap or work limits");
    if(o.query_cache_policy!=DistanceBSplineCachePolicy::Rolling && o.query_cache_policy!=DistanceBSplineCachePolicy::Retain)
      throw std::invalid_argument("Invalid distance query cache policy");
    if((o.full_refresh!=DistanceFullRefresh::Full && o.full_refresh!=DistanceFullRefresh::Rows &&
        o.full_refresh!=DistanceFullRefresh::Sliding) ||
       (o.full_simd_order!=DistanceFullSIMDOrder::Contiguous && o.full_simd_order!=DistanceFullSIMDOrder::Compact &&
        o.full_simd_order!=DistanceFullSIMDOrder::Density) || !o.full_stencil_history || o.full_stencil_history>32)
      throw std::invalid_argument("Invalid full query refresh, SIMD order or history capacity");
    if(!pool) pool=std::make_shared<halfspace::detail::BatchWorkerPool>(o.workers);
    // Covers rounded exported cell planes at |key|<=2^30. Constant corrections
    // retain C2; the budget also covers query normalization and summation.
    cover=std::nextafter(h*(std::sqrt(3.)/2+coordinate_guard),INFINITY);
    guard=std::nextafter(32*coordinate_guard*h+128*std::numeric_limits<double>::epsilon()*o.cap_m,INFINITY);
    correction=std::nextafter(h+guard,INFINITY);
    const long double reach=(static_cast<long double>(o.cap_m)+cover)/h;
    if(!std::isfinite(reach) || reach>maximum_abs_index-16 || !std::isfinite(correction) ||
       correction>=o.cap_m)
      throw std::invalid_argument("Distance cap must exceed interpolation correction and fit the grid");
    extent=static_cast<std::int64_t>(std::ceil(reach));
    squared_limit=static_cast<std::uint64_t>(std::ceil(reach*reach))+1;
    if(squared_limit<o.max_conversion_lut_entries)
    {
      conversion_lut.reserve(static_cast<std::size_t>(squared_limit+1));
      for(std::uint64_t q=0; q<=squared_limit; ++q) conversion_lut.push_back(convert(q));
    }
  }
  double convert(std::uint64_t distance) const
  { return std::min(options.cap_m,std::nextafter(std::sqrt(static_cast<double>(distance))*h-cover,-INFINITY)); }
  Control control(std::uint64_t distance,ID owner,DistanceBSplineUpdate& stats) const
  {
    if(!owner) return {options.cap_m,0};
    double value;
    if(distance<conversion_lut.size()) { value=conversion_lut[distance]; ++stats.conversion_lut_hits; }
    else { value=convert(distance); ++stats.conversion_sqrt_calls; }
    return value<options.cap_m ? Control{value,owner} : Control{options.cap_m,0};
  }
  CachedControl cachedControl(const Key& key,std::uint8_t* queried=nullptr) const
  {
    if(queried) *queried=0;
    if(!query_index || query_index->provenCap(key,squared_limit)) return {options.cap_m,squared_limit+1,0};
    if(queried) *queried=1;
    const auto best=query_index->nearest(key,squared_limit);
    DistanceBSplineUpdate ignored;
    const auto c=control(best.first,best.second,ignored);
    return {c.value,c.owner ? best.first : squared_limit+1,c.owner};
  }
  void publishFullBlocks(const std::vector<Key>& keys,SourceDirectory& next_ids,ID next_id,
                         const std::vector<Key>& positions,std::vector<std::shared_ptr<Block>>& prepared,
                         DistanceBSplineUpdate& stats,Clock::time_point controls_start)
  {
    Blocks next_blocks; next_blocks.reserve(positions.size());
    std::unordered_map<ID,std::shared_ptr<BlockSet>> lists; lists.reserve(keys.size());
    std::size_t next_active=0;
    for(std::size_t i=0; i<positions.size(); ++i) if(prepared[i])
    {
      next_active+=prepared[i]->active;
      for(ID id : prepared[i]->owners)
      {
        auto& list=lists[id];
        if(!list) { list=std::make_shared<BlockSet>(); list->reserve(4); }
        list->insert(positions[i]);
      }
      next_blocks.emplace(positions[i],std::move(prepared[i]));
    }
    if(next_blocks.size()>options.max_blocks) throw std::length_error("Distance field stored block limit exceeded");
    Dependencies next_dependencies; next_dependencies.reserve(lists.size());
    for(auto& [id,list] : lists) next_dependencies.emplace(id,std::move(list));
    stats.changed_blocks=next_blocks.size(); stats.control_update_ms=elapsed(controls_start);
    const auto commit_start=Clock::now(); auto next_keys=keys;
    blocks.swap(next_blocks); dependencies.swap(next_dependencies); source_ids.swap(next_ids); occupied.swap(next_keys);
    next_source_id=next_id; active=next_active; initialized=true; stats.generation=++generation;
    stats.commit_ms=elapsed(commit_start);
  }
  DistanceBSplineUpdate sparseRebuild(const std::vector<Key>& keys,SourceDirectory& next_ids,ID next_id,
                                    DistanceBSplineUpdate stats,Clock::time_point preparation_start)
  {
    // A source tile's AABB is a superset of its centers. Coarse output candidates
    // may grow slightly, but no active coefficient is lost; every control still
    // queries the exact global integer nearest index.
    std::unordered_set<Key,Hash> candidates;
    next_ids.visitBounds([&](const Key& source_low,const Key& source_high) {
      ++stats.candidate_source_blocks;
      Key low{},high{};
      for(int a=0; a<3; ++a)
      { low[a]=blockCoordinate(source_low[a]-extent); high[a]=blockCoordinate(source_high[a]+extent); }
      for(auto x=low[0]; x<=high[0]; ++x) for(auto y=low[1]; y<=high[1]; ++y) for(auto z=low[2]; z<=high[2]; ++z)
      {
        if(stats.candidate_blocks>=options.max_candidate_block_visits)
          throw std::length_error("Distance candidate block work limit exceeded");
        ++stats.candidate_blocks; const Key position{x,y,z};
        if(blockDistance(source_low,source_high,position)>squared_limit)
        { ++stats.rejected_candidate_blocks; continue; }
        candidates.insert(position);
        if(candidates.size()>options.max_control_work/512) throw std::length_error("Distance control work limit exceeded");
      }
    });
    std::vector<Key> positions(candidates.begin(),candidates.end());
    std::sort(positions.begin(),positions.end());
    stats.algorithm="sparse"; stats.preparation_ms=elapsed(preparation_start);
    const auto index_start=Clock::now();
    std::vector<Source> sources; sources.reserve(keys.size());
    for(const auto& key : keys) sources.push_back({key,next_ids.at(key)});
    const NearestIndex nearest(std::move(sources),options.nearest_leaf_size);
    stats.index_build_sources=keys.size(); stats.index_build_ms=elapsed(index_start);
    const auto controls_start=Clock::now();
    std::vector<std::shared_ptr<Block>> prepared(positions.size());
    std::vector<DistanceBSplineUpdate> work(pool->workerCount());
    // Neighboring output blocks have very different nearest-search costs in
    // disconnected scenes. Claim small contiguous batches to balance workers.
    halfspace::detail::evaluatePointBatchDynamic(positions.size(),*pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
      auto& local=work[worker];
      const Source* witness=nullptr;
      for(std::size_t i=begin; i<end; ++i)
      {
        const auto& position=positions[i]; auto block=std::make_shared<Block>(options.cap_m);
        for(int x=0; x<8; ++x) for(int y=0; y<8; ++y) for(int z=0; z<8; ++z)
        {
          const Key key{8*position[0]+x,8*position[1]+y,8*position[2]+z};
          const auto best=nearest.nearestSeeded(key,squared_limit,witness);
          ++local.examined_controls; ++local.distance_queries;
          const auto c=control(best.first,best.second,local);
          if(c.owner)
          {
            block->controls[static_cast<std::size_t>(x*64+y*8+z)]=c;
            block->owners.push_back(c.owner); ++block->active; ++local.updated_coefficients;
          }
        }
        if(block->active)
        {
          std::sort(block->owners.begin(),block->owners.end());
          block->owners.erase(std::unique(block->owners.begin(),block->owners.end()),block->owners.end());
          prepared[i]=std::move(block);
        }
      }
    });
    stats.parallel_control_blocks=pool->workerCount()>1 ? positions.size() : 0;
    for(const auto& local : work)
    {
      stats.examined_controls+=local.examined_controls; stats.distance_queries+=local.distance_queries;
      stats.updated_coefficients+=local.updated_coefficients;
      stats.conversion_lut_hits+=local.conversion_lut_hits; stats.conversion_sqrt_calls+=local.conversion_sqrt_calls;
    }
    publishFullBlocks(keys,next_ids,next_id,positions,prepared,stats,controls_start);
    return stats;
  }
  bool denseRebuild(const std::vector<Key>& keys,SourceDirectory& next_ids,
                    ID next_id,DistanceBSplineUpdate& stats,Clock::time_point preparation_start)
  {
    const auto layout=denseLayout(next_ids,extent,options.max_dense_cells);
    Key low{},high{}; std::size_t count=1;
    if(layout) for(int a=0; a<3; ++a)
    {
      low[a]=blockCoordinate(layout->low[a]);
      high[a]=blockCoordinate(layout->low[a]+static_cast<std::int64_t>(layout->shape[a])-1);
      const auto size=static_cast<std::size_t>(high[a]-low[a]+1);
      if(size>options.max_control_work/512/count) { count=options.max_control_work/512+1; break; }
      count*=size;
    }
    if(!layout || count>options.max_control_work/512 || count>options.max_candidate_block_visits ||
       layout->cells>(options.max_control_work-count*512)/3)
    {
      if(options.full_build==DistanceBSplineBuild::EDT)
        throw std::length_error("Dense distance transform exceeds cell, block or control work limit");
      return false;
    }
    stats.algorithm="edt"; stats.candidate_blocks=count;
    stats.preparation_ms=elapsed(preparation_start);
    const auto edt_start=Clock::now();
    std::vector<Source> sources; sources.reserve(keys.size());
    for(const auto& key : keys) sources.push_back({key,next_ids.at(key)});
    ExactEDT edt(*layout,sources,squared_limit,*pool);
    stats.edt_cells=layout->cells; stats.edt_axis_work=3*layout->cells;
    stats.distance_transform_ms=elapsed(edt_start);
    const auto controls_start=Clock::now();
    std::vector<Key> positions; positions.reserve(count);
    for(auto x=low[0]; x<=high[0]; ++x) for(auto y=low[1]; y<=high[1]; ++y) for(auto z=low[2]; z<=high[2]; ++z)
      positions.push_back({x,y,z});
    std::vector<std::shared_ptr<Block>> prepared(count);
    std::vector<DistanceBSplineUpdate> work(pool->workerCount());
    halfspace::detail::evaluatePointBatch(count,*pool,[&](std::size_t worker,std::size_t begin,std::size_t end) {
      auto& local=work[worker];
      for(std::size_t i=begin; i<end; ++i)
      {
        const auto& position=positions[i];
        auto block=std::make_shared<Block>(options.cap_m);
        for(int x=0; x<8; ++x) for(int y=0; y<8; ++y) for(int z=0; z<8; ++z)
        {
          const Key key{8*position[0]+x,8*position[1]+y,8*position[2]+z};
          const auto best=edt.nearest(key); ++local.examined_controls;
          const auto c=control(best.first,best.second,local);
          if(c.owner)
          {
            block->controls[static_cast<std::size_t>(x*64+y*8+z)]=c;
            block->owners.push_back(c.owner); ++block->active; ++local.updated_coefficients;
          }
        }
        if(block->active)
        {
          std::sort(block->owners.begin(),block->owners.end());
          block->owners.erase(std::unique(block->owners.begin(),block->owners.end()),block->owners.end());
          prepared[i]=std::move(block);
        }
      }
    });
    for(const auto& local : work)
    {
      stats.examined_controls+=local.examined_controls; stats.updated_coefficients+=local.updated_coefficients;
      stats.conversion_lut_hits+=local.conversion_lut_hits; stats.conversion_sqrt_calls+=local.conversion_sqrt_calls;
    }
    publishFullBlocks(keys,next_ids,next_id,positions,prepared,stats,controls_start);
    return true;
  }
  DistanceBSplineUpdate update(const std::vector<Key>& keys)
  {
    const auto preparation_start=Clock::now();
    DistanceBSplineUpdate stats; stats.initial=!initialized; stats.generation=generation;
    stats.source_blocks=source_ids.blockCount();
    // Equality to the immutable published snapshot certifies sortedness,
    // uniqueness, source limits and support bounds under these fixed options.
    if(initialized && keys==occupied)
    { stats.unchanged=true; stats.algorithm="unchanged"; stats.preparation_ms=elapsed(preparation_start); return stats; }
    if(keys.size()>options.max_sources) throw std::length_error("Distance field source limit exceeded");
    if(!std::is_sorted(keys.begin(),keys.end()) || std::adjacent_find(keys.begin(),keys.end())!=keys.end())
      throw std::invalid_argument("Distance field snapshot must be sorted and unique");
    for(const auto& key : keys)
    {
      validKey(key);
      for(auto coordinate : key)
        if(coordinate-extent < -maximum_abs_index+8 || coordinate+extent>maximum_abs_index-8)
          throw std::out_of_range("Truncated distance support exceeds supported grid range");
    }
    if(generation==std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("Distance generation overflow");
    if(keys.empty())
    {
      stats.algorithm="empty"; stats.preparation_ms=elapsed(preparation_start);
      const auto commit_start=Clock::now();
      stats.removed_voxels=occupied.size(); stats.changed_blocks=blocks.size();
      stats.changed_source_blocks=source_ids.blockCount(); stats.source_blocks=0;
      stats.updated_coefficients=active;
      blocks.clear(); dependencies.clear(); source_ids.clear(); occupied.clear(); active=0;
      query_index.reset();
      history.clear();
      initialized=true; stats.generation=++generation; stats.commit_ms=elapsed(commit_start); return stats;
    }
    std::vector<Key> added,removed;
    std::set_difference(keys.begin(),keys.end(),occupied.begin(),occupied.end(),std::back_inserter(added));
    std::set_difference(occupied.begin(),occupied.end(),keys.begin(),keys.end(),std::back_inserter(removed));
    stats.added_voxels=added.size(); stats.removed_voxels=removed.size();
    auto next_id=next_source_id;
    std::vector<ID> removed_ids;
    auto next_ids=source_ids.updated(added,removed,next_id,removed_ids,stats);
    std::unordered_map<Key,std::vector<Source>,Hash> dirty;
    for(ID id : removed_ids)
    {
      const auto found=dependencies.find(id);
      if(found!=dependencies.end()) for(const auto& block : *found->second) dirty.try_emplace(block);
    }
    std::sort(removed_ids.begin(),removed_ids.end());
    if(options.query_only)
    {
      stats.algorithm="query"; stats.preparation_ms=elapsed(preparation_start);
      const auto start=Clock::now();
      std::vector<Source> insertions; insertions.reserve(added.size());
      for(const auto& key : added) insertions.push_back({key,next_ids.at(key)});
      auto next_index=std::make_unique<QueryIndex>(keys,next_ids,insertions,removed_ids,query_index.get(),options,stats);
      stats.index_build_ms=elapsed(start);
      auto next_history=history;
      if(!options.cache_history_frames || insertions.size()+removed_ids.size()>options.max_cache_delta_sources) next_history.clear();
      else
      {
        next_history.push_back({generation+1,std::move(insertions),removed_ids});
        while(next_history.size()>options.cache_history_frames) next_history.pop_front();
      }
      const auto commit_start=Clock::now();
      auto next_keys=keys;
      query_index.swap(next_index); source_ids.swap(next_ids); occupied.swap(next_keys);
      history.swap(next_history);
      next_source_id=next_id; initialized=true; stats.generation=++generation;
      stats.commit_ms=elapsed(commit_start); return stats;
    }
    const bool full=!initialized || occupied.empty();
    if(full && options.full_build!=DistanceBSplineBuild::Sparse && denseRebuild(keys,next_ids,next_id,stats,preparation_start)) return stats;
    if(full) return sparseRebuild(keys,next_ids,next_id,stats,preparation_start);
    const bool recompute=full || added.size()>16;
    std::size_t visits=0;
    for(const auto& key : added)
    {
      const ID id=next_ids.at(key);
      Key low{},high{};
      for(int a=0; a<3; ++a) { low[a]=blockCoordinate(key[a]-extent); high[a]=blockCoordinate(key[a]+extent); }
      for(auto x=low[0]; x<=high[0]; ++x) for(auto y=low[1]; y<=high[1]; ++y) for(auto z=low[2]; z<=high[2]; ++z)
      {
        if(++visits>options.max_candidate_block_visits) throw std::length_error("Distance candidate block work limit exceeded");
        ++stats.candidate_blocks;
        if(blockDistance(key,{x,y,z})>squared_limit) { ++stats.rejected_candidate_blocks; continue; }
        auto& sources=dirty[{x,y,z}];
        if(!recompute) sources.push_back({key,id});
        if(dirty.size()>options.max_control_work/512) throw std::length_error("Distance control work limit exceeded");
      }
    }
    if(dirty.size()>options.max_control_work/512) throw std::length_error("Distance control work limit exceeded");
    stats.preparation_ms=elapsed(preparation_start);
    std::unique_ptr<NearestIndex> nearest;
    const auto find_nearest=[&](const Key& key) {
      if(!nearest)
      {
        const auto start=Clock::now();
        std::vector<Source> sources; sources.reserve(keys.size());
        for(const auto& source : keys) sources.push_back({source,next_ids.at(source)});
        nearest=std::make_unique<NearestIndex>(std::move(sources),options.nearest_leaf_size);
        stats.index_build_sources=keys.size(); stats.index_build_ms=elapsed(start);
      }
      ++stats.distance_queries; return nearest->nearest(key,squared_limit);
    };
    stats.algorithm=recompute ? "sparse" : "incremental";
    const auto control_start=Clock::now();
    // Output/dependency directories are copied; source payload changes are local.
    auto next_blocks=blocks; auto next_dependencies=dependencies;
    std::unordered_map<ID,std::shared_ptr<BlockSet>> edited_dependencies;
    const auto edit_dependency=[&](ID id) -> BlockSet& {
      auto found=edited_dependencies.find(id);
      if(found!=edited_dependencies.end()) return *found->second;
      const auto old=dependencies.find(id);
      auto set=old==dependencies.end() ? std::make_shared<BlockSet>() : std::make_shared<BlockSet>(*old->second);
      edited_dependencies.emplace(id,set); return *set;
    };
    std::size_t next_active=active;
    for(const auto& [position,insertions] : dirty)
    {
      const auto old=blocks.find(position);
      const Block* previous=old==blocks.end() ? nullptr : old->second.get();
      auto block=previous ? std::make_shared<Block>(*previous) : std::make_shared<Block>(options.cap_m);
      bool changed=false;
      for(int x=0; x<8; ++x) for(int y=0; y<8; ++y) for(int z=0; z<8; ++z)
      {
        const Key key{8*position[0]+x,8*position[1]+y,8*position[2]+z};
        auto& c=block->controls[static_cast<std::size_t>(x*64+y*8+z)];
        const auto before=c;
        ++stats.examined_controls;
        if(stats.examined_controls>options.max_control_work-stats.edt_axis_work-stats.candidate_distance_checks)
          throw std::length_error("Distance control work limit exceeded");
        if(recompute || (c.owner && std::binary_search(removed_ids.begin(),removed_ids.end(),c.owner)))
        {
          const auto best=find_nearest(key);
          c=control(best.first,best.second,stats);
        }
        else
          for(const auto& source : insertions)
          {
            if(stats.candidate_distance_checks>=options.max_control_work-stats.edt_axis_work-stats.examined_controls)
              throw std::length_error("Distance control work limit exceeded");
            ++stats.candidate_distance_checks;
            const auto distance=squared(key,source.key);
            if(distance>squared_limit) continue;
            const auto candidate=control(distance,source.id,stats);
            if(candidate.value<c.value || (candidate.value==c.value && candidate.owner && candidate.owner<c.owner)) c=candidate;
          }
        if(c.value!=before.value || c.owner!=before.owner)
        { changed=true; if(c.value!=before.value) ++stats.updated_coefficients; }
      }
      if(!changed) continue;
      block->owners.clear(); block->active=0;
      for(const auto& c : block->controls) if(c.owner) { block->owners.push_back(c.owner); ++block->active; }
      std::sort(block->owners.begin(),block->owners.end());
      block->owners.erase(std::unique(block->owners.begin(),block->owners.end()),block->owners.end());
      if(previous) for(ID id : previous->owners)
        if(!std::binary_search(block->owners.begin(),block->owners.end(),id)) edit_dependency(id).erase(position);
      for(ID id : block->owners)
        if(!previous || !std::binary_search(previous->owners.begin(),previous->owners.end(),id)) edit_dependency(id).insert(position);
      next_active-=previous ? previous->active : 0; next_active+=block->active;
      if(block->active) next_blocks.insert_or_assign(position,std::move(block));
      else next_blocks.erase(position);
      ++stats.changed_blocks;
    }
    stats.control_update_ms=elapsed(control_start)-stats.index_build_ms;
    const auto commit_start=Clock::now();
    if(next_blocks.size()>options.max_blocks) throw std::length_error("Distance field stored block limit exceeded");
    for(const auto& [id,set] : edited_dependencies)
      if(set->empty()) next_dependencies.erase(id); else next_dependencies.insert_or_assign(id,set);
    for(ID id : removed_ids) next_dependencies.erase(id);
    auto next_keys=keys;
    // All throwing operations precede these noexcept container swaps.
    blocks.swap(next_blocks); dependencies.swap(next_dependencies); source_ids.swap(next_ids);
    occupied.swap(next_keys); next_source_id=next_id; active=next_active; initialized=true;
    stats.generation=++generation; stats.commit_ms=elapsed(commit_start); return stats;
  }
};

DistanceBSpline::DistanceBSpline(double h,const DistanceBSplineOptions& o) : impl_(std::make_unique<Impl>(h,o)) {}
DistanceBSpline::~DistanceBSpline()=default;
DistanceBSpline::DistanceBSpline(DistanceBSpline&&) noexcept=default;
DistanceBSpline& DistanceBSpline::operator=(DistanceBSpline&&) noexcept=default;
DistanceBSplineUpdate DistanceBSpline::update(const std::vector<Key>& keys) { return impl_->update(keys); }
DistanceBSplineUpdate DistanceBSpline::rebuild(const std::vector<Key>& keys)
{
  if(impl_->generation==std::numeric_limits<std::uint64_t>::max()) throw std::overflow_error("Distance generation overflow");
  auto fresh=std::make_unique<Impl>(impl_->h,impl_->options,impl_->pool);
  auto stats=fresh->update(keys); stats.generation=impl_->generation+1; fresh->generation=stats.generation;
  if(!fresh->history.empty()) fresh->history.back().generation=stats.generation;
  impl_.swap(fresh); return stats;
}
double DistanceBSpline::controlValue(const Key& key) const
{
  if(!impl_->initialized) throw std::logic_error("Distance field has no published snapshot");
  validKey(key);
  if(impl_->options.query_only)
  {
    if(!impl_->query_index) return impl_->options.cap_m;
    const auto best=impl_->query_index->nearest(key,impl_->squared_limit);
    DistanceBSplineUpdate unused;
    return impl_->control(best.first,best.second,unused).value;
  }
  const auto position=blockKey(key);
  const auto found=impl_->blocks.find(position);
  return found==impl_->blocks.end() ? impl_->options.cap_m : found->second->controls[slot(key,position)].value;
}
DistanceBSplineQueryPreparation DistanceBSpline::prepareQueries(const std::vector<Eigen::Vector3d>& points,
    DistanceBSplineQueryCache& cache) const
{
  if(!impl_->initialized || !impl_->options.query_only || !cache.impl_)
    throw std::logic_error("Query cache requires a published query-storage field");
  if(points.size()>impl_->options.max_control_work/64) throw std::length_error("Distance query preparation work limit exceeded");
  auto phase_start=Clock::now();
  std::vector<Key> supports; supports.reserve(points.size());
  for(const auto& point : points)
  {
    if(!point.allFinite()) throw std::invalid_argument("Nonfinite distance field query");
    const Weights a[3]{weights(point.x(),impl_->h),weights(point.y(),impl_->h),weights(point.z(),impl_->h)};
    supports.push_back({a[0].first,a[1].first,a[2].first});
  }
  DistanceBSplineQueryPreparation stats; stats.requested_controls=points.size()*64;
  stats.support_ms=elapsed(phase_start); phase_start=Clock::now();
  auto& c=*cache.impl_;
  try
  {
    const bool same_geometry=c.identity==impl_->identity && c.generation==impl_->generation;
    const auto same=[](const CachedControl& a,const CachedControl& b) {
      return a.value==b.value && a.owner==b.owner && a.squared_distance==b.squared_distance;
    };
    if(c.identity!=impl_->identity)
    {
      stats.evicted_controls+=c.controls.size();
      c.clearControls();
      c.identity=impl_->identity; c.generation=impl_->generation; c.prepared=false;
      stats.full_invalidation=true;
    }
    else if(c.generation!=impl_->generation)
    {
      if(impl_->options.query_cache_policy==DistanceBSplineCachePolicy::Retain)
      {
        // A static retention cache can contain many historical poses. Clear it
        // once rather than scan all retained controls for a dynamic delta.
        stats.evicted_controls+=c.controls.size(); c.clearControls();
        c.prepared=false; stats.full_invalidation=true;
      }
      else
      {
        std::vector<Source> added; std::vector<ID> removed;
        auto expected=c.generation;
        for(const auto& delta : impl_->history) if(delta.generation>c.generation)
        {
          if(expected==std::numeric_limits<std::uint64_t>::max() || delta.generation!=expected+1) break;
          expected=delta.generation; ++stats.delta_frames;
          for(const auto& source : delta.added)
          {
            if(impl_->source_ids.contains(source)) added.push_back(source);
          }
          removed.insert(removed.end(),delta.removed.begin(),delta.removed.end());
        }
        if(expected!=impl_->generation || added.size()>64)
        {
          stats.evicted_controls+=c.controls.size();
          c.clearControls();
          c.prepared=false; stats.full_invalidation=true;
        }
        else
        {
          std::sort(removed.begin(),removed.end()); removed.erase(std::unique(removed.begin(),removed.end()),removed.end());
          std::sort(added.begin(),added.end(),[](const Source& a,const Source& b) { return a.id<b.id; });
          added.erase(std::unique(added.begin(),added.end(),[](const Source& a,const Source& b) { return a.id==b.id; }),added.end());
          struct Ref { Key key; CachedControl* value; };
          std::vector<Ref> requery;
          if(!removed.empty()) for(auto& [key,value] : c.controls)
            if(value.owner && std::binary_search(removed.begin(),removed.end(),value.owner)) requery.push_back({key,&value});
          stats.retained_controls=c.controls.size()-requery.size();
          DistanceBSplineUpdate ignored;
          if(!added.empty()) for(const auto& [position,tile] : c.tiles)
          {
            (void)position;
            std::array<const Source*,64> candidates{}; std::size_t count=0;
            for(const auto& source : added)
            {
              Key nearest=source.key;
              for(int a=0; a<3; ++a) nearest[a]=std::clamp(source.key[a],tile.low[a],tile.high[a]);
              if(squared(source.key,nearest)<=impl_->squared_limit) candidates[count++]=&source;
            }
            if(!count) continue;
            for(const auto& key : tile.keys)
            {
              auto& value=c.controls.at(key);
              if(value.owner && std::binary_search(removed.begin(),removed.end(),value.owner)) continue;
              const auto before=value;
              for(std::size_t i=0; i<count; ++i)
              {
                const auto source=candidates[i];
                if(stats.insertion_checks>=impl_->options.max_control_work) throw std::length_error("Cached insertion work limit exceeded");
                ++stats.insertion_checks;
                const auto q=squared(key,source->key);
                if(q>impl_->squared_limit || (value.owner &&
                   (q>value.squared_distance || (q==value.squared_distance && source->id>=value.owner)))) continue;
                const auto converted=impl_->control(q,source->id,ignored);
                if(converted.owner) value={converted.value,q,converted.owner};
              }
              stats.updated_controls+=before.value!=value.value;
              stats.retained_controls-=!same(before,value);
            }
          }
          std::vector<CachedControl> results(requery.size());
          std::vector<std::uint8_t> queried(requery.size());
          const auto nearest_start=Clock::now();
          queryControlBatch(requery.size(),*impl_->pool,impl_->options.query_serial_threshold,stats,[&](std::size_t,std::size_t begin,std::size_t end) {
            for(std::size_t i=begin; i<end; ++i) results[i]=impl_->cachedControl(requery[i].key,&queried[i]);
          });
          stats.nearest_ms+=elapsed(nearest_start);
          for(std::size_t i=0; i<requery.size(); ++i)
          {
            auto& value=*requery[i].value;
            stats.updated_controls+=value.value!=results[i].value;
            stats.retained_controls+=same(value,results[i]); value=results[i];
            stats.distance_queries+=queried[i]; stats.proven_cap_controls+=!queried[i];
          }
          stats.owner_requeries=requery.size();
        }
      }
      c.generation=impl_->generation;
    }
    stats.cache_update_ms=elapsed(phase_start); phase_start=Clock::now();
    if(c.prepared && c.identity==impl_->identity && c.generation==impl_->generation && c.supports==supports &&
       (same_geometry || c.stencils.empty()))
    {
      stats.distinct_controls=c.last_distinct; stats.cache_hits=c.last_distinct;
      stats.support_tiles=c.last_support_tiles;
      stats.stencil_reused_queries=c.stencils.size(); stats.stencil_control_slots=c.stencils.size()*64;
      stats.cached_controls=c.controls.size(); return stats;
    }
    auto keys=querySupportKeys(supports,impl_->options.max_query_cache_controls,stats.support_tiles);
    stats.support_ms+=elapsed(phase_start);
    stats.distinct_controls=keys.size();
    if(keys.size()>impl_->options.max_query_cache_controls) throw std::length_error("Distance query cache limit exceeded");
    bool reuse_stencils=same_geometry && c.prepared;
    c.prepared=false; // A failed/evicting preparation must not reuse an old support list.
    if(c.controls.size()>impl_->options.max_query_cache_controls-keys.size())
    {
      const auto missing=static_cast<std::size_t>(std::count_if(keys.begin(),keys.end(),
          [&](const Key& key) { return c.controls.find(key)==c.controls.end(); }));
      if(missing>impl_->options.max_query_cache_controls-c.controls.size())
      {
        stats.evicted_controls+=c.controls.size();
        c.clearControls(); reuse_stencils=false;
      }
    }
    std::vector<Key> missing;
    for(const auto& key : keys)
    {
      if(c.controls.find(key)!=c.controls.end()) { ++stats.cache_hits; continue; }
      missing.push_back(key);
    }
    std::vector<CachedControl> computed(missing.size());
    std::vector<std::uint8_t> queried(missing.size());
    const auto nearest_start=Clock::now();
    queryControlBatch(missing.size(),*impl_->pool,impl_->options.query_serial_threshold,stats,[&](std::size_t,std::size_t begin,std::size_t end) {
      for(std::size_t i=begin; i<end; ++i) computed[i]=impl_->cachedControl(missing[i],&queried[i]);
    });
    stats.nearest_ms+=elapsed(nearest_start);
    const auto publish_start=Clock::now();
    const auto required=c.controls.size()+missing.size();
    const auto available=static_cast<long double>(c.controls.bucket_count())*c.controls.max_load_factor();
    if(static_cast<long double>(required)>available)
    {
      const auto maximum=impl_->options.max_query_cache_controls;
      const auto growth=c.controls.size()>maximum/2 ? maximum : c.controls.size()*2;
      c.controls.reserve(std::max(required,growth)); ++stats.control_directory_rehashes;
    }
    for(std::size_t i=0; i<missing.size(); ++i)
    {
      stats.distance_queries+=queried[i]; stats.proven_cap_controls+=!queried[i];
      c.insert(missing[i],computed[i]);
    }
    const auto stencil_start=Clock::now();
    const auto previous_stencils=c.stencils.size();
    // Bound the copied coefficient payload separately from distinct controls.
    // Duplicate-heavy large batches keep the existing hash-lookup path.
    if(points.size()<=impl_->options.max_query_cache_controls/64)
    {
      c.stencils.resize(points.size());
      for(std::size_t n=0; n<supports.size(); ++n)
      {
        if(reuse_stencils && n<previous_stencils && n<c.supports.size() && supports[n]==c.supports[n])
        { ++stats.stencil_reused_queries; continue; }
        const auto& first=supports[n];
        for(int i=0; i<4; ++i) for(int j=0; j<4; ++j) for(int k=0; k<4; ++k)
          c.stencils[n][static_cast<std::size_t>(i*16+j*4+k)]=c.controls.at({first[0]+i,first[1]+j,first[2]+k}).value;
        ++stats.stencil_packed_queries;
      }
    }
    else c.stencils.clear();
    stats.stencil_ms=elapsed(stencil_start); stats.stencil_control_slots=c.stencils.size()*64;
    // Keep the current and previous distinct support batches. Without this bound,
    // a moving robot makes every future geometry delta scan all past pose supports.
    if(impl_->options.query_cache_policy==DistanceBSplineCachePolicy::Rolling && c.supports!=supports)
    {
      // All three batches are sorted. Stream the previous-only keys directly
      // instead of materializing a union and a second eviction array.
      auto current=c.current_keys.begin(),next=keys.begin();
      for(const auto& key : c.previous_keys)
      {
        while(current!=c.current_keys.end() && *current<key) ++current;
        while(next!=keys.end() && *next<key) ++next;
        if((current==c.current_keys.end() || *current!=key) &&
           (next==keys.end() || *next!=key)) stats.evicted_controls+=c.erase(key);
      }
      c.previous_keys=std::move(c.current_keys);
    }
    c.current_keys=std::move(keys);
    c.supports=std::move(supports); c.last_distinct=stats.distinct_controls; c.last_support_tiles=stats.support_tiles; c.prepared=true;
    stats.publish_ms=elapsed(publish_start); stats.cached_controls=c.controls.size(); return stats;
  }
  catch(...)
  {
    // A failed directory mutation cannot leave a cache whose tiles omit a live control.
    c.clearControls(); c.supports.clear(); c.identity.reset(); c.prepared=false; c.last_distinct=0; c.last_support_tiles=0;
    throw;
  }
}
DistanceBSplineSample DistanceBSpline::evaluate(const Eigen::Vector3d& p,bool hessian,
    const DistanceBSplineQueryCache* prepared) const
{
  if(!impl_->initialized) throw std::logic_error("Distance field has no published snapshot");
  if(!p.allFinite()) throw std::invalid_argument("Nonfinite distance field query");
  const double h=impl_->h,cap=impl_->options.cap_m;
  if(impl_->options.query_only && prepared && (!prepared->impl_ ||
     prepared->impl_->identity!=impl_->identity || prepared->impl_->generation!=impl_->generation))
    throw std::logic_error("Stale or foreign distance query cache");
  const Weights a[3]{weights(p.x(),h),weights(p.y(),h),weights(p.z(),h)};
  std::array<Key,8> cached_keys{}; std::array<const Block*,8> cached_blocks{}; std::size_t cached=0;
  return sampleControls(a,h,cap,impl_->correction,hessian,[&](const Key& key,unsigned) {
    double value;
    if(impl_->options.query_only)
    {
      if(prepared)
      {
        const auto found=prepared->impl_->controls.find(key);
        if(found==prepared->impl_->controls.end()) throw std::logic_error("Distance query controls not prepared");
        value=found->second.value;
      }
      else value=controlValue(key);
    }
    else
    {
      const auto position=blockKey(key); std::size_t cache=0;
      while(cache<cached && cached_keys[cache]!=position) ++cache;
      if(cache==cached)
      {
        const auto found=impl_->blocks.find(position);
        cached_keys[cached]=position; cached_blocks[cached]=found==impl_->blocks.end() ? nullptr : found->second.get(); ++cached;
      }
      const auto block=cached_blocks[cache]; if(!block) return cap;
      value=block->controls[slot(key,position)].value;
    }
    return value;
  });
}
DistanceBSplineSample DistanceBSpline::evaluatePrepared(const Eigen::Vector3d& p,std::size_t index,
    const DistanceBSplineQueryCache& prepared,bool hessian) const
{
  if(!impl_->initialized || !impl_->options.query_only || !prepared.impl_ || !prepared.impl_->prepared ||
     prepared.impl_->identity!=impl_->identity || prepared.impl_->generation!=impl_->generation)
    throw std::logic_error("Stale or foreign prepared distance stencil");
  if(!p.allFinite()) throw std::invalid_argument("Nonfinite distance field query");
  const auto& c=*prepared.impl_;
  if(index>=c.supports.size()) throw std::out_of_range("Prepared distance query index out of range");
  const Weights a[3]{weights(p.x(),impl_->h),weights(p.y(),impl_->h),weights(p.z(),impl_->h)};
  if(c.supports[index]!=Key{a[0].first,a[1].first,a[2].first})
    throw std::logic_error("Point outside its prepared distance stencil");
  if(c.stencils.empty()) return evaluate(p,hessian,&prepared);
  const auto& values=c.stencils[index];
  return sampleControls(a,impl_->h,impl_->options.cap_m,impl_->correction,hessian,
                        [&](const Key&,unsigned slot) { return values[slot]; });
}
DistanceBSplineQueryPreparation DistanceBSpline::prepareFullQueries(const std::vector<Eigen::Vector3d>& points,
    DistanceBSplineFullQueryCache& cache) const
{
  if(!cache.impl_) throw std::logic_error("Moved-from full query cache");
  auto& c=*cache.impl_; DistanceBSplineQueryPreparation stats;
  try
  {
    if(!impl_->initialized || impl_->options.query_only)
      throw std::logic_error("Full query cache requires a published full field");
    const auto capacity=impl_->options.full_stencil_history,extras=capacity-1;
    if(points.size()>impl_->options.max_query_cache_controls/(64*capacity) || points.size()>impl_->options.max_control_work/64)
      throw std::length_error("Full query stencil control limit exceeded");
    auto start=Clock::now();
    const bool same=c.identity==impl_->identity && c.generation==impl_->generation && c.view;
    if(!same)
    {
      auto view=makeFullReadView(impl_->blocks,impl_->options.cap_m,impl_->options.max_read_directory_slots);
      c.stencils.clear(); c.history.clear(); c.history_age.clear(); c.simd_order.clear(); c.population.clear(); c.history_clock=0;
      c.prepared=false; c.view=std::move(view);
      c.identity=impl_->identity; c.generation=impl_->generation;
      stats.full_invalidation=true; stats.full_read_copied_controls=c.view->blocks.size()*512;
    }
    stats.cache_update_ms=elapsed(start);
    stats.full_read_blocks=c.view->blocks.size(); stats.full_read_control_slots=stats.full_read_blocks*512;
    stats.full_read_directory_slots=c.view->directory.size();
    stats.full_read_payload_bytes=stats.full_read_blocks*sizeof(ReadBlock)+stats.full_read_directory_slots*sizeof(std::size_t);
    const auto old_size=c.stencils.size(); const bool prepared=c.prepared;
    c.stencils.resize(points.size()); c.history.resize(points.size()*extras); c.history_age.resize(c.history.size(),0);
    if(impl_->options.full_simd_order==DistanceFullSIMDOrder::Density) c.population.resize(points.size());
    bool order_changed=!prepared || old_size!=points.size(); start=Clock::now();
    for(std::size_t i=0; i<points.size(); ++i)
    {
      const auto first=supportFirst(points[i],impl_->h); auto& stencil=c.stencils[i];
      const bool previous=prepared && i<old_size;
      const auto old_mask=stencil.active;
      if(previous && stencil.first==first) ++stats.stencil_reused_queries;
      else
      {
        bool historical=false;
        if(previous && extras)
        {
          if(c.history_clock==std::numeric_limits<std::uint64_t>::max())
            throw std::overflow_error("Full stencil history clock exhausted");
          const auto base=i*extras; std::size_t victim=base;
          for(auto j=base; j<base+extras; ++j)
          {
            if(c.history_age[j] && c.history[j].first==first)
            {
              std::swap(stencil,c.history[j]); c.history_age[j]=++c.history_clock;
              historical=true; break;
            }
            if(c.history_age[j]<c.history_age[victim]) victim=j;
          }
          if(!historical) { c.history[victim]=stencil; c.history_age[victim]=++c.history_clock; }
        }
        if(historical) { ++stats.full_history_hits; ++stats.stencil_reused_queries; }
        else
        {
          std::size_t overlap=0;
          if(impl_->options.full_refresh==DistanceFullRefresh::Full)
          { stencil.first=first; packFullStencil(*c.view,stencil,impl_->options.cap_m); }
          else overlap=packFullStencilRows(*c.view,stencil,first,impl_->options.cap_m,
              previous && impl_->options.full_refresh==DistanceFullRefresh::Sliding);
          stats.full_sliding_queries+=overlap>0; stats.full_stencil_overlap_slots+=overlap;
          stats.full_stencil_read_slots+=64-overlap; ++stats.stencil_packed_queries;
        }
      }
      order_changed=order_changed || (impl_->options.full_simd_order==DistanceFullSIMDOrder::Density ?
          old_mask!=stencil.active : (old_mask==0)!=(stencil.active==0));
      stats.full_cap_queries+=stencil.active==0;
      const auto population=static_cast<unsigned char>(__builtin_popcountll(stencil.active));
      stats.full_active_control_slots+=population;
      if(!c.population.empty()) c.population[i]=population;
    }
    if(impl_->options.full_simd_order!=DistanceFullSIMDOrder::Contiguous && order_changed)
    {
      c.simd_order.clear(); c.simd_order.reserve(points.size());
      for(std::size_t i=0; i<points.size(); ++i) if(c.stencils[i].active) c.simd_order.push_back(i);
      if(impl_->options.full_simd_order==DistanceFullSIMDOrder::Density)
        std::sort(c.simd_order.begin(),c.simd_order.end(),[&](std::size_t a,std::size_t b) {
          const auto am=c.stencils[a].active,bm=c.stencils[b].active;
          const auto ac=c.population[a],bc=c.population[b];
          return ac!=bc ? ac>bc : am!=bm ? am<bm : a<b;
        });
      stats.full_simd_order_rebuilds=1;
    }
    stats.full_history_entries=c.history.size();
    stats.full_stencil_payload_bytes=(c.stencils.size()+c.history.size())*sizeof(distance_detail::FullStencil)+
        c.history_age.size()*sizeof(std::uint64_t)+c.simd_order.size()*sizeof(std::size_t)+c.population.size();
    c.prepared=true; stats.stencil_ms=elapsed(start);
    stats.stencil_control_slots=points.size()*64; stats.requested_controls=stats.cached_controls=stats.stencil_control_slots;
    return stats;
  }
  catch(...)
  {
    c.prepared=false; c.stencils.clear(); c.history.clear(); c.history_age.clear(); c.simd_order.clear(); c.population.clear();
    c.history_clock=0; c.view.reset(); c.identity.reset(); throw;
  }
}
DistanceBSplineSample DistanceBSpline::evaluateFullPrepared(const Eigen::Vector3d& p,std::size_t index,
    const DistanceBSplineFullQueryCache& prepared,bool hessian) const
{
  if(!impl_->initialized || impl_->options.query_only || !prepared.impl_ || !prepared.impl_->prepared ||
     prepared.impl_->identity!=impl_->identity || prepared.impl_->generation!=impl_->generation || !prepared.impl_->view)
    throw std::logic_error("Stale or foreign full distance stencil");
  if(!p.allFinite()) throw std::invalid_argument("Nonfinite full distance query");
  const auto& stencils=prepared.impl_->stencils;
  if(index>=stencils.size()) throw std::out_of_range("Full distance query index out of range");
  if(!stencils[index].active)
  {
    if(supportFirst(p,impl_->h)!=stencils[index].first) throw std::logic_error("Point outside its full cap stencil");
    DistanceBSplineSample result; result.value_m=impl_->options.cap_m-impl_->correction; return result;
  }
  const Weights a[3]{weights(p.x(),impl_->h),weights(p.y(),impl_->h),weights(p.z(),impl_->h)};
  if(stencils[index].first!=Key{a[0].first,a[1].first,a[2].first})
    throw std::logic_error("Point outside its full distance stencil");
  return sampleFullStencil(a,impl_->h,impl_->options.cap_m,impl_->correction,hessian,stencils[index]);
}
std::size_t DistanceBSpline::evaluateFullPreparedBatch(const std::vector<Eigen::Vector3d>& points,
    const DistanceBSplineFullQueryCache& prepared,std::size_t begin,std::size_t end,
    std::vector<DistanceBSplineSample>& results,bool hessian,bool simd) const
{
  if(!impl_->initialized || impl_->options.query_only || !prepared.impl_ || !prepared.impl_->prepared ||
     prepared.impl_->identity!=impl_->identity || prepared.impl_->generation!=impl_->generation || !prepared.impl_->view)
    throw std::logic_error("Stale or foreign full distance batch");
  if(points.size()!=prepared.impl_->stencils.size() || results.size()!=points.size() || begin>end || end>points.size())
    throw std::invalid_argument("Full distance batch has wrong size or range");
  if(begin==end) return 0;
  if(simd && !hessian && distance_detail::simdAvailable() && impl_->options.full_simd_order!=DistanceFullSIMDOrder::Contiguous)
    return distance_detail::sampleSIMDIndexed(points.data(),prepared.impl_->stencils.data(),
        prepared.impl_->simd_order.data(),prepared.impl_->simd_order.size(),begin,end,
        impl_->h,impl_->options.cap_m,impl_->correction,results.data());
  const auto count=simd ? distance_detail::sampleSIMD(points.data()+begin,prepared.impl_->stencils.data()+begin,
      end-begin,impl_->h,impl_->options.cap_m,impl_->correction,results.data()+begin,hessian) : 0;
  for(auto i=begin+count; i<end; ++i) results[i]=evaluateFullPrepared(points[i],i,prepared,hessian);
  return count;
}
bool DistanceBSpline::fullSimdAvailable() { return distance_detail::simdAvailable(); }
double DistanceBSpline::voxelSize() const { return impl_->h; }
double DistanceBSpline::capMeters() const { return impl_->options.cap_m; }
double DistanceBSpline::cellCoverRadiusMeters() const { return impl_->cover; }
double DistanceBSpline::interpolationCorrectionMeters() const { return impl_->correction; }
double DistanceBSpline::numericalGuardMeters() const { return impl_->guard; }
double DistanceBSpline::farFieldValueMeters() const { return impl_->options.cap_m-impl_->correction; }
std::uint64_t DistanceBSpline::generation() const { return impl_->generation; }
std::size_t DistanceBSpline::blockCount() const { return impl_->blocks.size(); }
std::size_t DistanceBSpline::coefficientCount() const { return impl_->active; }
const std::vector<Key>& DistanceBSpline::occupiedKeys() const { return impl_->occupied; }
const DistanceBSplineOptions& DistanceBSpline::options() const { return impl_->options; }
} // namespace rokae_demo
