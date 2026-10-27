#include "bspline.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace method05 {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
std::size_t side(const Box& b, int a) { return static_cast<std::size_t>(b.upper[a]-b.lower[a]); }
bool overlaps(const Box& a, const Box& b) {
  for(int d=0;d<3;++d) if(a.lower[d]>=b.upper[d] || b.lower[d]>=a.upper[d]) return false;
  return true;
}
template<class Function> void parallel(std::size_t count,unsigned workers,Function fn) {
  std::atomic<std::size_t> next{0}; std::exception_ptr error; std::mutex mutex;
  std::atomic<bool> failed{false}; std::vector<std::thread> threads;
  auto run=[&](unsigned lane) {
    try { fn(lane,next,failed,count); }
    catch(...) { failed=true;std::lock_guard<std::mutex> lock(mutex);if(!error) error=std::current_exception(); }
  };
  try { for(unsigned i=0;i<workers;++i) threads.emplace_back(run,i); }
  catch(...) { failed=true;for(auto& t:threads)t.join();throw; }
  for(auto& t:threads)t.join();
  if(error)std::rethrow_exception(error);
}
Box expand(Box b,std::int64_t halo) {
  for(int a=0;a<3;++a) { b.lower[a]-=halo;b.upper[a]+=halo; }
  cells(b);return b;
}
template<class Distance> std::size_t workspace(const Box& core,const Policy& p,unsigned workers) {
  const auto b=expand(core,p.halo);const auto length=std::max({side(b,0),side(b,1),side(b,2)});
  return cells(b)*sizeof(Distance)+workers*(length*(sizeof(Distance)+2*sizeof(std::int64_t))+256)+
      side(core,0)*sizeof(double)+(std::size_t(p.sentinel)+1)*sizeof(double);
}
std::int64_t floor_divide(std::int64_t n,std::int64_t d) { return n/d-(n<0 && n%d!=0); }
// FH lower envelopes in integer arithmetic. Source labels are unnecessary for
// this immutable scalar field. Saturation is exact because later terms >= 0.
template<class Distance> void edt(std::vector<Distance>& data,const Box& b,
                                  const Policy& p,unsigned workers) {
  std::size_t stride=1;
  for(int axis=0;axis<3;++axis) {
    const auto size=side(b,axis),width=size*stride;
    parallel(data.size()/size,workers,[&](unsigned,auto& next,auto& failed,std::size_t count) {
      std::vector<Distance> line(size);
      std::vector<std::int64_t> sites(size),begins(size);
      while(!failed) {
        const auto first=next.fetch_add(32);if(first>=count)break;
        for(auto id=first;id<std::min(count,first+32);++id) {
          const auto base=(id/stride)*width+id%stride;
          for(std::size_t x=0;x<size;++x)line[x]=data[base+x*stride];
          std::size_t used=0;
          for(std::int64_t q=0;q<static_cast<std::int64_t>(size);++q) {
            if(line[q]>=p.sentinel)continue;
            std::int64_t begin=0;
            while(used) {
              const auto prev=sites[used-1];
              begin=floor_divide(std::int64_t(line[q])+q*q-std::int64_t(line[prev])-prev*prev,2*(q-prev))+1;
              if(begin>begins[used-1])break;
              --used;
            }
            if(!used)begin=0;
            if(begin>=static_cast<std::int64_t>(size))continue;
            sites[used]=q;begins[used++]=begin;
          }
          std::size_t site=0;
          for(std::int64_t x=0;x<static_cast<std::int64_t>(size);++x) {
            std::uint64_t distance=p.sentinel;
            if(used) {
              while(site+1<used && begins[site+1]<=x)++site;
              const auto delta=x-sites[site];
              distance=std::uint64_t(line[sites[site]])+std::uint64_t(delta*delta);
            }
            data[base+std::size_t(x)*stride]=static_cast<Distance>(std::min<std::uint64_t>(distance,p.sentinel));
          }
        }
      }
    });
    stride=width;
  }
}
void write_at(int fd,const void* ptr,std::size_t bytes,std::size_t offset) {
  const auto* p=static_cast<const char*>(ptr);
  while(bytes) {
    const auto n=pwrite(fd,p,bytes,static_cast<off_t>(offset));
    if(n<0 && errno==EINTR)continue;
    if(n<=0)throw std::runtime_error("Cannot write B-spline controls");
    p+=n;bytes-=n;offset+=n;
  }
}
template<class Distance> BuildStats build_typed(const Occupancy& occupied,const Policy& p,
    const Box& controls,const std::filesystem::path& output,const BuildOptions& options) {
  const auto started=Clock::now();BuildStats stats;stats.controls=cells(controls);
  stats.distance_bytes_per_cell=sizeof(Distance);
  if(stats.controls>options.max_output_bytes/sizeof(double))throw std::length_error("Control file exceeds output budget");
  std::vector<Box> pending{controls},tiles;
  while(!pending.empty()) {
    auto b=pending.back();pending.pop_back();
    const auto bytes=workspace<Distance>(b,p,options.workers);
    if(bytes<=options.max_workspace_bytes) { tiles.push_back(b);continue; }
    int axis=0;for(int a=1;a<3;++a)if(side(b,a)>side(b,axis))axis=a;
    if(side(b,axis)<=1)throw std::length_error("EDT halo alone exceeds workspace budget");
    const auto mid=b.lower[axis]+static_cast<std::int64_t>(side(b,axis)/2);
    auto high=b;high.lower[axis]=mid;b.upper[axis]=mid;
    pending.push_back(high);pending.push_back(b);
    if(pending.size()+tiles.size()>1000000)throw std::length_error("Too many bounded EDT tiles");
  }
  std::vector<double> conversion(std::size_t(p.sentinel)+1);
  for(std::size_t i=0;i<conversion.size();++i)conversion[i]=p.control(static_cast<std::uint32_t>(i));
  const auto fd=open(output.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  if(fd<0)throw std::runtime_error("Control output already exists or cannot be created");
  try {
    if(ftruncate(fd,static_cast<off_t>(stats.controls*sizeof(double))))throw std::runtime_error("Cannot size control file");
    for(const auto& core:tiles) {
      const auto b=expand(core,p.halo);
      stats.peak_workspace_bytes=std::max(stats.peak_workspace_bytes,workspace<Distance>(core,p,options.workers));
      std::vector<Distance> distances(cells(b),static_cast<Distance>(p.sentinel));
      auto t=Clock::now();const auto painted=occupied.paint(b,distances.data(),distances.size());
      stats.occupancy_paint_seconds+=elapsed(t);stats.visited_regions+=painted.visited_regions;
      t=Clock::now();
      if(!painted.occupied_cells) ++stats.empty_tiles;
      else if(std::all_of(distances.begin(),distances.end(),[](auto d){return d==0;})) ++stats.solid_tiles;
      else {edt(distances,b,p,options.workers);stats.edt_cells+=distances.size();stats.edt_axis_cells+=3*distances.size();}
      stats.distance_transform_seconds+=elapsed(t);++stats.tiles;
      t=Clock::now();std::vector<double> row(side(core,0));
      for(auto z=core.lower[2];z<core.upper[2];++z)for(auto y=core.lower[1];y<core.upper[1];++y) {
        const auto src=std::size_t(core.lower[0]-b.lower[0])+side(b,0)*
            (std::size_t(y-b.lower[1])+side(b,1)*std::size_t(z-b.lower[2]));
        for(std::size_t x=0;x<row.size();++x)row[x]=conversion[distances[src+x]];
        const auto dst=std::size_t(core.lower[0]-controls.lower[0])+side(controls,0)*
            (std::size_t(y-controls.lower[1])+side(controls,1)*std::size_t(z-controls.lower[2]));
        write_at(fd,row.data(),row.size()*sizeof(double),dst*sizeof(double));
      }
      stats.coefficient_write_seconds+=elapsed(t);
    }
    auto sync=Clock::now();if(fsync(fd))throw std::runtime_error("Cannot sync controls");
    stats.coefficient_write_seconds+=elapsed(sync);close(fd);
  } catch(...) { close(fd);throw; }
  stats.total_seconds=elapsed(started);return stats;
}
} // namespace

std::size_t cells(const Box& b) {
  std::size_t count=1;
  for(int a=0;a<3;++a) {
    if(b.lower[a]<-(std::int64_t{1}<<30) || b.upper[a]>(std::int64_t{1}<<30) ||
       b.upper[a]<=b.lower[a] || b.upper[a]-b.lower[a]>(std::int64_t{1}<<20))
      throw std::invalid_argument("Invalid control/source integer box");
    const auto n=side(b,a);if(n>std::numeric_limits<std::size_t>::max()/count)throw std::length_error("Box overflow");
    count*=n;
  }
  return count;
}
Policy::Policy(double spacing,double range,bool signed_distance_samples):h(spacing),cap(range) {
  if(!std::isfinite(h) || h<=0 || !std::isfinite(1/h/h) || !std::isfinite(cap) || cap<=0)
    throw std::invalid_argument("Invalid B-spline spacing/cap");
  cover=std::nextafter(h*(std::sqrt(3.)/2+1e-5),INFINITY);
  guard=std::nextafter(32*1e-5*h+128*std::numeric_limits<double>::epsilon()*cap,INFINITY);
  correction=std::nextafter(h+guard,INFINITY);
  // Signed geometric samples are a distance estimate. The occupancy-cover and
  // global downward corrections belong only to the legacy unsigned lower bound.
  if(signed_distance_samples)cover=guard=correction=0;
  const long double reach=(static_cast<long double>(cap)+cover)/h;
  const long double limit=std::ceil(reach*reach)+1;
  if(correction>=cap || !std::isfinite(limit) || limit>std::numeric_limits<std::uint32_t>::max()-1)
    throw std::invalid_argument("Unsupported cap/spacing or squared distance range");
  squared_limit=static_cast<std::uint32_t>(limit);sentinel=squared_limit+1;
  halo=static_cast<std::int64_t>(std::ceil(std::sqrt(static_cast<double>(squared_limit))));
}
double Policy::control(std::uint32_t distance) const {
  return distance>squared_limit?cap:std::min(cap,std::nextafter(std::sqrt(double(distance))*h-cover,-INFINITY));
}
Box covering_controls(const Point& lo,const Point& hi,double h) {
  if(!std::isfinite(h) || h<=0)throw std::invalid_argument("Invalid control spacing");
  Box b;
  for(int a=0;a<3;++a) {
    const auto first=std::floor(lo[a]/h-.5)-1,last=std::floor(hi[a]/h-.5)+3;
    if(!std::isfinite(first) || !std::isfinite(last) || lo[a]>hi[a] ||
       first<-(double(std::int64_t{1}<<30)) || last>double(std::int64_t{1}<<30))
      throw std::invalid_argument("Invalid world query bounds");
    b.lower[a]=static_cast<std::int64_t>(first);b.upper[a]=static_cast<std::int64_t>(last);
  }
  cells(b);return b;
}
BuildStats build(const Occupancy& o,const Policy& p,const Box& b,const std::filesystem::path& path,const BuildOptions& options) {
  if(!options.workers || options.workers>8 || !options.max_workspace_bytes || !options.max_output_bytes)
    throw std::invalid_argument("Invalid build resource options");
  return p.sentinel<=std::numeric_limits<std::uint16_t>::max()?
      build_typed<std::uint16_t>(o,p,b,path,options):build_typed<std::uint32_t>(o,p,b,path,options);
}

struct Occupancy::Impl {
  struct Node { Box box; std::size_t begin,end; int left=-1,right=-1; };
  std::vector<Region> regions;std::vector<std::array<std::uint64_t,8>> masks;
  std::vector<std::size_t> order;std::vector<Node> nodes;std::uint64_t count=0;
  int tree(std::size_t begin,std::size_t end) {
    Node n{regions[order[begin]].box,begin,end};
    for(auto i=begin+1;i<end;++i)for(int a=0;a<3;++a) {
      n.box.lower[a]=std::min(n.box.lower[a],regions[order[i]].box.lower[a]);
      n.box.upper[a]=std::max(n.box.upper[a],regions[order[i]].box.upper[a]);
    }
    const int id=static_cast<int>(nodes.size());nodes.push_back(n);if(end-begin<=8)return id;
    int axis=0;for(int a=1;a<3;++a)if(side(n.box,a)>side(n.box,axis))axis=a;
    const auto mid=begin+(end-begin)/2;
    std::nth_element(order.begin()+begin,order.begin()+mid,order.begin()+end,[&](auto i,auto j) {
      return regions[i].box.lower[axis]+regions[i].box.upper[axis]<regions[j].box.lower[axis]+regions[j].box.upper[axis];
    });
    nodes[id].left=tree(begin,mid);nodes[id].right=tree(mid,end);return id;
  }
  template<class D> void visit(int id,const Box& b,D* out,PaintStats& stats) const {
    const auto& n=nodes[id];if(!overlaps(b,n.box))return;
    if(n.left>=0){visit(n.left,b,out,stats);visit(n.right,b,out,stats);return;}
    for(auto i=n.begin;i<n.end;++i) {
      const auto& r=regions[order[i]];if(!overlaps(b,r.box))continue;++stats.visited_regions;
      Box clip;for(int a=0;a<3;++a){clip.lower[a]=std::max(b.lower[a],r.box.lower[a]);clip.upper[a]=std::min(b.upper[a],r.box.upper[a]);}
      for(auto z=clip.lower[2];z<clip.upper[2];++z)for(auto y=clip.lower[1];y<clip.upper[1];++y) {
        const auto row=side(b,0)*(std::size_t(y-b.lower[1])+side(b,1)*std::size_t(z-b.lower[2]));
        if(r.mask<0) {
          std::fill(out+row+std::size_t(clip.lower[0]-b.lower[0]),out+row+std::size_t(clip.upper[0]-b.lower[0]),D{0});
          stats.occupied_cells+=side(clip,0);
        } else for(auto x=clip.lower[0];x<clip.upper[0];++x) {
          const auto bit=(std::size_t(x-r.box.lower[0])*side(r.box,1)+std::size_t(y-r.box.lower[1]))*side(r.box,2)+std::size_t(z-r.box.lower[2]);
          if(masks[r.mask][bit/64]&(std::uint64_t{1}<<(bit%64))) {out[row+std::size_t(x-b.lower[0])]=0;++stats.occupied_cells;}
        }
      }
    }
  }
};
Occupancy::Occupancy(std::vector<Region> regions,std::vector<std::array<std::uint64_t,8>> masks) {
  auto p=std::make_shared<Impl>();p->regions=std::move(regions);p->masks=std::move(masks);
  if(p->regions.size()>3000000)throw std::length_error("Too many compressed regions");
  for(const auto& r:p->regions) {
    auto n=cells(r.box);if(r.mask< -1)throw std::invalid_argument("Invalid mask index");
    if(r.mask>=0) {
      if(n>512 || std::size_t(r.mask)>=p->masks.size())throw std::invalid_argument("Invalid mixed occupancy tile");
      const auto& m=p->masks[r.mask];std::uint64_t actual=0;
      for(std::size_t bit=0;bit<512;++bit)if(m[bit/64]&(std::uint64_t{1}<<(bit%64))) {
        if(bit>=n)throw std::invalid_argument("Occupancy bit outside region");
        ++actual;
      }
      n=actual;
    }
    if(n!=r.count || !n || p->count>std::numeric_limits<std::uint64_t>::max()-n)throw std::invalid_argument("Occupancy count mismatch");
    p->count+=n;
  }
  p->order.resize(p->regions.size());std::iota(p->order.begin(),p->order.end(),0);
  if(!p->order.empty())p->tree(0,p->order.size());
  impl_=std::move(p);
}
Occupancy Occupancy::load(const std::filesystem::path& directory) {
  const auto rp=directory/"occupancy_regions.int64.bin",mp=directory/"occupancy_masks.uint64.bin";
  const auto rb=std::filesystem::file_size(rp),mb=std::filesystem::file_size(mp);
  if(rb%64 || rb/64>3000000 || mb%64 || mb/64>3000000)throw std::invalid_argument("Invalid occupancy file sizes");
  std::vector<Region> regions;regions.reserve(rb/64);std::ifstream f(rp,std::ios::binary);
  for(std::size_t i=0;i<rb/64;++i) {
    std::array<std::int64_t,8> row;if(!f.read(reinterpret_cast<char*>(row.data()),64) || row[7]<0)throw std::runtime_error("Invalid occupancy record");
    regions.push_back({{{row[0],row[1],row[2]},{row[3],row[4],row[5]}},row[6],static_cast<std::uint64_t>(row[7])});
  }
  std::vector<std::array<std::uint64_t,8>> masks(mb/64);std::ifstream mf(mp,std::ios::binary);
  if(mb && !mf.read(reinterpret_cast<char*>(masks.data()),mb))throw std::runtime_error("Cannot read occupancy masks");
  return Occupancy(std::move(regions),std::move(masks));
}
std::uint64_t Occupancy::occupied_count() const {return impl_->count;}
std::size_t Occupancy::storage_bytes() const {
  return impl_->regions.capacity()*sizeof(Region)+impl_->masks.capacity()*64+
      impl_->order.capacity()*sizeof(std::size_t)+impl_->nodes.capacity()*sizeof(Impl::Node);
}
Occupancy::PaintStats Occupancy::paint(const Box& b,std::uint16_t* out,std::size_t n) const {
  if(n!=cells(b) || !out)throw std::invalid_argument("Invalid occupancy destination");
  PaintStats s;if(!impl_->nodes.empty())impl_->visit(0,b,out,s);return s;
}
Occupancy::PaintStats Occupancy::paint(const Box& b,std::uint32_t* out,std::size_t n) const {
  if(n!=cells(b) || !out)throw std::invalid_argument("Invalid occupancy destination");
  PaintStats s;if(!impl_->nodes.empty())impl_->visit(0,b,out,s);return s;
}
} // namespace method05
