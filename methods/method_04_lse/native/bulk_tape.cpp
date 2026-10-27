#include "local_tape.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
#include <immintrin.h>
extern "C" __m256d _ZGVdN4v_exp(__m256d);
extern "C" __m256d _ZGVdN4v_log1p(__m256d);
#define BULK_AVX __attribute__((target("avx2")))
#endif

namespace rokae_demo::halfspace {
namespace {
struct Frame {
  const LocalTape* tape;
  double* values;
  double xyz[3*32];
  LocalTape::Buffers* counters;
  bool reuse_enabled=false;
  unsigned char reuse[8][8]{};
};
using Step=void (*)(const LocalTape::Instruction*,Frame*);

void prepare_reuse(Frame& f,unsigned width) {
  f.reuse_enabled=false;
  if(!f.tape->bulk_coordinate_reuse || f.tape->bulk_dependencies.size()!=f.tape->instructions.size() || width<=4)return;
  std::uint64_t coordinates[3][32];
  for(unsigned d=0;d<3;++d)for(unsigned i=0;i<width;++i) {
    const double value=f.xyz[d*width+i];
    if(!std::isfinite(value))return;
    std::memcpy(&coordinates[d][i],&value,sizeof(value));
  }
  const unsigned groups=width/4;
  for(unsigned mask=0;mask<8;++mask)for(unsigned g=0;g<groups;++g) {
    f.reuse[mask][g]=g;
    if(mask==7)continue;
    for(unsigned h=0;h<g;++h) {
      if(f.reuse[mask][h]!=h)continue;
      bool equal=true;
      for(unsigned d=0;d<3 && equal;++d) {
        // A zero plane coefficient still produces a SIGNED zero. Preserve
        // ignored-coordinate signs so the original leaf arithmetic is equal.
        const std::uint64_t key=(mask&(1u<<d))?UINT64_MAX:(UINT64_C(1)<<63);
        for(unsigned lane=0;lane<4;++lane)
          equal=equal && ((coordinates[d][4*g+lane]^coordinates[d][4*h+lane])&key)==0;
      }
      if(equal){f.reuse[mask][g]=h;break;}
    }
  }
  f.reuse_enabled=true;
}

#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
BULK_AVX inline __m256d weight(__m256d scaled,Frame& f) {
  const auto zero=_mm256_setzero_pd();
  auto mask=_mm256_cmp_pd(scaled,_mm256_set1_pd(750),_CMP_LE_OQ);
  if(!_mm256_movemask_pd(mask)) return zero;
  ++f.counters->exp_groups;
  const auto arg=_mm256_blendv_pd(zero,_mm256_sub_pd(zero,scaled),mask);
  return _mm256_and_pd(_ZGVdN4v_exp(arg),mask);
}
template<int Op> BULK_AVX inline __m256d finish(
    const LocalTape::Instruction& n,__m256d anchor,__m256d sum,Frame& f) {
  const auto zero=_mm256_setzero_pd(),one=_mm256_set1_pd(1);
  auto nonzero=_mm256_cmp_pd(sum,zero,_CMP_NEQ_OQ);
  auto c=_mm256_set1_pd(n.zero_correction);
  if(_mm256_movemask_pd(nonzero)) {
    const auto arg=Op==2?sum:_mm256_div_pd(
        _mm256_sub_pd(_mm256_set1_pd(n.original_count-1),sum),_mm256_add_pd(one,sum));
    ++f.counters->log_groups;
    auto value=_mm256_div_pd(_ZGVdN4v_log1p(arg),_mm256_set1_pd(f.tape->beta));
    c=_mm256_blendv_pd(c,value,nonzero);
  }
  return _mm256_add_pd(anchor,c);
}

// Groups is the number of four-double vectors sharing one decoded instruction.
// Arity=0 is a leaf, 1..3 specialize the retained arity, -1 keeps the old loop.
template<unsigned Groups,int Op,int Arity> BULK_AVX void step(
    const LocalTape::Instruction* instruction,Frame* frame) {
  auto& f=*frame;const auto& n=*instruction;
  constexpr unsigned width=Groups*4;
  const auto& t=*f.tape;
  const auto beta=_mm256_set1_pd(t.beta),zero=_mm256_setzero_pd();
  const unsigned char* reuse=nullptr;
  if(f.reuse_enabled) {
    const auto mask=t.bulk_dependencies[instruction-t.instructions.data()];
    if(mask!=7)reuse=f.reuse[mask];
  }
  unsigned reused=0;
  for(unsigned g=0;g<Groups;++g) {
    if(reuse && reuse[g]!=g) {
      auto* output=f.values+std::size_t(n.destination)*width;
      _mm256_storeu_pd(output+4*g,_mm256_loadu_pd(output+4*reuse[g]));
      ++reused;continue;
    }
    const auto load=[&](int slot) __attribute__((target("avx2"))) {
      return _mm256_loadu_pd(f.values+std::size_t(slot)*width+g*4);
    };
    __m256d result;
    if constexpr(Arity==0) {
      const auto& l=t.leaves[n.leaf];
      auto x=_mm256_loadu_pd(f.xyz+g*4),y=_mm256_loadu_pd(f.xyz+width+g*4),
           z=_mm256_loadu_pd(f.xyz+2*width+g*4);
      result=_mm256_sub_pd(_mm256_add_pd(_mm256_add_pd(
          _mm256_mul_pd(_mm256_set1_pd(l[0]),x),_mm256_mul_pd(_mm256_set1_pd(l[1]),y)),
          _mm256_mul_pd(_mm256_set1_pd(l[2]),z)),_mm256_set1_pd(l[3]));
    } else if constexpr(Arity==1) {
      // MIN uses the ORIGINAL arity's bias even when only one child survives.
      result=_mm256_add_pd(load(t.children[n.begin]),_mm256_set1_pd(n.zero_correction));
    } else if constexpr(Arity==2 || Arity==3) {
      auto a=load(t.children[n.begin]),b=load(t.children[n.begin+1]);
      auto choose_b=Op==2?_mm256_cmp_pd(b,a,_CMP_GT_OQ):_mm256_cmp_pd(b,a,_CMP_LT_OQ);
      auto anchor=_mm256_blendv_pd(a,b,choose_b);
      auto chosen=_mm256_and_pd(choose_b,_mm256_set1_pd(1));
      __m256d other0,other1;
      if constexpr(Arity==2) other0=_mm256_blendv_pd(b,a,choose_b);
      else {
        auto c=load(t.children[n.begin+2]);
        auto choose_c=Op==2?_mm256_cmp_pd(c,anchor,_CMP_GT_OQ):_mm256_cmp_pd(c,anchor,_CMP_LT_OQ);
        anchor=_mm256_blendv_pd(anchor,c,choose_c);
        chosen=_mm256_blendv_pd(chosen,_mm256_set1_pd(2),choose_c);
        // Non-anchor children remain in their original summation order.
        auto first=_mm256_cmp_pd(chosen,zero,_CMP_EQ_OQ);
        auto last=_mm256_cmp_pd(chosen,_mm256_set1_pd(2),_CMP_EQ_OQ);
        other0=_mm256_blendv_pd(a,b,first);other1=_mm256_blendv_pd(c,b,last);
      }
      auto gap=_mm256_mul_pd(beta,Op==2?_mm256_sub_pd(anchor,other0):_mm256_sub_pd(other0,anchor));
      auto sum=_mm256_add_pd(zero,weight(gap,f));
      if constexpr(Arity==3) {
        gap=_mm256_mul_pd(beta,Op==2?_mm256_sub_pd(anchor,other1):_mm256_sub_pd(other1,anchor));
        sum=_mm256_add_pd(sum,weight(gap,f));
      }
      result=finish<Op>(n,anchor,sum,f);
    } else {
      auto anchor=load(t.children[n.begin]),chosen=zero;
      for(int k=1;k<n.count;++k) {
        auto value=load(t.children[n.begin+k]);
        auto mask=Op==2?_mm256_cmp_pd(value,anchor,_CMP_GT_OQ):_mm256_cmp_pd(value,anchor,_CMP_LT_OQ);
        anchor=_mm256_blendv_pd(anchor,value,mask);
        chosen=_mm256_blendv_pd(chosen,_mm256_set1_pd(k),mask);
      }
      auto sum=zero;
      for(int k=0;k<n.count;++k) {
        auto value=load(t.children[n.begin+k]);
        auto gap=_mm256_mul_pd(beta,Op==2?_mm256_sub_pd(anchor,value):_mm256_sub_pd(value,anchor));
        auto mask=_mm256_and_pd(_mm256_cmp_pd(chosen,_mm256_set1_pd(k),_CMP_NEQ_OQ),
            _mm256_cmp_pd(gap,_mm256_set1_pd(750),_CMP_LE_OQ));
        if(_mm256_movemask_pd(mask)) {
          ++f.counters->exp_groups;
          auto arg=_mm256_blendv_pd(zero,_mm256_sub_pd(zero,gap),mask);
          sum=_mm256_add_pd(sum,_mm256_and_pd(_ZGVdN4v_exp(arg),mask));
        }
      }
      result=finish<Op>(n,anchor,sum,f);
    }
    _mm256_storeu_pd(f.values+std::size_t(n.destination)*width+g*4,result);
  }
  if(reused) {f.counters->reused_node_visits+=4*reused;f.counters->reused_edge_visits+=4*reused*n.count;}
}
template<unsigned Groups,int Op> Step arity(const LocalTape::Instruction& n,bool specialized) {
  if(specialized) switch(n.count) {
    case 1:return &step<Groups,Op,1>;
    case 2:return &step<Groups,Op,2>;
    case 3:return &step<Groups,Op,3>;
  }
  return &step<Groups,Op,-1>;
}
template<unsigned Groups> Step select(const LocalTape::Instruction& n,bool specialized) {
  if(n.op==0) return &step<Groups,0,0>;
  return n.op==2?arity<Groups,2>(n,specialized):arity<Groups,1>(n,specialized);
}
Step select(const LocalTape& t,const LocalTape::Instruction& n) {
  if(t.bulk_width==32)return select<8>(n,t.bulk_specialized);
  if(t.bulk_width==16)return select<4>(n,t.bulk_specialized);
  return select<1>(n,t.bulk_specialized);
}
#endif
} // namespace

struct LocalTape::BulkNative {
  using Function=void (*)(Frame*);
  void* memory=nullptr;std::size_t bytes=0;
  Function function=nullptr;
  std::shared_ptr<BulkBudget> budget;
  ~BulkNative() {
    if(memory) munmap(memory,bytes);
    if(budget) {
      std::lock_guard<std::mutex> lock(budget->mutex);
      budget->resident_bytes-=bytes;--budget->active;
    }
  }
};

std::shared_ptr<LocalTape::BulkNative> LocalTape::compile_bulk() const {
  std::lock_guard<std::mutex> lock(bulk_mutex);
  if(bulk_native || bulk_attempted)return bulk_native;
  if(!bulk_jit || !bulk_budget || instructions.size()>bulk_jit_max_nodes ||
      bulk_calls.load()<bulk_jit_min_points || !simd || !simd_available())return {};
  bulk_attempted=true;
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
  // SysV x86-64: r12 holds the Frame across precompiled AVX2 helper calls.
  // One emitted call per instruction; no external compiler, child process,
  // runtime opcode branch, or writable-and-executable mapping.
  const auto page_size=sysconf(_SC_PAGESIZE);
  if(page_size<=0)return {};
  const auto page=std::size_t(page_size);
  const auto needed=12+instructions.size()*25;
  const auto bytes=((needed+page-1)/page)*page;
  std::lock_guard<std::mutex> admission(bulk_budget->mutex);
  if(bulk_budget->active>=bulk_budget->maximum_active ||
      bulk_budget->resident_bytes>bulk_budget->maximum_bytes ||
      bytes>bulk_budget->maximum_bytes-bulk_budget->resident_bytes ||
      bulk_budget->seconds>=bulk_budget->maximum_seconds) {
    ++bulk_budget->skipped;return {};
  }
  const auto started=std::chrono::steady_clock::now();
  auto kernel=std::make_shared<BulkNative>();kernel->bytes=bytes;
  kernel->memory=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(kernel->memory==MAP_FAILED) {kernel->memory=nullptr;++bulk_budget->failures;return {};}
  auto cursor=static_cast<unsigned char*>(kernel->memory);
  auto emit=[&](std::initializer_list<unsigned char> v){for(auto b:v)*cursor++=b;};
  auto address=[&](std::uint64_t value){std::memcpy(cursor,&value,8);cursor+=8;};
  emit({0xf3,0x0f,0x1e,0xfa,0x41,0x54,0x49,0x89,0xfc}); // endbr64; push r12; mov r12,rdi
  for(const auto& n:instructions) {
    emit({0x48,0xbf});address(reinterpret_cast<std::uint64_t>(&n)); // movabs rdi,instruction
    emit({0x4c,0x89,0xe6}); // mov rsi,r12
    emit({0x48,0xb8});address(reinterpret_cast<std::uint64_t>(select(*this,n)));
    emit({0xff,0xd0}); // call rax (stack is 16-byte aligned)
  }
  emit({0x41,0x5c,0xc3}); // pop r12; ret
  if(mprotect(kernel->memory,bytes,PROT_READ|PROT_EXEC)) {
    ++bulk_budget->failures;return {};
  }
  kernel->function=reinterpret_cast<BulkNative::Function>(kernel->memory);
  kernel->budget=bulk_budget;
  bulk_budget->resident_bytes+=bytes;++bulk_budget->active;++bulk_budget->compiled;
  bulk_budget->peak_bytes=std::max(bulk_budget->peak_bytes,bulk_budget->resident_bytes);
  bulk_budget->peak_active=std::max(bulk_budget->peak_active,bulk_budget->active);
  bulk_budget->seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  bulk_native=kernel;return kernel;
#else
  return {};
#endif
}

void LocalTape::bulk(const Vec3* points,double* out,std::size_t count,Buffers& b) const {
  if(bulk_width!=4 && bulk_width!=16 && bulk_width!=32)
    throw std::invalid_argument("Bulk width must be 4, 16 or 32");
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
  if(simd && simd_available()) {
    bulk_calls+=count;
    const auto kernel=compile_bulk();
    b.batch.resize(std::size_t(slots)*bulk_width);
    Frame frame{this,b.batch.data(),{},&b};std::size_t i=0;
    for(;i+bulk_width<=count;i+=bulk_width) {
      for(unsigned j=0;j<bulk_width;++j) {
        frame.xyz[j]=points[i+j].x;frame.xyz[bulk_width+j]=points[i+j].y;
        frame.xyz[2*bulk_width+j]=points[i+j].z;
      }
      prepare_reuse(frame,bulk_width);
      if(kernel) {kernel->function(&frame);b.bulk_jit_points+=bulk_width;}
      else for(const auto& n:instructions)select(*this,n)(&n,&frame);
      for(unsigned j=0;j<bulk_width;++j)out[i+j]=-b.batch[std::size_t(root_slot)*bulk_width+j];
      b.bulk_points+=bulk_width;simd_groups+=bulk_width/4;
    }
    for(;i+4<=count;i+=4) {
      std::array<Vec3,4> p;std::array<double,4> v;std::copy_n(points+i,4,p.begin());four(p,v,b);
      std::copy(v.begin(),v.end(),out+i);
    }
    for(;i<count;++i)out[i]=value(points[i],b);
    return;
  }
#endif
  for(std::size_t i=0;i<count;++i)out[i]=value(points[i],b);
}
} // namespace rokae_demo::halfspace
