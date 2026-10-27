#include "local_tape.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <new>
#include <stdexcept>

namespace rokae_demo::halfspace {
namespace {
std::uint64_t bits(double x) {
  std::uint64_t value;std::memcpy(&value,&x,sizeof(value));return value;
}
std::uint64_t mix(std::uint64_t value) {
  value=(value^(value>>30))*UINT64_C(0xbf58476d1ce4e5b9);
  value=(value^(value>>27))*UINT64_C(0x94d049bb133111eb);
  return value^(value>>31);
}
struct Entry {std::uint64_t hash=0;int node=-1;};
}

void LocalTape::eliminate_common_subexpressions(std::size_t maximum_nodes,std::size_t scratch_bytes) {
  const auto start=std::chrono::steady_clock::now();
  cse={};cse.input_nodes=cse.output_nodes=instructions.size();
  struct Timer {CseStatistics& s;decltype(start) t;~Timer(){
    s.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
  }} timer{cse,start};
  // The table and every scratch array have fixed, precomputed capacities.
  // Abort before allocation for oversized inputs; never rewrite a live tape.
  if(instructions.empty() || instructions.size()>maximum_nodes || slots<=0 ||
     std::size_t(slots)>maximum_nodes || native || bulk_native || calls.load() || bulk_calls.load() || simd_groups.load()) {
    cse.skipped=true;return;
  }
  std::size_t buckets=1;while(buckets<2*instructions.size())buckets*=2;
  const auto estimate=buckets*sizeof(Entry)+instructions.size()*(sizeof(Instruction)+3*sizeof(int)+1)+
      children.size()*2*sizeof(int)+std::size_t(slots)*sizeof(int);
  cse.scratch_estimate_bytes=estimate;
  if(estimate>scratch_bytes) {cse.skipped=true;return;}
  cse.attempted=true;
  try {
    std::vector<Entry> table(buckets);
    std::vector<int> producer(slots,-1),logical_children;
    std::vector<Instruction> unique;
    logical_children.reserve(children.size());unique.reserve(instructions.size());
    for(const auto& source:instructions) {
      const auto begin=logical_children.size();
      for(int k=source.begin;k<source.begin+source.count;++k) {
        const auto slot=children.at(k);
        if(slot<0 || std::size_t(slot)>=producer.size() || producer[slot]<0)
          throw std::invalid_argument("CSE input is not a valid execution tape");
        logical_children.push_back(producer[slot]);
      }
      std::uint64_t hash=UINT64_C(0xcbf29ce484222325);
      auto add=[&](std::uint64_t word){hash=(hash^mix(word))*UINT64_C(0x100000001b3);};
      add(source.op);add(source.original_count);add(source.count);add(bits(source.zero_correction));
      if(!source.op)for(double value:leaves.at(source.leaf))add(bits(value));
      else for(std::size_t k=begin;k<logical_children.size();++k)add(logical_children[k]);
      hash=mix(hash);
      auto same=[&](const Instruction& other) {
        if(other.op!=source.op || other.count!=source.count || other.original_count!=source.original_count ||
           bits(other.zero_correction)!=bits(source.zero_correction))return false;
        if(!source.op)return std::memcmp(leaves.at(source.leaf).data(),leaves.at(other.leaf).data(),4*sizeof(double))==0;
        return std::equal(logical_children.begin()+begin,logical_children.end(),logical_children.begin()+other.begin);
      };
      int id=-1;
      // Bound collision work as well as storage. Hash equality is only a
      // candidate: the complete ordered key is compared before aliasing.
      for(std::size_t probe=0;probe<64;++probe) {
        auto& entry=table[(hash+probe)&(buckets-1)];
        if(entry.node<0) {
          id=int(unique.size());auto node=source;node.begin=int(begin);node.destination=id;
          unique.push_back(node);entry={hash,id};break;
        }
        if(entry.hash==hash && same(unique[entry.node])) {
          id=entry.node;logical_children.resize(begin);break;
        }
      }
      if(id<0) {cse.skipped=true;return;}
      producer.at(source.destination)=id;
    }
    if(unique.size()==instructions.size())return;
    const int root=producer.at(root_slot);
    std::vector<int> last(unique.size()),assigned(unique.size()),free,physical_children;
    std::vector<unsigned char> released(unique.size(),0);
    free.reserve(unique.size());physical_children.reserve(logical_children.size());
    for(std::size_t i=0;i<unique.size();++i) {
      last[i]=std::max(last[i],int(i));
      const auto& n=unique[i];
      for(int k=n.begin;k<n.begin+n.count;++k)last[logical_children[k]]=int(i);
    }
    last.at(root)=int(unique.size()); // output remains live even if root aliases an earlier node
    int new_slots=0;
    for(std::size_t i=0;i<unique.size();++i) {
      auto& n=unique[i];const int begin=n.begin;
      if(free.empty())n.destination=new_slots++;
      else {n.destination=free.back();free.pop_back();}
      assigned[i]=n.destination;n.begin=int(physical_children.size());
      for(int k=begin;k<begin+n.count;++k)physical_children.push_back(assigned[logical_children[k]]);
      for(int k=begin;k<begin+n.count;++k) {
        const auto child=logical_children[k];
        if(last[child]==int(i) && !released[child]) {free.push_back(assigned[child]);released[child]=1;}
      }
    }
    // Commit only after successful construction. Every retained instruction is
    // the same operation on the same ordered values, with identical constants.
    cse.output_nodes=unique.size();cse.removed_nodes=instructions.size()-unique.size();
    instructions.swap(unique);children.swap(physical_children);slots=new_slots;root_slot=assigned[root];
  } catch(const std::bad_alloc&) {
    cse.skipped=true; // original tape is intact; the ordinary evaluator remains available
  }
}
} // namespace rokae_demo::halfspace
