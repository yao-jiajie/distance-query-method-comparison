#pragma once
#include <rokae_demo/boundary_direct_tree.hpp>
#include <fstream>
#include <type_traits>

namespace rokae_demo::direct_checkpoint {
// Private same-build format. The Python phase record pins input, binary and
// artifact hashes. Loaded data remains UNVALIDATED and must pass every audit.
struct Archive {
  std::istream* in=nullptr;std::ostream* out=nullptr;
  std::size_t bytes=0,allocated=0;
  static constexpr std::size_t cap=256ULL*1024*1024;
  void require(bool ok,const char* why) { if(!ok)throw std::runtime_error(why); }
  void raw(void* p,std::size_t n) {
    require(n<=cap-bytes,"Construction checkpoint byte limit");bytes+=n;
    if(in) { in->read(static_cast<char*>(p),n);require(bool(*in),"Truncated construction checkpoint"); }
    else { out->write(static_cast<const char*>(p),n);require(bool(*out),"Construction checkpoint write failed"); }
  }
  template<class T> void operator()(T& value) {
    if constexpr(std::is_same_v<T,bool>) {
      unsigned char flag=value ? 1 : 0;raw(&flag,1);require(flag<=1,"Invalid checkpoint boolean");value=flag!=0;
    }
    else if constexpr(std::is_arithmetic_v<T> || std::is_enum_v<T>)raw(&value,sizeof(value));
    else fields(*this,value);
  }
  template<class... T> void record(T&... values) { ((*this)(values),...); }
  void allocation(std::size_t count,std::size_t size) {
    require(count<=10000000 && count<=(cap-allocated)/size,"Construction checkpoint allocation limit");allocated+=count*size;
  }
};
template<class T,std::size_t N> void fields(Archive& a,std::array<T,N>& value) { for(auto& item:value)a(item); }
template<class T> void fields(Archive& a,std::vector<T>& value) {
  std::size_t n=value.size();a(n);if(a.in) { a.allocation(n,sizeof(T));value.resize(n); }
  for(auto& item:value)a(item);
}
inline void fields(Archive& a,std::string& value) {
  std::size_t n=value.size();a(n);a.require(n<=65536,"Checkpoint string limit");
  if(a.in) { a.allocation(n,1);value.resize(n); }a.raw(value.data(),n);
}
template<class A,class B> void fields(Archive& a,std::pair<A,B>& value) { a.record(value.first,value.second); }
inline void fields(Archive& a,std::map<std::string,double>& value) {
  std::size_t n=value.size();a(n);a.require(n<=2048,"Checkpoint metric limit");
  if(a.in) { value.clear();for(std::size_t i=0;i<n;++i) { std::string k;double v;a.record(k,v);a.require(value.emplace(k,v).second,"Duplicate checkpoint metric"); } }
  else for(auto& item:value) { auto k=item.first;a.record(k,item.second); }
}
inline void fields(Archive& a,halfspace::Vec3& v) { a.record(v.x,v.y,v.z); }
inline void fields(Archive& a,OctreeBox& b) { a.record(b.lower,b.upper); }
inline void fields(Archive& a,BoundarySupportPlane& p) { a.record(p.axis,p.coordinate,p.outward_signs,p.patches); }
inline void fields(Archive& a,BoundaryPlaneRegistry& r) { a.record(r.coordinates,r.supports,r.patch_provenance_complete); }
inline void fields(Archive& a,halfspace::HalfspaceLeaf& p) { a.record(p.id,p.normal,p.point,p.offset,p.convex_part_ids,p.source_face_ids,p.source_type); }
inline void fields(Archive& a,halfspace::SerializedNode& n) { a.record(n.id,n.op,n.leaf_id,n.children); }
inline void fields(Archive& a,halfspace::SerializedTree& t) { a.record(t.nodes,t.root_id); }
inline void fields(Archive& a,OctreeBoundaryFace& f) { a.record(f.axis,f.sign,f.plane,f.u,f.v,f.voxel_id,f.convex_cell_id); }
inline void fields(Archive& a,OctreeBoundaryPatch& p) { a.record(p.axis,p.sign,p.plane,p.u0,p.u1,p.v0,p.v1,p.source_face_ids); }
inline void fields(Archive& a,OctreeBoundary& b) { a.record(b.voxel_faces_before,b.internal_faces_removed,b.faces,b.patches,b.extraction_ms,b.merge_ms); }
inline void fields(Archive& a,SparseVoxelOccupancy& o) {
  a.record(o.voxel_size,o.occupied_voxels,o.lower,o.upper,o.dense_extent,o.dense_bits,o.boundary_plane_signs,o.box,o.sampling_box,o.required_depth);
}
inline void fields(Archive& a,BoundaryDirectSplit& s) { a.record(s.lower,s.upper,s.support,s.cut,s.left_occupied,s.right_occupied); }
inline void fields(Archive& a,BoundaryDirectResult& r) {
  a.require(!r.tree.raw && !r.tree.simplified,"Checkpoint requires serialized compact construction");
  a.record(r.registry,r.dimensions,r.occupied,r.leaf_sources,r.tree.leaves,r.tree.leaf_references,r.serialized,r.splits,
    r.split_checks,r.allocated_nodes,r.constructed_nodes,r.expanded_nodes,r.expanded_plane_refs,r.free_terminals,r.occupied_terminals,
    r.phi_full,r.phi_folded,r.construction_interned,r.expanded_counts_saturated,r.emitted_nodes,r.emitted_edges,r.dag_edges,
    r.recursion_depth,r.expression_depth,r.registry_ms,r.canonical_ms,r.tree_ms,r.prefix_ms,r.recursion_ms,r.serialization_ms,r.core_ms);
}
inline void save(const std::filesystem::path& path,double h,SparseVoxelOccupancy& occupancy,
                 OctreeBoundary& boundary,BoundaryDirectResult& result,std::map<std::string,double>& metrics) {
  auto temporary=path;temporary+=".tmp";std::ofstream stream(temporary,std::ios::binary);
  Archive a{nullptr,&stream};std::string magic="M04_UNVALIDATED_CONSTRUCTION_V1";
  a.record(magic,h,occupancy,boundary,result,metrics);stream.close();a.require(bool(stream),"Checkpoint close failed");
  std::filesystem::rename(temporary,path);
}
inline void load(const std::filesystem::path& path,double h,SparseVoxelOccupancy& occupancy,
                 OctreeBoundary& boundary,BoundaryDirectResult& result,std::map<std::string,double>& metrics) {
  if(std::filesystem::file_size(path)>Archive::cap)throw std::runtime_error("Construction checkpoint file limit");
  std::ifstream stream(path,std::ios::binary);Archive a{&stream,nullptr};std::string magic;double saved_h=0;
  a.record(magic,saved_h);a.require(magic=="M04_UNVALIDATED_CONSTRUCTION_V1" && saved_h==h,"Incompatible construction checkpoint");
  a.record(occupancy,boundary,result,metrics);a.require(stream.peek()==std::char_traits<char>::eof(),"Trailing checkpoint bytes");
}
} // namespace rokae_demo::direct_checkpoint
