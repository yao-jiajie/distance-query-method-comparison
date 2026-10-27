#include "bspline.h"
#include "coarse_rounding.h"
#include <rokae_demo/distance_bspline.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <unistd.h>

using namespace method05;
using Json=nlohmann::json;
namespace {
bool same(double a,double b){return std::memcmp(&a,&b,8)==0;}
template<class F> bool rejects(F fn){try{fn();return false;}catch(const std::exception&){return true;}}
std::vector<double> read(const std::filesystem::path& p) {
  std::vector<double> v(std::filesystem::file_size(p)/8);std::ifstream f(p,std::ios::binary);f.read(reinterpret_cast<char*>(v.data()),v.size()*8);return v;
}
}
int main(int argc,char** argv) {
 const auto root=std::filesystem::temp_directory_path()/("method05-checks-"+std::to_string(getpid()));
 try {
  std::filesystem::create_directory(root);Json cases=Json::array();
  auto require=[&](bool pass,const char* name){if(!pass)throw std::runtime_error(name);cases.push_back({{"name",name},{"passed",true}});};
  bool neighbors=true,exception_flags=true;
  const std::uint64_t special_bits[]{0,0x8000000000000000ULL,1,0x8000000000000001ULL,
    0x000fffffffffffffULL,0x800fffffffffffffULL,0x0010000000000000ULL,0x8010000000000000ULL,
    0x3ff0000000000000ULL,0xbff0000000000000ULL,0x7fefffffffffffffULL,0xffefffffffffffffULL,
    0x7ff0000000000000ULL,0xfff0000000000000ULL,0x7ff8000000000042ULL,0x7ff0000000000042ULL};
  auto check_neighbor=[&](std::uint64_t bits,bool flags) {
    double x;std::memcpy(&x,&bits,8);
    for(bool up:{false,true}) {
      std::feclearexcept(FE_ALL_EXCEPT);const auto expected=std::nextafter(x,up?INFINITY:-INFINITY);const auto expected_flags=std::fetestexcept(FE_ALL_EXCEPT);
      std::feclearexcept(FE_ALL_EXCEPT);const auto actual=detail::neighbor(x,up);const auto actual_flags=std::fetestexcept(FE_ALL_EXCEPT);
      neighbors=neighbors && same(actual,expected);if(flags)exception_flags=exception_flags && actual_flags==expected_flags;
    }
  };
  for(auto bits:special_bits)check_neighbor(bits,true);
  std::uint64_t neighbor_rng=0x97a31d8;
  for(unsigned n=0;n<20000;++n){neighbor_rng=neighbor_rng*6364136223846793005ULL+1442695040888963407ULL;check_neighbor(neighbor_rng,false);}
  std::feclearexcept(FE_ALL_EXCEPT);
  require(neighbors,"inline_binary64_neighbors_match_libm_bits_including_zero_subnormal_and_nan");
  require(exception_flags,"neighbor_boundary_fallback_preserves_libm_exception_flags");
  Policy p(.002,.008);Box controls{{-9,-8,-7},{11,10,9}};
  std::vector<Region> regions{{{{-5,-4,-3},{1,2,1}},-1,144},{{{3,-2,-2},{5,0,0}},0,4},
    {{{14,0,0},{15,1,1}},-1,1},{{{20,-1,-1},{21,0,0}},-1,1}};
  std::vector<std::array<std::uint64_t,8>> masks(1);masks[0][0]=0xa5;
  Occupancy occupancy(regions,masks);BuildOptions options;options.workers=8;options.max_workspace_bytes=64*1024*1024;
  const auto one=build(occupancy,p,controls,root/"one.bin",options);auto values=read(root/"one.bin");
  std::vector<rokae_demo::VoxelIndex> keys;
  for(const auto& r:regions)for(auto x=r.box.lower[0];x<r.box.upper[0];++x)
    for(auto y=r.box.lower[1];y<r.box.upper[1];++y)for(auto z=r.box.lower[2];z<r.box.upper[2];++z) {
      const auto bit=(x-r.box.lower[0])*(r.box.upper[1]-r.box.lower[1])*(r.box.upper[2]-r.box.lower[2])+
        (y-r.box.lower[1])*(r.box.upper[2]-r.box.lower[2])+z-r.box.lower[2];
      if(r.mask<0 || (masks[r.mask][bit/64]&(std::uint64_t{1}<<(bit%64))))keys.push_back({x,y,z});
    }
  std::sort(keys.begin(),keys.end());require(keys.size()==150 && occupancy.occupied_count()==150,"mixed_mask_and_solid_source_counts");
  rokae_demo::DistanceBSplineOptions old_options;old_options.cap_m=p.cap;old_options.workers=8;
  old_options.max_dense_cells=1000000;old_options.max_control_work=20000000;
  old_options.full_build=rokae_demo::DistanceBSplineBuild::EDT;
  rokae_demo::DistanceBSpline old(p.h,old_options);old.rebuild(keys);
  require(same(old.cellCoverRadiusMeters(),p.cover) && same(old.interpolationCorrectionMeters(),p.correction) &&
      same(old.numericalGuardMeters(),p.guard),"upstream_constant_corrections_preserved_bitwise");
  bool brute=true,upstream=true;std::size_t i=0;
  for(auto z=controls.lower[2];z<controls.upper[2];++z)for(auto y=controls.lower[1];y<controls.upper[1];++y)
    for(auto x=controls.lower[0];x<controls.upper[0];++x,++i) {
      std::uint64_t best=p.sentinel;
      for(const auto& k:keys)best=std::min(best,std::uint64_t((k[0]-x)*(k[0]-x)+(k[1]-y)*(k[1]-y)+(k[2]-z)*(k[2]-z)));
      brute=brute && same(values[i],p.control(static_cast<std::uint32_t>(best)));
      upstream=upstream && same(values[i],old.controlValue({x,y,z}));
    }
  require(brute,"all_controls_match_exhaustive_integer_nearest_source");
  require(upstream,"all_controls_match_original_distance_bspline");
  auto small=options;small.max_workspace_bytes=14000;
  const auto tiled=build(occupancy,p,controls,root/"tiled.bin",small);
  require(tiled.tiles>1 && read(root/"tiled.bin")==values && tiled.peak_workspace_bytes<=small.max_workspace_bytes,
      "bounded_halo_tiles_equal_one_global_transform");
  require(one.distance_bytes_per_cell==2 && one.peak_workspace_bytes<cells(controls)*16+100000,
      "compact_squared_distances_no_source_owner_payload");
  auto tiny=options;tiny.max_workspace_bytes=1;
  require(rejects([&]{build(occupancy,p,controls,root/"too-small.bin",tiny);}) && !std::filesystem::exists(root/"too-small.bin"),
      "halo_memory_limit_rejected_before_file_creation");
  require(rejects([&]{build(occupancy,p,controls,root/"one.bin",options);}),"existing_output_is_not_overwritten");
  require(rejects([&]{Policy invalid(.002,.001);}) && rejects([&]{Policy invalid(0,.2);}),"invalid_spacing_and_cap_rejected");
  require(rejects([&]{Occupancy invalid({{{{0,0,0},{1,1,1}},-1,2}},{});}),"source_record_count_is_checked");
  auto bad=masks;bad[0][7]=1;
  require(rejects([&]{Occupancy invalid(regions,bad);}),"mask_bits_outside_partial_tile_are_rejected");
  Field field(p,controls,root/"one.bin");Field vector_field(p,controls,values);
  std::vector<Point> points;
  for(int j=0;j<135;++j)points.push_back({-.011+.0016*(j%13),-.009+.0014*(j%11),-.007+.0012*(j%9)});
  points[0]={0,0,0};points[1]={-0.,0.,-0.};points[2]={.001,-.003,.005};points[3]={.017,.015,.013};
  bool scalar=true,gradients=true,fd=true,mapped=true;
  for(const auto& point:points) {
    const auto actual=field.sample(point);const auto expected=old.evaluate(Eigen::Vector3d(point[0],point[1],point[2]));
    scalar=scalar && same(actual.value,expected.value_m);mapped=mapped && same(actual.value,vector_field.value(point));
    for(int a=0;a<3;++a) {
      gradients=gradients && std::abs(actual.gradient[a]-expected.gradient[a])<1e-13;
      auto lo=point,hi=point;lo[a]-=1e-7;hi[a]+=1e-7;
      fd=fd && std::abs((field.value(hi)-field.value(lo))/2e-7-actual.gradient[a])<1e-6;
    }
  }
  require(scalar,"point_values_match_upstream_including_faces_negative_coordinates_and_cap");
  require(gradients,"raw_spatial_gradients_match_upstream");
  require(fd,"analytic_gradients_match_finite_differences");
  require(mapped,"read_only_mapping_and_owned_control_values_match");
  QueryCache cache;std::vector<double> batch;field.values(points,batch,cache,true);bool simd=true;
  for(std::size_t j=0;j<points.size();++j)simd=simd && same(batch[j],field.value(points[j]));
  require(simd && (!Field::simd_available() || cache.statistics.simd_points==132),"value_only_simd_and_scalar_remainder_match");
  const auto refreshed=cache.statistics.refreshed_stencils;field.values(points,batch,cache,true);
  require(cache.statistics.refreshed_stencils==refreshed && cache.statistics.reused_stencils==points.size(),"same_cell_support_reused_without_field_copy");
  auto moved=points;moved[4][0]+=.003;field.values(moved,batch,cache,false);
  require(cache.statistics.refreshed_stencils>refreshed && same(batch[4],field.value(moved[4])),"cell_crossing_refreshes_changed_stencil");
  require(rejects([&]{field.prepared_sample(points[4],4,cache);}),"mismatched_prepared_point_is_rejected");
  moved[0][0]=std::numeric_limits<double>::quiet_NaN();
  require(rejects([&]{field.values(moved,batch,cache);}) && !cache.valid,"nonfinite_preparation_invalidates_partial_cache");
  field.values(points,batch,cache);require(cache.valid,"cache_recovers_after_rejected_input");
  require(rejects([&]{vector_field.prepared_sample(points[0],0,cache);}),"foreign_field_cannot_use_prepared_cache");
  require(rejects([&]{field.value({1,0,0});}),"outside_published_controls_is_not_treated_as_cap");
  const auto cap=field.sample(points[3]);require(same(cap.value,p.cap-p.correction) && cap.gradient==Point{},"proved_cap_support_returns_constant_and_zero_gradient");
  std::vector<Point> centers;std::vector<double> radii;std::vector<std::int64_t> ids;
  for(int j=0;j<1037;++j){centers.push_back(points[j%points.size()]);radii.push_back(.0001*(j%5));ids.push_back(2000-j);}
  QueryCache insufficient;insufficient.max_control_slots=65536;
  require(rejects([&]{minimum(field,centers,radii,ids,insufficient);}),"legacy_65536_slot_limit_rejects_1037_spheres");
  QueryCache enough;const auto hit=minimum(field,centers,radii,ids,enough);
  double best=INFINITY;std::size_t winner=0;
  for(std::size_t j=0;j<centers.size();++j) {
    const auto raw=old.evaluate(Eigen::Vector3d(centers[j][0],centers[j][1],centers[j][2])).value_m-radii[j];
    if(raw<best || (raw==best && ids[j]<ids[winner])){best=raw;winner=j;}
  }
  const auto reference=field.sample(centers[winner]);
  require(hit.index==winner && same(hit.clearance,best) && hit.sphere_id==ids[winner] && hit.gradient==reference.gradient,
      "global_minimum_radius_and_lowest_id_ties_match_exhaustive_upstream");
  require(enough.statistics.gradient_queries==1,"only_active_sphere_gradient_is_evaluated");
  PrunedCache missing;
  require(rejects([&]{minimum_pruned(field,centers,radii,ids,missing);}),"pruning_requires_this_fields_complete_coefficient_scan");
  require(rejects([&]{minimum_pruned_fast(field,centers,radii,ids,missing);}),"fast_coarse_also_requires_actual_coefficient_scan");
  const auto& certificate=field.prepare_query_bounds(8);bool differences=true;
  const auto nx=std::size_t(controls.upper[0]-controls.lower[0]),ny=std::size_t(controls.upper[1]-controls.lower[1]);
  for(std::size_t index=0;index<values.size();++index) {
    const auto x=index%nx,y=index/nx%ny,z=index/(nx*ny);
    if(x+1<nx)differences=differences && certificate.adjacent_difference[0]>=std::abs((long double)values[index+1]-values[index]);
    if(y+1<ny)differences=differences && certificate.adjacent_difference[1]>=std::abs((long double)values[index+nx]-values[index]);
    if(z+1<std::size_t(controls.upper[2]-controls.lower[2]))differences=differences && certificate.adjacent_difference[2]>=std::abs((long double)values[index+nx*ny]-values[index]);
  }
  require(differences && certificate.controls_scanned==values.size(),"actual_neighbor_differences_enclosed_by_outward_scan");
  auto matches=[](const Minimum& a,const Minimum& b) {
    bool result=same(a.clearance,b.clearance) && same(a.field_value,b.field_value) && a.index==b.index && a.sphere_id==b.sphere_id && a.active_support_all_cap==b.active_support_all_cap;
    for(int axis=0;axis<3;++axis)result=result && same(a.gradient[axis],b.gradient[axis]);
    return result;
  };
  Field restored(p,controls,values);restored.restore_verified_bounds(certificate);PrunedCache restored_cache;
  require(matches(hit,minimum_pruned_fast(restored,centers,radii,ids,restored_cache)) &&
      restored.query_bounds().preparation_seconds==0,"verified_cached_bounds_restore_original_values_without_new_scan");
  const auto before_prefault=restored.value(points[0]);
  require(restored.prefault_controls()>=0 && same(before_prefault,restored.value(points[0])),"cached_field_page_prefault_preserves_coefficients_and_values");
  require(rejects([&]{restored.restore_verified_bounds(certificate);}),"prepared_bounds_cannot_be_silently_replaced");
  bool invalid_certificates=true;
  for(unsigned test=0;test<7;++test) {
    auto b=certificate;
    switch(test) {
      case 0:b.controls_scanned=0;break;
      case 1:b.adjacent_difference[0]=-1;break;
      case 2:b.adjacent_difference[1]=NAN;break;
      case 3:b.support_deviation=0;break;
      case 4:b.arithmetic_guard=0;break;
      case 5:b.coefficient_max=p.cap+1;break;
      default:b.coefficient_min=b.coefficient_max+1;break;
    }
    Field other(p,controls,values);
    invalid_certificates=invalid_certificates && rejects([&]{other.restore_verified_bounds(b);});
    other.prepare_query_bounds(8);
    invalid_certificates=invalid_certificates && same(other.value(points[0]),field.value(points[0]));
  }
  require(invalid_certificates,"invalid_cached_bounds_reject_then_fresh_scan_recovers");
  PrunedCache accelerated;require(matches(hit,minimum_pruned(field,centers,radii,ids,accelerated)),
      "pruned_global_value_id_and_gradient_match_original_bitwise");
  require(accelerated.statistics.gradient_queries==1 && accelerated.statistics.coarse_coefficient_reads==centers.size() &&
      accelerated.statistics.evaluated_spheres+accelerated.statistics.pruned_spheres==centers.size(),"all_spheres_bounded_only_winner_differentiated");
  PrunedCache scalar_coarse,simd_coarse;
  require(matches(hit,minimum_pruned_fast(field,centers,radii,ids,scalar_coarse,false)) &&
      matches(hit,minimum_pruned_fast(field,centers,radii,ids,simd_coarse,true)),"precomputed_scalar_and_simd_coarse_match_original_minimum_bitwise");
  bool same_lower=true;for(std::size_t k=0;k<centers.size();++k)
    same_lower=same_lower && same(scalar_coarse.lower[k],simd_coarse.lower[k]) && simd_coarse.lower[k]<=accelerated.lower[k];
  require(same_lower,"four_lane_and_scalar_bounds_match_bits_and_enclose_old_protected_bounds");
  PrunedCache eager_selection;
  require(matches(hit,minimum_pruned_fast(field,centers,radii,ids,eager_selection,true,true,false)) &&
      eager_selection.lower==simd_coarse.lower && eager_selection.candidates==simd_coarse.candidates &&
      eager_selection.keys.size()==centers.size() && simd_coarse.keys.empty(),
      "lazy_support_keys_and_vector_selection_match_eager_lower_and_candidate_order");
  require(simd_coarse.statistics.coarse_support_keys==0 &&
      simd_coarse.statistics.candidate_key_recomputations==simd_coarse.statistics.evaluated_spheres &&
      eager_selection.statistics.coarse_support_keys==centers.size() && eager_selection.statistics.candidate_key_recomputations==0,
      "only_full_candidates_recompute_keys_while_eager_reference_retains_every_key");
  const auto candidate_points=centers.size()-centers.size()%4;
  require(!Field::simd_available() || simd_coarse.statistics.candidate_simd_scanned_points==candidate_points,
      "candidate_mask_counters_match_full_blocks_only");
  PrunedCache no_vectors;
  require(matches(hit,minimum_pruned_fast(field,centers,radii,ids,no_vectors,false,false,true)) &&
      no_vectors.keys.empty() &&
      no_vectors.statistics.candidate_simd_scanned_points==0 && no_vectors.candidates==eager_selection.candidates,
      "compact_selection_scalar_fallback_keeps_candidate_order_without_key_array");
  PrunedCache switched_selection;
  bool switched=matches(hit,minimum_pruned_fast(field,centers,radii,ids,switched_selection));
  switched=switched && matches(hit,minimum_pruned_fast(field,centers,radii,ids,switched_selection,true,true,false)) &&
      switched_selection.keys.size()==centers.size();
  switched=switched && matches(hit,minimum_pruned_fast(field,centers,radii,ids,switched_selection)) && switched_selection.keys.empty();
  require(switched,"same_workspace_can_switch_lazy_eager_lazy_without_stale_keys");
  const auto prepared=simd_coarse.statistics.offset_preparations;
  minimum_pruned_fast(field,centers,radii,ids,simd_coarse);
  require(simd_coarse.statistics.offset_preparations==prepared,"unchanged_field_and_radii_reuse_precomputed_offsets");
  auto changed_radii=radii;changed_radii[0]+=.001;
  require(matches(minimum(field,centers,changed_radii,ids,enough),minimum_pruned_fast(field,centers,changed_radii,ids,simd_coarse)) &&
      simd_coarse.statistics.offset_preparations==prepared+1,"in_place_radius_change_rebuilds_protected_offsets");
  changed_radii[0]+=.002;
  require(matches(minimum(field,centers,changed_radii,ids,enough),minimum_pruned_fast(field,centers,changed_radii,ids,simd_coarse)) &&
      simd_coarse.statistics.offset_preparations==prepared+2,"same_radius_vector_address_cannot_reuse_stale_offsets");
  Policy ramp_policy(.002,.2);Box ramp_box{{-32,-4,-4},{32,4,4}};std::vector<double> ramp_values(cells(ramp_box));
  for(std::size_t k=0;k<ramp_values.size();++k)ramp_values[k]=.002*(int(k%64)-32);
  Field ramp(ramp_policy,ramp_box,ramp_values);ramp.prepare_query_bounds(8);
  std::vector<Point> varying(1037);std::vector<double> varying_radii(1037);std::vector<std::int64_t> varying_ids(1037);
  for(std::size_t k=0;k<varying.size();++k){varying[k]={-.059+.117*k/(varying.size()-1),0,0};varying_radii[k]=.0001*(k%5);varying_ids[k]=2000-k;}
  QueryCache ramp_reference;PrunedCache ramp_fast;
  require(matches(minimum(ramp,varying,varying_radii,varying_ids,ramp_reference),minimum_pruned(ramp,varying,varying_radii,varying_ids,ramp_fast)) &&
      ramp_fast.statistics.evaluated_spheres<100 && (!Field::simd_available() || ramp_fast.statistics.simd_points>0),
      "packed_candidate_simd_reduces_supports_and_preserves_bits");
  bool random_ok=true,lower_ok=true,fast_random_ok=true,fast_lower_ok=true,selection_random_ok=true;
  PrunedCache scalar_random,simd_random,eager_random;std::uint64_t rng=0x5a19d43;
  auto unit=[&](){rng=rng*6364136223846793005ULL+1442695040888963407ULL;return double(rng>>11)*0x1p-53;};
  for(unsigned trial=0;trial<24;++trial) {
    for(std::size_t k=0;k<varying.size();++k){varying[k]={-.059+.117*unit(),-.003+.006*unit(),-.003+.006*unit()};varying_radii[k]=.025*unit();}
    // Include identical points with reversed IDs, duplicate IDs and large radius differences.
    varying[0]=varying[1];varying_radii[0]=varying_radii[1];varying_ids[0]=varying_ids[1];
    const auto ref=minimum(ramp,varying,varying_radii,varying_ids,ramp_reference);
    random_ok=random_ok && matches(ref,minimum_pruned(ramp,varying,varying_radii,varying_ids,ramp_fast,trial%2==0));
    fast_random_ok=fast_random_ok && matches(ref,minimum_pruned_fast(ramp,varying,varying_radii,varying_ids,scalar_random,false,trial%2==0)) &&
        matches(ref,minimum_pruned_fast(ramp,varying,varying_radii,varying_ids,simd_random,true,trial%2==0));
    selection_random_ok=selection_random_ok && matches(ref,minimum_pruned_fast(ramp,varying,varying_radii,varying_ids,eager_random,true,trial%2==0,false)) &&
        eager_random.lower==simd_random.lower && eager_random.candidates==simd_random.candidates && simd_random.keys.empty();
    for(std::size_t k=0;k<varying.size();++k)lower_ok=lower_ok && ramp_fast.lower[k]<=ramp_reference.values[k]-varying_radii[k];
    for(std::size_t k=0;k<varying.size();++k)fast_lower_ok=fast_lower_ok && same(scalar_random.lower[k],simd_random.lower[k]) &&
        simd_random.lower[k]<=ramp_fast.lower[k];
  }
  require(random_ok,"arbitrary_state_jumps_radii_ties_and_scalar_tail_match_exhaustive_bitwise");
  require(lower_ok,"every_random_sphere_lower_bound_encloses_original_computed_value");
  require(fast_random_ok,"fast_coarse_arbitrary_jumps_changed_radii_and_candidate_simd_match_bits");
  require(fast_lower_ok,"merged_rounding_envelope_dominates_all_random_old_lower_bounds");
  require(selection_random_ok,"random_state_jumps_and_radius_changes_preserve_seed_exclusion_and_candidate_order");
  auto rough_values=ramp_values;for(auto& c:rough_values)c=-.2+.4*unit();
  Field rough(ramp_policy,ramp_box,std::move(rough_values));const auto& rough_bound=rough.prepare_query_bounds(8);
  QueryCache rough_ref;PrunedCache rough_fast;
  require(rough_bound.adjacent_difference[0]>ramp_policy.h && matches(minimum(rough,varying,varying_radii,varying_ids,rough_ref),
      minimum_pruned(rough,varying,varying_radii,varying_ids,rough_fast)),"rough_controls_use_measured_bound_instead_of_assuming_unit_lipschitz");
  require(matches(minimum(rough,varying,varying_radii,varying_ids,rough_ref),minimum_pruned_fast(rough,varying,varying_radii,varying_ids,simd_random)),
      "fast_offsets_preserve_arbitrary_rough_control_field_not_only_unit_lipschitz_fields");
  std::vector<Point> ties(17,{0,0,0});std::vector<double> tie_radii(17,.001);std::vector<std::int64_t> tie_ids(17,8);tie_ids[16]=1;
  require(matches(minimum(ramp,ties,tie_radii,tie_ids,ramp_reference),minimum_pruned(ramp,ties,tie_radii,tie_ids,ramp_fast)) &&
      minimum_pruned(ramp,ties,tie_radii,tie_ids,ramp_fast).index==16,"strict_pruning_keeps_equal_values_and_lowest_id");
  require(matches(minimum(ramp,ties,tie_radii,tie_ids,ramp_reference),minimum_pruned_fast(ramp,ties,tie_radii,tie_ids,simd_random)),
      "fast_coarse_retains_equal_and_duplicate_id_candidates");
  std::vector<Point> boundary_points{{0,0,0},{-0.,-0.,-0.}};
  for(int k=-28;k<=28;++k)for(double phase:{.5,1.}) {
    const auto x=(k+phase)*ramp_policy.h;
    boundary_points.push_back({x,0,0});boundary_points.push_back({std::nextafter(x,-INFINITY),0,0});
    boundary_points.push_back({std::nextafter(x,INFINITY),0,0});
  }
  bool boundaries=true;PrunedCache boundary_scalar,boundary_simd;
  for(std::size_t n:{std::size_t(1),2UL,3UL,4UL,5UL,17UL,boundary_points.size()}) {
    std::vector<Point> q(boundary_points.begin(),boundary_points.begin()+n);std::vector<double> rs(n,0);std::vector<std::int64_t> is(n);
    for(std::size_t k=0;k<n;++k)is[k]=n-k;
    const auto ref=minimum(ramp,q,rs,is,ramp_reference);
    boundaries=boundaries && matches(ref,minimum_pruned_fast(ramp,q,rs,is,boundary_scalar,false)) &&
        matches(ref,minimum_pruned_fast(ramp,q,rs,is,boundary_simd,true));
    for(std::size_t k=0;k<n;++k)boundaries=boundaries && same(boundary_scalar.lower[k],boundary_simd.lower[k]);
  }
  require(boundaries,"fp64_coarse_preserves_negative_half_cell_boundaries_zero_and_all_tail_sizes");
  bool invalid_lanes=true;
  for(std::size_t lane=0;lane<9;++lane) {
    std::vector<Point> q(9,{0,0,0});std::vector<double> rs(9,0);std::vector<std::int64_t> is(9,1);
    q[lane][0]=10;invalid_lanes=invalid_lanes && rejects([&]{minimum_pruned_fast(ramp,q,rs,is,simd_random);});
    q[lane][0]=NAN;invalid_lanes=invalid_lanes && rejects([&]{minimum_pruned_fast(ramp,q,rs,is,simd_random);});
    q[lane][0]=INFINITY;invalid_lanes=invalid_lanes && rejects([&]{minimum_pruned_fast(ramp,q,rs,is,simd_random);});
  }
  require(invalid_lanes,"every_simd_lane_and_scalar_tail_reject_domain_and_nonfinite_input_before_loads");
  auto bad_radii=tie_radii;bad_radii[4]=NAN;
  require(rejects([&]{minimum_pruned_fast(ramp,ties,bad_radii,tie_ids,simd_random);}),"cached_offsets_cannot_hide_nonfinite_radius_mutation");
  std::vector<double> huge_radii(ties.size(),std::numeric_limits<double>::max());
  require(matches(minimum(ramp,ties,huge_radii,tie_ids,ramp_reference),minimum_pruned_fast(ramp,ties,huge_radii,tie_ids,simd_random)) &&
      simd_random.statistics.coarse_reference_fallbacks>=ties.size(),"offset_overflow_falls_back_to_original_protected_filter");
  require(matches(minimum(ramp,ties,huge_radii,tie_ids,ramp_reference),minimum_pruned_fast(ramp,ties,huge_radii,tie_ids,eager_random,true,true,false)) &&
      std::isinf(simd_random.lower.front()) && simd_random.lower.front()<0 && eager_random.candidates==simd_random.candidates,
      "negative_infinite_lower_bound_ties_keep_scalar_reference_seed_and_candidates");
  bool compact_ties=true;
  for(std::size_t n=1;n<=19;++n) {
    std::vector<Point> q(n,{0,0,0});std::vector<double> rs(n,.001);std::vector<std::int64_t> is(n,INT64_MAX);
    is.back()=INT64_MIN;if(n>4)is[3]=INT64_MIN;
    const auto expected=minimum(ramp,q,rs,is,ramp_reference);
    compact_ties=compact_ties && matches(expected,minimum_pruned_fast(ramp,q,rs,is,simd_random)) &&
        matches(expected,minimum_pruned_fast(ramp,q,rs,is,eager_random,true,true,false)) &&
        simd_random.candidates==eager_random.candidates;
  }
  require(compact_ties,"all_tail_sizes_equal_lower_bounds_and_extreme_duplicate_ids_keep_earliest_index");
  const auto changed_field_preparations=scalar_coarse.statistics.offset_preparations;
  require(matches(minimum(ramp,ties,tie_radii,tie_ids,ramp_reference),minimum_pruned_fast(ramp,ties,tie_radii,tie_ids,scalar_coarse)) &&
      scalar_coarse.statistics.offset_preparations==changed_field_preparations+1,"offset_cache_rebuilds_for_new_field_identity_and_array_shape");
  varying.back()={10,0,0};
  require(rejects([&]{minimum_pruned(ramp,varying,varying_radii,varying_ids,ramp_fast);}),"out_of_domain_sphere_cannot_be_hidden_by_pruning");
  varying.back()[0]=NAN;
  require(rejects([&]{minimum_pruned(ramp,varying,varying_radii,varying_ids,ramp_fast);}),"nonfinite_sphere_cannot_be_hidden_by_pruning");
  auto invalid_controls=ramp_values;invalid_controls.back()=NAN;Field corrupt(ramp_policy,ramp_box,std::move(invalid_controls));
  require(rejects([&]{corrupt.prepare_query_bounds(8);}),"certificate_scan_rejects_corruption_even_outside_query_supports");
  require(rejects([&]{minimum_pruned(vector_field,centers,radii,ids,accelerated);}),"prepared_bound_cannot_be_reused_for_another_field");
  vector_field.prepare_query_bounds(8);
  require(matches(hit,minimum_pruned(vector_field,centers,radii,ids,accelerated)),"private_query_workspace_can_switch_between_certified_fields");
  std::fesetround(FE_UPWARD);const bool rounding_rejected=rejects([&]{minimum_pruned(ramp,ties,tie_radii,tie_ids,ramp_fast);}) &&
      rejects([&]{minimum_pruned_fast(ramp,ties,tie_radii,tie_ids,simd_random);});std::fesetround(FE_TONEAREST);
  require(rounding_rejected,"changed_rounding_mode_cannot_invalidate_pruning_guard_silently");
  std::atomic<bool> concurrent{true};std::vector<std::thread> threads;
  for(int lane=0;lane<8;++lane)threads.emplace_back([&]{try{PrunedCache own;const auto h=minimum_pruned(field,centers,radii,ids,own);
    if(!same(h.clearance,hit.clearance) || h.gradient!=hit.gradient)concurrent=false;}catch(...){concurrent=false;}});
  for(auto& t:threads)t.join();
  require(concurrent,"eight_workers_share_one_immutable_field_with_private_stencils");
  concurrent=true;threads.clear();
  for(int lane=0;lane<8;++lane)threads.emplace_back([&]{try{PrunedCache own;
    if(!matches(hit,minimum_pruned_fast(field,centers,radii,ids,own)))concurrent=false;}catch(...){concurrent=false;}});
  for(auto& t:threads)t.join();
  require(concurrent,"eight_workers_share_field_with_private_fast_coarse_offsets");
  Occupancy empty({},{});const auto empty_stats=build(empty,p,controls,root/"empty.bin",options);
  require(empty_stats.empty_tiles==1 && empty_stats.edt_cells==0,"empty_halo_proof_skips_edt");
  Field empty_field(p,controls,root/"empty.bin");require(same(empty_field.value(points[0]),p.cap-p.correction),"empty_scene_has_original_far_value");
  empty_field.prepare_query_bounds(8);PrunedCache cap_fast;QueryCache cap_ref;
  require(matches(minimum(empty_field,centers,radii,ids,cap_ref),minimum_pruned(empty_field,centers,radii,ids,cap_fast)),
      "pruned_all_cap_value_zero_gradient_radius_ties_match_bitwise");
  require(matches(minimum(empty_field,centers,radii,ids,cap_ref),minimum_pruned_fast(empty_field,centers,radii,ids,cap_fast)),
      "fast_coarse_preserves_far_cap_zero_gradient_and_unknown_support_flag");
  const auto halo=p.halo;Box full_box{{controls.lower[0]-halo,controls.lower[1]-halo,controls.lower[2]-halo},
      {controls.upper[0]+halo,controls.upper[1]+halo,controls.upper[2]+halo}};
  Occupancy solid({{full_box,-1,cells(full_box)}},{});const auto solid_stats=build(solid,p,controls,root/"solid.bin",options);
  Field solid_field(p,controls,root/"solid.bin");
  require(solid_stats.solid_tiles==1 && solid_stats.edt_cells==0 &&
      std::abs(solid_field.value(points[0])-(p.control(0)-p.correction))<1e-15,
      "solid_halo_skips_edt_and_preserves_constant_controls");
  const auto solid_sample=solid_field.sample(points[0]);
  require(std::all_of(solid_sample.gradient.begin(),solid_sample.gradient.end(),[](double g){return std::abs(g)<1e-12;}),
      "homogeneous_occupied_interior_gradient_matches_zero_with_roundoff");
  Policy wide(.002,.52);require(wide.sentinel>65535 && rejects([&]{build(empty,wide,{{0,0,0},{1,1,1}},root/"wide.bin",tiny);}),
      "uint32_range_is_selected_and_workspace_guard_applies");
  // A signed-distance sample field must reproduce a plane on both sides of
  // its surface, with no occupancy-cover offset or interior constant plateau.
  Policy signed_policy(.002,.2,true);Box signed_box{{-8,-8,-8},{9,9,9}};
  std::vector<double> signed_controls(cells(signed_box));std::size_t si=0;
  for(auto z=signed_box.lower[2];z<signed_box.upper[2];++z)
    for(auto y=signed_box.lower[1];y<signed_box.upper[1];++y)
      for(auto x=signed_box.lower[0];x<signed_box.upper[0];++x)
        signed_controls[si++]=(double(x)+.5)*signed_policy.h-.003;
  Field signed_field(signed_policy,signed_box,std::move(signed_controls));
  bool signed_plane=signed_policy.cover==0 && signed_policy.correction==0;
  for(const auto& point:std::vector<Point>{{-.006,.001,.003},{-.001,.002,-.003},{.005,-.002,.001}}) {
    const auto sample=signed_field.sample(point);
    signed_plane=signed_plane && std::abs(sample.value-(point[0]-.003))<1e-14 &&
      std::abs(sample.gradient[0]-1)<1e-12 && std::abs(sample.gradient[1])<1e-12 && std::abs(sample.gradient[2])<1e-12;
  }
  require(signed_plane,"signed_distance_controls_reproduce_signed_plane_and_gradient_without_occupancy_offsets");
  signed_field.prepare_query_bounds(8);QueryCache signed_reference;PrunedCache signed_pruned;
  const std::vector<Point> signed_points{{-.006,.001,.003},{-.001,.002,-.003},{.005,-.002,.001}};
  const std::vector<double> signed_radii{.001,.012,.007};const std::vector<std::int64_t> signed_ids{12,3,8};
  const auto signed_hit=minimum(signed_field,signed_points,signed_radii,signed_ids,signed_reference);
  require(matches(signed_hit,minimum_pruned_fast(signed_field,signed_points,signed_radii,signed_ids,signed_pruned)),
      "signed_distance_negative_values_keep_pruned_minimum_and_active_gradient_equal_to_exhaustive");
  Json report={{"passed",true},{"cases",cases},{"scope","Software formulas, signed controls, occupancy, resource bounds and concurrent queries only; no FCL error acceptance"}};
  if(argc>1){std::ofstream out(argv[1]);out<<report.dump(2)<<'\n';}
  std::cout<<report.dump(2)<<std::endl;std::filesystem::remove_all(root);return 0;
 }catch(const std::exception& e){std::cerr<<"Method05 software check failed: "<<e.what()<<"; fixtures in "<<root<<'\n';return 1;}
}
