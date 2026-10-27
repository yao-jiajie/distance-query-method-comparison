#include "sampled_field.h"
#include "accelerated_query.h"
#include "tail_bound_arithmetic.h"
#include <atomic>
#include <thread>
#include <unistd.h>
#include <cmath>
#include <sstream>
#include <cstring>
namespace method04 {
Json sampled_analytic_tests() {
  const auto root=std::filesystem::temp_directory_path()/("lse-sampled-"+std::to_string(getpid()));
  std::filesystem::create_directories(root/"source");
  const auto source=root/"source", dest=root/"sampled";
  write_json(source/"program.json",{{"leaves",Json::array({{{"id",0},{"normal",{-1,0,0}},{"offset",0}}})},
    {"nodes",Json::array({{{"id",0},{"op",0},{"leaf_id",0},{"children",Json::array()}}})},{"root_id",0}});
  write_json(source/"field.json",{{"complete",true},{"strict_sign_certified",true},
    {"program_file","program.json"},{"beta_per_m",100000},{"lse_error_m",.002}});
  Json q={{"field_directory",source.string()},{"sample_directory",dest.string()},{"threads",8},
    {"sample_dims_xyz",{5,5,5}},{"sample_tile_xyz",{2,2,2}},{"sample_origin_m",{0,0,0}},
    {"resolution_m",.002},{"sample_max_bytes",500},{"query_regional_pruning",false},
    {"sampling_scope","software_fixture"},{"whole_dataset_field",false}};
  Json cases=Json::array();
  auto require=[&](bool pass,const char* name) {
    if(!pass) throw std::runtime_error(std::string("Sampled LSE regression: ")+name);
    cases.push_back({{"name",name},{"passed",true}});
  };
  {
    auto same=[](double a,double b){return std::memcmp(&a,&b,sizeof(double))==0;};
    using H::query_detail::TailBoundArithmetic;
    std::uint64_t state=0xa93f12b68c74d501ULL;
    auto random=[&] {state^=state<<13;state^=state>>7;state^=state<<17;return state;};
    bool weights=true,errors=true;
    for(double beta:{std::numeric_limits<double>::denorm_min(),1e-300,.001,1.,3.,1000.,
                     30113.337386596966,1e300,std::numeric_limits<double>::max()}) {
      TailBoundArithmetic old(beta,false),fast(beta,true);
      for(unsigned i=0;i<12000;++i) {
        double scaled=(random()%16000000)*.0001;
        if(i<8) scaled=750.+(int(i)-4)*std::numeric_limits<double>::epsilon()*750.;
        weights=weights && same(old.weight(scaled),fast.weight(scaled));
        auto bits=random()&0x7fefffffffffffffULL;double mass;std::memcpy(&mass,&bits,8);
        if(i<8) mass=std::nextafter(0x1p-54,i&1?0.:1.)*(i<4?1.:.5);
        if(i>=8 && i<64) mass=std::numeric_limits<double>::denorm_min()*(i-8);
        errors=errors && same(old.error(mass),fast.error(mass));
      }
    }
    require(weights,"tail_exp_shortcut_matches_libm_including_underflow_boundary");
    require(errors,"tail_log1p_and_zero_quotient_match_libm_across_binary64_ranges");
    TailBoundArithmetic old(30113.337386596966,false),fast(30113.337386596966,true);
    const auto weight=fast.weight(800.);
    const auto error=fast.error(H::query_detail::outward(weight,true));
    require(same(weight,old.weight(800.)) && same(error,old.error(H::query_detail::outward(weight,true))) &&
        fast.exp_underflow_shortcuts==1 && fast.log1p_identity_shortcuts==1 &&
        fast.zero_quotient_shortcuts==1 && fast.exp_calls==0 && fast.log1p_calls==0,
        "tail_shortcuts_record_omitted_libm_and_subnormal_division");
    bool fallback=true;
    const int previous_round=std::fegetround();
    for(int rounding:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
      if(std::fesetround(rounding))continue;
      TailBoundArithmetic reference(30113.,false),guarded(30113.,true);
      fallback=fallback && same(reference.weight(800.),guarded.weight(800.)) &&
          same(reference.error(1e-320),guarded.error(1e-320)) &&
          guarded.exp_underflow_shortcuts==0 && guarded.log1p_identity_shortcuts==0;
    }
    std::fesetround(previous_round);
#if defined(__SSE2__)
    const auto previous_csr=_mm_getcsr();_mm_setcsr(previous_csr|0x8040);
    TailBoundArithmetic reference(30113.,false),guarded(30113.,true);
    fallback=fallback && same(reference.weight(800.),guarded.weight(800.)) &&
        same(reference.error(1e-320),guarded.error(1e-320)) &&
        guarded.exp_underflow_shortcuts==0 && guarded.log1p_identity_shortcuts==0;
    _mm_setcsr(previous_csr);
#endif
    require(fallback,"tail_shortcuts_fall_back_for_rounding_modes_and_ftz_daz");
  }
  {
    const auto fixture=root/"tail-shortcuts";std::filesystem::create_directory(fixture);
    Json leaves=Json::array(),nodes=Json::array();
    const double offsets[]={0,.05,.003,.0016,.0004,.00004};
    for(int i=0;i<6;++i) {
      leaves.push_back({{"id",i},{"normal",{1,0,0}},{"offset",offsets[i]}});
      nodes.push_back({{"id",i},{"op",0},{"leaf_id",i},{"children",Json::array()}});
    }
    nodes.push_back({{"id",6},{"op",2},{"leaf_id",-1},{"children",{0,1,2,3,4,5,2}}});
    write_json(fixture/"program.json",{{"leaves",leaves},{"nodes",nodes},{"root_id",6}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",30113.337386596966},{"lse_error_m",.002}});
    Field field(fixture/"field.json");
    AcceleratedQuery old(field,{{"sample_tail_shortcuts",false}}),current(field,{{"sample_tail_shortcuts",true}});
    const auto a=old.prepare_region({-.001,0,0},{.001,0,0},.000025,nullptr,false);
    const auto b=current.prepare_region({-.001,0,0},{.001,0,0},.000025,nullptr,false);
    const auto ca=old.prepare_region({-.000001,0,0},{.000001,0,0},.00005,&a);
    const auto cb=current.prepare_region({-.000001,0,0},{.000001,0,0},.00005,&b);
    auto same=[](double a,double b){return std::memcmp(&a,&b,8)==0;};
    auto wa=old.workspace(),wb=current.workspace();std::vector<double> va(3),vb(3);
    const std::vector<H::Vec3> points{{-.000001,0,0},{0,0,0},{.000001,0,0}};
    old.evaluate_region(points,va,*wa,ca);current.evaluate_region(points,vb,*wb,cb);
    require(same(a.tail_error_bound_m,b.tail_error_bound_m) && same(ca.tail_error_bound_m,cb.tail_error_bound_m) &&
        a.retained_nodes==b.retained_nodes && ca.retained_nodes==cb.retained_nodes &&
        ca.tail_pruned_references==cb.tail_pruned_references && std::memcmp(va.data(),vb.data(),va.size()*8)==0 &&
        b.construction.tail_exp_underflow_shortcuts>0 && cb.construction.tail_log1p_identity_shortcuts>0 &&
        a.construction.tail_exp_underflow_shortcuts==0,
        "tail_shortcuts_preserve_parent_child_budget_selection_and_values");
  }
  {
    std::vector<H::Vec3> points;
    for(int i=0;i<135;++i) points.push_back({(i%11-5)*.000003,(i%7-3)*.00001,(i%5-2)*.0001});
    points[0]={0,0,0};points[1]={.08,0,0};points[2]={-.08,0,0};
    bool correct=true,jitted=true;
    for(unsigned width:{4u,16u,32u})for(bool specialized:{false,true})for(int op:{1,2})for(int count:{1,2,3,4}) {
      auto budget=std::make_shared<H::LocalTape::BulkBudget>();
      {
        H::LocalTape t;t.beta=100000;t.jit_enabled=false;t.bulk_width=width;
        t.bulk_specialized=specialized;t.bulk_budget=budget;t.bulk_jit_min_points=1;
        t.slots=5;t.root_slot=4;
        t.leaves={{{1,0,0,0}},{{-1,0,0,0}},{{0,1,0,0}},{{0,0,1,0}}};
        for(int i=0;i<4;++i)t.instructions.push_back({0,i,0,0,0,i,0});
        t.children={0,1,2,0}; // includes multiplicity at retained arity four
        t.instructions.push_back({op,4,0,count,count+3,-1,op==1?std::log(double(count+3))/t.beta:0});
        H::LocalTape::Buffers scalar,bulk;
        std::vector<double> reference(points.size()),values(points.size());
        for(std::size_t i=0;i<points.size();++i)reference[i]=t.value(points[i],scalar);
        t.bulk(points.data(),values.data(),points.size(),bulk);
        for(std::size_t i=0;i<points.size();++i)correct=correct && std::abs(values[i]-reference[i])<1e-12;
        if(H::LocalTape::simd_available())jitted=jitted && budget->compiled==1 && bulk.bulk_jit_points>0;
        // The same compiled plan supports independent buffers in eight callers.
        if(width==32 && specialized && op==1 && count==3) {
          std::atomic<bool> pass{true};std::vector<std::thread> threads;
          for(int k=0;k<8;++k)threads.emplace_back([&]{
            H::LocalTape::Buffers b;std::vector<double> out(points.size());
            t.bulk(points.data(),out.data(),points.size(),b);
            for(std::size_t i=0;i<out.size();++i)if(std::abs(out[i]-reference[i])>1e-12)pass=false;
          });
          for(auto& thread:threads)thread.join();
          correct=correct && pass;
        }
      }
      correct=correct && budget->resident_bytes==0 && budget->active==0;
    }
    require(correct,"bulk_4_16_32_fp64_ties_cutoffs_arity_bias_multiplicity_and_concurrent_buffers");
    require(jitted,"bulk_native_dispatch_is_used_and_live_code_budget_is_released");
    H::LocalTape t;t.beta=100000;t.slots=1;t.root_slot=0;t.jit_enabled=false;
    t.leaves={{{1,0,0,0}}};t.instructions={{0,0,0,0,0,0,0}};
    t.bulk_budget=std::make_shared<H::LocalTape::BulkBudget>();t.bulk_budget->maximum_bytes=1;t.bulk_jit_min_points=1;
    H::LocalTape::Buffers b;std::vector<double> out(points.size());t.bulk(points.data(),out.data(),points.size(),b);
    bool finite=true;for(std::size_t i=0;i<out.size();++i)finite=finite && out[i]==-points[i].x;
    require(finite && t.bulk_budget->resident_bytes==0 &&
        (!H::LocalTape::simd_available() || t.bulk_budget->skipped==1),"bulk_native_byte_limit_falls_back_to_interpreter");
    t.simd=false;t.bulk(points.data(),out.data(),points.size(),b);
    finite=true;for(std::size_t i=0;i<out.size();++i)finite=finite && out[i]==-points[i].x;
    require(finite,"bulk_scalar_fallback_without_avx2");
    auto shared=std::make_shared<H::LocalTape::BulkBudget>();shared->maximum_active=1;
    auto create=[&]{
      auto tape=std::make_unique<H::LocalTape>();tape->beta=100000;tape->slots=1;tape->root_slot=0;
      tape->jit_enabled=false;tape->leaves={{{1,0,0,0}}};tape->instructions={{0,0,0,0,0,0,0}};
      tape->bulk_budget=shared;tape->bulk_jit_min_points=1;return tape;
    };
    auto first=create(),second=create();first->bulk(points.data(),out.data(),points.size(),b);
    second->bulk(points.data(),out.data(),points.size(),b);first.reset();
    auto third=create();third->bulk(points.data(),out.data(),points.size(),b);
    require(!H::LocalTape::simd_available() || (shared->compiled==2 && shared->peak_active==1 && shared->skipped==1),
        "bulk_native_active_limit_is_reusable_after_plan_release");
    third.reset();second.reset();require(shared->active==0 && shared->resident_bytes==0,
        "bulk_native_budget_returns_to_zero_after_all_plans");
  }
  {
    auto make=[] {
      auto t=std::make_unique<H::LocalTape>();t->beta=100000;t->jit_enabled=false;t->bulk_jit=false;
      t->slots=13;t->root_slot=12;
      t->leaves={{{1,0,0,0}},{{1,0,0,0}},{{0,1,0,0}},{{0,1,0,-0.}}};
      for(int i=0;i<4;++i)t->instructions.push_back({0,i,0,0,0,i,0});
      auto add=[&](int op,int original,std::initializer_list<int> children) {
        const int begin=t->children.size(),id=t->instructions.size();
        t->children.insert(t->children.end(),children);
        t->instructions.push_back({op,id,begin,int(children.size()),original,-1,
          op==1?std::log1p(double(original-1))/t->beta:0});
      };
      add(1,2,{0,2});add(1,2,{1,2}); // exact duplicates after leaf canonicalization
      add(1,3,{0,2}); // original MIN arity must remain distinct
      add(1,2,{2,0}); // ordered inputs remain distinct
      add(2,2,{0,0});add(2,3,{1,1,1}); // multiplicity remains significant
      add(2,4,{4,5,6,7});add(1,3,{10,8,9});add(2,2,{11,3});return t;
    };
    auto same=[](double a,double b){return std::memcmp(&a,&b,sizeof(double))==0;};
    bool correct=true;
    for(unsigned width:{4u,16u,32u}) {
      auto old=make(),merged=make();old->bulk_width=merged->bulk_width=width;
      merged->eliminate_common_subexpressions(250000,32*1024*1024);
      correct=correct && merged->cse.attempted && !merged->cse.skipped && merged->instructions.size()==11 &&
          merged->cse.removed_nodes==2 && merged->cse.scratch_estimate_bytes<=32*1024*1024;
      H::LocalTape::Buffers a,b;std::vector<H::Vec3> points;
      for(int i=0;i<135;++i)points.push_back({.0001*std::sin(i),.0001*std::cos(i),.0002});
      points[0]={0.,-0.,0.};points[1]={-0.,0.,-0.};points[2]={.08,.08,.08};points[3]={-.08,-.08,-.08};
      for(const auto& p:points) {
        const double x=old->value(p,a),y=merged->value(p,b);
        const auto g=old->gradient(p,a),h=merged->gradient(p,b);
        correct=correct && same(x,y) && same(g.value,h.value) && same(g.gradient.x,h.gradient.x) &&
            same(g.gradient.y,h.gradient.y) && same(g.gradient.z,h.gradient.z);
      }
      std::vector<double> x(points.size()),y(points.size());
      old->bulk(points.data(),x.data(),points.size(),a);merged->bulk(points.data(),y.data(),points.size(),b);
      for(std::size_t i=0;i<x.size();++i)correct=correct && same(x[i],y[i]);
    }
    require(correct,"cse_preserves_leaf_bits_order_min_bias_multiplicity_scalar_gradient_and_simd");
    for(bool node_cap:{false,true}) {
      auto t=make();t->eliminate_common_subexpressions(node_cap?1:250000,node_cap?33554432:1);
      require(t->cse.skipped && !t->cse.attempted && t->instructions.size()==13 && t->children.size()==22,
          node_cap?"cse_node_guard_falls_back_before_allocation":"cse_scratch_guard_falls_back_before_allocation");
    }
    H::LocalTape t;t.beta=100000;t.slots=3;t.root_slot=1;t.jit_enabled=false;
    t.leaves={{{1,0,0,0}},{{1,0,0,0}},{{0,1,0,0}}};
    t.instructions={{0,0,0,0,0,0,0},{0,1,0,0,0,1,0},{0,2,0,0,0,2,0}};
    t.eliminate_common_subexpressions(100,32768);H::LocalTape::Buffers b;
    require(t.instructions.size()==2 && t.root_slot!=t.instructions.back().destination &&
        t.value({.003,.009,.007},b)==-.003,"cse_retains_earlier_aliased_root_across_later_dead_instructions");
  }
  {
    const auto fixture=root/"regional-cse";std::filesystem::create_directory(fixture);
    Json leaves=Json::array(),nodes=Json::array();
    const double offsets[]={0,.01,.02};
    for(int i=0;i<3;++i) {
      leaves.push_back({{"id",i},{"normal",{1,0,0}},{"offset",offsets[i]}});
      nodes.push_back({{"id",i},{"op",0},{"leaf_id",i},{"children",Json::array()}});
    }
    nodes.push_back({{"id",3},{"op",2},{"leaf_id",-1},{"children",{0,1}}});
    nodes.push_back({{"id",4},{"op",2},{"leaf_id",-1},{"children",{0,2}}});
    nodes.push_back({{"id",5},{"op",1},{"leaf_id",-1},{"children",{3,4}}});
    write_json(fixture/"program.json",{{"leaves",leaves},{"nodes",nodes},{"root_id",5}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",100000},{"lse_error_m",.002}});
    Field field(fixture/"field.json");
    AcceleratedQuery merged(field,{{"sample_common_subexpressions",true},{"query_region_cell_size_m",.00001},
        {"query_region_min_queries",1},{"query_region_hierarchy_levels",0},{"query_jit",false}});
    auto region=merged.prepare_region({.000099,0,0},{.000101,0,0},.00005,nullptr,false);
    merged.compile_region(region);
    require(region.retained_nodes==4 && region.evaluation_nodes==3 && region.cse.removed_nodes==1,
        "cse_merges_different_global_nodes_made_identical_by_regional_pruning");
    std::vector<H::Vec3> points;for(int i=0;i<129;++i)points.push_back({.000099+.000002*i/128,0,0});
    auto w=merged.workspace();auto checked=field.workspace();std::vector<double> values(points.size());
    merged.evaluate_region(points,values,*w,region);bool correct=true;
    for(std::size_t i=0;i<points.size();++i)correct=correct && std::abs(values[i]-field.checked_value(points[i],checked.value))<1e-14;
    require(correct && w->totals.node_visits==129*3 && w->totals.cse_saved_node_visits==129,
        "cse_streaming_statistics_count_emitted_execution_nodes");
    merged.evaluate(points,values,*w);const H::Vec3 p{.0001,0,0};const auto actual=merged.gradient(p,checked.gradient,*w);
    const auto expected=field.checked_gradient(p,checked.gradient);
    require(w->totals.cse_saved_node_visits>129 && std::abs(actual.value-expected.value)<1e-14 &&
        actual.gradient.x==expected.gradient.x,"cse_cached_scalar_simd_and_gradient_paths_remain_consistent");
  }
  {
    auto make=[] {
      auto t=std::make_unique<H::LocalTape>();t->beta=100000;t->jit_enabled=false;t->bulk_jit=false;
      t->slots=8;t->root_slot=7;
      t->leaves={{{-0.,1,0,0}},{{0,-1,0,.0001}},{{1,0,0,0}},{{0,0,1,0}}};
      for(int i=0;i<4;++i)t->instructions.push_back({0,i,0,0,0,i,0});
      t->children={0,1,0,1,4,5,3,6,2};
      t->instructions.push_back({2,4,0,2,2,-1,0});
      t->instructions.push_back({2,5,2,2,2,-1,0});
      t->instructions.push_back({1,6,4,3,3,-1,std::log(3.)/t->beta});
      t->instructions.push_back({2,7,7,2,2,-1,0});return t;
    };
    bool correct=true,reused=true,native=true;
    std::vector<H::Vec3> points;
    for(int i=0;i<135;++i)points.push_back({(i%32-16)*.00001,.0001+(i/32)*.00002,.001});
    for(unsigned width:{4u,16u,32u})for(bool cse:{false,true})for(bool jit:{false,true}) {
      auto old=make(),cached=make();old->bulk_width=cached->bulk_width=width;
      if(cse)cached->eliminate_common_subexpressions(100,32768);
      cached->bulk_coordinate_reuse=true;cached->prepare_bulk_dependencies();
      cached->bulk_jit=jit;cached->bulk_jit_min_points=1;cached->bulk_budget=std::make_shared<H::LocalTape::BulkBudget>();
      H::LocalTape::Buffers a,b;std::vector<double> x(points.size()),y(points.size());
      old->bulk(points.data(),x.data(),points.size(),a);cached->bulk(points.data(),y.data(),points.size(),b);
      correct=correct && std::memcmp(x.data(),y.data(),x.size()*sizeof(double))==0;
      if(H::LocalTape::simd_available() && width>4)reused=reused && b.reused_node_visits>0 && b.reused_edge_visits>0;
      if(width==4)correct=correct && b.reused_node_visits==0;
      if(jit && H::LocalTape::simd_available())native=native && b.bulk_jit_points>0;
    }
    require(correct,"coordinate_reuse_is_bitwise_equal_with_cse_widths_remainders_and_native_calls");
    require(reused && native,"coordinate_reuse_reduces_math_groups_in_interpreted_and_native_paths");
    H::LocalTape old,cached;
    auto init=[](H::LocalTape& t) {
      t.beta=100000;t.slots=1;t.root_slot=0;t.bulk_jit=false;t.jit_enabled=false;
      t.leaves={{{1,-0.,-0.,0}}};t.instructions={{0,0,0,0,0,0,0}};
    };
    init(old);init(cached);cached.bulk_coordinate_reuse=true;cached.prepare_bulk_dependencies();
    std::vector<H::Vec3> zeros;
    for(int i=0;i<64;++i)zeros.push_back({-0.,(i/4)%2?-1.:1.,1.});
    H::LocalTape::Buffers a,b;std::vector<double> x(64),y(64);
    old.bulk(zeros.data(),x.data(),64,a);cached.bulk(zeros.data(),y.data(),64,b);
    require(std::memcmp(x.data(),y.data(),x.size()*sizeof(double))==0 && std::signbit(x[0])!=std::signbit(x[4]),
        "coordinate_reuse_keeps_ignored_axis_signs_and_signed_zero_results");
    zeros.resize(32);zeros[0].x=NAN;x.resize(32);y.resize(32);H::LocalTape::Buffers fallback;
    old.bulk(zeros.data(),x.data(),32,a);cached.bulk(zeros.data(),y.data(),32,fallback);
    require(fallback.reused_node_visits==0 && std::isnan(x[0]) && std::isnan(y[0]) &&
        std::memcmp(x.data()+1,y.data()+1,31*sizeof(double))==0,
        "coordinate_reuse_disables_nonfinite_batches_without_changing_fallback");
  }
  auto bad=q;bad["sample_max_bytes"]=499;
  bool rejected=false;try{sample_lse(bad);}catch(const std::exception&){rejected=true;}
  require(rejected && !std::filesystem::exists(dest),"byte_guard_before_allocation");
  sample_lse(q);
  const auto meta=read_json(dest/"field.unsealed.json");write_json(dest/"field.json",meta);
  {
    method02::Field grid(dest/"field.json");
    float p[3]={.0033f,.0041f,.0062f},v;double g[3];
    require(grid.sample(p,.001f,v,g) && std::abs(v-(p[0]-.001f))<2e-9 && std::abs(g[0]-1)<1e-6 &&
      std::abs(g[1])<1e-6 && std::abs(g[2])<1e-6,"plane_values_radius_and_raw_gradient");
    float outside[3]={-.001f,0,0};require(!grid.sample(outside,0,v,g),"out_of_domain_unknown");
    float nan[3]={NAN,0,0};require(!grid.sample(nan,0,v,g),"nonfinite_point_unknown");
    require(meta["grid_points"]==125 && std::filesystem::file_size(dest/"field.float32.bin")==500,
      "tiles_write_every_node_once");
  }
  {
    auto tiled=q;tiled["sample_directory"]=(root/"tiled").string();tiled["sample_scheduling"]="tiles";
    tiled["sample_dims_xyz"]={17,9,7};tiled["sample_max_bytes"]=17*9*7*4;
    tiled["sample_origin_m"]={-.063,-.054,.043};
    auto regional=tiled;regional["sample_directory"]=(root/"regional").string();
    regional["sample_scheduling"]="regions";regional["sample_chunk_points"]=11;
    sample_lse(tiled);sample_lse(regional);
    auto bytes=[](const std::filesystem::path& p){std::ifstream f(p,std::ios::binary);return std::string(std::istreambuf_iterator<char>(f),{});};
    const auto a=bytes(root/"tiled/field.float32.bin"),b=bytes(root/"regional/field.float32.bin");
    bool correct=a==b;
    std::vector<float> nodes(17*9*7);std::memcpy(nodes.data(),b.data(),b.size());
    for(int z=0;z<7;++z) for(int y=0;y<9;++y) for(int x=0;x<17;++x)
      correct=correct && nodes[(z*9+y)*17+x]==float(double(float(-.063))+x*double(float(.002)));
    require(correct,"region_partition_and_partial_row_writes_match_all_legacy_nodes");
    auto hierarchical=regional;hierarchical["sample_directory"]=(root/"hierarchical").string();
    hierarchical["sample_hierarchy_levels"]=1;
    sample_lse(hierarchical);
    const auto hierarchy_meta=read_json(root/"hierarchical/field.unsealed.json");
    require(bytes(root/"hierarchical/field.float32.bin")==a &&
        hierarchy_meta["streaming_profile"]["parent_regions"].get<int>()>0 &&
        hierarchy_meta["streaming_profile"]["resident_parent_plan_bytes_after_sampling"]==0,
        "hierarchical_negative_origin_and_partial_rows_preserve_lattice");
    // More than eight coarse groups exercise bounded admission and release.
    auto many=hierarchical;many["sample_directory"]=(root/"many-parents").string();
    many["sample_dims_xyz"]={33,31,21};many["sample_max_bytes"]=33*31*21*4;
    many["sample_region_extent_m"]=.004;
    sample_lse(many);const auto many_meta=read_json(root/"many-parents/field.unsealed.json");
    const auto many_bytes=bytes(root/"many-parents/field.float32.bin");
    std::vector<float> many_nodes(33*31*21);std::memcpy(many_nodes.data(),many_bytes.data(),many_bytes.size());
    bool all_written=true;
    for(int z=0;z<21;++z) for(int y=0;y<31;++y) for(int x=0;x<33;++x)
      all_written=all_written && many_nodes[(z*31+y)*33+x]==float(double(float(-.063))+x*double(float(.002)));
    require(many_meta["streaming_profile"]["parent_regions"].get<int>()>8 &&
        many_meta["streaming_profile"]["peak_active_parent_regions"].get<int>()<=8 &&
        many_meta["streaming_profile"]["resident_parent_plan_bytes_after_sampling"]==0 &&
        many_meta["grid_points"]==33*31*21 && all_written,
        "parent_admission_is_bounded_and_every_parent_is_released");
    auto invalid=many;invalid["sample_directory"]=(root/"bad-levels").string();
    invalid["sample_hierarchy_levels"]=2;bool rejected=false;
    try{sample_lse(invalid);}catch(const std::exception&){rejected=true;}
    require(rejected && !std::filesystem::exists(root/"bad-levels"),"hierarchy_guard_before_output_creation");
  }
  {
    const auto fixture=root/"inherited-tails";std::filesystem::create_directory(fixture);
    Json leaves=Json::array(),nodes=Json::array();const double offsets[]={0,.0003,.0015};
    for(int i=0;i<3;++i) {
      leaves.push_back({{"id",i},{"normal",{1,0,0}},{"offset",offsets[i]}});
      nodes.push_back({{"id",i},{"op",0},{"leaf_id",i},{"children",Json::array()}});
    }
    nodes.push_back({{"id",3},{"op",2},{"leaf_id",-1},{"children",{0,1,2,1}}});
    write_json(fixture/"program.json",{{"leaves",leaves},{"nodes",nodes},{"root_id",3}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",10000},{"lse_error_m",.002}});
    Field field(fixture/"field.json");AcceleratedQuery accelerated(field,Json::object());
    const H::Vec3 outer_lo{-.0002,0,0},outer_hi{.0002,0,0},lo{-.000005,0,0},hi{.000005,0,0};
    const auto parent=accelerated.prepare_region(outer_lo,outer_hi,.000025,nullptr,false);
    const auto child=accelerated.prepare_region(lo,hi,.00005,&parent);
    require(parent.tail_error_bound_m>0 && child.inherited_tail_error_bound_m==parent.tail_error_bound_m &&
        child.tail_error_bound_m>parent.tail_error_bound_m && child.tail_error_bound_m<=.00005 &&
        child.construction.bounds_node_visits==parent.retained_nodes && parent.retained_nodes<4 &&
        child.construction.ancestor_plan_reuses==1 && !parent.compact && child.compact,
        "child_scans_reduced_parent_and_carries_nonzero_root_budget");
    auto work=accelerated.workspace();auto checked=field.workspace();
    std::vector<H::Vec3> points;for(int i=0;i<=100;++i) points.push_back({lo.x+(hi.x-lo.x)*i/100,0,0});
    std::vector<double> values(points.size());accelerated.evaluate_region(points,values,*work,child);
    bool correct=true;
    for(std::size_t i=0;i<points.size();++i) {
      const double full=field.checked_value(points[i],checked.value),hard=-field.program->evaluate(points[i],checked.value);
      correct=correct && std::abs(values[i]-full)<=child.tail_error_bound_m+1e-12 &&
          hard-values[i]>=-1e-12 && hard-values[i]<=field.smooth->errorBound()+1e-12;
    }
    const auto grandchild=accelerated.prepare_region(lo,hi,.00005,&child);
    require(correct && grandchild.tail_error_bound_m>=child.tail_error_bound_m &&
        grandchild.tail_error_bound_m<=.00005,"nested_inheritance_preserves_original_arity_and_total_budget");
    bool rejected=false;try{accelerated.prepare_region(lo,hi,parent.tail_error_bound_m/2,&parent);}
    catch(const std::exception&){rejected=true;}
    require(rejected,"inherited_error_cannot_be_reset_by_child_budget");
    rejected=false;try{accelerated.prepare_region({-.001,0,0},hi,.00005,&parent);}
    catch(const std::exception&){rejected=true;}
    require(rejected,"child_box_must_be_contained_in_parent");
    AcceleratedQuery other(field,Json::object());rejected=false;
    try{other.prepare_region(lo,hi,.00005,&parent);}catch(const std::exception&){rejected=true;}
    require(rejected,"foreign_parent_is_rejected");
    AcceleratedQuery limited(field,{{"query_region_max_plan_bytes",1}});
    const auto fallback_parent=limited.prepare_region(outer_lo,outer_hi,.000025,nullptr,false);
    const auto fallback_child=limited.prepare_region(lo,hi,.00005,&fallback_parent);
    require(fallback_child.tail_error_bound_m==0 && fallback_child.retained_nodes==4 && fallback_child.evaluation_edges==4,
        "oversize_parent_and_child_fall_back_to_original_without_tail_error");
  }
  {
    const auto fixture=root/"retained-error";std::filesystem::create_directory(fixture);
    Json leaves=Json::array(),nodes=Json::array();
    const double offsets[]={0,.0004,-.001};
    for(int i=0;i<3;++i) {
      leaves.push_back({{"id",i},{"normal",{1,0,0}},{"offset",offsets[i]}});
      nodes.push_back({{"id",i},{"op",0},{"leaf_id",i},{"children",Json::array()}});
    }
    nodes.push_back({{"id",3},{"op",2},{"leaf_id",-1},{"children",{0,1}}});
    nodes.push_back({{"id",4},{"op",2},{"leaf_id",-1},{"children",{3,2}}});
    write_json(fixture/"program.json",{{"leaves",leaves},{"nodes",nodes},{"root_id",4}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",10000},{"lse_error_m",.002}});
    Field field(fixture/"field.json");
    AcceleratedQuery old(field,{{"sample_tail_retained_error",false}}),current(field,Json::object());
    const H::Vec3 lo{-.000001,0,0},hi{.000001,0,0};
    const auto conservative=old.prepare_region(lo,hi,.00005),tight=current.prepare_region(lo,hi,.00005);
    auto work=current.workspace();auto checked=field.workspace();
    std::vector<H::Vec3> points{{lo},{hi},{0,0,0}};std::vector<double> values(3);
    current.evaluate_region(points,values,*work,tight);bool correct=true;
    for(std::size_t i=0;i<points.size();++i)
      correct=correct && std::abs(values[i]-field.checked_value(points[i],checked.value))<=tight.tail_error_bound_m+1e-14;
    require(correct && tight.tail_error_bound_m<conservative.tail_error_bound_m*.1 &&
        tight.retained_nodes==conservative.retained_nodes,
        "omitted_subtree_error_is_not_propagated_through_deleted_edge");
  }
  for(bool reject_retry:{false,true}) {
    const auto fixture=root/(reject_retry?"reject-retry":"accept-retry");std::filesystem::create_directory(fixture);
    const std::vector<double> offsets=reject_retry?std::vector<double>{0,.00006,.00006,.01}:
        std::vector<double>{0,.0001,.01};
    Json leaves=Json::array(),nodes=Json::array();
    for(std::size_t i=0;i<offsets.size();++i) {
      leaves.push_back({{"id",i},{"normal",{1,0,0}},{"offset",offsets[i]}});
      nodes.push_back({{"id",i},{"op",0},{"leaf_id",i},{"children",Json::array()}});
    }
    if(reject_retry) {
      nodes.push_back({{"id",4},{"op",2},{"leaf_id",-1},{"children",{0,1}}});
      nodes.push_back({{"id",5},{"op",2},{"leaf_id",-1},{"children",{4,2}}});
      nodes.push_back({{"id",6},{"op",2},{"leaf_id",-1},{"children",{5,3}}});
    } else nodes.push_back({{"id",3},{"op",2},{"leaf_id",-1},{"children",{0,1,2}}});
    write_json(fixture/"program.json",{{"leaves",leaves},{"nodes",nodes},{"root_id",nodes.size()-1}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",10000},{"lse_error_m",.002}});
    Field field(fixture/"field.json");AcceleratedQuery accelerated(field,{{"sample_tail_budget_retries",2}});
    const H::Vec3 lo{-.000001,0,0},hi{.000001,0,0};
    const auto parent=accelerated.prepare_region({-.00002,0,0},{.00002,0,0},.000025,nullptr,false);
    auto child=accelerated.prepare_region(lo,hi,.00005,&parent,false);
    require(child.construction.tail_selection_passes>1 && child.tail_error_bound_m<=.00005 &&
        (reject_retry?child.construction.tail_retry_rejects>0:
         child.construction.tail_retry_accepts>0 && child.retained_nodes<parent.retained_nodes),
        reject_retry?"over_budget_retry_rolls_back_to_accepted_selection":"larger_local_allowance_requires_and_passes_root_check");
    const auto parent_nodes=parent.retained_nodes;
    const auto compilation=accelerated.compile_region(child);
    require(child.compact && !parent.compact && compilation.region_builds==0 &&
        parent.retained_nodes==parent_nodes,"deferred_compilation_preserves_immutable_parent_and_only_charges_delta");
    auto work=accelerated.workspace();auto checked=field.workspace();
    std::vector<H::Vec3> points;for(int i=0;i<=40;++i) points.push_back({lo.x+(hi.x-lo.x)*i/40,0,0});
    std::vector<double> values(points.size());accelerated.evaluate_region(points,values,*work,child);
    bool correct=true;
    for(std::size_t i=0;i<points.size();++i) {
      const double full=field.checked_value(points[i],checked.value),hard=-field.program->evaluate(points[i],checked.value);
      correct=correct && std::abs(values[i]-full)<=child.tail_error_bound_m+1e-12 &&
          hard-values[i]>=-1e-12 && hard-values[i]<=field.smooth->errorBound()+1e-12;
    }
    require(correct,reject_retry?"rejected_retry_fallback_keeps_value_bound":"accepted_retry_keeps_value_and_one_sided_hard_bounds");
  }
  {
    const auto fixture=root/"adaptive-source";std::filesystem::create_directory(fixture);
    write_json(fixture/"program.json",{{"leaves",Json::array({
      {{"id",0},{"normal",{1,0,0}},{"offset",0}},{{"id",1},{"normal",{-1,0,0}},{"offset",0}}})},
      {"nodes",Json::array({{{"id",0},{"op",0},{"leaf_id",0},{"children",Json::array()}},
      {{"id",1},{"op",0},{"leaf_id",1},{"children",Json::array()}},
      {{"id",2},{"op",2},{"leaf_id",-1},{"children",{0,1}}}})},{"root_id",2}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",100000},{"lse_error_m",.002}});
    auto request=q;request["field_directory"]=fixture.string();request["sample_dims_xyz"]={33,7,5};
    request["sample_origin_m"]={-.031,-.009,-.005};request["sample_max_bytes"]=33*7*5*4;
    request["sample_region_extent_m"]=.128;request["sample_tail_budget_m"]=.00005;
    request["sample_tail_budget_retries"]=2;request["sample_hierarchy_levels"]=1;
    request["sample_directory"]=(root/"adaptive-control").string();sample_lse(request);
    auto bytes=[](const std::filesystem::path& p){std::ifstream f(p,std::ios::binary);return std::string(std::istreambuf_iterator<char>(f),{});};
    const auto control=bytes(root/"adaptive-control/field.float32.bin");
    request["sample_adaptive_levels"]=2;request["sample_adaptive_min_nodes"]=1;
    request["sample_adaptive_min_points"]=1;request["sample_adaptive_cost_ratio"]=1.;
    request["sample_directory"]=(root/"adaptive").string();sample_lse(request);
    const auto meta=read_json(root/"adaptive/field.unsealed.json");
    require(bytes(root/"adaptive/field.float32.bin")==control && meta["grid_points"]==33*7*5 &&
        meta["streaming_profile"]["adaptive_splits"].get<int>()>0 &&
        meta["streaming_profile"]["sampled_leaf_depth_counts"][2].get<int>()>0,
        "adaptive_two_levels_preserve_negative_origin_degenerate_sizes_and_every_grid_node");
    request["sample_adaptive_plan_bytes"]=1024;
    request["sample_directory"]=(root/"adaptive-memory").string();sample_lse(request);
    const auto limited=read_json(root/"adaptive-memory/field.unsealed.json");
    require(bytes(root/"adaptive-memory/field.float32.bin")==control &&
        limited["streaming_profile"]["adaptive_memory_rejections"].get<int>()>0 &&
        limited["streaming_profile"]["sum_worker_peak_adaptive_held_plan_bytes"].get<int>()<=8*1024,
        "adaptive_memory_limit_discards_probes_and_samples_original_region");
    request["sample_adaptive_levels"]=3;request["sample_directory"]=(root/"invalid-adaptive").string();
    bool rejected=false;try{sample_lse(request);}catch(const std::exception&){rejected=true;}
    require(rejected && !std::filesystem::exists(root/"invalid-adaptive"),"adaptive_guards_precede_output_creation");
  }
  // Exercise the full eight-worker state-query pipeline with a small six-joint
  // synthetic robot. The fixture is not a scene accuracy/performance evaluation.
  {
    Json identity=Json::array();
    for(int i=0;i<4;++i) {Json row=Json::array();for(int j=0;j<4;++j) row.push_back(i==j?1:0);identity.push_back(row);}
    Json model={{"base",identity},{"nodes",Json::array()},{"bodies",Json::array()},
      {"spheres",Json::array()},{"pairs",Json::array()}};
    for(int i=0;i<6;++i) model["nodes"].push_back({{"id",i},{"parent",i-1},{"kind",1},
      {"q_index",i},{"home",identity},{"twist",{0,0,1,0,0,0}}});
    for(int i=0;i<2;++i) model["bodies"].push_back({{"id",i},{"node",i?5:-1},{"transform",identity}});
    model["spheres"].push_back({{"id",0},{"body",0},{"radius_m",.0001},{"center_m",{0,0,0}}});
    model["spheres"].push_back({{"id",1},{"body",1},{"radius_m",.0015},{"center_m",{.0033,.0041,.0062}}});
    model["pairs"].push_back({{"id",0},{"map_id",0},{"body_a",1},{"body_b",-1},{"kind",1},{"category",0}});
    model["pairs"].push_back({{"id",1},{"map_id",0},{"body_a",0},{"body_b",1},{"kind",0},{"category",0}});
    write_json(dest/"model.json",model);write_json(dest/"preflight.json",Json::object());
    std::vector<State> states(8,State{});
    std::ofstream f(root/"states.bin",std::ios::binary);
    f.write(reinterpret_cast<char*>(states.data()),states.size()*sizeof(State));f.close();
    const auto out=root/"state-query";std::filesystem::create_directory(out);
    auto r=q;
    r.update(Json{{"field_directory",dest.string()},{"output_directory",out.string()},
      {"query_representation","sampled_lse_trilinear"},{"states_binary",(root/"states.bin").string()},
      {"state_count",8},{"repeats",1},{"batch_size",1},{"baseline_state_indices",Json::array()},
      {"environment_margin_m",.010},{"self_margin_m",.001},{"error_validation_enabled",false}});
    benchmark(r);const auto result=read_json(out/"summary.json");
    require(result["unknown"]==0 && result["invalid_function_gradients"]==0 && result["invalid_self_witnesses"]==0 &&
      result["analytic_dag_loaded"]==false && result["query_representation"]=="sampled_lse_trilinear",
      "eight_worker_state_pipeline_without_analytic_dag");
    std::ifstream csv(out/"results.csv");std::string row;std::getline(csv,row);std::getline(csv,row);
    std::vector<double> columns;std::stringstream line(row);std::string column;
    while(std::getline(line,column,',')) columns.push_back(std::stod(column));
    require(columns[4]==1 && std::abs(columns[9]-.0033)<1e-8 && std::abs(columns[10]-1)<1e-6 &&
      std::abs(columns[14]-.0018)<1e-8 && std::abs(columns[15]+.0082)<1e-8,
      "state_output_active_gradient_radius_and_minus_10mm");
    r["whole_dataset_evaluation"]=true;bool reject=false;
    try{benchmark(r);}catch(const std::exception&){reject=true;}
    require(reject,"small_grid_rejected_for_formal_dataset");
  }
  {
    const auto fixture=root/"nested-lse";std::filesystem::create_directory(fixture);
    Json leaves=Json::array(),nodes=Json::array();
    const double offsets[]={0,.0004,.0007,-.001,.001};
    for(int i=0;i<5;++i) {
      const std::array<std::array<double,3>,5> normals{{{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1}}};
      leaves.push_back({{"id",i},{"normal",normals[i]},{"offset",offsets[i]}});
      nodes.push_back({{"id",i},{"op",0},{"leaf_id",i},{"children",Json::array()}});
    }
    nodes.push_back({{"id",5},{"op",2},{"leaf_id",-1},{"children",{0,1,2}}});
    nodes.push_back({{"id",6},{"op",1},{"leaf_id",-1},{"children",{5,5,3}}}); // DAG multiplicity
    nodes.push_back({{"id",7},{"op",2},{"leaf_id",-1},{"children",{6,4}}});
    write_json(fixture/"program.json",{{"leaves",leaves},{"nodes",nodes},{"root_id",7}});
    write_json(fixture/"field.json",{{"complete",true},{"strict_sign_certified",true},
      {"program_file","program.json"},{"beta_per_m",10000},{"lse_error_m",.002}});
    Field field(fixture/"field.json");AcceleratedQuery accelerated(field,{{"sample_plan_builders",2}});
    const H::Vec3 lo{-.00001,-.00001,-.00001},hi{.00001,.00001,.00001};
    const auto exact=accelerated.prepare_region(lo,hi,0),approximate=accelerated.prepare_region(lo,hi,.00005);
    std::vector<H::Vec3> points;for(int i=0;i<101;++i) points.push_back({lo.x+(hi.x-lo.x)*i/100.,.000009*std::sin(i),.000009*std::cos(i)});
    auto work=accelerated.workspace();std::vector<double> original(points.size()),values(points.size());
    accelerated.evaluate_region(points,original,*work,exact);
    accelerated.evaluate_region(points,values,*work,approximate);
    auto checked=field.workspace();double max_error=0;bool all=true;
    for(std::size_t i=0;i<points.size();++i) {
      const auto reference=field.checked_value(points[i],checked.value);
      const double hard=-field.program->evaluate(points[i],checked.value);
      max_error=std::max(max_error,std::abs(values[i]-reference));
      all=all && std::abs(original[i]-reference)<1e-12 && hard-values[i]>=-1e-12 &&
          hard-values[i]<=field.smooth->errorBound()+1e-12;
    }
    require(all,"nested_min_max_original_arity_preserves_one_sided_bound");
    require(approximate.tail_pruned_references>0 && max_error>1e-9 &&
      max_error<=approximate.tail_error_bound_m+1e-12 && approximate.tail_error_bound_m<=.00005,
      "nonzero_tail_pruning_with_root_maximum_path_budget");
    const auto nested_parent=accelerated.prepare_region(lo,hi,.000025,nullptr,false);
    const auto nested_child=accelerated.prepare_region(lo,hi,.00005,&nested_parent);
    accelerated.evaluate_region(points,values,*work,nested_child);bool nested_valid=true;
    for(std::size_t i=0;i<points.size();++i) {
      const double reference=field.checked_value(points[i],checked.value),hard=-field.program->evaluate(points[i],checked.value);
      nested_valid=nested_valid && std::abs(values[i]-reference)<=nested_child.tail_error_bound_m+1e-12 &&
          hard-values[i]>=-1e-12 && hard-values[i]<=field.smooth->errorBound()+1e-12;
    }
    require(nested_valid && nested_parent.tail_error_bound_m>0 &&
        nested_child.inherited_tail_error_bound_m==nested_parent.tail_error_bound_m,
        "inherited_nested_min_max_shared_nodes_and_original_min_bias");
    points.push_back({.1,0,0});values.resize(points.size());bool rejected=false;
    try{accelerated.evaluate_region(points,values,*work,approximate);}catch(const std::exception&){rejected=true;}
    require(rejected,"pinned_plan_rejects_points_outside_certified_region");
    std::vector<H::Vec3> center{{0,0,0}};std::vector<double> expected(1);accelerated.evaluate_region(center,expected,*work,approximate);
    std::atomic<int> ready{0};std::atomic<bool> go{false},passed{true};std::vector<std::thread> workers;
    for(int lane=0;lane<8;++lane) workers.emplace_back([&] {
      ++ready;while(!go) std::this_thread::yield();
      try {
        const auto region=accelerated.prepare_region(lo,hi,.00005);
        auto w=accelerated.workspace();std::vector<H::Vec3> p{{0,0,0}};std::vector<double> v(1);
        accelerated.evaluate_region(p,v,*w,region);
        if(std::abs(v[0]-expected[0])>1e-12) passed=false;
      }catch(...){passed=false;}
    });
    while(ready!=8) std::this_thread::yield();
    go=true;
    for(auto& t:workers) t.join();
    const auto stats=accelerated.cache_statistics();
    require(passed && stats["stream_builder_peak_active"].get<int>()<=2 && stats["stream_builder_limit"]==2,
      "bounded_independent_region_builders_eight_worker_consistency");
  }
  // A multilinear polynomial is reconstructed by trilinear interpolation.
  // Check the derivative of that interpolant, including a non-unit gradient.
  {
    std::vector<float> data(125);
    const float h=.002f;
    for(int z=0;z<5;++z) for(int y=0;y<5;++y) for(int x=0;x<5;++x)
      data[(z*5+y)*5+x]=(x*h)*(y*h)+2*(z*h);
    std::ofstream f(dest/"field.float32.bin",std::ios::binary);f.write(reinterpret_cast<char*>(data.data()),500);f.close();
    method02::Field grid(dest/"field.json");float p[3]={.0033f,.0041f,.0062f},v;double g[3];
    require(grid.sample(p,0,v,g) && std::abs(g[0]-p[1])<2e-6 && std::abs(g[1]-p[0])<2e-6 &&
      std::abs(g[2]-2)<2e-6,"nonlinear_interpolant_gradient_not_normalized");
    bool pass=true;
    for(int d=0;d<3;++d) {
      const float old=p[d],step=.0001f;float a,b;
      p[d]=old+step;grid.sample(p,0,a);p[d]=old-step;grid.sample(p,0,b);p[d]=old;
      pass=pass && std::abs((a-b)/(2*step)-g[d])<2e-5;
    }
    require(pass,"interpolant_gradient_finite_difference");
  }
  // Test exactly the shared SHUA SIMD hard-min/filter used online.
  {
    std::vector<float> data(125,.003f);
    std::ofstream f(dest/"field.float32.bin",std::ios::binary);f.write(reinterpret_cast<char*>(data.data()),500);f.close();
    method02::Field grid(dest/"field.json");float p[3]={.003f,.004f,.005f},v;double g[3];
    require(grid.sample(p,0,v,g) && g[0]==0 && g[1]==0 && g[2]==0,"zero_gradient_valid");
    shua::core::KinematicsDescription kin;
    shua::core::CollisionDescription col;
    shua_body_v1 body{};body.id=0;body.node=-1;
    for(int d=0;d<4;++d) body.transform[5*d]=1;
    col.bodies.push_back(body);
    for(int i=0;i<9;++i) {
      shua_sphere_v1 sphere{};sphere.id=i;sphere.body=0;sphere.radius=.0001f*(i+1);
      col.spheres.push_back(sphere);
    }
    shua_pair_v1 pair{};pair.id=0;pair.kind=1;pair.body_a=0;pair.body_b=-1;pair.map_id=0;col.pairs.push_back(pair);
    auto model=shua::core::CompileModel(kin,col);
    method02::Context direct(model,&grid,false),filtered(model,&grid,true);
    std::vector<float> centers(27);
    for(int i=0;i<9;++i) for(int d=0;d<3;++d) centers[3*i+d]=p[d];
    const auto cfg=collision_config(.010,.001);
    const auto a=direct.query(centers,cfg),b=filtered.query(centers,cfg);
    require(a.distance_complete && b.distance_complete && a.minimum_distance==b.minimum_distance &&
      a.distance_witness.sphere_a==8 && b.distance_witness.sphere_a==8 && std::abs(a.minimum_distance-.0021)<1e-9,
      "shared_simd_minimum_and_nearest_filter");
  }
  {
    const auto out=root/"points-query";std::filesystem::create_directory(out);
    const std::vector<std::array<float,3>> points{{{.003f,.004f,.005f}},{{-.001f,0,0}},{{NAN,0,0}}};
    std::ofstream f(root/"points.bin",std::ios::binary);
    f.write(reinterpret_cast<const char*>(points.data()),points.size()*sizeof(points[0]));f.close();
    auto request=q;request["output_directory"]=out.string();request["query_points_binary"]=(root/"points.bin").string();
    sampled_query_points(request);const auto result=read_json(out/"point_query.json");
    require(result["unknown"]==2 && result["points"]==3 && result["analytic_dag_loaded"]==false,
      "point_output_marks_unknown_and_never_loads_dag");
  }
  {
    auto metadata=read_json(source/"field.json");metadata["field_value_offset_m"]=1e100;
    write_json(source/"field.json",metadata);
    auto request=q;const auto bad_dir=root/"failed-sample";request["sample_directory"]=bad_dir.string();
    request["sample_hierarchy_levels"]=1;request["sample_region_extent_m"]=.004;
    request["sample_dims_xyz"]={33,31,21};request["sample_max_bytes"]=33*31*21*4;
    bool rejected=false;try{sample_lse(request);}catch(const std::exception&){rejected=true;}
    require(rejected && std::filesystem::exists(bad_dir/"field.float32.bin.partial") &&
      !std::filesystem::exists(bad_dir/"field.json") && !std::filesystem::exists(bad_dir/"field.unsealed.json"),
      "failed_hierarchical_sampling_cancels_waiters_and_never_publishes_partial_field");
  }
  std::filesystem::remove_all(root);
  return {{"passed",true},{"cases",cases},{"scope","Synthetic software fixtures; no scene/FCL error verification"}};
}
}
