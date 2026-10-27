// Read-only diagnostic, not a production query implementation or timing run.
#define main method05_existing_state_entry
#include "/home/yjj/distance-query-method-comparison/methods/method_05_bspline/native/states.cpp"
#undef main
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

int main(int argc,char** argv) {
 try {
  if(argc!=3)throw std::invalid_argument("request.json output.json");
  const auto request=read(argv[1]);const std::filesystem::path field_path=request.at("field_metadata").get<std::string>();
  const auto meta=read(field_path);Policy p(meta.at("resolution_m"),meta.at("cap_m"));
  Box box{meta.at("control_lower").get<Key>(),meta.at("control_upper_exclusive").get<Key>()};
  Field field(p,box,field_path.parent_path()/meta.at("data_file").get<std::string>());
  const auto file=field_path.parent_path()/meta.at("data_file").get<std::string>();
  const int fd=open(file.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("open");
  const auto bytes=std::filesystem::file_size(file);const auto* data=static_cast<const double*>(mmap(nullptr,bytes,PROT_READ,MAP_SHARED,fd,0));
  if(data==MAP_FAILED)throw std::runtime_error("mmap");
  const auto model=read(request.at("model_json").get<std::string>());const auto compiled=compile_self(model);
  const auto count=request.at("state_count").get<std::size_t>();std::vector<State> states(count);
  std::ifstream in(request.at("states_binary").get<std::string>(),std::ios::binary);in.read(reinterpret_cast<char*>(states.data()),count*sizeof(State));
  constexpr std::size_t samples=64;std::array<Json,samples> rows;std::vector<std::thread> threads;std::exception_ptr error;std::mutex mutex;
  for(unsigned lane=0;lane<8;++lane)threads.emplace_back([&,lane]{try {
    Worker worker(compiled,model,field);
    for(std::size_t s=lane;s<samples;s+=8) {
      const auto index=s*(count-1)/(samples-1);const auto actual=worker.run(states[index]);
      if(actual.unknown)throw std::runtime_error("Unknown diagnostic state");
      std::vector<double> lower(1037),upper(1037),axis_lower(1037),constant_lower(1037);std::size_t seed=0,axis_seed=0,constant_seed=0;double slack=INFINITY,cheap_upper=INFINITY;
      for(std::size_t i=0;i<1037;++i) {
        const auto& x=worker.points()[i];Key key;double squared=0;
        for(int axis=0;axis<3;++axis){key[axis]=std::int64_t(std::floor(x[axis]/p.h));const auto d=x[axis]-(key[axis]+.5)*p.h;squared+=d*d;}
        const auto at=std::size_t(key[0]-box.lower[0])+std::size_t(box.upper[0]-box.lower[0])*
          (std::size_t(key[1]-box.lower[1])+std::size_t(box.upper[1]-box.lower[1])*std::size_t(key[2]-box.lower[2]));
        const auto c=data[at];const auto e=std::sqrt(p.h*p.h+squared);
        lower[i]=c-p.correction-e-worker.radii()[i]-1e-8;
        upper[i]=c-p.correction+e-worker.radii()[i]+1e-8;
        double axis_error=0;
        for(int a=0;a<3;++a){const auto u=x[a]/p.h-.5,t=u-std::floor(u),v=std::min(t,1-t);axis_error+=(p.h+1e-12)*(1./3+v*v-v*v*v/3);}
        axis_lower[i]=c-p.correction-axis_error-worker.radii()[i]-1e-8;
        constant_lower[i]=c-p.correction-(13./8)*(p.h+1e-12)-worker.radii()[i]-1e-8;
        if(lower[i]<lower[seed] || (lower[i]==lower[seed] && worker.ids()[i]<worker.ids()[seed]))seed=i;
        if(axis_lower[i]<axis_lower[axis_seed] || (axis_lower[i]==axis_lower[axis_seed] && worker.ids()[i]<worker.ids()[axis_seed]))axis_seed=i;
        if(constant_lower[i]<constant_lower[constant_seed] || (constant_lower[i]==constant_lower[constant_seed] && worker.ids()[i]<worker.ids()[constant_seed]))constant_seed=i;
        cheap_upper=std::min(cheap_upper,upper[i]);
        const auto exact=field.value(x)-worker.radii()[i];
        slack=std::min(slack,exact-lower[i]);
        if(lower[i]>exact || upper[i]<exact || axis_lower[i]>exact || constant_lower[i]>exact)throw std::runtime_error("Diagnostic bound violation");
      }
      const auto seed_upper=field.value(worker.points()[seed])-worker.radii()[seed];
      const auto axis_upper=field.value(worker.points()[axis_seed])-worker.radii()[axis_seed];
      const auto constant_upper=field.value(worker.points()[constant_seed])-worker.radii()[constant_seed];
      std::size_t oracle_candidates=0,seed_candidates=0,cheap_candidates=0,axis_candidates=0,constant_candidates=0;
      for(std::size_t i=0;i<1037;++i){oracle_candidates+=lower[i]<=actual.proxy;seed_candidates+=lower[i]<=seed_upper;cheap_candidates+=lower[i]<=cheap_upper;axis_candidates+=axis_lower[i]<=axis_upper;constant_candidates+=constant_lower[i]<=constant_upper;}
      if(!oracle_candidates || !seed_candidates)throw std::runtime_error("No retained candidate");
      rows[s]={{"sampled_row",index},{"oracle_upper_candidates",oracle_candidates},{"one_real_seed_candidates",seed_candidates},
        {"cheap_upper_candidates",cheap_candidates},{"axis_one_real_seed_candidates",axis_candidates},{"constant_one_real_seed_candidates",constant_candidates},{"minimum_lower_slack_m",slack}};
    }
  }catch(...){std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}});
  for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
  Json statistics;
  for(const auto* name:{"oracle_upper_candidates","one_real_seed_candidates","cheap_upper_candidates","axis_one_real_seed_candidates","constant_one_real_seed_candidates"}) {
    std::vector<std::size_t> values;for(const auto& r:rows)values.push_back(r.at(name));std::sort(values.begin(),values.end());
    double mean=0;for(auto v:values)mean+=double(v)/samples;
    statistics[name]={{"minimum",values.front()},{"median",(values[31]+values[32])/2.},{"p95",values[60]},{"maximum",values.back()},{"mean",mean}};
  }
  save(argv[2],{{"passed",true},{"states",samples},{"threads",8},{"sphere_queries_checked",samples*1037},
    {"diagnostic_roundoff_m",1e-8},{"axis_difference_envelope_m",p.h+1e-12},{"statistics",statistics},{"rows",rows},
    {"scope","Read-only candidate-count diagnostic using 64 evenly selected states from the saved 4096-state trial. No performance measurement, production pruning, field modification or mesh/FCL error acceptance. Floating-point bound certification remains required before production."}});
  munmap(const_cast<double*>(data),bytes);close(fd);std::cout<<statistics.dump(2)<<'\n';return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
