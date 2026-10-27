#include "local_tape.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
#include <immintrin.h>
extern "C" __m256d _ZGVdN4v_exp(__m256d);
extern "C" __m256d _ZGVdN4v_log1p(__m256d);
#endif
extern char **environ;

namespace rokae_demo::halfspace {
struct LocalTape::Native {
  using Function = double (*)(const double *, double *);
  void *handle = nullptr;
  Function function = nullptr;
  std::string directory;
  ~Native() {
    if (handle)
      dlclose(handle);
    if (!directory.empty()) {
      unlink((directory + "/kernel.cpp").c_str());
      unlink((directory + "/kernel.so").c_str());
      unlink((directory + "/compiler.log").c_str());
      rmdir(directory.c_str());
    }
  }
};
std::size_t LocalTape::bytes() const {
  return sizeof(*this) + instructions.capacity() * sizeof(Instruction) +
         children.capacity() * sizeof(int) +
         bulk_dependencies.capacity()*sizeof(unsigned char)+
         leaves.capacity() * sizeof(std::array<double, 4>);
}
void LocalTape::prepare_bulk_dependencies() {
  std::vector<unsigned char> masks(slots,0);
  bulk_dependencies.resize(instructions.size());
  for(std::size_t i=0;i<instructions.size();++i) {
    const auto& n=instructions[i];unsigned char mask=0;
    if(!n.op) {
      const auto& plane=leaves.at(n.leaf);
      for(int d=0;d<3;++d)if(plane[d]!=0)mask|=1u<<d;
    } else for(int k=n.begin;k<n.begin+n.count;++k)mask|=masks.at(children.at(k));
    bulk_dependencies[i]=mask;masks.at(n.destination)=mask;
  }
}
namespace {
double correction(const LocalTape::Instruction &n, double sum, double beta) {
  if (sum == 0)
    return n.zero_correction;
  return (n.op == 2 ? std::log1p(sum)
                    : std::log1p((n.original_count - 1 - sum) / (1 + sum))) /
         beta;
}
} // namespace
double LocalTape::value(const Vec3 &p, Buffers &b) const {
  ++calls;
  maybe_compile();
  std::shared_ptr<Native> kernel;
  {
    std::lock_guard<std::mutex> lock(jit_mutex);
    kernel = native;
  }
  b.scalar.resize(slots);
  if (kernel) {
    ++jit_calls;
    const double x[]{p.x, p.y, p.z};
    return kernel->function(x, b.scalar.data());
  }
  for (const auto &n : instructions) {
    if (n.op == 0) {
      const auto &l = leaves[n.leaf];
      b.scalar[n.destination] = l[0] * p.x + l[1] * p.y + l[2] * p.z - l[3];
      continue;
    }
    int chosen = n.begin;
    double anchor = b.scalar[children[chosen]];
    for (int k = chosen + 1; k < n.begin + n.count; ++k) {
      double v = b.scalar[children[k]];
      if (n.op == 2 ? v > anchor : v < anchor) {
        anchor = v;
        chosen = k;
      }
    }
    double sum = 0;
    for (int k = n.begin; k < n.begin + n.count; ++k)
      if (k != chosen) {
        double v = b.scalar[children[k]],
               scaled = beta * (n.op == 2 ? anchor - v : v - anchor);
        sum += scaled > 750 ? 0 : std::exp(-scaled);
      }
    b.scalar[n.destination] = anchor + correction(n, sum, beta);
  }
  return -b.scalar[root_slot];
}
ValueGradient LocalTape::gradient(const Vec3 &p, Buffers &b) const {
  b.gradient.resize(slots);
  for (const auto &n : instructions) {
    if (n.op == 0) {
      const auto &l = leaves[n.leaf];
      b.gradient[n.destination] = {l[0] * p.x + l[1] * p.y + l[2] * p.z - l[3],
                                   {l[0], l[1], l[2]}};
      continue;
    }
    int chosen = n.begin;
    double anchor = b.gradient[children[chosen]].value;
    for (int k = chosen + 1; k < n.begin + n.count; ++k) {
      double v = b.gradient[children[k]].value;
      if (n.op == 2 ? v > anchor : v < anchor) {
        anchor = v;
        chosen = k;
      }
    }
    auto g = b.gradient[children[chosen]].gradient;
    double sum = 0;
    for (int k = n.begin; k < n.begin + n.count; ++k)
      if (k != chosen) {
        const auto &c = b.gradient[children[k]];
        double scaled =
                   beta * (n.op == 2 ? anchor - c.value : c.value - anchor),
               w = scaled > 750 ? 0 : std::exp(-scaled);
        sum += w;
        g.x += w * c.gradient.x;
        g.y += w * c.gradient.y;
        g.z += w * c.gradient.z;
      }
    g.x /= 1 + sum;
    g.y /= 1 + sum;
    g.z /= 1 + sum;
    b.gradient[n.destination] = {anchor + correction(n, sum, beta), g};
  }
  const auto &v = b.gradient[root_slot];
  return {-v.value, {-v.gradient.x, -v.gradient.y, -v.gradient.z}};
}
bool LocalTape::simd_available() {
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
  return __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
__attribute__((target("avx2"))) static void
vector_four(const LocalTape &tape, const std::array<Vec3, 4> &p,
            std::array<double, 4> &out, LocalTape::Buffers &b) {
  b.batch.resize(tape.slots * 4);
  const auto x = _mm256_setr_pd(p[0].x, p[1].x, p[2].x, p[3].x),
             y = _mm256_setr_pd(p[0].y, p[1].y, p[2].y, p[3].y),
             z = _mm256_setr_pd(p[0].z, p[1].z, p[2].z, p[3].z);
  const auto zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1),
             beta = _mm256_set1_pd(tape.beta);
  for (const auto &n : tape.instructions) {
    __m256d result;
    if (n.op == 0) {
      const auto &l = tape.leaves[n.leaf];
      result = _mm256_sub_pd(
          _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(l[0]), x),
                                      _mm256_mul_pd(_mm256_set1_pd(l[1]), y)),
                        _mm256_mul_pd(_mm256_set1_pd(l[2]), z)),
          _mm256_set1_pd(l[3]));
    } else {
      auto anchor =
          _mm256_loadu_pd(b.batch.data() + 4 * tape.children[n.begin]);
      auto chosen = _mm256_set1_pd(n.begin);
      for (int k = n.begin + 1; k < n.begin + n.count; ++k) {
        auto v = _mm256_loadu_pd(b.batch.data() + 4 * tape.children[k]);
        auto mask = n.op == 2 ? _mm256_cmp_pd(v, anchor, _CMP_GT_OQ)
                              : _mm256_cmp_pd(v, anchor, _CMP_LT_OQ);
        anchor = _mm256_blendv_pd(anchor, v, mask);
        chosen = _mm256_blendv_pd(chosen, _mm256_set1_pd(k), mask);
      }
      auto sum = zero;
      for (int k = n.begin; k < n.begin + n.count; ++k) {
        auto v = _mm256_loadu_pd(b.batch.data() + 4 * tape.children[k]);
        auto scaled = _mm256_mul_pd(beta, n.op == 2 ? _mm256_sub_pd(anchor, v)
                                                    : _mm256_sub_pd(v, anchor));
        auto mask = _mm256_and_pd(
            _mm256_cmp_pd(chosen, _mm256_set1_pd(k), _CMP_NEQ_OQ),
            _mm256_cmp_pd(scaled, _mm256_set1_pd(750), _CMP_LE_OQ));
        if (_mm256_movemask_pd(mask)) {
          auto arg = _mm256_blendv_pd(zero, _mm256_sub_pd(zero, scaled), mask);
          auto w = _mm256_and_pd(_ZGVdN4v_exp(arg), mask);
          sum = _mm256_add_pd(sum, w);
        }
      }
      auto nonzero = _mm256_cmp_pd(sum, zero, _CMP_NEQ_OQ);
      auto c = _mm256_set1_pd(n.zero_correction);
      if (_mm256_movemask_pd(nonzero)) {
        auto arg =
            n.op == 2
                ? sum
                : _mm256_div_pd(
                      _mm256_sub_pd(_mm256_set1_pd(n.original_count - 1), sum),
                      _mm256_add_pd(one, sum));
        auto log = _ZGVdN4v_log1p(arg);
        c = _mm256_blendv_pd(c, _mm256_div_pd(log, beta), nonzero);
      }
      result = _mm256_add_pd(anchor, c);
    }
    _mm256_storeu_pd(b.batch.data() + 4 * n.destination, result);
  }
  auto result =
      _mm256_xor_pd(_mm256_loadu_pd(b.batch.data() + 4 * tape.root_slot),
                    _mm256_set1_pd(-0.));
  _mm256_storeu_pd(out.data(), result);
}
#endif
void LocalTape::four(const std::array<Vec3, 4> &p, std::array<double, 4> &out,
                     Buffers &b) const {
  if (simd && simd_available()) {
#if defined(__x86_64__) && defined(METHOD04_LIBMVEC)
    calls += 4;
    ++simd_groups;
    vector_four(*this, p, out, b);
    return;
#endif
  }
  for (int i = 0; i < 4; ++i)
    out[i] = value(p[i], b);
}
void LocalTape::maybe_compile() const {
  if (!jit_enabled || !jit_budget || instructions.size() > jit_max_nodes ||
      calls.load() < jit_min_calls)
    return;
  std::lock_guard<std::mutex> lock(jit_mutex);
  if (jit_attempted)
    return;
  jit_attempted = true;
  std::lock_guard<std::mutex> budget(jit_budget->mutex);
  if (jit_budget->kernels >= jit_budget->maximum_kernels)
    return;
  const auto started = std::chrono::steady_clock::now();
  auto kernel = std::make_shared<Native>();
  char pattern[] = "/tmp/method04-lse-jit-XXXXXX";
  const char *directory = mkdtemp(pattern);
  if (!directory) {
    ++jit_budget->failures;
    return;
  }
  kernel->directory = directory;
  const auto source = kernel->directory + "/kernel.cpp",
             binary = kernel->directory + "/kernel.so",
             log = kernel->directory + "/compiler.log";
  {
    std::ofstream stream(source);
    stream << "#include <cmath>\nextern \"C\" double evaluate(const double* "
              "p,double* v){\n"
           << std::hexfloat;
    for (const auto &n : instructions) {
      if (n.op == 0) {
        auto l = leaves[n.leaf];
        stream << "v[" << n.destination << "]=" << l[0] << "*p[0]+" << l[1]
               << "*p[1]+" << l[2] << "*p[2]-(" << l[3] << ");\n";
        continue;
      }
      stream << "{int chosen=0;double a=v[" << children[n.begin] << "],s=0;\n";
      for (int k = 1; k < n.count; ++k)
        stream << "{double b=v[" << children[n.begin + k] << "];if(b"
               << (n.op == 2 ? ">" : "<") << "a){a=b;chosen=" << k << ";}}\n";
      for (int k = 0; k < n.count; ++k)
        stream << "if(chosen!=" << k << "){double b=v[" << children[n.begin + k]
               << "],g=" << beta << "*(" << (n.op == 2 ? "a-b" : "b-a")
               << ");s+=(g>750?0:std::exp(-g));}\n";
      stream << "v[" << n.destination << "]=a+(s==0?" << n.zero_correction
             << ":"
             << (n.op == 2
                     ? "std::log1p(s)"
                     : "std::log1p((" + std::to_string(n.original_count - 1) +
                           "-s)/(1+s))")
             << "/" << beta << ");}\n";
    }
    stream << "return -v[" << root_slot << "]; }\n";
  }
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_addopen(&actions, 1, log.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC, 0600);
  posix_spawn_file_actions_adddup2(&actions, 1, 2);
  std::vector<std::string> arguments{"c++",
                                     "-std=c++17",
                                     "-O2",
                                     "-shared",
                                     "-fPIC",
                                     "-fno-fast-math",
                                     "-ffp-contract=off",
                                     source,
                                     "-o",
                                     binary,
                                     "-lm"};
  std::vector<char *> argv;
  for (auto &a : arguments)
    argv.push_back(a.data());
  argv.push_back(nullptr);
  pid_t pid;
  int status = 0;
  const int error =
      posix_spawnp(&pid, "c++", &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  if (!error) {
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
  }
  if (!error && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
    std::ifstream size(binary, std::ios::binary | std::ios::ate);
    auto bytes = size ? static_cast<std::size_t>(size.tellg()) : 0;
    if (bytes && jit_budget->bytes + bytes <= jit_budget->maximum_bytes) {
      kernel->handle = dlopen(binary.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (kernel->handle) {
        kernel->function = reinterpret_cast<Native::Function>(
            dlsym(kernel->handle, "evaluate"));
        if (kernel->function) {
          native = kernel;
          ++jit_budget->kernels;
          jit_budget->bytes += bytes;
        }
      }
    }
  }
  if (!native)
    ++jit_budget->failures;
  jit_budget->seconds +=
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
}
} // namespace rokae_demo::halfspace
