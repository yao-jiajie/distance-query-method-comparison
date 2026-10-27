#include "kinematics/kinematics.hpp"
#include "detail/profile.hpp"

namespace shua::detail {
void fk(const Model &m, const double *q, Scratch &s) {
  CORE_PROFILE_SCOPE(s, 1);
  for (size_t i = 0; i < m.joints.size(); ++i) {
    auto &n = m.joints[i];
    M e = exponential(n, n.kind ? q[n.q_index] : 0);
    s.prefix[i] = n.parent < 0 ? e : mul(s.prefix[n.parent], e);
    s.poses[i] = mul(mul(m.base, s.prefix[i]), matrix(n.home));
  }
}

} // namespace shua::detail
