#pragma once
#include "detail/common.hpp"

namespace shua::detail {
inline M identity() {
  M m{};
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}
inline M matrix(const double *p) {
  M m;
  std::copy(p, p + 16, m.begin());
  return m;
}
inline M mul(const M &a, const M &b) {
  M c = identity();
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c[4 * i + j] = 0;
      for (int k = 0; k < 3; ++k)
        c[4 * i + j] += a[4 * i + k] * b[4 * k + j];
    }
    c[4 * i + 3] = a[4 * i + 3];
    for (int k = 0; k < 3; ++k)
      c[4 * i + 3] += a[4 * i + k] * b[4 * k + 3];
  }
  return c;
}
inline void rigid(const double *p) {
  for (int i = 0; i < 16; ++i)
    require(std::isfinite(p[i]), "nonfinite transform");
  require(std::abs(p[12]) + std::abs(p[13]) + std::abs(p[14]) +
                  std::abs(p[15] - 1) <
              1e-9,
          "invalid homogeneous row");
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double v = 0;
      for (int k = 0; k < 3; ++k)
        v += p[4 * k + i] * p[4 * k + j];
      require(std::abs(v - (i == j)) < 1e-8, "rotation must be orthonormal");
    }
  double det = p[0] * (p[5] * p[10] - p[6] * p[9]) -
               p[1] * (p[4] * p[10] - p[6] * p[8]) +
               p[2] * (p[4] * p[9] - p[5] * p[8]);
  require(std::abs(det - 1) < 1e-8, "rotation must be proper");
}
inline M exponential(const shua_node_v1 &n, double q) {
  M t = identity();
  if (n.kind == 0)
    return t;
  if (n.kind == 2) {
    for (int i = 0; i < 3; ++i)
      t[4 * i + 3] = n.twist[i + 3] * q;
    return t;
  }
  const double *w = n.twist;
  double K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0}, K2[9]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        K2[3 * i + j] += K[3 * i + k] * K[3 * k + j];
  double s = std::sin(q), c = 1 - std::cos(q), v = q - s;
  if (std::abs(q) < 1e-4) {
    double q2 = q * q;
    c = q2 * (.5 - q2 / 24 + q2 * q2 / 720);
    v = q * q2 * (1. / 6 - q2 / 120 + q2 * q2 / 5040);
  }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      int k = 3 * i + j;
      t[4 * i + j] += s * K[k] + c * K2[k];
      t[4 * i + 3] += ((i == j ? q : 0) + c * K[k] + v * K2[k]) * w[3 + j];
    }
  return t;
}

} // namespace shua::detail
