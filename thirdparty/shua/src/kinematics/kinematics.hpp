#pragma once
#include "geometry/scratch.hpp"

namespace shua::detail {
void fk(const Model &m, const double *q, Scratch &s);

} // namespace shua::detail
