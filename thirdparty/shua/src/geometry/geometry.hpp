#pragma once
#include "geometry/scratch.hpp"

namespace shua::detail {
void centers(const Model &m, Scratch &s);
void refit(const Model &m, Scratch &s);
double lower(const Box &a, const Box &b);

} // namespace shua::detail
