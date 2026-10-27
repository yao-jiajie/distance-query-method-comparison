#pragma once
#include "lse.h"
#include "sphere_minimum.h"
#include "spatial_bounds.h"
#include <rokae_demo/region_pruned_smooth_tree.hpp>

namespace method04 {
// One immutable field and one byte-bounded plan cache are shared by the eight
// outer workers. Every caller owns its values, gradients and statistics.
class AcceleratedQuery {
public:
  struct Workspace {
    H::ValueBatchWorkspace batch;
    H::RegionPrunedSmoothTree::Workspace regional;
    H::RegionPruningStatistics totals;
    std::vector<H::Vec3> points;
    std::vector<double> values;
    std::vector<double> lower;
    double value_seconds=0, gradient_seconds=0, bounds_seconds=0;
    SpatialBounds::Statistics bound_statistics;
    Workspace(const H::SmoothTree &field,
              const H::RegionPrunedSmoothTree &regions)
        : batch(field.makeValueBatchWorkspace(1)),
          regional(regions.makeWorkspace()) {}
  };
  AcceleratedQuery(const Field &, const Json &);
  std::unique_ptr<Workspace> workspace() const;
  void evaluate(const std::vector<H::Vec3> &, std::vector<double> &,
                Workspace &) const;
  H::ValueGradient gradient(const H::Vec3 &, std::vector<H::ValueGradient> &,
                            Workspace &) const;
  using RegionSession=H::RegionPrunedSmoothTree::RegionSession;
  RegionSession prepare_region(const H::Vec3&,const H::Vec3&,double tail_budget=0,
                               const RegionSession* parent=nullptr,bool compile=true) const;
  H::RegionPruningStatistics compile_region(RegionSession& session) const {
    return regions_.compileRegion(session);
  }
  void evaluate_region(const std::vector<H::Vec3>&,std::vector<double>&,Workspace&,const RegionSession&) const;
  Json cache_statistics() const;
  void lower_bounds(const std::vector<H::Vec3>&, Workspace&) const;
  Json profile(const Workspace&) const;
  void clear_cache() const { regions_.clearCache(); if(bounds_) bounds_->clear(); }
  void persistence_enabled(bool value) const { regions_.persistenceEnabled(value); }
  static Json statistics(const H::RegionPruningStatistics &);

private:
  H::SmoothTree fast_;
  const H::SmoothTree &checked_;
  H::RegionPrunedSmoothTree regions_;
  bool regional_;
  bool trusted_math_;
  H::RegionPruningOptions options_;
  double value_offset_m_;
  std::unique_ptr<SpatialBounds> bounds_;
};
int acceleration_check(const Json &);
int export_sphere_query_points(const Json &);
int sphere_minimum_check(const Json &);
} // namespace method04
