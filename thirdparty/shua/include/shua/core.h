#ifndef SHUA_CORE_V1_H
#define SHUA_CORE_V1_H
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#ifdef SHUA_CORE_BUILD
#define SHUA_CORE_API __declspec(dllexport)
#else
#define SHUA_CORE_API __declspec(dllimport)
#endif
#else
#define SHUA_CORE_API
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* ABI 1. All matrices row-major T_A_B, meters/radians. All descriptors copied
 * at compile, grid values borrowed immutable until context destruction.
 * Grid metadata copied at context construction. No CUDA public types.
 * Error codes: 0 success, 1 invalid argument, 2 unsupported calibration,
 * 3 context busy, 4 internal error. error() is thread-local until next call. */
typedef struct shua_node_v1 {
  int64_t id;
  int32_t parent, q_index, kind, reserved;
  double twist[6], home[16];
} shua_node_v1;
typedef struct shua_body_v1 {
  int64_t id, robot_id, link_id;
  int32_t node, reserved;
  double transform[16];
} shua_body_v1;
typedef struct shua_sphere_v1 {
  int64_t id;
  int32_t body, reserved;
  double center[3];
  float radius;
  uint32_t padding;
} shua_sphere_v1;
/* kind=0 sphere group pair; kind=1 group/map. category=0 external, 1 self.
 * body_a/body_b are indices; map_id is stable ID, used for kind=1. */
typedef struct shua_pair_v1 {
  /* Pair/body/sphere/map stable IDs are nonnegative; -1 is absent witness. */
  int64_t id, map_id;
  int32_t body_a, body_b, kind, category;
} shua_pair_v1;
typedef struct shua_model_desc_v1 {
  uint32_t abi_version, struct_size;
  uint64_t model_id, revision;
  uint64_t dof, node_count, body_count, sphere_count, pair_count;
  double base[16];
  const shua_node_v1 *nodes;
  const shua_body_v1 *bodies;
  const shua_sphere_v1 *spheres;
  const shua_pair_v1 *pairs;
  /* nonzero flexibility rejected; zero/empty explicitly rigid. */
  const double *flexibility;
  uint64_t flexibility_count;
} shua_model_desc_v1;
typedef struct shua_map_v1 {
  int64_t id;
  const float *values;
  uint64_t value_count;
  int32_t nx, ny, nz, reserved;
  float origin[3], resolution;
  double max_error, rms_error;
} shua_map_v1;
/* Fixed-step compressed field: two signed INT16 codes in each int32 word,
 * low code first, x-fast ordering. Decode = float(code) * 0.0001f;
 * -32768 denotes an invalid node. word_count must be ceil(nx*ny*nz/2),
 * including padding for odd node counts. Words are borrowed immutable until
 * context destruction; no FP32 source or decoded grid is retained. */
typedef struct shua_map_int16_v1 {
  uint32_t abi_version, struct_size;
  int64_t id;
  const int32_t *words;
  uint64_t word_count;
  int32_t nx, ny, nz, reserved;
  float origin[3], resolution;
  double max_error, rms_error;
} shua_map_int16_v1;
/* Independent variable-step descriptor. Existing shua_map_int16_v1 remains
 * fixed at 0.0001f. step_m is explicit, finite and positive; invalid code
 * -32768 remains invalid at every step. Extreme decoded arithmetic that
 * overflows follows the usual Unknown behavior. */
typedef struct shua_map_int16_step_v1 {
  uint32_t abi_version, struct_size;
  int64_t id;
  const int32_t *words;
  uint64_t word_count;
  int32_t nx, ny, nz, reserved;
  float origin[3], resolution;
  double max_error, rms_error;
  float step_m;
  uint32_t step_reserved;
} shua_map_int16_step_v1;
typedef struct shua_config_v1 {
  uint32_t abi_version, struct_size;
  int32_t calculate_collision, calculate_self_collision, calculate_distance,
      calculate_contacts;
  uint64_t num_max_contacts;
  double distance_threshold, self_distance_threshold;
  int32_t compute_distance_early_exit, reserved;
} shua_config_v1;
/* strategy=0 Serial, 1 Parallel, 2 Auto (currently conservative serial).
 * budget=0 context default; budget=1 always direct serial. */
typedef struct shua_batch_options_v1 {
  uint32_t abi_version, struct_size;
  int32_t strategy, budget, stop_batch_on_invalid, reserved;
} shua_batch_options_v1;
typedef struct shua_witness_v1 {
  int64_t pair_id, body_a, body_b, sphere_a, sphere_b, map_id;
} shua_witness_v1;
typedef struct shua_contact_v1 {
  shua_witness_v1 witness;
  double distance, threshold, point_a[3], point_b[3], direction[3];
  int32_t direction_valid, source; /* source=0 analytic, 1 EstimatedFromField */
} shua_contact_v1;
typedef struct shua_result_v1 {
  uint64_t model_id, revision;
  /* status=0 Safe, 1 Collision, 2 Unknown, 3 Skipped. reason bit 1=unknown map,
   * bit 2=early exit, bit 4=batch cancellation, bit 8=numeric overflow.
   * NaN distance means unrequested.
   */
  int32_t status, checked, distance_computed, distance_complete;
  int32_t coverage_complete, contacts_complete, reason, reserved;
  double minimum_distance, minimum_clearance;
  shua_witness_v1 distance_witness, clearance_witness;
  uint64_t contact_count, checks;
} shua_result_v1;
SHUA_CORE_API const char *shua_v1_error(void);
SHUA_CORE_API int shua_v1_compile(const shua_model_desc_v1 *, void **model);
SHUA_CORE_API void shua_v1_model_destroy(void *);
SHUA_CORE_API int shua_v1_context_create(void *model, const shua_map_v1 *,
                                         uint64_t map_count, uint32_t workers,
                                         void **context);
SHUA_CORE_API void shua_v1_context_destroy(void *);
/* Exact nearest-node rejection on immutable borrowed FP32 maps. Disabled in
 * the raw C context until enabled here. Prepares a conservative bound from
 * actual adjacent node differences; no ideal-ESDF assumption is required.
 * Unsupported maps/environments and contact queries use the original sampler.
 * INT16 filtering, when enabled, takes precedence. Cached bounds survive
 * disabling and require immutable map storage for the context's lifetime. */
SHUA_CORE_API int shua_v1_context_set_nearest_filter(void *, int32_t enabled);
/* Six uint64 values: enabled, maps, prepared maps, preprocessing nanoseconds,
 * tested SIMD lanes, skipped SIMD lanes. Counters accumulate across queries. */
SHUA_CORE_API int shua_v1_context_nearest_info(void *, uint64_t *, uint64_t count);
/* Maximum states per native dispatch; 0 keeps the whole request in one
 * dispatch. All inputs are validated before any chunk executes. Result order,
 * contact strides and stop_batch_on_invalid apply to the entire request. */
SHUA_CORE_API int shua_v1_context_set_batch_size(void *, uint64_t states);
/* Explicit mixed storage constructor. Map IDs must be unique across both
 * arrays. Passing zero FP32 maps creates a pure compressed-map context. */
SHUA_CORE_API int shua_v1_context_create_mixed(void *model,
    const shua_map_v1 *fp32_maps, uint64_t fp32_count,
    const shua_map_int16_v1 *int16_maps, uint64_t int16_count,
    uint32_t workers, void **context);
SHUA_CORE_API int shua_v1_context_create_mixed_step(void *model,
    const shua_map_v1 *fp32_maps, uint64_t fp32_count,
    const shua_map_int16_step_v1 *int16_maps, uint64_t int16_count,
    uint32_t workers, void **context);
/* Optional exact INT16 candidate filter applies only to borrowed FP32 maps;
 * direct INT16 maps bypass it and do not require any FP32 source.
 * auxiliary INT16 storage is per context and retained until context destruction.
 * Disabled by default. Only complete distance queries without contacts use it.
 * Other modes, unsupported maps and floating-point environments fall back to
 * the FP32 path. No approximate value is published as a distance or witness. */
SHUA_CORE_API int shua_v1_context_set_int16_filter(void *, int32_t enabled);
/* Ten uint64 values: enabled, FP32 borrowed bytes, INT16 allocated bytes,
 * quantization metadata bytes, encoded map count, preprocessing nanoseconds,
 * filter groups, skipped lanes, refined lanes, total map count. */
SHUA_CORE_API int shua_v1_context_int16_info(void *, uint64_t *, uint64_t count);
SHUA_CORE_API int shua_v1_reserve(void *, uint64_t max_states,
                                  uint64_t contacts_per_state);
/* q strides are in double elements. q is (states,dof), inner stride 1.
 * Results have states slots, contacts has states*contact_stride slots.
 * All inputs and outputs disjoint; contacts may be NULL only when disabled.
 * Complete validation occurs before any output is modified. */
SHUA_CORE_API int shua_v1_query_batch(void *, const double *q, uint64_t states,
                                      uint64_t dof, uint64_t row_stride,
                                      const shua_config_v1 *,
                                      const shua_batch_options_v1 *,
                                      shua_result_v1 *, shua_contact_v1 *,
                                      uint64_t contact_stride);
SHUA_CORE_API int shua_v1_link_poses(void *, const double *q, uint64_t dof,
                                     double *poses, uint64_t pose_count);
SHUA_CORE_API int shua_v1_sphere_centers(void *, const double *q, uint64_t dof,
                                         float *centers, uint64_t sphere_count);
/* complete input ordering equals compile descriptor sphere ordering. */
SHUA_CORE_API int shua_v1_query_centers(void *, const float *centers,
                                        uint64_t sphere_count,
                                        const shua_config_v1 *,
                                        shua_result_v1 *, shua_contact_v1 *,
                                        uint64_t contact_capacity);
#ifdef __cplusplus
}
#endif
#endif
