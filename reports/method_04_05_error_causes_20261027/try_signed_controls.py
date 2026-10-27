"""Probe a signed-control B-spline variant without changing the published field."""
import hashlib
import json
from pathlib import Path

import igl
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOMETRY = ROOT / 'artifacts/method_04/lse_2mm_50b0bea6367f/geometry.json'
records = json.loads((HERE / 'point_analysis.json').read_text())
h = .002
offsets = np.asarray([[x, y, z] for x in range(4) for y in range(4) for z in range(4)])
points = np.asarray([r['center_m'] for r in records])
u = points/h - .5
base = np.floor(u).astype(np.int64)-1
keys, inverse = np.unique((base[:, None, :]+offsets).reshape(-1, 3), axis=0, return_inverse=True)
control_points = (keys+.5)*h
controls = np.full(len(keys), np.inf)
parts = json.loads(GEOMETRY.read_text())['parts']
for part in parts:
    vertices = np.asarray(part['vertices_world_m'], dtype=np.float64)
    faces = np.asarray(part['triangles'], dtype=np.int64)
    unsigned = igl.signed_distance(control_points, vertices, faces, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
    inside = np.abs(igl.winding_number(vertices, faces, control_points)) > .5
    controls = np.minimum(controls, np.where(inside, -unsigned, unsigned))
# Clamp both signs. All stencils used below are strictly within the cap.
assert np.max(np.abs(controls)) < .2
controls = np.clip(controls, -.2, .2)
stencils = controls[inverse].reshape(len(records), 64)
results = []
for index, record in enumerate(records):
    t = u[index]-np.floor(u[index])
    weights = np.asarray([[(1-x)**3/6, (3*x**3-6*x*x+4)/6,
        (-3*x**3+3*x*x+3*x+1)/6, x**3/6] for x in t])
    combined = np.asarray([weights[0, x]*weights[1, y]*weights[2, z] for x, y, z in offsets])
    assert abs(combined.sum()-1) < 1e-14
    # No voxel-cover or global interpolation offset in this distance estimate.
    value = float(combined @ stencils[index])
    reference = record['exact_triangle_signed_distance_m']
    results.append(dict(source_method=record['method'], state_index=record['state_index'],
        sphere_id=record['sphere_id'], reference_center_distance_m=reference,
        original_bspline_center_value_m=record['bspline_value_m'],
        proposed_center_value_m=value, proposed_sphere_gap_m=value-record['radius_m'],
        center_abs_error_m=abs(value-reference)))
output = dict(scope='Bounded point feasibility probe; not a rebuilt field, state minimum or FCL acceptance',
    resolution_m=h, unique_control_points=len(keys), point_records=len(records),
    reference='Independent Float64 per-convex triangle distance with winding-number sign; minimum across 288 pieces',
    controls='Signed distance samples, no prefilter, no voxel input, no global downward bias',
    radius_and_margin_scope='Radius only subtracted in proposed_sphere_gap_m; no safety margin subtracted',
    max_center_abs_error_m=max(r['center_abs_error_m'] for r in results),
    mean_center_abs_error_m=float(np.mean([r['center_abs_error_m'] for r in results])),
    full_state_queries_performed=False, original_fields_modified=False,
    geometry_sha256=hashlib.sha256(GEOMETRY.read_bytes()).hexdigest(),
    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), records=results)
(HERE / 'signed_control_feasibility.json').write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n')
print(json.dumps({k: v for k, v in output.items() if k != 'records'}, ensure_ascii=False))
for row in results:
    print(row['state_index'], row['sphere_id'], 'error_mm', row['center_abs_error_m']*1000,
          'value_mm', row['proposed_center_value_m']*1000)
