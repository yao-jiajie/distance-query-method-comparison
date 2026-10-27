"""Check remaining over-budget states at the new method's saved winning centers."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import igl
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
report = ROOT/'reports/method_05_bspline_signed_formal_20261027'
with gzip.open(OUT/'method_5/differences.csv.gz', 'rt') as stream:
    bad = {int(row['state_index']): row for row in csv.DictReader(stream) if float(row['environment_abs_error_m']) > .002}
with (report/'results.csv').open() as stream:
    rows = []
    for row in csv.DictReader(stream):
        index = int(row['state_index'])
        if index in bad:
            rows.append(row)
        if index >= max(bad):
            break
points = np.asarray([[float(row[f'query_{axis}_m']) for axis in 'xyz'] for row in rows])
cfg = json.loads((ROOT/'config/method_05_bspline_signed.json').read_text())
geometry_path = ROOT/cfg['geometry_json']
assert hashlib.sha256(geometry_path.read_bytes()).hexdigest() == cfg['source_geometry_sha256']
distances = np.full(len(rows), np.inf)
for part in json.loads(geometry_path.read_text())['parts']:
    v, f = np.asarray(part['vertices_world_m'], np.float64), np.asarray(part['triangles'], np.int64)
    unsigned = igl.signed_distance(points, v, f, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
    inside = np.abs(igl.winding_number(v, f, points)) > .5
    distances = np.minimum(distances, np.where(inside, -unsigned, unsigned))
selection = json.loads((ROOT/cfg['field_selection']).read_text())
field_path = ROOT/selection['field_metadata'];meta = json.loads(field_path.read_text())
lower, upper = np.asarray(meta['control_lower']), np.asarray(meta['control_upper_exclusive'])
nx, ny, nz = upper-lower
controls = np.memmap(field_path.parent/meta['data_file'], mode='r', dtype='<f8', shape=(nz,ny,nx))
result = []
for row, point, distance in zip(rows, points, distances):
    index = int(row['state_index']);radius = float(row['sphere_radius_m'])
    u = point/meta['resolution_m']-.5;base = np.floor(u).astype(int)-1-lower;t = u-np.floor(u)
    w = [[(1-x)**3/6,(3*x**3-6*x*x+4)/6,(-3*x**3+3*x*x+3*x+1)/6,x**3/6] for x in t]
    value = meta['cap_m']
    for x in range(4):
        for y in range(4):
            for z in range(4):
                value += (float(controls[base[2]+z,base[1]+y,base[0]+x])-meta['cap_m'])*w[0][x]*w[1][y]*w[2][z]
    assert abs(value-float(row['function_value_m'])) < 1e-14
    result.append(dict(state_index=index,sphere_id=int(row['winning_sphere_id']),
        fcl_global_gap_m=float(bad[index]['reference_environment_m']),
        bspline_global_gap_m=float(row['environment_proxy_m']),
        direct_triangle_gap_at_bspline_winner_m=float(distance-radius),
        same_point_bspline_triangle_error_m=abs(value-distance),scalar_stencil_reproduced=True))
output = dict(states=len(result),same_indices_as_methods_02_03=set(bad)=={64283,115180,123682,142441,238757,307057,648496},
    max_same_point_bspline_triangle_error_m=max(r['same_point_bspline_triangle_error_m'] for r in result),
    scope='Direct triangle reference at saved winning centers; not an independent global minimum across all spheres',
    field_metadata_sha256=selection['field_metadata_sha256'],source_geometry_sha256=cfg['source_geometry_sha256'],records=result)
(OUT/'remaining_state_diagnostics.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in output.items() if k!='records'},ensure_ascii=False))
