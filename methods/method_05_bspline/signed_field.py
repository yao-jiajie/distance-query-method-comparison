"""Independent signed geometric samples for the half-cell B-spline lattice."""
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import igl
import numpy as np
from scipy.spatial import ConvexHull


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def geometry(path):
    parts = json.loads(Path(path).read_text())['parts']
    parsed, vertices, faces, offset = [], [], [], 0
    for part in parts:
        v, f = np.asarray(part['vertices_world_m'], np.float64), np.asarray(part['triangles'], np.int64)
        planes = ConvexHull(v).equations
        parsed.append((v, f, planes, np.array([v.min(axis=0), v.max(axis=0)])))
        vertices.append(v); faces.append(f+offset); offset += len(v)
    return parsed, np.vstack(vertices), np.vstack(faces)


def worker_init(geometry_path, output, dims, origin, spacing, cap):
    global V, F, TREE, PAYLOAD, DIMS, ORIGIN, SPACING, CAP
    _, V, F = geometry(geometry_path)
    TREE = igl.AABB(); TREE.init(V, F)
    DIMS, ORIGIN, SPACING, CAP = np.asarray(dims), np.asarray(origin), spacing, cap
    PAYLOAD = np.memmap(output, dtype='<f8', mode='r+', shape=(int(np.prod(DIMS)),))


def worker_chunk(bounds):
    begin, end = bounds
    i = np.arange(begin, end, dtype=np.int64)
    keys = np.column_stack((i % DIMS[0], (i//DIMS[0]) % DIMS[1], i//(DIMS[0]*DIMS[1])))
    points = ORIGIN + keys*SPACING
    distance = np.sqrt(TREE.squared_distance(V, F, points)[0])
    PAYLOAD[begin:end] = np.minimum(CAP, distance)
    return end-begin


def direct_signed(points, parsed, vertices, faces):
    tree = igl.AABB(); tree.init(vertices, faces)
    values = np.sqrt(tree.squared_distance(vertices, faces, points)[0])
    for _, _, planes, bounds in parsed:
        chosen = np.flatnonzero(np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1))
        if not len(chosen):
            continue
        depth = np.max(points[chosen] @ planes[:, :3].T+planes[:, 3], axis=1)
        inside = depth <= 0
        take = chosen[inside]
        values[take] = np.minimum(values[take], depth[inside])
    return values


def audit(parsed, vertices, faces, origin, dims, h):
    rng = np.random.default_rng(20261027)
    points = [origin+rng.random((512, 3))*(dims-1)*h]
    for v, f, _, _ in parsed:
        triangle = v[f[int(rng.integers(len(f)))]]
        center = triangle.mean(axis=0)
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        normal /= np.linalg.norm(normal)
        points.append(np.vstack((v.mean(axis=0), center, center+normal*1e-6, center-normal*1e-6)))
    points = np.vstack(points)
    values = direct_signed(points, parsed, vertices, faces)
    reference = np.full(len(points), np.inf)
    for v, f, _, _ in parsed:
        unsigned = igl.signed_distance(points, v, f, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
        inside = np.abs(igl.winding_number(v, f, points)) > .5
        reference = np.minimum(reference, np.where(inside, -unsigned, unsigned))
    error = float(np.max(np.abs(values-reference)))
    if error > 1e-7:
        raise ValueError(f'Independent geometry algorithm audit failed: {error}')
    return dict(points=len(points), max_abs_error_m=error,
        reference='Per-convex unsigned triangle distance and generalized winding-number sign',
        scope='Deterministic random, interior and surface-offset points; not every control')


def build(request):
    started = time.perf_counter()
    out = Path(request['field_directory'])
    payload = out/'controls.float64.partial'
    if payload.exists() or (out/'controls.float64.bin').exists():
        raise ValueError('Signed builder does not overwrite controls')
    source = Path(request['geometry_json'])
    if sha(source) != request['source_geometry_sha256']:
        raise ValueError('Geometry identity changed')
    lower, upper = np.asarray(request['control_lower']), np.asarray(request['control_upper_exclusive'])
    dims = upper-lower
    h, cap = request['resolution_m'], request['cap_m']
    origin = (lower+.5)*h
    count, chunk = int(np.prod(dims)), request['build_chunk_points']
    if request['threads'] != 8 or count*8 > request['max_output_bytes'] or np.any(dims < 4):
        raise ValueError('Signed field scope/worker/output budget mismatch')
    def progress(phase, **extra):
        value = dict(complete=False, phase=phase, control_count=count, **extra)
        save(out/'progress.json', value)
        print(json.dumps(value), flush=True)
    progress('geometry_preparation')
    parsed, vertices, faces = geometry(source)
    prep_seconds = time.perf_counter()-started
    t = time.perf_counter()
    validation = audit(parsed, vertices, faces, origin, dims, h)
    validation_seconds = time.perf_counter()-t
    save(out/'geometry_audit.json', validation)
    with payload.open('xb') as stream:
        stream.truncate(count*8)
    t = time.perf_counter(); last = t; completed = 0
    bounds = ((i, min(i+chunk, count)) for i in range(0, count, chunk))
    with mp.get_context('spawn').Pool(8, initializer=worker_init,
            initargs=(str(source), str(payload), dims.tolist(), origin.tolist(), h, cap)) as pool:
        for done in pool.imap_unordered(worker_chunk, bounds, chunksize=1):
            completed += done; now = time.perf_counter()
            if now-last >= 10 or completed == count:
                progress('unsigned_control_sampling', completed=completed, total=count,
                    elapsed_seconds=now-t, workers=8)
                last = now
    unsigned_seconds = time.perf_counter()-t
    data = np.memmap(payload, dtype='<f8', mode='r+', shape=(int(dims[2]), int(dims[1]), int(dims[0])))
    t = time.perf_counter()
    for part_index, (_, _, planes, box) in enumerate(parsed):
        lo = np.maximum(0, np.ceil((box[0]-origin)/h).astype(np.int64))
        hi = np.minimum(dims-1, np.floor((box[1]-origin)/h).astype(np.int64))
        size = hi-lo+1
        if np.all(size > 0):
            volume = int(np.prod(size))
            for begin in range(0, volume, chunk):
                i = np.arange(begin, min(volume, begin+chunk), dtype=np.int64)
                keys = np.column_stack((i % size[0], (i//size[0]) % size[1], i//(size[0]*size[1])))+lo
                points = origin+keys*h
                depth = np.full(len(points), -np.inf)
                for plane in planes:
                    depth = np.maximum(depth, points @ plane[:3]+plane[3])
                inside = depth <= 0
                x, y, z = keys[inside].T
                data[z, y, x] = np.minimum(data[z, y, x], depth[inside])
        if part_index % 16 == 0 or part_index+1 == len(parsed):
            progress('signed_control_interiors', completed_parts=part_index+1, total_parts=len(parsed))
    sign_seconds = time.perf_counter()-t
    t = time.perf_counter(); data.flush(); flush_seconds = time.perf_counter()-t
    flat = data.reshape(-1)
    minimum, maximum = float('inf'), -float('inf')
    for begin in range(0, count, chunk):
        values = flat[begin:begin+chunk]
        if not np.all(np.isfinite(values)):
            raise ValueError('Nonfinite signed controls')
        minimum, maximum = min(minimum, float(values.min())), max(maximum, float(values.max()))
    del flat, data
    final = out/'controls.float64.bin'
    payload.replace(final)
    metadata = dict(complete=True, field_kind='static_signed_distance_bspline',
        dtype='float64', axis_order='z,y,x; x contiguous', data_file=final.name,
        data_sha256=sha(final), resolution_m=h, cap_m=cap,
        cover_radius_m=0., interpolation_correction_m=0., numerical_guard_m=0.,
        negative_distance_truncated=False, control_lower=lower.tolist(),
        control_upper_exclusive=upper.tolist(), control_count=count, field_bytes=count*8,
        whole_dataset_field=True, construction_scope='whole_dataset_controls',
        field_definition='Cubic uniform B-spline of independently sampled min per-convex signed Euclidean distance; positive controls capped at R, negative controls untruncated',
        coordinate_policy='p_k=(k+0.5)*h, origin0', distance_is_conservative_lower_bound=False,
        geometry_parts=len(parsed), source_geometry_sha256=sha(source),
        sampling_geometry_preparation_seconds=prep_seconds, geometry_audit_seconds=validation_seconds,
        unsigned_control_sampling_seconds=unsigned_seconds, signed_interiors_seconds=sign_seconds,
        output_flush_seconds=flush_seconds, builder_elapsed_seconds=time.perf_counter()-started,
        min_m=minimum, max_m=maximum, threads=8, builder_parallelism='8 processes for unsigned distances; serial convex interior sign pass',
        numpy=importlib.metadata.version('numpy'), libigl=importlib.metadata.version('libigl'),
        mesh_to_occupancy_seconds_this_run=0., source_occupancy_reused=False,
        source_distance_fields_reused=False, error_validation_performed=False,
        algorithm_validation=validation)
    save(out/'field.unsealed.json', metadata)
    save(out/'progress.json', dict(complete=True, phase='signed_controls_built', completed=count, total=count))


if __name__ == '__main__':
    build(json.loads(Path(sys.argv[1]).read_text()))
