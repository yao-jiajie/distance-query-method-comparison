"""Build the pinned SHUA min-of-convex FP32 field from runtime FCL geometry."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import time

import igl
import numpy as np
from scipy.spatial import ConvexHull

_worker_tree = _worker_vertices = _worker_faces = _worker_flat = None
_worker_dims = _worker_origin = _worker_spacing = None


def _unsigned_worker_init(directory, preflight):
    global _worker_tree, _worker_vertices, _worker_faces, _worker_flat
    global _worker_dims, _worker_origin, _worker_spacing
    directory = Path(directory)
    parts = json.loads((directory/'geometry.json').read_text())['parts']
    vertices, faces, offset = [], [], 0
    for part in parts:
        v = np.asarray(part['vertices_world_m'], np.float64)
        vertices.append(v); faces.append(np.asarray(part['triangles'], np.int64)+offset); offset += len(v)
    _worker_vertices = np.vstack(vertices); _worker_faces = np.vstack(faces)
    _worker_tree = igl.AABB(); _worker_tree.init(_worker_vertices, _worker_faces)
    _worker_flat = np.memmap(directory/'field.float32.bin', mode='r+', dtype=np.float32,
                             shape=(preflight['grid_points'],))
    _worker_dims = np.asarray(preflight['dims_xyz'], np.int64)
    _worker_origin = np.asarray(preflight['origin_m'], np.float64)
    _worker_spacing = preflight['resolution_m']


def _unsigned_worker_chunk(bounds):
    begin, end = bounds; dims = _worker_dims
    indices = np.arange(begin, end, dtype=np.int64)
    ijk = np.column_stack([indices % dims[0], (indices//dims[0]) % dims[1], indices//(dims[0]*dims[1])])
    points = _worker_origin + ijk*_worker_spacing
    _worker_flat[begin:end] = np.sqrt(_worker_tree.squared_distance(_worker_vertices, _worker_faces, points)[0]).astype(np.float32)
    return end-begin


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build(directory, request):
    directory = Path(directory)
    metadata_path = directory / 'field.json'
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text())
        if meta.get('complete') and meta['field_cache_key'] == request['field_cache_key']:
            if sha(directory / meta['data_file']) != meta['data_sha256']:
                raise ValueError('Cached map checksum changed')
            for name, key in [('geometry.json', 'source_geometry_sha256'), ('model.json', 'source_model_sha256'), ('preflight.json', 'source_preflight_sha256')]:
                if sha(directory/name) != meta[key]:
                    raise ValueError('Cached map source changed: '+name)
            return meta
        raise ValueError('Existing field is incomplete or belongs to other inputs')
    pre = json.loads((directory / 'preflight.json').read_text())
    n = pre['grid_points']
    mem = {key: int(value.split()[0]) * 1024 for key, value in
           (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}
    available = mem['MemAvailable']
    workspace = request['builder_workspace_per_worker_bytes']
    requested_workers = request['builder_workers']
    affordable_workers = max(0, (available-request['memory_reserve_bytes']-pre['field_bytes'])//workspace)
    builder_workers = min(requested_workers, affordable_workers)
    memory_limit = min(request['max_field_bytes'], max(0, available - request['memory_reserve_bytes'] - workspace))
    save(directory / 'memory_preflight.json', {'field_bytes': pre['field_bytes'],
         'available_bytes': available, 'max_field_bytes': request['max_field_bytes'],
         'reserve_bytes': request['memory_reserve_bytes'], 'builder_workers': builder_workers,
         'estimated_workspace_per_worker_bytes': workspace, 'fits': pre['field_bytes'] <= memory_limit and builder_workers>=1,
         'policy': 'bounded worker count and point chunks; shared mmap output; no automatic resolution changes'})
    if pre['field_bytes'] > memory_limit or builder_workers<1 or not pre['within_int32_gather']:
        raise MemoryError(f"2mm map needs {pre['field_bytes'] / 1024**3:.3f} GiB; current field budget {memory_limit / 1024**3:.3f} GiB")
    started = time.perf_counter()
    geometry = json.loads((directory / 'geometry.json').read_text())
    parts, all_v, all_f, audits = [], [], [], []
    offset = 0
    for part in geometry['parts']:
        v = np.asarray(part['vertices_world_m'], dtype=np.float64)
        f = np.asarray(part['triangles'], dtype=np.int64)
        area = np.linalg.norm(np.cross(v[f[:, 1]]-v[f[:, 0]], v[f[:, 2]]-v[f[:, 0]]), axis=1)
        if np.any(area <= 1e-18):
            raise ValueError('Degenerate runtime FCL triangle: ' + part['id'])
        planes = ConvexHull(v).equations
        residual = float(np.max(v @ planes[:, :3].T + planes[:, 3]))
        if residual > 1e-8:
            raise ValueError('Runtime convex plane residual is too large')
        parts.append((v, f, planes, np.array([v.min(axis=0), v.max(axis=0)])))
        all_v.append(v); all_f.append(f + offset); offset += len(v)
        audits.append({'id': part['id'], 'vertices': len(v), 'triangles': len(f),
                       'hull_max_vertex_residual_m': residual})
    vertices, faces = np.vstack(all_v), np.vstack(all_f)
    tree = igl.AABB(); tree.init(vertices, faces)
    preparation_seconds = time.perf_counter() - started
    dims = np.asarray(pre['dims_xyz'], dtype=np.int64)
    origin = np.asarray(pre['origin_m'], dtype=np.float64)
    spacing = pre['resolution_m']; chunk = request['build_chunk_points']

    def unsigned(points):
        return np.sqrt(tree.squared_distance(vertices, faces, points)[0])

    def exact(points):
        distance = unsigned(points)
        for _, _, planes, bounds in parts:
            selection = np.flatnonzero(np.all((points >= bounds[0]) & (points <= bounds[1]), axis=1))
            if not len(selection):
                continue
            depth = np.max(points[selection] @ planes[:, :3].T + planes[:, 3], axis=1)
            inside = depth <= 0
            take = selection[inside]
            distance[take] = np.minimum(distance[take], depth[inside])
        return distance

    check_start = time.perf_counter()
    rng = np.random.default_rng(20261023)
    probes = [origin + rng.random((512, 3)) * (dims - 1) * spacing]
    for v, f, _, _ in parts:
        tri = v[f[int(rng.integers(len(f)))]]
        center = tri.mean(axis=0)
        normal = np.cross(tri[1]-tri[0], tri[2]-tri[0]); normal /= np.linalg.norm(normal)
        probes.append(np.vstack([v.mean(axis=0), center, center + normal*1e-6, center - normal*1e-6]))
    points = np.vstack(probes)
    ours = exact(points)
    reference = np.full(len(points), np.inf)
    for v, f, _, _ in parts:
        unsigned_reference = igl.signed_distance(points, v, f, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
        winding = np.abs(igl.winding_number(v, f, points))
        reference = np.minimum(reference, np.where(winding > .5, -unsigned_reference, unsigned_reference))
    error = np.abs(reference - ours)
    validation = {'probes': len(points), 'max_abs_error_m': float(error.max()),
                  'sign_disagreements_beyond_1e_8': int(np.sum((ours*reference < 0) & (np.abs(reference)>1e-8))),
                  'reference': 'min of per-convex libigl unsigned triangle distance with winding-number sign',
                  'scope': 'seeded points, per-piece interior and surface +/-1um probes; not all field nodes'}
    if validation['max_abs_error_m'] > 1e-7 or validation['sign_disagreements_beyond_1e_8']:
        raise ValueError('Field algorithm reference check failed: ' + str(validation))
    validation_seconds = time.perf_counter() - check_start
    save(directory / 'geometry_audit.json', {'parts': audits, 'algorithm_validation': validation})
    data_file = 'field.float32.bin'
    field = np.memmap(directory/data_file, mode='w+', dtype=np.float32,
                      shape=(int(dims[2]), int(dims[1]), int(dims[0])))
    flat = field.reshape(-1)
    t0 = time.perf_counter(); last = t0
    completed = 0
    bounds = ((begin, min(n, begin+chunk)) for begin in range(0, n, chunk))
    with multiprocessing.get_context('spawn').Pool(builder_workers, initializer=_unsigned_worker_init,
            initargs=(str(directory), pre)) as pool:
        for count in pool.imap_unordered(_unsigned_worker_chunk, bounds, chunksize=1):
            completed += count; now = time.perf_counter()
            if now-last >= 10 or completed == n:
                save(directory/'progress.json', {'phase': 'unsigned_field', 'completed_nodes': completed,
                     'total_nodes': n, 'builder_workers': builder_workers, 'elapsed_seconds': now-t0, 'complete': False})
                print(json.dumps({'phase': 'unsigned_field', 'completed': completed, 'total': n, 'workers': builder_workers}), flush=True); last = now
    unsigned_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    for part_index, (_, _, planes, bounds) in enumerate(parts):
        lower = np.maximum(0, np.ceil((bounds[0]-origin)/spacing).astype(np.int64))
        upper = np.minimum(dims-1, np.floor((bounds[1]-origin)/spacing).astype(np.int64))
        size = upper-lower+1
        if np.any(size <= 0):
            continue
        volume = int(np.prod(size))
        for begin in range(0, volume, chunk):
            indices = np.arange(begin, min(volume, begin+chunk), dtype=np.int64)
            ijk = np.column_stack([indices % size[0], (indices//size[0]) % size[1], indices//(size[0]*size[1])]) + lower
            points = origin + ijk*spacing; depth = np.full(len(points), -np.inf)
            for plane in planes:
                depth = np.maximum(depth, points @ plane[:3] + plane[3])
            inside = depth <= 0
            ix, iy, iz = ijk[inside].T
            field[iz, iy, ix] = np.minimum(field[iz, iy, ix], depth[inside])
        if part_index % 16 == 0 or part_index+1 == len(parts):
            save(directory/'progress.json', {'phase': 'signed_interiors', 'completed_parts': part_index+1,
                 'total_parts': len(parts), 'elapsed_seconds': time.perf_counter()-t0, 'complete': False})
            print(json.dumps({'phase': 'signed_interiors', 'completed': part_index+1, 'total': len(parts)}), flush=True)
    sign_seconds = time.perf_counter()-t0
    t0 = time.perf_counter(); field.flush(); flush_seconds = time.perf_counter()-t0
    minimum = maximum = None
    for begin in range(0, n, chunk):
        values = flat[begin:begin+chunk]
        if not np.all(np.isfinite(values)):
            raise ValueError('Field contains nonfinite nodes')
        low, high = float(values.min()), float(values.max())
        minimum = low if minimum is None else min(minimum, low)
        maximum = high if maximum is None else max(maximum, high)
    t0 = time.perf_counter(); digest = sha(directory/data_file); hash_seconds = time.perf_counter()-t0
    meta = {'complete': True, 'field_cache_key': request['field_cache_key'], 'data_file': data_file,
            'data_sha256': digest, 'dtype': 'float32', 'axis_order': 'z,y,x; x contiguous',
            **{key: pre[key] for key in ['origin_m', 'dims_xyz', 'resolution_m', 'requested_resolution_m', 'grid_points', 'field_bytes']},
            'field_definition': 'min of signed Euclidean distance to each runtime fixed convex; not exact signed distance to union in overlaps',
            'geometry_parts': len(parts), 'source_geometry_sha256': sha(directory/'geometry.json'),
            'source_model_sha256': sha(directory/'model.json'), 'source_preflight_sha256': sha(directory/'preflight.json'),
            'map_geometry_preparation_seconds': preparation_seconds,
            'field_sampling_seconds': unsigned_seconds, 'field_sign_seconds': sign_seconds,
            'field_output_flush_seconds': flush_seconds, 'field_validation_seconds': validation_seconds,
            'field_hash_seconds': hash_seconds, 'field_total_elapsed_seconds': time.perf_counter()-started,
            'min_m': minimum, 'max_m': maximum, 'algorithm_validation': validation,
            'libigl': importlib.metadata.version('libigl'), 'numpy': np.__version__,
            'interpolation': 'SHUA FP32 trilinear; no truncation', 'outside_policy': 'Unknown, never safe/infinite-clearance fallback',
            'builder_workers': builder_workers,
            'builder_policy': 'bounded process pool for unsigned field, serial convex interiors; BLAS/OpenMP environment budget 1 per worker; libigl wheel internal threads not asserted'}
    save(metadata_path, meta)
    save(directory/'progress.json', {'phase': 'complete', 'complete': True, 'field_bytes': pre['field_bytes']})
    return meta
