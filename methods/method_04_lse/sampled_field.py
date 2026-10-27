"""Sealing and scope checks for an LSE lookup grid, separate from its source DAG."""
from pathlib import Path
import hashlib
import json
import math
import struct

KIND = 'sampled_lse_trilinear'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(data)
    return digest.hexdigest()


def grid_spec(domain, *, smoke=False, profile_dims=None, profile_offset=None):
    """Reuse only TSDF geometry, rounded to the shared kernel's FP32 parameters."""
    fp32 = lambda value: struct.unpack('<f', struct.pack('<f', value))[0]
    h = fp32(domain['resolution_m'])
    if abs(h - .002) > 1e-9:
        raise ValueError('Frozen lookup spacing is 2 mm')
    dims = list(domain['dims_xyz'])
    origin = [fp32(x) for x in domain['origin_m']]
    if len(dims) != 3 or any(type(n) is not int or n < 2 for n in dims):
        raise ValueError('Invalid domain dimensions')
    if any(not math.isfinite(x) for x in origin):
        raise ValueError('Invalid domain origin')
    if profile_dims is not None:
        if len(profile_dims) != 3 or any(type(n) is not int or n < 3 or n > d for n, d in zip(profile_dims, dims)) or math.prod(profile_dims) > 65536:
            raise ValueError('Profile grid must fit domain, have dimensions >=3 and at most 65536 nodes')
        offset = [0, 0, 0] if profile_offset is None else list(profile_offset)
        if len(offset) != 3 or any(type(i) is not int or i < 0 or i + n > d
                                   for i, n, d in zip(offset, profile_dims, dims)):
            raise ValueError('Profile offset must keep the small grid inside the shared domain')
        # Each standalone profile uses the same FP32 origin convention as the
        # shared query kernel. Rounding a shifted origin need not reproduce
        # every bit of the original large-grid lattice; paired profiles match.
        origin = [fp32(o + i * h) for o, i in zip(origin, offset)]
        dims = list(profile_dims)
    elif profile_offset is not None:
        raise ValueError('Profile offset requires profile dimensions')
    elif smoke:
        origin = [fp32(o + ((n - 5) // 2) * h) for o, n in zip(origin, dims)]
        dims = [5, 5, 5]
    count = math.prod(dims)
    if count > 2**31 - 1:
        raise ValueError('Grid exceeds shared SHUA index range')
    return dict(sample_dims_xyz=dims, sample_origin_m=origin,
                resolution_m=h, grid_points=count, field_bytes=count * 4)


def validate_sampled(path, *, baseline_sha, full=False):
    path = Path(path)
    if path.name != 'field.json' or sha(path) != path.with_suffix('.json.sha256').read_text().strip():
        raise ValueError('Sampled metadata is not sealed or changed')
    meta = json.loads(path.read_text())
    if not meta.get('complete') or meta.get('field_kind') != KIND:
        raise ValueError('Require a complete sampled LSE field')
    if meta.get('baseline_request_sha256') != baseline_sha:
        raise ValueError('Frozen scene/robot/trajectory reference changed')
    if not meta.get('whole_scene_geometry'):
        raise ValueError('Require whole fixed-scene source geometry')
    if abs(meta['resolution_m'] - .002) > 1e-9 or meta['source_smoothing_error_bound_m'] > .002000000001:
        raise ValueError('Require 2 mm grid and source smoothing budget <=2 mm')
    tail = meta.get('analytic_approximation_error_bound_m', 0.)
    budget = meta.get('tail_budget_m', 0.)
    if not (math.isfinite(tail) and math.isfinite(budget) and 0 <= tail <= budget <= .001):
        raise ValueError('Invalid analytic tail budget or root bound')
    if budget > 0 and not meta.get('preserves_hard_proxy_smoothing_bound', False):
        raise ValueError('Tail approximation must preserve the original hard-proxy budget')
    if meta.get('source_value_offset_m') != 0:
        raise ValueError('Source offset must be zero; barrier offset is applied online')
    if full and not meta.get('whole_dataset_field'):
        raise ValueError('Small smoke grid cannot evaluate the complete dataset')
    if meta['dtype'] != 'float32' or meta['axis_order'] != 'z,y,x; x contiguous':
        raise ValueError('Wrong grid encoding')
    if math.prod(meta['dims_xyz']) * 4 != meta['field_bytes']:
        raise ValueError('Grid byte count changed')
    if set(meta['files_sha256']) != {'field.float32.bin', 'model.json', 'preflight.json'}:
        raise ValueError('Wrong sealed file set')
    for name, expected in meta['files_sha256'].items():
        if sha(path.parent / name) != expected:
            raise ValueError('Sampled artifact changed: ' + name)
    if (path.parent / meta['data_file']).name != 'field.float32.bin' or meta['data_file'] != 'field.float32.bin':
        raise ValueError('Wrong grid data file')
    if (path.parent / meta['data_file']).stat().st_size != meta['field_bytes']:
        raise ValueError('Wrong grid size')
    return meta
