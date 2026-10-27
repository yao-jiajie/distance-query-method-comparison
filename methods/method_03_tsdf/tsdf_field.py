"""Bounded mesh-derived normalized TSDF with explicit sampling provenance."""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

SHARED_DIRECTORY = Path(__file__).resolve().parents[1]/'method_02_esdf'
sys.path.insert(0, str(SHARED_DIRECTORY))
import field as mesh_field
from field import sha, save


GRID_KEYS = ('origin_m', 'dims_xyz', 'resolution_m', 'requested_resolution_m',
             'grid_points', 'field_bytes')


def validate_lattice(metadata, preflight):
    """Bind interpretation of the byte array to the sealed grid definition."""
    for key in GRID_KEYS:
        if metadata[key] != preflight[key]:
            raise ValueError('Field lattice changed: ' + key)
    dims = preflight['dims_xyz']
    if (len(dims) != 3 or any(type(v) is not int or v < 2 for v in dims) or
            math.prod(dims) != preflight['grid_points'] or
            preflight['field_bytes'] != 4 * preflight['grid_points']):
        raise ValueError('Invalid field lattice dimensions or byte count')
    if (len(preflight['origin_m']) != 3 or
            not all(math.isfinite(v) for v in preflight['origin_m']) or
            not math.isfinite(preflight['resolution_m']) or preflight['resolution_m'] <= 0):
        raise ValueError('Invalid field lattice coordinates')


def validate_source(directory):
    directory=Path(directory)
    meta=json.loads((directory/'field.json').read_text())
    if not meta.get('complete') or meta['dtype']!='float32' or meta['axis_order']!='z,y,x; x contiguous' or meta.get('value_units')=='normalized_tsdf':
        raise ValueError('Require completed metric mesh samples')
    if sha(directory/meta['data_file'])!=meta['data_sha256']:
        raise ValueError('Source field checksum changed')
    for name,key in [('geometry.json','source_geometry_sha256'),('model.json','source_model_sha256'),('preflight.json','source_preflight_sha256')]:
        if sha(directory/name)!=meta[key]:raise ValueError('Source field source changed: '+name)
    validate_lattice(meta, json.loads((directory/'preflight.json').read_text()))
    if (directory/meta['data_file']).stat().st_size != meta['field_bytes']:
        raise ValueError('Source field byte count changed')
    return meta


def build(directory,request,*,reuse_samples=None):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    mu=float(request['truncation_m'])
    if not np.isfinite(mu) or mu<=0:raise ValueError('truncation_m must be finite and positive')
    with np.errstate(over='ignore', under='ignore'):
        mu32 = np.float32(mu)
    if not np.isfinite(mu32) or mu32 <= 0:
        raise ValueError('truncation_m must be representable as positive finite FP32')
    pre=json.loads((directory/'preflight.json').read_text())
    validate_lattice(pre, pre)
    path=directory/'field.json'
    if path.exists():
        meta=json.loads(path.read_text())
        if not meta.get('complete') or meta['field_cache_key']!=request['field_cache_key'] or meta['truncation_m']!=mu:
            raise ValueError('TSDF cache parameters changed')
        if (meta['dtype'], meta['value_units'], meta['axis_order']) != ('float32', 'normalized_tsdf', 'z,y,x; x contiguous'):
            raise ValueError('TSDF cache format changed')
        validate_lattice(meta, pre)
        if sha(directory/meta['data_file'])!=meta['data_sha256']:raise ValueError('TSDF checksum changed')
        for name,key in [('geometry.json','source_geometry_sha256'),('model.json','source_model_sha256'),('preflight.json','source_preflight_sha256')]:
            if sha(directory/name)!=meta[key]:raise ValueError('TSDF source changed: '+name)
        for name,expected in meta['implementation_sha256'].items():
            if sha(name)!=expected:raise ValueError('TSDF implementation changed: '+name)
        source=Path(meta['sampling_directory'])
        if sha(source/'field.json')!=meta['sampling_metadata_sha256']:raise ValueError('Sampling metadata changed')
        validate_source(source)
        return meta
    started=time.perf_counter()
    n=int(pre['grid_points']); size=int(pre['field_bytes'])
    if size!=4*n or size>request['max_field_bytes']:raise MemoryError('TSDF field budget exceeded')
    available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    if available < size+request['memory_reserve_bytes']+64*1024**2:raise MemoryError('Insufficient memory for bounded TSDF conversion')
    sampling_start=time.perf_counter()
    if reuse_samples is not None:
        source=Path(reuse_samples).resolve();meta=validate_source(source);sampling_reused=True
        for key in ['origin_m','dims_xyz','resolution_m','grid_points','field_bytes']:
            if meta[key]!=pre[key]:raise ValueError('Shared sample lattice changed: '+key)
        for name,key in [('geometry.json','source_geometry_sha256'),('model.json','source_model_sha256')]:
            if sha(directory/name)!=meta[key]:raise ValueError('Shared sampling geometry/model differs')
    else:
        source=directory/'mesh_sampling';source.mkdir(exist_ok=True)
        for name in ['geometry.json','model.json','preflight.json']:
            target=source/name;data=(directory/name).read_bytes()
            if target.exists() and target.read_bytes()!=data:raise ValueError('Independent sampling input changed')
            if not target.exists():target.write_bytes(data)
        sampling_reused=(source/'field.json').exists()
        meta=mesh_field.build(source,request)
    sampling_seconds=time.perf_counter()-sampling_start
    samples=np.memmap(source/meta['data_file'],dtype=np.float32,mode='r',shape=(n,))
    data_file='tsdf.normalized.float32.bin';output=np.memmap(directory/data_file,dtype=np.float32,mode='w+',shape=(n,))
    chunk=int(request['build_chunk_points']);positive=negative=0;maximum_decode_error=0.
    t=time.perf_counter();last=t
    for begin in range(0,n,chunk):
        values=np.asarray(samples[begin:begin+chunk])
        if not np.all(np.isfinite(values)):raise ValueError('Nonfinite mesh distance samples')
        normalized=np.clip(values/mu32,-1.,1.).astype(np.float32)
        output[begin:begin+len(values)]=normalized
        positive+=int(np.count_nonzero(normalized>=1));negative+=int(np.count_nonzero(normalized<=-1))
        valid=np.abs(normalized)<1
        if np.any(valid):maximum_decode_error=max(maximum_decode_error,float(np.max(np.abs(normalized[valid]*mu32-values[valid]))))
        if time.perf_counter()-last>10 or begin+chunk>=n:
            save(directory/'progress.json',{'complete':False,'phase':'tsdf_normalization','completed_nodes':min(n,begin+chunk),'total_nodes':n})
            last=time.perf_counter()
    normalization_seconds=time.perf_counter()-t
    t=time.perf_counter();output.flush();flush_seconds=time.perf_counter()-t
    del output,samples
    t=time.perf_counter();digest=sha(directory/data_file);hash_seconds=time.perf_counter()-t
    implementation={str(p.resolve()):sha(p) for p in [Path(__file__),SHARED_DIRECTORY/'field.py']}
    result={**{key:pre[key] for key in ['origin_m','dims_xyz','resolution_m','requested_resolution_m','grid_points','field_bytes']},
        'complete':True,'field_cache_key':request['field_cache_key'],'dtype':'float32','value_units':'normalized_tsdf',
        'axis_order':'z,y,x; x contiguous','data_file':data_file,'data_sha256':digest,'truncation_m':mu,
        'field_definition':'clip(min-per-convex signed Euclidean mesh distance / mu, -1, 1); negative inside; not union exterior SDF in overlaps',
        'geometry_parts':meta['geometry_parts'],'observation':'All mesh-derived nodes observed; implicit weight 1; no RGB-D fusion',
        'positive_saturated_nodes':positive,'negative_saturated_nodes':negative,
        'maximum_unsaturated_node_decode_error_m':maximum_decode_error,
        'sampling_mode':'shared_esdf_samples_validation_only' if reuse_samples else 'independent_mesh_sampling',
        'sampling_directory':str(source.resolve()),'sampling_metadata_sha256':sha(source/'field.json'),
        'sampling_data_sha256':meta['data_sha256'],'sampling_reused':sampling_reused,
        'sampling_first_build_seconds':meta['field_total_elapsed_seconds'],
        'sampling_build_or_validation_seconds_this_call':sampling_seconds,
        'independent_end_to_end_field_seconds':time.perf_counter()-started if not reuse_samples and not sampling_reused else None,
        'tsdf_normalization_seconds':normalization_seconds,'tsdf_output_flush_seconds':flush_seconds,
        'tsdf_hash_seconds':hash_seconds,'field_elapsed_seconds_this_call':time.perf_counter()-started,
        'source_geometry_sha256':sha(directory/'geometry.json'),'source_model_sha256':sha(directory/'model.json'),
        'source_preflight_sha256':sha(directory/'preflight.json'),'implementation_sha256':implementation,
        'interpolation':'Shared metric decode T*mu, followed by SHUA FP32 trilinear and sphere-radius subtraction',
        'saturation_policy':'Winning cell touching saturation is Unknown; negative clipping requires all eligible sphere cells to be checked',
        'outside_policy':'Unknown; never silently safe','surface_level':0.,'surface_offset_m':0.}
    save(path,result);save(directory/'progress.json',{'complete':True,'phase':'complete','sampling_mode':result['sampling_mode'],'field_bytes':size})
    return result
