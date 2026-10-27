"""Mesh-derived sparse occupied cells and explicit construction work guards."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import time
import igl
import numpy as np
from scipy.spatial import ConvexHull


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def save(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)


def geometry_parts(data):
    parts=data['parts']
    if not parts or len({p['id'] for p in parts})!=len(parts):raise ValueError('Require unique nonempty fixed geometry')
    for p in parts:
        v=np.asarray(p['vertices_world_m'],np.float64);f=np.asarray(p['triangles'],np.int64)
        if v.ndim!=2 or v.shape[1]!=3 or len(v)<4 or not np.isfinite(v).all():raise ValueError('Invalid convex vertices')
        if f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid convex triangles')
        if np.any(np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)<=1e-18):raise ValueError('Degenerate convex triangle')
    return parts


def preflight(data,cfg):
    parts=geometry_parts(data);h=cfg['resolution_m']
    if not math.isfinite(h) or h<=0:raise ValueError('Invalid voxel spacing')
    inventory=[];lo=np.full(3,np.inf);hi=-lo
    for part in parts:
        v=np.asarray(part['vertices_world_m']);low=np.floor(v.min(0)/h).astype(np.int64)-1;high=np.floor(v.max(0)/h).astype(np.int64)+1
        dims=high-low+1;cells=math.prod(map(int,dims));lo=np.minimum(lo,v.min(0));hi=np.maximum(hi,v.max(0))
        inventory.append({'id':part['id'],'lower_key':low.tolist(),'shape':dims.tolist(),'candidate_cells':cells})
    total=sum(p['candidate_cells'] for p in inventory);grid=np.floor(hi/h).astype(np.int64)-np.floor(lo/h).astype(np.int64)+3
    return {'geometry_parts':len(parts),'candidate_cells_per_part_sum':total,'candidate_work_limit':cfg['max_candidate_cells'],
        'fits_candidate_work_limit':total<=cfg['max_candidate_cells'],'full_bounding_grid_cells_estimate':math.prod(map(int,grid)),
        'dense_fp32_gib_estimate':math.prod(map(int,grid))*4/2**30,'parts':inventory,
        'scope':'Exact work count for per-part padded AABB raster scan, including duplicates; canonical DAG/sign sizes are checked after occupancy; not a measured memory requirement',
        'resolution_m':h,'grid_origin_m':[0.,0.,0.],'whole_geometry_retained':True}


def layout(keys):
    if keys.ndim!=2 or keys.shape[1]!=3 or len(keys)==0:raise ValueError('Empty or invalid occupancy')
    coordinates=[]
    for axis in range(3):
        u,v=(axis+1)%3,(axis+2)%3;ordered=keys[np.lexsort((keys[:,axis],keys[:,u],keys[:,v]))]
        different=(ordered[1:,u]!=ordered[:-1,u])|(ordered[1:,v]!=ordered[:-1,v])|((ordered[1:,axis]-ordered[:-1,axis])!=1)
        starts=np.r_[True,different];ends=np.r_[different,True]
        coordinates.append(len(np.union1d(ordered[starts,axis],ordered[ends,axis]+1)))
    canonical=math.prod(n+1 for n in coordinates)
    return {'boundary_coordinate_counts':coordinates,'canonical_cells':canonical,'all_sign_strata':math.prod(2*n+1 for n in coordinates),
        'core_array_bytes_estimate':max(9*canonical+8*len(keys),canonical+math.prod(n+2 for n in coordinates)*4),
        'scope':'Core construction estimate; excludes boundary hash, DAG, query workspaces and allocator overhead'}


def voxelize(data,directory,cfg):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    info=preflight(data,cfg);save(directory/'occupancy_preflight.json',info)
    if not info['fits_candidate_work_limit']:raise ValueError(f"Candidate cell guard: {info['candidate_cells_per_part_sum']:,} > {cfg['max_candidate_cells']:,}; geometry and resolution unchanged")
    started=time.perf_counter();h=cfg['resolution_m'];threshold=math.sqrt(3)*h/2+cfg['roundoff_m'];occupied=np.empty((0,3),dtype=np.int64);sampled=0
    for part,box in zip(data['parts'],info['parts'],strict=True):
        v=np.asarray(part['vertices_world_m'],np.float64);f=np.asarray(part['triangles'],np.int64);planes=ConvexHull(v).equations
        tree=igl.AABB();tree.init(v,f);dims=np.asarray(box['shape'],np.int64);lower=np.asarray(box['lower_key'],np.int64)
        for first in range(0,box['candidate_cells'],cfg['chunk_points']):
            ids=np.arange(first,min(box['candidate_cells'],first+cfg['chunk_points']),dtype=np.int64)
            keys=np.column_stack([ids//(dims[1]*dims[2]),(ids//dims[2])%dims[1],ids%dims[2]])+lower
            points=(keys+.5)*h;distance=np.sqrt(tree.squared_distance(v,f,points)[0]);inside=np.ones(len(points),dtype=bool)
            for plane in planes:inside&=points@plane[:3]+plane[3]<=1e-12
            chosen=keys[inside|(distance<=threshold)]
            if len(chosen):
                occupied=np.unique(np.concatenate([occupied,chosen]),axis=0)
                if len(occupied)>cfg['max_occupied']:raise MemoryError('Occupied-key guard exceeded; no partial field published')
            sampled+=len(points)
        save(directory/'progress.json',{'complete':False,'phase':'mesh_to_occupancy','sampled_candidates':sampled,'total_candidates':info['candidate_cells_per_part_sum'],'occupied_keys':len(occupied),'last_part':part['id']})
    occupied.astype('<i8',copy=False).tofile(directory/'occupied.int64.bin')
    result={'complete':True,'occupied_count':len(occupied),'sampled_candidates':sampled,'resolution_m':h,'roundoff_m':cfg['roundoff_m'],
        'classification':'closed cell occupied if center is inside any source convex or within sqrt(3)*h/2+roundoff of its finite triangle boundary',
        'ideal_outward_bound_m':math.sqrt(3)*h+cfg['roundoff_m'],'ideal_bound_scope':'Assumes exact geometry classification and arithmetic; floating implementation is not an interval certificate',
        'source_geometry_sha256':sha(directory/'selected_geometry.json'),'data_sha256':sha(directory/'occupied.int64.bin'),'mesh_to_occupancy_seconds':time.perf_counter()-started,'layout':layout(occupied)}
    save(directory/'occupancy.json',result);return result
