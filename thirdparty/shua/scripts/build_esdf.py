"""Build 2mm FP32 min-of-convex signed-distance maps with libigl.

Outside the convex union libigl's reusable AABB supplies exact triangle distance.
Inside a convex part, its nearest supporting plane supplies exact negative depth.
Taking min over those interior depths yields min-of-part SDF, including overlaps.
No original visual mesh, active arm, or active tool is baked into these maps.
"""
from __future__ import annotations
import argparse,importlib.metadata,json,time
from pathlib import Path
import igl
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from esdf_scene import SphereScene,OUT,entries,mesh_of,write_json,memory_metrics

def positions(indices,dims,origin):
    nx,ny,nz=dims
    return origin+np.column_stack((indices%nx,(indices//nx)%ny,indices//(nx*ny)))*.002

def prepare(s,layer):
    parts=[];audits=[]
    for index in s.layers[layer]:
        obj=s.static[index];mesh=mesh_of(obj)
        if not (mesh.is_watertight and mesh.is_winding_consistent and mesh.is_convex):
            raise RuntimeError(f'Nonclosed/nonconvex collision part: {obj.GetName()}')
        if mesh.volume<0: mesh.invert()
        hull=ConvexHull(mesh.vertices);equations=hull.equations
        # All STL vertices must lie on or inside the hull to roundoff. The
        # original mesh's convexity is checked above; hull is not a repair.
        residual=float(np.max(mesh.vertices@equations[:,:3].T+equations[:,3]))
        assert residual<1e-8
        parts.append((mesh,equations))
        audits.append({'name':obj.GetName(),'vertices':len(mesh.vertices),'faces':len(mesh.faces),
                       'watertight':True,'winding_consistent':True,'convex':True,'hull_max_vertex_residual_m':residual})
    combined=trimesh.util.concatenate([p[0] for p in parts])
    v=np.asarray(combined.vertices,np.float64);f=np.asarray(combined.faces,np.int64)
    tree=igl.AABB();tree.init(v,f)
    return parts,v,f,tree,audits

def exact_min(points,parts,tree,v,f):
    distance=np.sqrt(tree.squared_distance(v,f,points)[0])
    for mesh,planes in parts:
        select=np.flatnonzero(np.all((points>=mesh.bounds[0])&(points<=mesh.bounds[1]),axis=1))
        if not len(select):continue
        depth=np.max(points[select]@planes[:,:3].T+planes[:,3],axis=1)
        inside=depth<=0
        distance[select[inside]]=np.minimum(distance[select[inside]],depth[inside])
    return distance

def validate(parts,tree,v,f,origin,dims):
    rng=np.random.default_rng(20261015)
    points=origin+rng.random((512,3))*(np.asarray(dims)-1)*.002
    # Interior, face and +/-1um face-normal probes exercise thin parts and overlaps.
    for mesh,_ in parts:
        k=int(rng.integers(len(mesh.faces)));p=mesh.triangles_center[k];normal=mesh.face_normals[k]
        points=np.vstack((points,mesh.center_mass,p,p+normal*1e-6,p-normal*1e-6))
    ours=exact_min(points,parts,tree,v,f)
    reference=np.full(len(points),np.inf)
    for mesh,_ in parts:
        vertices=np.asarray(mesh.vertices);faces=np.asarray(mesh.faces)
        distance=igl.signed_distance(points,vertices,faces,igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
        winding=igl.winding_number(vertices,faces,points)
        distance=np.where(winding>.5,-distance,distance)
        reference=np.minimum(reference,distance)
    error=np.abs(ours-reference)
    result={'probes':len(points),'max_abs_error_m':float(error.max()),
            'sign_disagreements_beyond_1e-8':int(np.sum((ours*reference<0)&(np.abs(reference)>1e-8))),
            'reference':'min of per-convex libigl unsigned signed_distance with exact winding-number sign; pseudonormal rejected on degenerate-face sign probes',
            'probe_policy':'seeded volume points plus every part centroid and face centroid +/-1um normal'}
    if result['max_abs_error_m']>1e-7 or result['sign_disagreements_beyond_1e-8']:
        raise RuntimeError(f'Field algorithm failed validation: {result}')
    return result

def build(entry_index,layer,chunk):
    e=entries()[entry_index];bounds=json.loads((OUT/'query-bounds.json').read_text())
    budget=next(x for x in bounds['entries'] if x['entry']['csv']==e['csv'])['layers'][layer]
    if not budget['within_int_max']:raise RuntimeError('CPU gather exceeds INT_MAX')
    folder=OUT/Path(e['csv']).stem;folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'layer{layer}-fp32.npy';meta=folder/f'layer{layer}-fp32.json'
    if meta.exists() and json.loads(meta.read_text()).get('complete'):return
    s=SphereScene(e['stage_angle_rad']);started=time.perf_counter();parts,v,f,tree,audits=prepare(s,layer)
    origin=np.asarray(budget['origin_m']);dims=budget['dims_xyz'];n=budget['grid_points']
    validation=validate(parts,tree,v,f,origin,dims)
    write_json(folder/f'layer{layer}-geometry-audit.json',{'parts':audits,'algorithm_validation':validation})
    field=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(dims[2],dims[1],dims[0]))
    flat=field.reshape(-1);query_start=time.perf_counter()
    for begin in range(0,n,chunk):
        end=min(n,begin+chunk);points=positions(np.arange(begin,end,dtype=np.int64),dims,origin)
        flat[begin:end]=np.sqrt(tree.squared_distance(v,f,points)[0]).astype(np.float32)
        if begin//chunk%20==0:
            field.flush();print('unsigned',e['csv'],'layer',layer,end,'/',n,'seconds',round(time.perf_counter()-query_start,1),flush=True)
    # Only touch each part's bounding subvolume for inside depths. Keep the
    # plane-product bounded by chunk rather than allocating a whole grid copy.
    for number,(mesh,planes) in enumerate(parts):
        lower=np.maximum(0,np.ceil((mesh.bounds[0]-origin)/.002).astype(int))
        upper=np.minimum(np.asarray(dims)-1,np.floor((mesh.bounds[1]-origin)/.002).astype(int))
        size=upper-lower+1
        if np.any(size<=0):continue
        for begin in range(0,int(np.prod(size)),chunk):
            local=np.arange(begin,min(int(np.prod(size)),begin+chunk),dtype=np.int64)
            ijk=np.column_stack((local%size[0],(local//size[0])%size[1],local//(size[0]*size[1])))+lower
            points=origin+ijk*.002
            depth=np.full(len(points),-np.inf)
            for plane in planes:depth=np.maximum(depth,points@plane[:3]+plane[3])
            inside=depth<=0;ix,iy,iz=ijk[inside].T
            field[iz,iy,ix]=np.minimum(field[iz,iy,ix],depth[inside])
        if number%100==0:print('interiors',layer,number,'/',len(parts),flush=True)
    field.flush()
    write_json(meta,{'complete':True,'entry':e,'layer':layer,**budget,'dtype':'float32','axis_order':'z,y,x; x contiguous',
                     'geometry':'MORA actual kMixGroup closed convex pieces; active arm and active tool excluded',
                     'field_definition':'min of exact signed distance to each convex piece; internal union surfaces may remain',
                     'build_seconds':time.perf_counter()-started,'libigl':importlib.metadata.version('libigl'),
                     'memory_process_counters':memory_metrics(),
                     'builder_thread_policy':'libigl wheel internal behavior; no claimed fixed CPU8 build; preprocessing excluded from query benchmark',
                     'validation':validation,'min_m':float(flat.min()),'max_m':float(flat.max())})
    print('COMPLETE',path,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--entry',type=int,default=0);p.add_argument('--layer',type=int,default=1)
    p.add_argument('--chunk',type=int,default=131072);a=p.parse_args()
    from benchmark_paths import ROOT as _repo_root
    if OUT.is_relative_to(_repo_root / 'archive'):
        raise SystemExit('Historical archive is read-only; set SHUA_BENCH_MAPS to a fresh results directory to rebuild.')
    build(a.entry,a.layer,a.chunk)
