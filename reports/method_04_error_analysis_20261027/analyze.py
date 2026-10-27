"""Decompose Method 04 errors at uniform and worst saved winning sphere centers."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import igl
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'methods/method_04_lse'))
from supervise import run

FIELD = ROOT/'artifacts/method_04/lse_2mm_50b0bea6367f'
SAMPLED = ROOT/'artifacts/method_04/lse_sampled_2mm_71bc403cc632'
FORMAL = ROOT/'reports/method_04_lse_sampled_formal_8t_1r_20261025_194646'
OLD_AUDIT = ROOT/'reports/method_04_05_distance_acceptance_20261026'


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def extract():
    selected=json.loads((OLD_AUDIT/'selected_cases.json').read_text())
    cases={c['state_index']:c for c in selected}
    baseline=json.loads((ROOT/'reports/method_01b_spheres_fcl_formal_8t_1r_20261023_204607/request.json').read_text())
    uniform={g['offset']+round(i*(g['count']-1)/15) for g in baseline['source_groups'] for i in range(16)}
    records=[]
    with (FORMAL/'results.csv').open() as stream:
        for row in csv.DictReader(stream):
            index=int(row['state_index'])
            if index in cases:
                reference=cases[index]
                records.append(dict(state_index=index,uniform_state=index in uniform,
                    reference_fcl_global_gap_m=reference['reference_environment_m'],
                    sphere_id=int(row['winning_sphere_id']),radius_m=float(row['sphere_radius_m']),
                    center_m=[float(row[f'query_{axis}_m']) for axis in 'xyz'],
                    formal_function_m=float(row['function_value_m']),formal_proxy_m=float(row['environment_proxy_m'])))
    assert len(records)==len(cases) and sum(r['uniform_state'] for r in records)==64
    np.asarray([r['center_m'] for r in records],dtype='<f8').tofile(HERE/'points.float64.bin')
    np.asarray([r['center_m'] for r in records],dtype='<f4').tofile(HERE/'points.float32.bin')
    save(HERE/'point_sources.json',records)
    print('Extracted',len(records),'winning centers, including 64 uniform states',flush=True)


def native():
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sdk=Path('/home/yjj/MicroiStream/build-deps/sdk-20261014/usr')
    env['LD_LIBRARY_PATH']=':'.join(map(str,[sdk/'local/lib',sdk/'lib','/home/yjj/MicroiStream/build-deps/install/lib']))
    for name,mode,request in [
        ('analytic','query',dict(field_directory=str(FIELD),include_hard_values=True,query_points_binary=str(HERE/'points.float64.bin'))),
        ('sampled','sampled-query',dict(sample_directory=str(SAMPLED),threads=8,query_points_binary=str(HERE/'points.float32.bin')))]:
        directory=HERE/name;directory.mkdir(exist_ok=True)
        request['output_directory']=str(directory);save(directory/'request.json',request)
        process=run([str(ROOT/'build/method_04_lse/lse_query'),mode,str(directory/'request.json')],
            env=env,log=directory/'query.log',memory_bytes=3*2**30,wall_seconds=600)
        save(directory/'supervision.json',process)
        print('Completed native',name,flush=True)


def occupied_distance(points, norm):
    regions=np.fromfile(FIELD/'occupancy_regions.int64.bin',dtype='<i8').reshape(-1,8)
    masks=np.memmap(FIELD/'occupancy_masks.uint64.bin',dtype='<u8',mode='r').reshape(-1,8)
    lo,hi=regions[:,:3]*.002,regions[:,3:6]*.002
    measure=lambda delta:np.max(delta,axis=1) if norm=='infinity' else np.einsum('ij,ij->i',delta,delta)
    result=[]
    for point in points:
        lower=measure(np.maximum(np.maximum(lo-point,point-hi),0.))
        best=math.inf
        for index in np.argsort(lower):
            if lower[index]>=best:
                break
            row=regions[index]
            if row[6]<0:
                best=float(lower[index]);continue
            ny,nz=row[4]-row[1],row[5]-row[2];cells=[]
            for word_id,word in enumerate(masks[row[6]]):
                bits=int(word)
                while bits:
                    bit=(bits & -bits).bit_length()-1;k=word_id*64+bit
                    cells.append(row[:3]+[k//(ny*nz),(k//nz)%ny,k%nz]);bits&=bits-1
            assert len(cells)==row[7]
            cell_lo=np.asarray(cells)*.002
            distance=measure(np.maximum(np.maximum(cell_lo-point,point-cell_lo-.002),0.))
            best=min(best,float(distance.min()))
        result.append(best if norm=='infinity' else math.sqrt(best))
    return np.asarray(result)


def summary(records):
    if not records:
        return dict(points=0)
    array=lambda key:np.asarray([r[key] for r in records])
    return dict(points=len(records),
        mean_direct_minus_hard_m=float(array('triangle_minus_hard_m').mean()),
        max_direct_minus_hard_m=float(array('triangle_minus_hard_m').max()),
        hard_minus_lse_min_m=float(array('hard_minus_lse_m').min()),
        hard_minus_lse_max_m=float(array('hard_minus_lse_m').max()),
        max_abs_lse_minus_sampled_m=float(np.max(np.abs(array('lse_minus_sampled_m')))),
        max_abs_softmin_triangle_difference_m=float(np.max(np.abs(array('distance_softmin_minus_triangle_m')))))


def analyze():
    started=time.perf_counter()
    records=json.loads((HERE/'point_sources.json').read_text())
    points=np.asarray([r['center_m'] for r in records])
    analytic=np.fromfile(HERE/'analytic/function_values_gradients.float64.bin',dtype='<f8').reshape(-1,4)
    sampled=np.fromfile(HERE/'sampled/function_values_gradients.float64.bin',dtype='<f8').reshape(-1,4)
    hard=np.fromfile(HERE/'analytic/hard_values.float64.bin',dtype='<f8')
    parts=json.loads((FIELD/'geometry.json').read_text())['parts']
    per_part=[]
    for part in parts:
        v,f=np.asarray(part['vertices_world_m'],np.float64),np.asarray(part['triangles'],np.int64)
        unsigned=igl.signed_distance(points,v,f,igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
        inside=np.abs(igl.winding_number(v,f,points))>.5
        per_part.append(np.where(inside,-unsigned,unsigned))
    per_part=np.asarray(per_part)
    triangle=per_part.min(axis=0)
    # A bounded alternative primitive experiment, not a replacement field.
    soft_budget=.00025;beta=math.log(len(parts))/soft_budget
    soft=triangle-np.log(np.exp(-beta*(per_part-triangle)).sum(axis=0))/beta
    euclidean=occupied_distance(points,'euclidean')
    infinity=occupied_distance(points,'infinity')
    assert len(records)==len(hard)==len(analytic)==len(sampled)
    for i,r in enumerate(records):
        assert sampled[i,0]==r['formal_function_m']
        assert float(np.float32(np.float32(sampled[i,0])-np.float32(r['radius_m'])))==r['formal_proxy_m']
        r.update(triangle_signed_distance_m=float(triangle[i]),occupied_euclidean_unsigned_m=float(euclidean[i]),
            occupied_infinity_unsigned_m=float(infinity[i]),hard_m=float(hard[i]),lse_m=float(analytic[i,0]),sampled_m=float(sampled[i,0]),
            triangle_minus_hard_m=float(triangle[i]-hard[i]),hard_minus_lse_m=float(hard[i]-analytic[i,0]),
            lse_minus_sampled_m=float(analytic[i,0]-sampled[i,0]),
            direct_minus_occupied_euclidean_m=float(triangle[i]-euclidean[i]),
            occupied_euclidean_minus_infinity_m=float(euclidean[i]-infinity[i]),
            occupied_infinity_minus_hard_m=float(infinity[i]-hard[i]),
            distance_softmin_m=float(soft[i]),distance_softmin_minus_triangle_m=float(soft[i]-triangle[i]),
            formal_value_reproduced=True)
    exterior=[r for r in records if r['triangle_signed_distance_m']>1e-8 and r['occupied_euclidean_unsigned_m']>1e-8]
    metrics=dict(all=summary(records),uniform=summary([r for r in records if r['uniform_state']]),
        exterior=dict(summary(exterior),max_abs_hard_minus_occupancy_infinity_m=max(abs(r['occupied_infinity_minus_hard_m']) for r in exterior),
            mean_occupancy_euclidean_minus_infinity_m=float(np.mean([r['occupied_euclidean_minus_infinity_m'] for r in exterior]))),
        softmin_budget_m=soft_budget,softmin_beta_per_m=beta,
        sampled_reproductions=len(records),analysis_seconds=time.perf_counter()-started,
        geometry_parts=len(parts),scope='64 uniform states plus saved worst/error/label selections; winning centers only, not global minima or population estimates')
    save(HERE/'point_analysis.json',records);save(HERE/'summary.json',metrics)
    print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)


def conclusions():
    analysis=json.loads((HERE/'summary.json').read_text())
    full=json.loads((OLD_AUDIT/'method_4/comparison_to_method01b.json').read_text())
    records=json.loads((HERE/'point_analysis.json').read_text())
    lo=full['overall']['signed_reference_minus_proxy_min_m']
    hi=full['overall']['signed_reference_minus_proxy_max_m']
    example=next(r for r in records if r['state_index']==12249)
    # Exact box distances illustrate the metric error without voxelization or
    # the large partition program. Normalized LSE tends to the same hard MAX.
    hard=.020;exact=math.sqrt(3)*hard
    toy=[]
    for budget in (.002,.0005,.0001):
        beta=math.log(6)/budget
        q=np.asarray([.030,-.030,.030,-.030,.030,-.030])-.010
        value=hard+math.log(float(np.exp(beta*(q-hard)).sum())/6)/beta
        toy.append(dict(smoothing_budget_m=budget,beta_per_m=beta,hard_m=hard,
            euclidean_m=exact,lse_m=value,euclidean_minus_lse_m=exact-value))
    output=dict(full_state_comparison=full['overall'],
        environment_failure_fraction=full['overall']['environment_rows_over_budget']/963979,
        ideal_best_constant_shift_m=(lo+hi)/2,
        minimum_possible_max_error_after_constant_shift_m=(hi-lo)/2,
        same_point_worst_state_example=example,box_corner=toy,
        box_corner_error_when_smoothing_budget_tends_to_zero_m=exact-hard,
        alternative_distance_softmin_budget_m=analysis['softmin_budget_m'],
        alternative_point_max_difference_m=analysis['all']['max_abs_softmin_triangle_difference_m'],
        alternative_interpolation_bound_if_unit_lipschitz_m=.002*math.sqrt(3)/2,
        alternative_combined_ideal_bound_m=analysis['softmin_budget_m']+.002*math.sqrt(3)/2,
        alternative_scope='Point feasibility only; no new field, gradients, state minima, timings or FCL acceptance',
        global_hard_equals_infinity_distance_proved=False,
        verified_exterior_points=analysis['exterior']['points'])
    save(HERE/'conclusions.json',output)
    print(json.dumps({k:v for k,v in output.items() if k not in ['same_point_worst_state_example','full_state_comparison','box_corner']},indent=2),flush=True)


if __name__=='__main__':
    {'extract':extract,'native':native,'analyze':analyze,'conclusions':conclusions}[sys.argv[1]]()
