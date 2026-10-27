"""Method03 mesh TSDF; default is targeted validation, never a full query run."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo
from tsdf_field import build, save, sha


def compare_saved(output,baseline,method02,summary,config):
    """Read saved references once, retaining original indices and unknown rows."""
    started=time.perf_counter()
    comparisons={name:{'compared_states':0,'finite_distance_states':0,'environment_max_abs_error_m':0.,'self_max_abs_error_m':0.,
        'environment_sum_abs':0.,'environment_sum_squared':0.,'label_mismatches':0,'false_safe':0,'false_unsafe':0,'unknown':0,'environment_rows_over_error_budget':0}
        for name in ['method01b','method02']}
    target=0;previous=-1;errors=[]
    with (output/'results.csv').open(newline='') as actual_stream,(baseline/'results.csv').open(newline='') as fcl,(method02/'results.csv').open(newline='') as esdf,(output/'label_mismatches.csv').open('w',newline='') as stream,(output/'distance_discrepancies.csv').open('w',newline='') as error_stream:
        actual=csv.DictReader(actual_stream);row=next(actual,None)
        error_writer=csv.DictWriter(error_stream,fieldnames=['baseline_state_index','reference','environment_abs_error_m','reference_environment_m','tsdf_environment_m']);error_writer.writeheader()
        writer=csv.writer(stream);writer.writerow(['baseline_state_index','reference','reference_safe','tsdf_safe','reference_environment_m','tsdf_environment_m'])
        for a,b in zip(csv.DictReader(fcl),csv.DictReader(esdf),strict=True):
            if row is None:break
            index=int(a['state_index'])
            if index!=int(b['baseline_state_index']):raise ValueError('Saved reference order changed')
            if index!=int(row['baseline_state_index']):continue
            if index<=previous:raise ValueError('Query state indices must be increasing')
            previous=index
            if int(row['state_index'])!=target:raise ValueError('TSDF result row order changed')
            for name,reference in [('method01b',a),('method02',b)]:
                result=comparisons[name];result['compared_states']+=1
                if int(row['unknown']):result['unknown']+=1;continue
                de,ds=float(row['environment_distance_m']),float(row['self_distance_m'])
                re,rs=float(reference['environment_distance_m']),float(reference['self_distance_m'])
                if not all(math.isfinite(v) for v in [de,ds,re,rs]):raise ValueError('Nonfinite accepted distance')
                if int(row['safe'])!=int(de>=config['environment_margin_m'] and ds>=config['self_margin_m']):raise ValueError('Incorrect safety label')
                e,s=abs(de-re),abs(ds-rs);result['finite_distance_states']+=1
                result['environment_max_abs_error_m']=max(result['environment_max_abs_error_m'],e)
                result['self_max_abs_error_m']=max(result['self_max_abs_error_m'],s)
                result['environment_sum_abs']+=e;result['environment_sum_squared']+=e*e
                budget=config['validation_max_environment_abs_error_m'] if name=='method01b' else 2e-7
                result['environment_rows_over_error_budget']+=e>budget
                if e>budget:
                    error={'baseline_state_index':index,'reference':name,'environment_abs_error_m':e,'reference_environment_m':re,'tsdf_environment_m':de}
                    error_writer.writerow(error)
                    if len(errors)<100:errors.append(error)
                old,new=int(reference['safe']),int(row['safe'])
                if old!=new:
                    result['label_mismatches']+=1;result['false_safe']+=new==1;result['false_unsafe']+=new==0
                    writer.writerow([index,name,old,new,re,de])
            target+=1;row=next(actual,None)
    if row is not None or target!=summary['states']:raise ValueError('Missing reference state rows')
    for name,result in comparisons.items():
        n=result['finite_distance_states'];budget=config['validation_max_environment_abs_error_m'] if name=='method01b' else 2e-7
        self_budget=config['validation_max_self_abs_error_m'] if name=='method01b' else 2e-7
        result['environment_mean_abs_error_m']=result.pop('environment_sum_abs')/n if n else None
        result['environment_rmse_m']=math.sqrt(result.pop('environment_sum_squared')/n) if n else None
        result.update(environment_error_budget_m=budget,self_error_budget_m=self_budget,thresholds_relaxed=False,
            all_rows_within_error_budget=result['unknown']==0 and result['environment_max_abs_error_m']<=budget and result['self_max_abs_error_m']<=self_budget)
        save(output/f'comparison_to_{name}.json',result)
    save(output/'distance_discrepancies.json',{'first_100_cases':errors,'all_cases_csv':'distance_discrepancies.csv','scope':'Differences from saved references; not proof of which side is correct'})
    return comparisons,time.perf_counter()-started


def selected_indices(baseline,method02):
    indices={g['offset']+round(i*(g['count']-1)/7) for g in baseline['source_groups'] for i in range(8)}
    source={key:[] for key in ['regular_32','method02_error_budget','method02_label_mismatch']}
    source['regular_32']=sorted(indices)
    audit=json.loads((method02/'error_budget_audit.json').read_text())
    source['method02_error_budget']=[row['baseline_state_index'] for row in audit['largest_environment_differences']]
    with (method02/'label_mismatches.csv').open(newline='') as stream:
        source['method02_label_mismatch']=[int(row['baseline_state_index']) for row in csv.DictReader(stream)]
    for values in source.values():indices.update(values)
    return sorted(indices),source


def run(args):
    started=time.perf_counter();root=Path(__file__).resolve().parents[2]
    cfg_path=(args.config or root/'config/method_03_tsdf.json').resolve();cfg=json.loads(cfg_path.read_text())
    if args.all_states and args.reuse_esdf_samples:raise ValueError('Shared ESDF samples are for validation only; full evaluation uses independently built mesh TSDF')
    if (cfg['threads'],cfg['repeats'],cfg['batch_size'],cfg['resolution_m'])!=(8,1,4096,.002):raise ValueError('Frozen policy: eight workers, one round, batch4096,2mm')
    if not math.isfinite(cfg['truncation_m']) or cfg['truncation_m']<=0:raise ValueError('Invalid TSDF truncation')
    baseline_dir=(cfg_path.parent/cfg['baseline_directory']).resolve();baseline_request_path=baseline_dir/'request.json'
    baseline=json.loads(baseline_request_path.read_text());baseline_summary=json.loads((baseline_dir/'summary.json').read_text())
    method02=(cfg_path.parent/cfg['method02_formal_directory']).resolve();m2=json.loads((method02/'summary.json').read_text())
    if not baseline_summary['complete'] or baseline_summary['implementation_id']!='method_01b_spheres_fcl' or baseline['state_count']!=963979:raise ValueError('Wrong sphere/FCL reference')
    if m2['states']!=963979 or m2['comparison_to_method01b']['compared_states']!=963979:raise ValueError('Method02 saved reference incomplete')
    for key in ['scene_manifest_sha256','sphere_urdf_sha256','states_binary_sha256']:
        if m2['provenance'][key]!=baseline['provenance'][key]:raise ValueError('Reference input mismatch: '+key)
    for key in ['environment_margin_m','self_margin_m']:
        if cfg[key]!=baseline[key]:raise ValueError('Safety thresholds must match')
    scene=root/'assets/scenes/fanuc_01_local/scene.json'
    if sha(scene)!=baseline['provenance']['scene_manifest_sha256']:raise ValueError('Frozen scene changed')
    for name,record in json.loads((scene.parent/'checksums.json').read_text())['files'].items():
        if sha(scene.parent/name)!=record['sha256']:raise ValueError('Scene asset changed: '+name)
    if sha(baseline['provenance']['sphere_urdf'])!=baseline['provenance']['sphere_urdf_sha256']:raise ValueError('Sphere model changed')
    full_states=Path(baseline['states_binary'])
    if sha(full_states)!=baseline['provenance']['states_binary_sha256']:raise ValueError('State input changed')
    for directory,meta in [(baseline_dir,baseline_summary),(method02,m2)]:
        if sha(directory/'results.csv')!=meta['results_csv_sha256']:raise ValueError('Saved reference CSV changed')
    mora_cfg=json.loads((root/'config/method_01_mora_spheres.json').read_text());sdk=Path(mora_cfg['sdk_prefix']);deps=Path(mora_cfg['dependency_prefix'])
    for p,key in [(sdk/'lib/libMORA.so','sdk_binary_sha256'),(sdk/'local/lib/libmicroi_ruckig.so','sdk_mir_binary_sha256'),(deps/'lib/libfcl.so.0.7.0','fcl_binary_sha256')]:
        if sha(p)!=baseline['provenance'][key]:raise ValueError('Reference runtime changed')
    for directory in [root/'thirdparty/shua',root/'thirdparty/tsdf_reference']:
        for name,expected in json.loads((directory/'source_manifest.json').read_text())['files_sha256'].items():
            if sha(directory/name)!=expected:raise ValueError('Pinned source changed: '+name)
    if not all(flag in Path('/proc/cpuinfo').read_text() for flag in ['avx2','fma']):raise ValueError('AVX2/FMA required')
    input_validation_seconds=time.perf_counter()-started
    policy='formal_8t_1r' if args.all_states else 'validation_8t_1r'
    name=f'method_03_tsdf_{policy}_'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S')
    output=(args.output or root/'reports'/name).resolve()
    if output.exists():raise ValueError('Output already exists')
    output.mkdir(parents=True)
    env=dict(os.environ)
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key]='1';env[key]='1'
    env['LD_LIBRARY_PATH']=':'.join(map(str,[sdk/'local/lib',sdk/'lib',deps/'lib']))
    build_dir=root/'build/method_03_tsdf';executable=build_dir/'tsdf_query'
    request={key:cfg[key] for key in ['resolution_m','truncation_m','threads','repeats','batch_size','nearest_filter','environment_margin_m','self_margin_m','max_field_bytes','memory_reserve_bytes','build_chunk_points','builder_workers','builder_workspace_per_worker_bytes','validation_max_environment_abs_error_m','validation_max_self_abs_error_m']}
    request.update(method_id='method_03_tsdf',baseline_request=str(baseline_request_path),output_directory=str(output),fk_reference_cases=baseline['fk_reference_cases'],whole_dataset_evaluation=args.all_states)
    native_request=output/'request.json';save(native_request,request)
    try:
        t=time.perf_counter()
        if not args.no_build:
            subprocess.run(['cmake','-S',str(root/'methods/method_03_tsdf'),'-B',str(build_dir),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_PREFIX_PATH='+';'.join(map(str,[sdk,sdk/'local',deps]))],check=True,env=env)
            subprocess.run(['cmake','--build',str(build_dir),'-j2'],check=True,env=env)
        build_seconds=time.perf_counter()-t if not args.no_build else 0.
        t=time.perf_counter();subprocess.run([str(executable),'test',str(native_request)],check=True,env=env);analytic_seconds=time.perf_counter()-t
        if args.check:
            save(output/'summary.json',{'complete':True,'analytic_only':True,'whole_dataset_evaluation':False,'query_started':False,'analytic_tests':json.loads((output/'analytic_tests.json').read_text())})
            print(json.dumps({'phase':'analytic_checks_complete','output':str(output)}),flush=True);return 0
        mode='shared_esdf_samples_validation_only' if args.reuse_esdf_samples else 'independent_mesh_sampling'
        implementation={str(p.relative_to(root)):sha(p) for p in sorted((root/'methods/method_03_tsdf').rglob('*')) if p.is_file() and p.suffix in ['.py','.cpp','.h','.txt']}
        shared_sources={str(p.relative_to(root)):sha(p) for p in sorted((root/'methods/method_02_esdf').rglob('*')) if p.is_file() and p.suffix in ['.py','.cpp','.h','.txt']}
        key_data={'method':'03_tsdf','baseline_request_sha256':sha(baseline_request_path),'resolution_m':cfg['resolution_m'],'truncation_m':cfg['truncation_m'],'sampling_mode':mode,'implementation':implementation,'shared_sources':shared_sources}
        key=hashlib.sha256(json.dumps(key_data,sort_keys=True).encode()).hexdigest()
        cache=root/'artifacts/method_03'/f'tsdf_2mm_mu{cfg["truncation_m"]*1000:g}mm_{key[:12]}'
        cache.mkdir(parents=True,exist_ok=True);request.update(field_directory=str(cache),field_cache_key=key)
        save(native_request,request);t=time.perf_counter()
        if not (cache/'preflight.json').exists():subprocess.run([str(executable),'prepare',str(native_request)],check=True,env=env)
        pre=json.loads((cache/'preflight.json').read_text())
        if pre['field_cache_key']!=key or not pre['complete']:raise ValueError('Stale TSDF preflight')
        preflight_seconds=time.perf_counter()-t;t=time.perf_counter();reused=(cache/'field.json').exists()
        field=build(cache,request,reuse_samples=(cfg_path.parent/cfg['reference_esdf_directory']).resolve() if args.reuse_esdf_samples else None)
        field_seconds=time.perf_counter()-t
        if args.prepare_only:
            save(output/'preparation.json',{'complete':True,'query_started':False,'field':field,'preflight':pre,'sampling_mode':mode});return 0
        # Native holds both normalized mmap and one shared metric decode, plus rows.
        available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
        query_nodes=963979 if args.all_states else 75
        required=2*field['field_bytes']+query_nodes*320+cfg['memory_reserve_bytes']
        save(output/'memory_preflight.json',{'available_bytes':available,'estimated_required_with_reserve':required,'fits':available>=required,'field_copies_shared_across_workers':True})
        if available<required:raise MemoryError('Insufficient memory for normalized map, shared decode, result buffer and reserve')
        t=time.perf_counter()
        if args.all_states:
            indices=[];count=baseline['state_count'];states=full_states;selection={'all_input_states':True}
        else:
            indices,selection=selected_indices(baseline,method02);count=len(indices);states=output/'states.float64.bin'
            with full_states.open('rb') as original,states.open('wb') as target:
                for index in indices:
                    original.seek(index*48);data=original.read(48)
                    if len(data)!=48:raise ValueError('Incomplete sampled state')
                    target.write(data)
        input_preparation_seconds=time.perf_counter()-t
        if args.all_states:
            _,hard=selected_indices(baseline,method02)
            validation_indices=sorted({round(i*(count-1)/63) for i in range(64)}|set(hard['method02_error_budget'])|set(hard['method02_label_mismatch']))
        else:validation_indices=list(range(count))
        request.update(states_binary=str(states),state_count=count,baseline_state_indices=indices,validation_indices=validation_indices,batch_size=cfg['batch_size'] if args.all_states else cfg['smoke_batch_size'],selection=selection)
        request['provenance']={**baseline['provenance'],'baseline_method_config_sha256':baseline['provenance']['method_config_sha256'],'method_config_sha256':sha(cfg_path),'query_states_sha256':sha(states),'method02_query_summary_sha256':sha(method02/'summary.json'),'tsdf_reference_manifest_sha256':sha(root/'thirdparty/tsdf_reference/source_manifest.json')}
        save(native_request,request)
        t=time.perf_counter();subprocess.run([str(executable),'run',str(native_request)],check=True,env=env);query_process_seconds=time.perf_counter()-t
        t=time.perf_counter();subprocess.run([str(executable),'verify',str(native_request)],check=True,env=env);verification_process_seconds=time.perf_counter()-t
        summary=json.loads((output/'summary.json').read_text());validation=json.loads((output/'validation.json').read_text())
        comparison,comparison_seconds=compare_saved(output,baseline_dir,method02,summary,cfg)
        implementation_passed=summary['unknown']==0 and summary['invalid_environment_witnesses']==0 and summary['invalid_self_witnesses']==0 and comparison['method02']['all_rows_within_error_budget']
        accepted=implementation_passed and validation['passed'] and comparison['method01b']['all_rows_within_error_budget']
        summary.update(complete=accepted,execution_complete=True,query_complete=True,validation_pending=False,implementation_checks_passed=implementation_passed,numerical_acceptance_passed=accepted,
            whole_dataset_evaluation=args.all_states,validation=validation,comparison_to_method01b=comparison['method01b'],comparison_to_method02=comparison['method02'],comparison_seconds=comparison_seconds,
            field_cache_reused=reused,sampling_mode=mode,input_validation_seconds=input_validation_seconds,input_preparation_seconds=input_preparation_seconds,
            native_build_seconds=build_seconds,analytic_test_process_seconds=analytic_seconds,field_preflight_process_seconds=preflight_seconds,
            field_build_or_cache_validation_seconds=field_seconds,native_query_process_seconds=query_process_seconds,independent_verification_process_seconds=verification_process_seconds,
            implementation_source_sha256=implementation,shared_source_sha256=shared_sources,native_executable_sha256=sha(executable),results_csv_sha256=sha(output/'results.csv'),provenance=request['provenance'],
            runner_elapsed_before_final_summary_seconds=time.perf_counter()-started)
        save(output/'summary.json',summary)
        if not accepted:save(output/'validation_failure.json',{'execution_complete':True,'query_complete':True,'numerical_acceptance_passed':False,'thresholds_relaxed':False,'reason':'Saved or independently requeried FCL mismatch, invalid witness, or TSDF band incomplete; inspect separate reports'})
        print(json.dumps({'phase':'finalized','states':count,'whole_dataset_evaluation':args.all_states,'implementation_checks_passed':implementation_passed,'numerical_acceptance_passed':accepted,'summary':str(output/'summary.json')},ensure_ascii=False),flush=True)
        return 0 if accepted else 2
    except Exception as error:
        save(output/'FAILED.json',{'execution_complete':False,'error':str(error)});raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--all-states',action='store_true');p.add_argument('--no-build',action='store_true')
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--check',action='store_true')
    p.add_argument('--reuse-esdf-samples',action='store_true',help='Validation only: derive TSDF from sealed existing mesh samples; no independent build-time claim')
    args=p.parse_args()
    if args.check and (args.all_states or args.prepare_only or args.reuse_esdf_samples):p.error('--check cannot be combined with query/preparation flags')
    raise SystemExit(run(args))

if __name__=='__main__':main()
