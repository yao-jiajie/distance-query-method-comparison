"""Native halfspace LSE integration. Default: bounded real-part smoke, no full run."""
from __future__ import annotations
import argparse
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
from occupancy import preflight,voxelize,save,sha
from supervise import run as bounded_run
from comparison import compare_saved
from calibration import calibrate_field
from theory_policy import MODE as THEORY_MODE, apply_theory_policy, finalize_without_error_validation
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'methods/method_03_tsdf'))
import importlib.util
_spec=importlib.util.spec_from_file_location("method03_selection",ROOT/"methods/method_03_tsdf/runner.py")
_shared=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_shared)
selected_indices=_shared.selected_indices


def validate_inputs(cfg):
    baseline_dir=(ROOT/'config'/cfg['baseline_directory']).resolve();baseline_request=baseline_dir/'request.json'
    baseline=json.loads(baseline_request.read_text());summary=json.loads((baseline_dir/'summary.json').read_text())
    if not summary['complete'] or summary['implementation_id']!='method_01b_spheres_fcl':raise ValueError('Require complete matched sphere/FCL reference')
    if (cfg['threads'],cfg['repeats'],cfg['batch_size'],cfg['resolution_m'])!=(8,1,4096,.002):raise ValueError('Frozen comparison policy:8workers/1round/batch4096/2mm')
    if baseline['state_count']!=963979:raise ValueError('Wrong input dataset')
    if cfg['self_margin_m']!=baseline['self_margin_m']:raise ValueError('Self margin must match')
    if cfg['reference_environment_margin_m']!=baseline['environment_margin_m'] or cfg['reference_environment_margin_m']!=.012:raise ValueError('FCL reference retains its historical 12mm margin')
    if cfg.get('lse_parameter_selection')==THEORY_MODE:
        if cfg.get('error_validation_enabled',True) or cfg.get('environment_euclidean_error_used_for_acceptance',True):raise ValueError('Theory-only policy must disable measured error acceptance')
        if not math.isfinite(cfg['environment_margin_m']) or cfg['environment_margin_m']<0:raise ValueError('Separate barrier offset must be finite and nonnegative')
    elif (cfg['environment_margin_m'],cfg['environment_underestimate_min_m'],cfg['environment_underestimate_max_m'])!=(.006,0.,.006):raise ValueError('LSE target: FCL minus LSE in [0,6]mm; subtract a separate 6mm')
    scene=ROOT/'assets/scenes/fanuc_01_local/scene.json'
    if sha(scene)!=baseline['provenance']['scene_manifest_sha256']:raise ValueError('Scene manifest changed')
    for name,record in json.loads((scene.parent/'checksums.json').read_text())['files'].items():
        if sha(scene.parent/name)!=record['sha256']:raise ValueError('Scene asset changed')
    for path,key in [(baseline['provenance']['sphere_urdf'],'sphere_urdf_sha256'),(baseline['states_binary'],'states_binary_sha256')]:
        if sha(path)!=baseline['provenance'][key]:raise ValueError('Frozen input changed: '+str(path))
    sdk_cfg=json.loads((ROOT/'config/method_01_mora_spheres.json').read_text());sdk=Path(sdk_cfg['sdk_prefix']);deps=Path(sdk_cfg['dependency_prefix'])
    for path,key in [(sdk/'lib/libMORA.so','sdk_binary_sha256'),(sdk/'local/lib/libmicroi_ruckig.so','sdk_mir_binary_sha256'),(deps/'lib/libfcl.so.0.7.0','fcl_binary_sha256')]:
        if sha(path)!=baseline['provenance'][key]:raise ValueError('Reference runtime changed')
    for directory in [ROOT/'thirdparty/lse',ROOT/'thirdparty/shua']:
        for name,expected in json.loads((directory/'source_manifest.json').read_text())['files_sha256'].items():
            if sha(directory/name)!=expected:raise ValueError('Pinned source changed: '+name)
    if not all(v in Path('/proc/cpuinfo').read_text() for v in ['avx2','fma']):raise ValueError('SHUA requires AVX2/FMA')
    return baseline_dir,baseline_request,baseline,sdk,deps


def field_cache_validate(cache,request):
    if sha(cache/'field.json')!=(cache/'field.json.sha256').read_text().strip():raise ValueError('LSE metadata checksum changed')
    meta=json.loads((cache/'field.json').read_text())
    certified=meta['strict_sign_certified'] or (meta.get('construction_profile')=='compressed_binary_partition_phi_v1' and meta.get('closed_occupancy_set_certified',False))
    if not meta['complete'] or not certified or meta['field_cache_key']!=request['field_cache_key']:raise ValueError('LSE cache identity/certificate changed')
    if meta.get('initial_smoothing_error_m',meta['lse_error_m'])!=request['lse_error_m'] or meta['resolution_m']!=request['resolution_m']:raise ValueError('LSE field parameters changed')
    if meta.get('parameter_selection') and meta['parameter_selection']!=request.get('lse_parameter_selection'):raise ValueError('LSE parameter-selection policy changed')
    if meta['source_part_ids']!=request['source_part_ids'] or meta['whole_scene_geometry']!=request['whole_scene_geometry']:raise ValueError('LSE geometry scope changed')
    for name,digest in meta['files_sha256'].items():
        if sha(cache/name)!=digest:raise ValueError('LSE field artifact changed: '+name)
    return meta


def bind_query_cache(request, cfg, field, binary):
    """Bind disposable plans to sealed field bytes, executable and query settings."""
    if not cfg.get('query_plan_persistence', False):
        return
    identity={'format':2,'field_metadata_sha256':sha(field/'field.json'),
        'native_executable_sha256':sha(binary),
        'query_settings':{k:v for k,v in cfg.items() if k.startswith('query_')}}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    request.update(query_plan_cache_identity=digest,
        query_plan_cache_directory=str(ROOT/'artifacts/method_04/query_plans'/digest),
        query_cache_provenance=identity)


def reuse_frozen_field(path, request, cfg, output, binary, env):
    """Validate sealed bytes and re-export current FCL inputs before reuse."""
    path=path.resolve()
    if path.name!='field.json':raise ValueError('--field must name a sealed field.json')
    cache=path.parent;meta=json.loads(path.read_text())
    request.update(field_directory=str(cache),field_cache_key=meta['field_cache_key'],
        whole_scene_geometry=meta['whole_scene_geometry'],source_part_ids=meta['source_part_ids'])
    meta=field_cache_validate(cache,request)
    if not meta['whole_scene_geometry']:raise ValueError('State evaluation requires the complete fixed environment')
    if meta.get('construction_profile')!=cfg['construction_profile']:raise ValueError('Field construction profile changed')
    if meta.get('occupancy',{}).get('roundoff_m')!=cfg['roundoff_m']:raise ValueError('Field occupancy roundoff changed')
    check=output/'field_input_check'
    check_request=output/'field_input_check_request.json'
    save(check_request,{**request,'field_directory':str(check)})
    bounded_run([str(binary),'prepare',str(check_request)],env=env,
        log=output/'field_input_check.log',memory_bytes=cfg['worker_memory_bytes'],
        wall_seconds=cfg['worker_wall_timeout_s'])
    for name in ['model.json','geometry.json']:
        if sha(check/name)!=meta['files_sha256'][name]:
            raise ValueError('Sealed field differs from current frozen FCL input: '+name)
    geometry=json.loads((check/'geometry.json').read_text())
    if [p['id'] for p in geometry['parts']]!=meta['source_part_ids']:
        raise ValueError('Sealed field omits or reorders fixed parts')
    request['field_reuse_provenance']={'field_metadata_sha256':sha(path),
        'current_input_reexport_matches':True,'original_build_timing_reused':False}
    save(output/'whole_scene_preflight.json',preflight(geometry,cfg))
    return cache,meta


def run(args):
    started=time.perf_counter();cfg_path=(args.config or ROOT/'config/method_04_lse.json').resolve();cfg=json.loads(cfg_path.read_text())
    _,baseline_request,baseline,sdk,deps=validate_inputs(cfg)
    if args.field is None and cfg.get('field_artifact') and not args.preflight_only:args.field=(ROOT/cfg['field_artifact']).resolve()
    output=(args.output or ROOT/'reports'/('method_04_lse_'+('formal' if args.all_states else 'preflight' if args.preflight_only else 'preparation' if args.prepare_only else 'smoke')+'_'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S'))).resolve()
    if output.exists():raise ValueError('Output exists; select a new report directory')
    output.mkdir(parents=True)
    env=dict(os.environ)
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[key]='1';os.environ[key]='1'
    env['LD_LIBRARY_PATH']=':'.join(map(str,[sdk/'local/lib',sdk/'lib',deps/'lib']))
    build=ROOT/'build/method_04_lse';binary=build/'lse_query';native_request=output/'request.json'
    request={**cfg,'output_directory':str(output),'baseline_request':str(baseline_request),'fk_reference_cases':baseline['fk_reference_cases']}
    save(native_request,request)
    try:
        if not args.no_build:
            sysroot=Path(cfg['cgal_sysroot'])
            subprocess.run(['cmake','-S',str(ROOT/'methods/method_04_lse'),'-B',str(build),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_PREFIX_PATH='+';'.join(map(str,[sdk,sdk/'local',deps])),
                '-DCGAL_DIR='+cfg['cgal_dir'],'-DGMP_INCLUDE_DIR='+str(sysroot/'include/x86_64-linux-gnu'),'-DMPFR_INCLUDE_DIR='+str(sysroot/'include'),
                '-DGMP_LIBRARIES=/lib/x86_64-linux-gnu/libgmp.so.10','-DMPFR_LIBRARIES=/lib/x86_64-linux-gnu/libmpfr.so.6',
                '-DBoost_DIR='+str(sysroot/'lib/x86_64-linux-gnu/cmake/Boost-1.74.0')],check=True,env=env)
            subprocess.run(['cmake','--build',str(build),'--target','lse_query','-j2'],check=True,env=env)
        if args.check or cfg.get('error_validation_enabled',True):
            subprocess.run([str(binary),'test',str(native_request)],check=True,env=env)
        if args.check:
            save(output/'summary.json',{'complete':True,'analytic_only':True,'query_complete':False,'whole_dataset_evaluation':False});return 0
        if args.query_points or args.acceleration_check or args.sphere_check:
            if args.field is None or args.field.name!='field.json':raise ValueError('Point query/check requires --field /path/to/field.json')
            points=args.query_points or args.acceleration_check or args.sphere_check
            path=args.field.resolve();meta=json.loads(path.read_text());cache=path.parent
            request.update(field_directory=str(cache),field_cache_key=meta['field_cache_key'],whole_scene_geometry=meta['whole_scene_geometry'],source_part_ids=meta['source_part_ids'],query_points_binary=str(points.resolve()))
            if args.point_sources:
                request['query_point_sources']=str(args.point_sources.resolve())
            if args.sphere_check:
                if not args.point_sources or not args.reference_values:raise ValueError('--sphere-check requires --point-sources and --reference-values')
                request['query_reference_values']=str(args.reference_values.resolve())
            field_cache_validate(cache,request);bind_query_cache(request,cfg,cache,binary);save(native_request,request)
            mode='sphere-minimum-check' if args.sphere_check else 'acceleration-check' if args.acceleration_check else 'query'
            supervised=bounded_run([str(binary),mode,str(native_request)],env=env,log=output/'point_query.log',memory_bytes=cfg['worker_memory_bytes'],wall_seconds=cfg['worker_wall_timeout_s'])
            result=json.loads((output/('sphere_minimum_check.json' if args.sphere_check else 'acceleration_check.json' if args.acceleration_check else 'point_query.json')).read_text())
            result.update(output_contract='function_value_and_spatial_gradient',query_input_sha256=sha(points),field_metadata_sha256=sha(path),
                output_sha256=sha(output/('sphere_minimum_check.json' if args.sphere_check else 'accelerated_values.float64.bin' if args.acceleration_check else 'function_values_gradients.float64.bin')),native_executable_sha256=sha(binary),process_supervisor=supervised,whole_dataset_evaluation=False)
            if args.point_sources:result['query_point_sources_sha256']=sha(args.point_sources)
            if args.reference_values:result['query_reference_values_sha256']=sha(args.reference_values)
            save(output/'summary.json',result);print(json.dumps({'phase':mode+'_complete','points':result['points'],'output':str(output)}),flush=True);return 0
        implementation={str(p.relative_to(ROOT)):sha(p) for folder in ['methods/method_04_lse','methods/method_02_esdf/native'] for p in sorted((ROOT/folder).rglob('*')) if p.is_file() and p.suffix in ['.py','.cpp','.h','.hpp','.txt']}
        if args.field:
            if args.preflight_only:
                raise ValueError('--field reuse applies to preparation, state evaluation or point queries')
            field_started=time.perf_counter()
            cache,meta=reuse_frozen_field(args.field,request,cfg,output,binary,env)
            whole=True;reused=True;field_seconds=time.perf_counter()-field_started
            save(native_request,request)
        else:
            keydata={'baseline_request':sha(baseline_request),'implementation':implementation,'config_sha256':sha(cfg_path),'scope':'whole_scene' if args.all_states or args.prepare_only or args.preflight_only or args.scene_validation else 'explicit_one_part_smoke'}
            key=hashlib.sha256(json.dumps(keydata,sort_keys=True).encode()).hexdigest()
            cache=ROOT/'artifacts/method_04'/('lse_2mm_'+key[:12]);cache.mkdir(parents=True,exist_ok=True)
            (output/'construction_progress.json').symlink_to(cache/'progress.json')
            request.update(field_directory=str(cache),field_cache_key=key);save(native_request,request)
            if not (cache/'preflight.json').exists():subprocess.run([str(binary),'prepare',str(native_request)],check=True,env=env)
            geometry=json.loads((cache/'geometry.json').read_text());full=preflight(geometry,cfg)
            save(output/'whole_scene_preflight.json',full)
            whole=args.all_states or args.prepare_only or args.preflight_only or args.scene_validation
            if args.preflight_only:
                save(output/'summary.json',{'execution_complete':True,'complete':True,'query_complete':False,'whole_dataset_evaluation':False,'whole_scene_preflight':full});return 0
            selected=geometry if whole else {**geometry,'parts':[p for p in geometry['parts'] if p['id']==cfg['smoke_fixed_part_id']]}
            if not selected['parts']:raise ValueError('Smoke part missing from frozen geometry')
            request.update(source_part_ids=[p['id'] for p in selected['parts']],whole_scene_geometry=whole)
            selected_path=cache/'selected_geometry.json'
            if selected_path.exists() and json.loads(selected_path.read_text())!=selected:raise ValueError('Cached geometry changed')
            save(selected_path,selected);save(native_request,request)
            field_started=time.perf_counter();reused=(cache/'field.json').exists()
            if reused:meta=field_cache_validate(cache,request)
            else:
                compressed=whole and cfg.get('construction_profile')=='compressed_binary_partition_phi_v1'
                if not compressed:
                    occ=voxelize(selected,cache,cfg);size=occ['layout']
                    if size['canonical_cells']>cfg['max_canonical_cells'] or size['all_sign_strata']>cfg['max_sign_strata']:raise MemoryError('Canonical or sign-strata work guard; no partial field published')
                    available=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))*1024
                    if size['core_array_bytes_estimate']+cfg['memory_reserve_bytes']>available:raise MemoryError('Canonical memory estimate exceeds host reserve')
                    request['occupied_count']=occ['occupied_count'];save(native_request,request)
                else:
                    available=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))*1024
                    if cfg['construction_memory_bytes']+cfg['memory_reserve_bytes']>available:raise MemoryError('Compressed construction budget plus host reserve exceeds available memory')
                    import numpy as np
                    from scipy.spatial import ConvexHull
                    support_started=time.perf_counter()
                    voxel_geometry={**selected,'parts':[{**p,'support_planes':ConvexHull(np.asarray(p['vertices_world_m'],np.float64)).equations.tolist()} for p in selected['parts']]}
                    save(cache/'voxelization_geometry.json',voxel_geometry)
                    support_seconds=time.perf_counter()-support_started
                    if args.reuse_occupancy_report:
                        import shutil
                        previous=json.loads((args.reuse_occupancy_report/'request.json').read_text());source=Path(previous['field_directory'])
                        if (previous['resolution_m'],previous['roundoff_m'])!=(cfg['resolution_m'],cfg['roundoff_m']):raise ValueError('Reused occupancy resolution/roundoff changed')
                        for name in ['selected_geometry.json','voxelization_geometry.json']:
                            if sha(source/name)!=sha(cache/name):raise ValueError('Reused occupancy source geometry changed')
                        occ_source=json.loads((source/'occupancy.json').read_text())
                        if not occ_source['complete'] or 'compressed_occupied_regions' not in occ_source:raise ValueError('Require completed compressed occupancy')
                        digests={name:sha(source/name) for name in ['occupancy.json','occupancy_regions.int64.bin','occupancy_masks.uint64.bin']}
                        for name,digest in digests.items():
                            shutil.copy2(source/name,cache/name)
                            if sha(cache/name)!=digest:raise ValueError('Occupancy transfer changed bytes')
                        request['reuse_compressed_occupancy']=True
                        request['occupancy_reuse_provenance']={'source_report':str(args.reuse_occupancy_report.resolve()),'source_field_directory':str(source),'files_sha256':digests}
                        save(native_request,request)
                supervised=bounded_run([str(binary),'construct',str(native_request)],env=env,log=output/'construction.log',memory_bytes=cfg['construction_memory_bytes'] if compressed else cfg['worker_memory_bytes'],wall_seconds=cfg['construction_wall_timeout_s'] if compressed else cfg['worker_wall_timeout_s'])
                occ=json.loads((cache/'occupancy.json').read_text())
                files=['program.bin' if compressed else 'program.json','certificate.json','selected_geometry.json','occupancy.json','model.json','geometry.json','preflight.json']+(['voxelization_geometry.json','occupancy_regions.int64.bin','occupancy_masks.uint64.bin'] if compressed else ['occupied.int64.bin'])
                meta=json.loads((cache/'field.unsealed.json').read_text());meta.update(whole_scene_geometry=whole,source_geometry_sha256=sha(cache/'geometry.json'),source_model_sha256=sha(cache/'model.json'),
                    files_sha256={name:sha(cache/name) for name in files},
                    construction_supervisor=supervised,mesh_to_occupancy_seconds=occ['mesh_to_occupancy_seconds'],layout=occ.get('layout'),field_build_elapsed_seconds=time.perf_counter()-field_started)
                if compressed:
                    meta['convex_support_preparation_seconds']=support_seconds
                    meta['native_mesh_to_occupancy_seconds']=meta['mesh_to_occupancy_seconds']
                    meta['mesh_to_occupancy_seconds']+=support_seconds
                save(cache/'field.json',meta);(cache/'field.json.sha256').write_text(sha(cache/'field.json')+'\n');field_cache_validate(cache,request)
            field_seconds=time.perf_counter()-field_started
        if cfg.get('lse_parameter_selection')==THEORY_MODE:
            meta=apply_theory_policy(meta,cfg)
            save(cache/'field.json',meta);(cache/'field.json.sha256').write_text(sha(cache/'field.json')+'\n')
            field_cache_validate(cache,request)
        calibration=None
        if whole and cfg.get('lse_parameter_selection')=='fcl_calibrated_beta_and_offset':
            calibration=meta.get('parameter_calibration')
            if calibration is None:
                save(output/'progress.json',{'phase':'parameter_calibration','construction_complete':True,'whole_dataset_evaluation':False})
                meta,calibration=calibrate_field(cache,meta,request,cfg,baseline,baseline_request.parent,output,binary,env)
                field_cache_validate(cache,request)
            save(output/'parameter_calibration.json',calibration)
        if args.prepare_only:
            complete=calibration is None or calibration['passed']
            save(output/'summary.json',{'execution_complete':True,'construction_complete':True,'complete':complete,'parameter_calibration_passed':None if calibration is None else calibration['passed'],'query_complete':False,'whole_scene_geometry':whole,'whole_dataset_evaluation':False,'distance_error_validation_pending':cfg.get('error_validation_enabled',True),'error_validation_performed':False,'validation_status':'not_requested' if not cfg.get('error_validation_enabled',True) else 'pending','distance_error_acceptance_passed':None,'field_cache_reused':reused,'field_build_or_validation_seconds':field_seconds,'environment_margin_m':cfg['environment_margin_m'],'reference_environment_margin_m':cfg['reference_environment_margin_m'],'field':meta,'parameter_calibration':calibration,'native_executable_sha256':sha(binary),'field_metadata_sha256':sha(cache/'field.json'),'field_directory':str(cache),'runner_elapsed_seconds':time.perf_counter()-started})
            save(output/'progress.json',{'phase':'preparation_complete_theory_only' if cfg.get('lse_parameter_selection')==THEORY_MODE else 'construction_and_calibration_complete' if complete else 'construction_complete_calibration_failed','construction_complete':True,'parameter_calibration_passed':None if calibration is None else calibration['passed'],'whole_dataset_evaluation':False,'query_complete':False,'error_validation_performed':False})
            print(json.dumps({'phase':'preparation_complete','construction_complete':True,'parameter_calibration_passed':None if calibration is None else calibration['passed'],'field_directory':str(cache),'output':str(output)}),flush=True)
            return 0 if complete else 2
        if calibration is not None and not calibration['passed']:raise ValueError('FCL parameter calibration failed; field built but not ready for trajectory evaluation')
        bind_query_cache(request,cfg,cache,binary)
        request['distance_error_validation_pending_at_start']=meta.get('distance_error_validation_pending',True)
        m2=(ROOT/'config'/cfg['method02_formal_directory']).resolve()
        if cfg.get('error_validation_enabled',True):indices,selection=selected_indices(baseline,m2)
        else:indices=sorted({g['offset']+round(i*(g['count']-1)/7) for g in baseline['source_groups'] for i in range(8)});selection={'method02_error_budget':[],'method02_label_mismatch':[]}
        profile_count=getattr(args,'profile_states',None)
        if profile_count is not None:
            if cfg.get('error_validation_enabled',True):raise ValueError('Timing profile is separate from error verification')
            groups=baseline['source_groups']
            if profile_count<8 or profile_count>64 or profile_count%8 or profile_count%len(groups):
                raise ValueError('Profile requires 8..64 states, divisible by eight and source count')
            per_source=profile_count//len(groups);indices=[]
            for group in groups:
                if group['count']<per_source:raise ValueError('Insufficient source states')
                first=group['offset']+(group['count']-per_source)//2
                indices.extend(range(first,first+per_source))
            request.update(timing_profile_only=True,profile_selection='Consecutive middle window from every source; no FCL-error or prior-winner selection')
        if args.all_states:
            count=963979;states=Path(baseline['states_binary']);indices=[]
            validation=sorted({round(i*(count-1)/63) for i in range(64)}|set(selection['method02_error_budget'])|set(selection['method02_label_mismatch']))
        else:
            count=len(indices);states=output/'states.float64.bin';validation=list(range(count))
            with Path(baseline['states_binary']).open('rb') as src,states.open('wb') as dest:
                for i in indices:src.seek(i*48);data=src.read(48);assert len(data)==48;dest.write(data)
        if not cfg.get('error_validation_enabled',True):validation=[]
        request.update(state_count=count,states_binary=str(states),baseline_state_indices=indices,validation_indices=validation,batch_size=cfg['batch_size'] if args.all_states else cfg['smoke_batch_size'],whole_dataset_evaluation=args.all_states)
        if profile_count is not None:request['batch_size']=profile_count//8
        request['provenance']={**baseline['provenance'],'method_config_sha256':sha(cfg_path),'query_states_sha256':sha(states),'lse_manifest_sha256':sha(ROOT/'thirdparty/lse/source_manifest.json')};save(native_request,request)
        query_timeout=cfg.get('formal_query_wall_timeout_s',86400) if args.all_states else cfg['worker_wall_timeout_s']
        validation_timeout=cfg.get('formal_validation_wall_timeout_s',3600) if args.all_states else cfg['worker_wall_timeout_s']
        available=int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:')))*1024
        if cfg['worker_memory_bytes']+cfg['memory_reserve_bytes']>available:raise MemoryError('Query budget plus host reserve exceeds available memory')
        save(output/'progress.json',{'phase':'query_starting','completed':0,'total':count,'query_complete':False,'distance_error_acceptance_passed':None})
        query_supervisor=bounded_run([str(binary),'run',str(native_request)],env=env,log=output/'query.log',memory_bytes=cfg['worker_memory_bytes'],wall_seconds=query_timeout)
        if not cfg.get('error_validation_enabled',True):
            result=json.loads((output/'summary.json').read_text())
            result.update(whole_dataset_evaluation=args.all_states,whole_scene_geometry=whole,
                implementation_source_sha256=implementation,native_executable_sha256=sha(binary),
                results_csv_sha256=sha(output/'results.csv'),field_cache_reused=reused,
                field_build_or_validation_seconds=field_seconds,query_process_supervisor=query_supervisor,
                provenance=request['provenance'],runner_elapsed_seconds=time.perf_counter()-started)
            status=finalize_without_error_validation(output,result)
            print(json.dumps({'phase':'finalized','states':count,'error_validation_performed':False,
                'query_outputs_valid':result['query_outputs_valid'],'summary':str(output/'summary.json')}),flush=True)
            return status
        save(output/'progress.json',{'phase':'independent_validation','completed':count,'total':count,'query_complete':True,'distance_error_acceptance_passed':None})
        verify_supervisor=bounded_run([str(binary),'verify',str(native_request)],env=env,log=output/'validation.log',memory_bytes=cfg['worker_memory_bytes'],wall_seconds=validation_timeout)
        s=json.loads((output/'summary.json').read_text());v=json.loads((output/'validation.json').read_text())
        implementation_ok=s['unknown']==0 and s['invalid_function_gradients']==0 and s['invalid_self_witnesses']==0 and json.loads((output/'analytic_tests.json').read_text())['passed']
        comparisons=None;comparison_seconds=0.
        if whole:
            baseline_dir=baseline_request.parent
            for folder in [baseline_dir,m2]:
                expected=json.loads((folder/'summary.json').read_text())['results_csv_sha256']
                if sha(folder/'results.csv')!=expected:raise ValueError('Historical comparison CSV changed')
            comparisons,comparison_seconds=compare_saved(output,baseline_dir,m2,s,cfg)
        distance_passed=v['distance_error_acceptance_passed'] and (not whole or comparisons['method01b']['distance_error_acceptance_passed'])
        accepted=implementation_ok and v['passed'] and distance_passed and (not whole or comparisons['method01b']['self_max_abs_error_m']<=cfg['validation_max_self_abs_error_m'])
        s.update(execution_complete=True,query_complete=True,validation_pending=False,implementation_checks_passed=implementation_ok,function_gradient_validation_passed=implementation_ok and v['function_gradient_passed'],distance_error_acceptance_passed=distance_passed,environment_euclidean_error_used_for_acceptance=True,numerical_acceptance_passed=accepted,complete=accepted,comparison_to_saved_references=comparisons,comparison_seconds=comparison_seconds,
            whole_dataset_evaluation=args.all_states,whole_scene_geometry=whole,validation=v,implementation_source_sha256=implementation,native_executable_sha256=sha(binary),results_csv_sha256=sha(output/'results.csv'),
            field_cache_reused=reused,field_build_or_validation_seconds=field_seconds,query_process_supervisor=query_supervisor,validation_process_supervisor=verify_supervisor,
            provenance=request['provenance'],runner_elapsed_seconds=time.perf_counter()-started)
        save(output/'summary.json',s)
        save(output/'progress.json',{'phase':'finalized','completed':count,'total':count,'query_complete':True,'execution_complete':True,'numerical_acceptance_passed':accepted})
        if not s['complete']:save(output/'validation_failure.json',{'execution_complete':True,'numerical_acceptance_passed':False,'thresholds_relaxed':False,'reason':'Function/gradient, signed 0..6mm environment underestimate, or matched self-distance validation failed; inspect validation.json'})
        print(json.dumps({'phase':'finalized','summary':str(output/'summary.json'),'states':count,'whole_scene_geometry':whole,'whole_dataset_evaluation':args.all_states,'implementation_checks_passed':implementation_ok,'numerical_acceptance_passed':accepted},ensure_ascii=False),flush=True)
        return 0 if s['complete'] else 2
    except Exception as e:
        save(output/'FAILED.json',{'execution_complete':False,'error':str(e),'whole_dataset_evaluation':args.all_states})
        previous=json.loads((output/'progress.json').read_text()) if (output/'progress.json').exists() else {}
        save(output/'progress.json',{**previous,'phase':'failed','execution_complete':False,'error':str(e)})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path);p.add_argument('--output',type=Path);p.add_argument('--no-build',action='store_true')
    flags=p.add_mutually_exclusive_group();flags.add_argument('--check',action='store_true');flags.add_argument('--preflight-only',action='store_true');flags.add_argument('--prepare-only',action='store_true');flags.add_argument('--all-states',action='store_true');flags.add_argument('--scene-validation',action='store_true');flags.add_argument('--query-points',type=Path,help='Float64 XYZ binary; return f and raw df/dx,df/dy,df/dz for each point')
    flags.add_argument('--acceleration-check',type=Path,help='Bounded eight-worker scalar/gradient comparison on at most 4096 Float64 XYZ points')
    flags.add_argument('--sphere-check',type=Path,help='Eight-worker sphere-pruning correctness check against saved exhaustive values for one actual 1037-sphere state')
    flags.add_argument('--profile-states',type=int,help='Bounded 8-worker single-round timing profile on 8..64 consecutive source-window states; no error verification')
    p.add_argument('--point-sources',type=Path,help='Explicit exported point_sources.json for active-sphere reduction verification in --acceleration-check')
    p.add_argument('--reference-values',type=Path,help='Saved exhaustive original-LSE Float64 values for --sphere-check')
    p.add_argument('--field',type=Path,help='Reuse a sealed field.json for point checks or state evaluation; state mode rechecks current FCL geometry/model hashes')
    p.add_argument('--reuse-occupancy-report',type=Path,help='Reuse a completed compressed occupancy from a previous construction report; geometry and parameter hashes are checked')
    raise SystemExit(run(p.parse_args()))
if __name__=='__main__':main()
