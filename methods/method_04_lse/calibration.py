"""Fit LSE parameters to signed FCL errors without using held-out states to fit."""
import csv
import json
import math
from pathlib import Path
import struct
import time

from occupancy import save, sha
from supervise import run as bounded_run


def calibration_cases(baseline, baseline_directory):
    selection={}
    for group in baseline['source_groups']:
        for j in range(4):
            index=group['offset']+round((2*j+1)*(group['count']-1)/8)
            selection[index]='train' if j%2==0 else 'held_out'
    if len(selection)!=16:raise ValueError('Require four source groups and sixteen distinct calibration states')
    directory=Path(baseline_directory)
    expected=json.loads((directory/'summary.json').read_text())['results_csv_sha256']
    if sha(directory/'results.csv')!=expected:raise ValueError('Frozen FCL reference CSV changed')
    distances={}
    with (directory/'results.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            index=int(row['state_index'])
            if index in selection:distances[index]=float(row['environment_distance_m'])
            if len(distances)==len(selection):break
    if len(distances)!=16:raise ValueError('Missing FCL reference state')
    cases=[]
    with Path(baseline['states_binary']).open('rb') as stream:
        for index,split in sorted(selection.items()):
            stream.seek(index*48);q=struct.unpack('<6d',stream.read(48))
            if not all(math.isfinite(v) for v in (*q,distances[index])):raise ValueError('Nonfinite calibration input')
            cases.append({'baseline_state_index':index,'split':split,
                'q_internal_rad':q,'fcl_clearance_m':distances[index]})
    return cases


def fit_parameters(candidates, lower, upper, tolerance):
    """For f=f_beta+b, each fitted error imposes e-upper <= b <= e-lower."""
    if not candidates or not all(math.isfinite(v) for v in (lower,upper,tolerance)) or lower>upper or tolerance<0:
        raise ValueError('Invalid calibration target/candidates')
    results=[]
    for candidate in candidates:
        splits={key:[] for key in ('train','held_out')}
        for row in candidate['cases']:
            error=row['fcl_clearance_m']-row['unshifted_lse_clearance_m']
            if not math.isfinite(error):raise ValueError('Nonfinite calibration error')
            splits[row['split']].append(error)
        if any(not values for values in splits.values()):raise ValueError('Require training and held-out cases')
        train=splits['train'];lo=max(train)-upper;hi=min(train)-lower
        offset=(lo+hi)/2
        checked={}
        for split,values in splits.items():
            shifted=[value-offset for value in values]
            checked[split]={'states':len(values),'signed_error_min_m':min(shifted),
                'signed_error_max_m':max(shifted),'violations':sum(v<lower-tolerance or v>upper+tolerance for v in shifted)}
        results.append({'beta_per_m':candidate['beta_per_m'],
            'scalar_error_bound_m':candidate['scalar_error_bound_m'],
            'field_value_offset_m':offset,'training_offset_interval_m':[lo,hi],
            'training_error_span_m':max(train)-min(train),
            'training_feasible':checked['train']['violations']==0,'checks':checked})
    # Select using training data only. Held-out errors cannot change this choice.
    selected=min(results,key=lambda r:(not r['training_feasible'],
        0 if r['training_feasible'] else r['training_error_span_m'],r['beta_per_m']))
    passed=selected['training_feasible'] and selected['checks']['held_out']['violations']==0
    return {'complete':True,'passed':passed,'target_signed_error_m':[lower,upper],
        'numerical_roundoff_m':tolerance,'selected':selected,'candidates':results,
        'selection_uses_held_out_cases':False,'formal_trajectory_evaluation':False,
        'global_error_bound_proved':False,
        'scope':'Eight training states and eight separate held-out states; global spatial/trajectory error remains unverified',
        'reason':'sample_calibration_passed' if passed else 'No passing training fit, or selected fit failed held-out validation; original construction retained'}


def calibrate_field(cache, meta, request, cfg, baseline, baseline_directory, output, binary, env):
    started=time.perf_counter()
    cases=calibration_cases(baseline,baseline_directory)
    calibration_request={**request,'calibration_cases':cases,
        'calibration_beta_multipliers':cfg['calibration_beta_multipliers']}
    path=output/'calibration_request.json';save(path,calibration_request)
    supervisor=bounded_run([str(binary),'calibrate',str(path)],env=env,
        log=output/'calibration.log',memory_bytes=cfg['worker_memory_bytes'],
        wall_seconds=cfg['calibration_wall_timeout_s'])
    measurements=json.loads((cache/'calibration_measurements.json').read_text())
    if not measurements['complete']:raise ValueError('Incomplete calibration measurements')
    result=fit_parameters(measurements['candidates'],cfg['environment_underestimate_min_m'],
        cfg['environment_underestimate_max_m'],cfg['environment_error_roundoff_m'])
    result.update(process_supervisor=supervisor,calibration_total_seconds=time.perf_counter()-started,
        reference_results_sha256=sha(Path(baseline_directory)/'results.csv'),
        calibration_request_sha256=sha(path),initial_beta_per_m=meta['beta_per_m'],
        initial_smoothing_error_m=cfg['lse_error_m'])
    save(cache/'calibration.json',result);save(output/'parameter_calibration.json',result)
    meta.update(parameter_selection=cfg['lse_parameter_selection'],
        initial_smoothing_error_m=cfg['lse_error_m'],parameter_calibration_passed=result['passed'],
        parameter_calibration=result,distance_error_validation_pending=True,
        sign_certificate_scope='Unshifted hard occupancy program only; the calibrated field offset is not covered by that certificate')
    if result['passed']:
        chosen=result['selected']
        meta.update(beta_per_m=chosen['beta_per_m'],lse_error_m=chosen['scalar_error_bound_m'],
            scalar_error_bound_m=chosen['scalar_error_bound_m'],field_value_offset_m=chosen['field_value_offset_m'])
    for name in ('calibration.json','calibration_measurements.json'):
        meta['files_sha256'][name]=sha(cache/name)
    save(cache/'field.json',meta);(cache/'field.json.sha256').write_text(sha(cache/'field.json')+'\n')
    return meta,result
