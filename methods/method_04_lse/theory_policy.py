"""Theory-only reporting and immutable publication of an existing LSE field."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil

from occupancy import save, sha

MODE='theoretical_smoothing_bound'


def apply_theory_policy(metadata, config):
    """A construction bound is not an empirical distance acceptance result."""
    result=deepcopy(metadata)
    budget=config['lse_error_m'];bound=result['scalar_error_bound_m']
    if not math.isfinite(budget) or budget<=0 or not math.isfinite(bound) or bound>budget+1e-15:
        raise ValueError('Field theoretical smoothing bound exceeds requested budget')
    if result.get('field_value_offset_m',0)!=0:
        raise ValueError('Theory-only profile requires an unshifted LSE field')
    result.pop('parameter_calibration',None)
    result.setdefault('source_error_probe_count',result.get('probe_count',0))
    result.setdefault('source_max_smoothing_difference_m',result.get('max_smoothing_difference_m'))
    result.update(parameter_selection=MODE,initial_smoothing_error_m=budget,lse_error_m=budget,
        field_value_offset_m=0.,parameter_calibration_passed=None,
        parameter_calibration_status='not_requested',distance_error_validation_pending=False,
        distance_error_acceptance_passed=None,distance_error_validation_status='not_requested',
        theoretical_error_scope='0 <= f_hard-f_LSE <= scalar_error_bound_m in exact arithmetic; not an Euclidean/FCL distance bound',
        error_validation_performed_this_profile=False,error_probes_performed=False,
        probe_count=0,max_smoothing_difference_m=None)
    return result


def publish_theory_field(source, artifacts, config):
    """Copy sealed unchanged program/data into a separate theory-only profile."""
    source=Path(source).resolve();directory=source.parent
    digest=sha(source)
    if digest!=(directory/'field.json.sha256').read_text().strip():raise ValueError('Source field seal changed')
    original=json.loads(source.read_text())
    for name,expected in original['files_sha256'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Invalid field artifact path')
        if sha(directory/path)!=expected:raise ValueError('Source field artifact changed: '+name)
    metadata=apply_theory_policy(original,config)
    key=hashlib.sha256(json.dumps({'source_field_sha256':digest,'policy':MODE,
        'smoothing_budget_m':config['lse_error_m'],'field_value_offset_m':0.},sort_keys=True).encode()).hexdigest()
    target=Path(artifacts)/('lse_2mm_theory_'+key[:12])
    if target.exists():raise ValueError('Theory field profile already exists: '+str(target))
    target.mkdir(parents=True)
    kept={name:expected for name,expected in original['files_sha256'].items() if not name.startswith('calibration')}
    for name,expected in kept.items():
        destination=target/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(directory/name,destination)
        if sha(destination)!=expected:raise ValueError('Field copy changed: '+name)
    metadata.update(field_cache_key=key,files_sha256=kept,
        source_field_directory=str(directory),source_field_metadata_sha256=digest,
        source_parameter_calibration_passed=original.get('parameter_calibration_passed'),
        field_program_reused=True,construction_timing_scope='Inherited source construction measurements; no new mesh voxelization or DAG construction in this profile publication')
    save(target/'field.json',metadata);(target/'field.json.sha256').write_text(sha(target/'field.json')+'\n')
    return target


def finalize_without_error_validation(output,summary):
    """Complete execution without relabelling a skipped validation as passed."""
    output=Path(output)
    valid=summary['unknown']==0 and summary['invalid_function_gradients']==0 and summary['invalid_self_witnesses']==0
    skipped={'performed':False,'status':'not_requested','passed':None,
        'reason':'user_selected_theoretical_smoothing_bound_only'}
    summary.update(complete=valid,execution_complete=True,query_complete=True,
        validation_pending=False,error_validation_performed=False,validation_status='not_requested',
        implementation_checks_passed=None,query_outputs_valid=valid,
        function_gradient_validation_passed=None,distance_error_acceptance_passed=None,
        environment_euclidean_error_used_for_acceptance=False,numerical_acceptance_passed=None,
        comparison_to_saved_references=None,comparison_seconds=0.,validation=skipped,
        validation_process_supervisor=None,theoretical_error_bound_m=summary['field']['scalar_error_bound_m'],
        theoretical_error_scope=summary['field']['theoretical_error_scope'])
    save(output/'validation.json',skipped);save(output/'summary.json',summary)
    save(output/'progress.json',{'phase':'finalized','completed':summary['states'],
        'total':summary['states'],'query_complete':True,'execution_complete':True,
        'query_outputs_valid':valid,'error_validation_performed':False,
        'distance_error_acceptance_passed':None,'numerical_acceptance_passed':None})
    return 0 if valid else 2
