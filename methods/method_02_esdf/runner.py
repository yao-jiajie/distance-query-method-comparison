"""Build a shared 2mm environment field and run Method02 (32 states by default)."""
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
import time
from zoneinfo import ZoneInfo


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def compare(output, baseline, summary, config):
    """Streaming comparison with the original saved 1B row at the same state ID."""
    started = time.perf_counter()
    env_max = self_max = env_sum = env_sq = 0.
    count = mismatch = false_safe = 0
    unknown = 0
    strata = {channel: {kind: {'states': 0, 'max_abs_error_m': 0., 'sum_abs': 0., 'sum_sq': 0.}
                       for kind in ['separated', 'penetrating']}
              for channel in ['environment', 'self']}
    mismatch_path = output/'label_mismatches.csv'
    with (output/'results.csv').open(newline='') as stream, (baseline/'results.csv').open(newline='') as reference, mismatch_path.open('w', newline='') as details:
        actual = csv.DictReader(stream); old = csv.DictReader(reference)
        writer = csv.writer(details)
        writer.writerow(['baseline_state_index', 'fcl_safe', 'esdf_safe', 'fcl_environment_m', 'esdf_environment_m', 'fcl_self_m', 'shua_self_m'])
        target = next(actual, None)
        for row in old:
            if target is None:
                break
            index = int(row['state_index'])
            if index != int(target['baseline_state_index']):
                continue
            if int(target['state_index']) != count:
                raise ValueError('Method02 result row order changed')
            de, ds = float(target['environment_distance_m']), float(target['self_distance_m'])
            re, rs = float(row['environment_distance_m']), float(row['self_distance_m'])
            if not all(math.isfinite(x) for x in [de, ds, re, rs]):
                raise ValueError('Nonfinite distance in result comparison')
            e, s = abs(de-re), abs(ds-rs)
            env_max = max(env_max, e); self_max = max(self_max, s); env_sum += e; env_sq += e*e
            a, b = int(row['safe']), int(target['safe'])
            unknown += int(target['unknown'])
            if not int(target['unknown']) and b != int(de >= summary['environment_margin_m'] and ds >= summary['self_margin_m']):
                raise ValueError('Saved safety label disagrees with configured thresholds')
            for channel, reference_distance, error in [('environment', re, e), ('self', rs, s)]:
                group = strata[channel]['separated' if reference_distance >= 0 else 'penetrating']
                group['states'] += 1
                group['max_abs_error_m'] = max(group['max_abs_error_m'], error)
                group['sum_abs'] += error; group['sum_sq'] += error*error
            if a != b:
                mismatch += 1; false_safe += b == 1
                writer.writerow([index, a, b, re, de, rs, ds])
            count += 1
            target = next(actual, None)
        if target is not None or count != summary['states']:
            raise ValueError('Incomplete or mismatched Method02/FCL state mapping')
    if unknown:
        raise ValueError('Unknown queries cannot be accepted as completed comparison')
    for channel in strata.values():
        for group in channel.values():
            number = group['states']
            group['mean_abs_error_m'] = group.pop('sum_abs')/number if number else None
            group['rmse_m'] = math.sqrt(group.pop('sum_sq')/number) if number else None
            group.pop('sum_abs', None); group.pop('sum_sq', None)
    result = {'compared_states': count, 'environment_max_abs_error_m': env_max,
              'environment_mean_abs_error_m': env_sum/count, 'environment_rmse_m': math.sqrt(env_sq/count),
              'self_max_abs_error_m': self_max, 'label_mismatches': mismatch, 'false_safe': false_safe,
              'false_unsafe': mismatch-false_safe, 'unknown': unknown, 'thresholds_relaxed': False,
              'distance_strata_by_fcl_sign': strata,
              'environment_error_budget_m': config['validation_max_environment_abs_error_m'],
              'self_error_budget_m': config['validation_max_self_abs_error_m'],
              'all_rows_within_error_budget': env_max <= config['validation_max_environment_abs_error_m'] and self_max <= config['validation_max_self_abs_error_m'],
              'comparison_seconds': time.perf_counter()-started,
              'scope': 'All output rows matched to saved Method1B distances and labels; field witness is estimated and has map ID, not exact convex ownership'}
    save(output/'comparison_to_method01b.json', result)
    return result


def run(args):
    runner_started = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    config_path = (args.config or root/'config/method_02_esdf.json').resolve()
    config = json.loads(config_path.read_text())
    baseline_directory = (config_path.parent/config['baseline_directory']).resolve()
    baseline_request_path = baseline_directory/'request.json'
    baseline = json.loads(baseline_request_path.read_text())
    baseline_summary = json.loads((baseline_directory/'summary.json').read_text())
    if not baseline_summary['complete'] or baseline_summary['implementation_id'] != 'method_01b_spheres_fcl':
        raise ValueError('Method02 requires the completed matching 1064-sphere FCL reference')
    if baseline['state_count'] != 963979 or baseline['threads'] != 8 or baseline['repeats'] != 1:
        raise ValueError('Unexpected reference policy')
    if config['threads'] != 8 or config['repeats'] != 1 or config['batch_size'] != 4096:
        raise ValueError('Comparison policy is eight workers, one round, batch4096')
    for k in ['environment_margin_m', 'self_margin_m']:
        if config[k] != baseline[k]:
            raise ValueError('Safety thresholds must match Method1B')
    sphere_path = Path(baseline['provenance']['sphere_urdf'])
    if sha(sphere_path) != baseline['provenance']['sphere_urdf_sha256']:
        raise ValueError('Sphere model changed')
    scene_path = root/'assets/scenes/fanuc_01_local/scene.json'
    if sha(scene_path) != baseline['provenance']['scene_manifest_sha256']:
        raise ValueError('Frozen scene changed')
    checks = json.loads((scene_path.parent/'checksums.json').read_text())['files']
    for name, record in checks.items():
        if sha(scene_path.parent/name) != record['sha256']:
            raise ValueError('Frozen scene asset changed: '+name)
    sdk = Path(json.loads((root/'config/method_01_mora_spheres.json').read_text())['sdk_prefix'])
    dependency = Path(json.loads((root/'config/method_01_mora_spheres.json').read_text())['dependency_prefix'])
    for path, key in [(sdk/'lib/libMORA.so', 'sdk_binary_sha256'), (sdk/'local/lib/libmicroi_ruckig.so', 'sdk_mir_binary_sha256'), (dependency/'lib/libfcl.so.0.7.0', 'fcl_binary_sha256')]:
        if sha(path) != baseline['provenance'][key]:
            raise ValueError('Reference runtime library changed: '+str(path))
    source_states = Path(baseline['states_binary'])
    if sha(source_states) != baseline['provenance']['states_binary_sha256']:
        raise ValueError('Full joint-state input changed')
    manifest_path = root/'thirdparty/shua/source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for path, expected in manifest['files_sha256'].items():
        if sha(manifest_path.parent/path) != expected:
            raise ValueError('Pinned SHUA source changed: '+path)
    if not all(x in Path('/proc/cpuinfo').read_text() for x in ['avx2', 'fma']):
        raise ValueError('SHUA CPU backend requires AVX2/FMA')
    input_validation_seconds = time.perf_counter()-runner_started
    name = 'method_02_esdf_' + ('formal_8t_1r_' if args.all_states else 'validation_8t_1r_') + datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S')
    output = (args.output or root/'reports'/name).resolve()
    if output.exists():
        raise ValueError('Output already exists; choose another --output')
    output.mkdir(parents=True)
    key_data = {'scene': baseline['provenance']['scene_manifest_sha256'],
                'sphere': baseline['provenance']['sphere_urdf_sha256'], 'states': baseline['provenance']['states_binary_sha256'],
                'source_request_sha256': sha(baseline_request_path), 'resolution_m': config['resolution_m'],
                'geometry': 'runtime_fcl_convex_min_signed', 'upstream': manifest['commit']}
    key = hashlib.sha256(json.dumps(key_data, sort_keys=True).encode()).hexdigest()
    cache = root/'artifacts/method_02'/('esdf_'+f"{config['resolution_m']*1000:g}mm_"+key[:12])
    cache.mkdir(parents=True, exist_ok=True)
    request = {k: config[k] for k in ['resolution_m', 'threads', 'batch_size', 'repeats', 'nearest_filter',
         'environment_margin_m', 'self_margin_m', 'max_field_bytes', 'memory_reserve_bytes', 'build_chunk_points',
         'builder_workers', 'builder_workspace_per_worker_bytes',
         'validation_max_environment_abs_error_m', 'validation_max_self_abs_error_m']}
    request.update(method_id='method_02_esdf', baseline_request=str(baseline_request_path),
         output_directory=str(output), field_directory=str(cache), field_cache_key=key,
         fk_reference_cases=baseline['fk_reference_cases'], whole_dataset_evaluation=args.all_states)
    request['provenance'] = {**baseline['provenance'],
          'baseline_method_config_sha256': baseline['provenance']['method_config_sha256'],
          'baseline_request_sha256': sha(baseline_request_path), 'method_config_sha256': sha(config_path),
          'shua_commit': manifest['commit'], 'shua_manifest_sha256': sha(manifest_path)}
    environment = dict(os.environ)
    for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        environment[k] = '1'; os.environ[k] = '1'
    environment['LD_LIBRARY_PATH'] = ':'.join(map(str, [sdk/'local/lib', sdk/'lib', dependency/'lib']))
    build_directory = root/'build/method_02_esdf'; executable = build_directory/'esdf_query'
    native_request = output/'request.json'
    save(native_request, request)
    try:
        build_started = time.perf_counter()
        if not args.no_build:
            subprocess.run(['cmake', '-S', str(root/'methods/method_02_esdf'), '-B', str(build_directory),
                 '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_PREFIX_PATH='+';'.join(map(str, [sdk, sdk/'local', dependency]))], check=True, env=environment)
            subprocess.run(['cmake', '--build', str(build_directory), '-j2'], check=True, env=environment)
        native_build_seconds = time.perf_counter()-build_started if not args.no_build else 0.
        test_started = time.perf_counter()
        subprocess.run([str(executable), 'test', str(native_request)], check=True, env=environment)
        analytic_test_process_seconds = time.perf_counter()-test_started
        preflight_started = time.perf_counter()
        preflight_reused = (cache/'preflight.json').exists()
        if not (cache/'preflight.json').exists():
            subprocess.run([str(executable), 'prepare', str(native_request)], check=True, env=environment)
        preflight_process_seconds = time.perf_counter()-preflight_started
        preflight = json.loads((cache/'preflight.json').read_text())
        if not preflight['complete'] or preflight['field_cache_key'] != key:
            raise ValueError('Field preflight does not match the frozen inputs')
        from field import build
        field_reused = (cache/'field.json').exists()
        field_stage_started = time.perf_counter()
        field = build(cache, request)
        field_build_or_cache_validation_seconds = time.perf_counter()-field_stage_started
        if args.prepare_only:
            save(output/'preparation.json', {'complete': True, 'field': field, 'preflight': preflight, 'query_started': False})
            print(json.dumps({'phase': 'prepared', 'field': str(cache/'field.json'), 'query_started': False}), flush=True)
            return
        preparation_start = time.perf_counter()
        if args.all_states:
            indices = []
            states_binary = source_states
            count = baseline['state_count']
        else:
            indices = [g['offset']+round(i*(g['count']-1)/7) for g in baseline['source_groups'] for i in range(8)]
            states_binary = output/'states.float64.bin'
            with source_states.open('rb') as source, states_binary.open('wb') as dest:
                for i in indices:
                    source.seek(i*48); data = source.read(48)
                    if len(data) != 48:
                        raise ValueError('Incomplete sampled state')
                    dest.write(data)
            count = len(indices)
        request.update(states_binary=str(states_binary), state_count=count, baseline_state_indices=indices,
                       batch_size=config['batch_size'] if args.all_states else config['smoke_batch_size'],
                       validation_indices=list(range(count)) if count<=64 else sorted({round(i*(count-1)/63) for i in range(64)}),
                       input_preparation_seconds=time.perf_counter()-preparation_start)
        request['provenance']['query_states_sha256'] = sha(states_binary)
        save(native_request, request)
        query_process_started = time.perf_counter()
        subprocess.run([str(executable), 'run', str(native_request)], check=True, env=environment)
        query_process_seconds = time.perf_counter()-query_process_started
        verification_process_started = time.perf_counter()
        subprocess.run([str(executable), 'verify', str(native_request)], check=True, env=environment)
        verification_process_seconds = time.perf_counter()-verification_process_started
        summary = json.loads((output/'summary.json').read_text())
        summary['validation'] = json.loads((output/'validation.json').read_text())
        summary['comparison_to_method01b'] = compare(output, baseline_directory, summary, config)
        summary['whole_dataset_evaluation'] = args.all_states
        summary['input_preparation_seconds'] = request['input_preparation_seconds']
        summary['input_validation_seconds'] = input_validation_seconds
        summary['native_build_seconds'] = native_build_seconds
        summary['analytic_test_process_seconds'] = analytic_test_process_seconds
        summary['field_preflight_reused'] = preflight_reused
        summary['field_preflight_process_seconds'] = preflight_process_seconds
        summary['field_cache_reused'] = field_reused
        summary['field_build_or_cache_validation_seconds'] = field_build_or_cache_validation_seconds
        summary['native_query_process_seconds'] = query_process_seconds
        summary['independent_verification_process_seconds'] = verification_process_seconds
        summary['provenance'] = request['provenance']
        summary['native_executable_sha256'] = sha(executable)
        source_directory = root/'methods/method_02_esdf'
        summary['implementation_source_sha256'] = {str(p.relative_to(root)): sha(p) for p in sorted(source_directory.rglob('*'))
            if p.is_file() and p.suffix in ['.cpp', '.h', '.py', '.txt']}
        summary['results_csv_sha256'] = sha(output/'results.csv')
        summary['runner_elapsed_before_final_summary_seconds'] = time.perf_counter()-runner_started
        save(output/'summary.json', summary)
        if not summary['comparison_to_method01b']['all_rows_within_error_budget']:
            summary['complete'] = False
            save(output/'summary.json', summary)
            raise ValueError('Saved reference comparison exceeds the configured numerical error budget')
        print(json.dumps({'phase': 'finalized', 'summary': str(output/'summary.json'), 'states': count,
              'query_wall_seconds': summary['query_wall_seconds'], 'validation': summary['validation']['passed'],
              'comparison': summary['comparison_to_method01b']}, ensure_ascii=False, indent=2), flush=True)
    except Exception as error:
        save(output/'FAILED.json', {'complete': False, 'error': str(error)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--all-states', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--no-build', action='store_true')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
