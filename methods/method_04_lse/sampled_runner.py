#!/usr/bin/env python3
"""Build LSE node samples offline; run the shared TSDF-style grid kernel online."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import time
from zoneinfo import ZoneInfo

from runner import ROOT, validate_inputs, field_cache_validate, bind_query_cache
from occupancy import save
from sampled_field import KIND, grid_spec, validate_sampled, sha
from supervise import run as bounded_run


def build_native(cfg, sdk, deps, env):
    build = ROOT / 'build/method_04_lse'
    sysroot = Path(cfg['cgal_sysroot'])
    subprocess.run(['cmake', '-S', str(ROOT / 'methods/method_04_lse'), '-B', str(build),
        '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_PREFIX_PATH=' + ';'.join(map(str, [sdk, sdk / 'local', deps])),
        '-DCGAL_DIR=' + cfg['cgal_dir'], '-DGMP_INCLUDE_DIR=' + str(sysroot / 'include/x86_64-linux-gnu'),
        '-DMPFR_INCLUDE_DIR=' + str(sysroot / 'include'), '-DGMP_LIBRARIES=/lib/x86_64-linux-gnu/libgmp.so.10',
        '-DMPFR_LIBRARIES=/lib/x86_64-linux-gnu/libmpfr.so.6',
        '-DBoost_DIR=' + str(sysroot / 'lib/x86_64-linux-gnu/cmake/Boost-1.74.0')], check=True, env=env)
    subprocess.run(['cmake', '--build', str(build), '--target', 'lse_query', '-j2'], check=True, env=env)


def run(args):
    started = time.perf_counter()
    cfg_path = args.config.resolve()
    cfg = json.loads(cfg_path.read_text())
    if cfg['environment_margin_m'] != .010 or cfg['lse_error_m'] != .002:
        raise ValueError('Frozen sampled-LSE policy: smoothing budget 2 mm; final minus 10 mm')
    if args.all_states and not args.field:
        raise ValueError('--all-states requires a prebuilt --field; no hidden full-grid sampling')
    if args.prepare_only and args.field:
        raise ValueError('--prepare-only builds a new grid; omit --field')
    _, baseline_path, baseline, sdk, deps = validate_inputs(cfg)
    output = (args.output or ROOT / 'reports' / ('method_04_lse_sampled_' +
        ('check' if args.check else 'preparation' if args.prepare_only else 'formal' if args.all_states else 'smoke') +
        '_' + datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S'))).resolve()
    if output.exists():
        raise ValueError('Output exists; choose a new report directory')
    output.mkdir(parents=True)
    env = dict(os.environ)
    for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    env['LD_LIBRARY_PATH'] = ':'.join(map(str, [sdk / 'local/lib', sdk / 'lib', deps / 'lib']))
    binary = ROOT / 'build/method_04_lse/lse_query'
    request = {**cfg, 'output_directory': str(output), 'baseline_request': str(baseline_path),
               'query_representation': KIND, 'error_validation_enabled': False}
    request_path = output / 'request.json'
    save(request_path, request)
    try:
        if not args.no_build:
            build_native(cfg, sdk, deps, env)
        if args.check:
            supervised = bounded_run([str(binary), 'test', str(request_path)], env=env,
                log=output / 'software_checks.log', memory_bytes=cfg['worker_memory_bytes'],
                wall_seconds=cfg['worker_wall_timeout_s'])
            save(output / 'summary.json', dict(complete=True, software_checks_only=True,
                whole_dataset_evaluation=False, error_validation_performed=False, supervisor=supervised))
            return 0
        preparation = None
        if args.field:
            field_validation_started = time.perf_counter()
            sample_dir = args.field.resolve().parent
            meta = validate_sampled(args.field.resolve(), baseline_sha=sha(baseline_path), full=args.all_states)
            preparation = dict(field_cache_reused=True, sampling_seconds_this_run=0,
                seal_validation_seconds=time.perf_counter() - field_validation_started)
        else:
            preparation_started = time.perf_counter()
            source = (args.source_field or ROOT / cfg['field_artifact']).resolve()
            source_meta = json.loads(source.read_text())
            source_meta = field_cache_validate(source.parent, {**cfg,
                'field_cache_key': source_meta['field_cache_key'],
                'source_part_ids': source_meta['source_part_ids'], 'whole_scene_geometry': True})
            domain_path = ROOT / cfg['sample_domain_metadata']
            domain = json.loads(domain_path.read_text())
            spec = grid_spec(domain, smoke=not args.prepare_only, profile_dims=getattr(args, 'profile_grid', None),
                             profile_offset=getattr(args, 'profile_offset', None))
            identity = dict(source_field_metadata_sha256=sha(source), domain_metadata_sha256=sha(domain_path),
                native_executable_sha256=sha(binary), config_sha256=sha(cfg_path), grid=spec,
                baseline_request_sha256=sha(baseline_path), format=1)
            key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            sample_dir = ROOT / 'artifacts/method_04' / ('lse_sampled_2mm_' + key[:12]) if args.prepare_only else output / 'field'
            if (sample_dir / 'field.json').exists():
                meta = validate_sampled(sample_dir / 'field.json', baseline_sha=sha(baseline_path), full=args.prepare_only)
                preparation = {'field_cache_reused': True, 'sampling_seconds_this_run': 0}
            else:
                available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                    if line.startswith('MemAvailable:'))) * 1024
                if available < cfg['worker_memory_bytes'] + cfg['memory_reserve_bytes']:
                    raise MemoryError('Sampling budget plus host reserve exceeds available memory')
                sample_dir.mkdir(parents=True, exist_ok=True)
                request.update(spec, field_directory=str(source.parent), sample_directory=str(sample_dir),
                    sample_tile_xyz=cfg['sample_tile_xyz'] if args.prepare_only or getattr(args, 'profile_grid', None) else [2, 2, 2],
                    source_field_metadata_sha256=sha(source), query_spatial_bounds=False,
                    sampling_scope='whole_tsdf_query_domain' if args.prepare_only else 'timing_profile' if getattr(args, 'profile_grid', None) else 'small_grid_smoke',
                    whole_dataset_field=bool(args.prepare_only))
                bind_query_cache(request, {**cfg, 'query_spatial_bounds': False}, source.parent, binary)
                save(request_path, request)
                (output / 'sampling_progress.json').symlink_to(sample_dir / 'progress.json')
                supervised = bounded_run([str(binary), 'sample-lse', str(request_path)], env=env,
                    log=output / 'sampling.log', memory_bytes=cfg['worker_memory_bytes'],
                    wall_seconds=cfg['sampling_wall_timeout_s'] if args.prepare_only else cfg['worker_wall_timeout_s'])
                publication_started = time.perf_counter()
                meta = json.loads((sample_dir / 'field.unsealed.json').read_text())
                for name in ['model.json', 'preflight.json']:
                    shutil.copyfile(source.parent / name, sample_dir / name)
                meta.update(cache_identity=identity, field_cache_key=key,
                    baseline_request_sha256=sha(baseline_path), source_field_directory=str(source.parent),
                    source_files_sha256=source_meta['files_sha256'], source_domain_geometry_only=str(domain_path),
                    files_sha256={name: sha(sample_dir / name) for name in ['field.float32.bin', 'model.json', 'preflight.json']},
                    sampling_process_supervisor=supervised)
                save(sample_dir / 'field.json', meta)
                (sample_dir / 'field.json.sha256').write_text(sha(sample_dir / 'field.json') + '\n')
                validate_sampled(sample_dir / 'field.json', baseline_sha=sha(baseline_path), full=args.prepare_only)
                preparation = dict(field_cache_reused=False, sampling_seconds_this_run=meta['lse_grid_sampling_seconds'],
                    source_loading_seconds=meta['source_loading_seconds'], supervisor=supervised,
                    publication_seconds=time.perf_counter() - publication_started)
            preparation['total_preparation_seconds_this_run'] = time.perf_counter() - preparation_started
        request.update(sample_directory=str(sample_dir), field_directory=str(sample_dir))
        if args.prepare_only:
            save(output / 'summary.json', dict(complete=True, preparation_only=True, field_directory=str(sample_dir),
                field=meta, preparation=preparation, error_validation_performed=False,
                whole_dataset_evaluation=False, runner_elapsed_seconds=time.perf_counter() - started))
            print(json.dumps({'phase': 'sampled_field_ready', 'field': str(sample_dir / 'field.json')}), flush=True)
            return 0
        if args.query_points or not args.field:
            points = args.query_points.resolve() if args.query_points else output / 'points.float32.bin'
            if not args.query_points:
                with points.open('wb') as stream:
                    for i in range(32):
                        p = [o + (1 + ((i + d) % 8) / 8) * meta['resolution_m'] for d, o in enumerate(meta['origin_m'])]
                        stream.write(struct.pack('<3f', *p))
            request['query_points_binary'] = str(points)
            mode = 'sampled-query'
        else:
            if args.all_states:
                indices = []
                states = Path(baseline['states_binary'])
                count = baseline['state_count']
            else:
                n = args.profile_states
                if n < 8 or n > 64 or n % 8 or n % len(baseline['source_groups']):
                    raise ValueError('Profile requires 8..64 states divisible by eight and source count')
                indices = []
                for group in baseline['source_groups']:
                    per = n // len(baseline['source_groups'])
                    first = group['offset'] + (group['count'] - per) // 2
                    indices.extend(range(first, first + per))
                count = len(indices)
                states = output / 'states.float64.bin'
                with Path(baseline['states_binary']).open('rb') as src, states.open('wb') as dest:
                    for i in indices:
                        src.seek(i * 48)
                        data = src.read(48)
                        if len(data) != 48:
                            raise ValueError('Truncated state input')
                        dest.write(data)
            request.update(states_binary=str(states), state_count=count, baseline_state_indices=indices,
                whole_dataset_evaluation=bool(args.all_states), repeats=1,
                batch_size=4096 if args.all_states else max(1, count // 8))
            mode = 'run'
        request['query_input_sha256'] = sha(points if mode == 'sampled-query' else states)
        save(request_path, request)
        supervised = bounded_run([str(binary), mode, str(request_path)], env=env, log=output / 'query.log',
            memory_bytes=cfg['worker_memory_bytes'],
            wall_seconds=cfg['formal_query_wall_timeout_s'] if args.all_states else cfg['worker_wall_timeout_s'])
        result = json.loads((output / ('summary.json' if mode == 'run' else 'point_query.json')).read_text())
        valid = result['unknown'] == 0 and result.get('invalid_function_gradients', 0) == 0 and result.get('invalid_self_witnesses', 0) == 0
        result.update(complete=True, execution_complete=True, query_outputs_valid=valid,
            implementation_id='method_04_lse_sampled', error_validation_performed=False,
            distance_error_acceptance_passed=None, whole_dataset_evaluation=bool(args.all_states),
            field_directory=str(sample_dir), field_metadata_sha256=sha(sample_dir / 'field.json'),
            field=meta, preparation_this_run=preparation, query_process_supervisor=supervised,
            native_executable_sha256=sha(binary), config_sha256=sha(cfg_path),
            query_input_sha256=request['query_input_sha256'],
            baseline_request_sha256=sha(baseline_path), runner_elapsed_seconds=time.perf_counter() - started)
        result['output_sha256'] = sha(output / ('results.csv' if mode == 'run' else 'function_values_gradients.float64.bin'))
        save(output / 'summary.json', result)
        save(output / 'progress.json', dict(phase='complete', query_complete=True,
             query_outputs_valid=valid, error_validation_performed=False, distance_error_acceptance_passed=None))
        print(json.dumps({'phase': 'complete', 'query_outputs_valid': valid, 'summary': str(output / 'summary.json')}), flush=True)
        return 0 if valid else 2
    except BaseException as exc:
        save(output / 'failure.json', {'complete': False, 'error': str(exc), 'whole_dataset_evaluation': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/method_04_lse_sampled.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-build', action='store_true')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check', action='store_true', help='Software regressions only; no scene/FCL verification')
    modes.add_argument('--prepare-only', action='store_true', help='Explicitly sample the full method03 query domain; potentially expensive')
    modes.add_argument('--profile-grid', type=int, nargs=3, metavar=('NX', 'NY', 'NZ'), help='Bounded grid at domain origin, at most65536 nodes; no full evaluation')
    modes.add_argument('--all-states', action='store_true', help='One 8-thread traversal of a prebuilt full --field')
    modes.add_argument('--query-points', type=Path, help='FP32 xyz points; prebuilt --field required')
    parser.add_argument('--field', type=Path, help='Prebuilt sealed sampled-LSE field.json')
    parser.add_argument('--source-field', type=Path, help='Analytic source field for sampling only')
    parser.add_argument('--profile-states', type=int, default=32)
    parser.add_argument('--profile-offset',type=int,nargs=3,metavar=('IX','IY','IZ'),
                        help='Grid-index displacement for --profile-grid; shifted origin is rounded to FP32')
    args = parser.parse_args()
    if args.query_points and not args.field:
        parser.error('--query-points requires --field')
    if args.profile_grid and args.field:
        parser.error('--profile-grid builds a bounded new sample; omit --field')
    if args.profile_offset is not None and not args.profile_grid:
        parser.error('--profile-offset requires --profile-grid')
    if args.source_field and args.field:
        parser.error('--source-field is for sampling; --field is for prebuilt lookup queries')
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
