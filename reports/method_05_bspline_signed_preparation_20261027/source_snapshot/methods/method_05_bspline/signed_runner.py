"""Build and query the independently sampled signed-distance B-spline variant."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
import runner as legacy
from signed_field import save, sha

BUILD = ROOT/'build/method_05_bspline_signed'


def validate_sources(cfg):
    for key, digest in [('geometry_json', 'source_geometry_sha256'), ('model_json', 'source_model_sha256'),
                        ('sample_domain_metadata', 'sample_domain_metadata_sha256')]:
        if sha(ROOT/cfg[key]) != cfg[digest]:
            raise ValueError('Signed variant source changed: '+key)
    baseline_path = ROOT/cfg['baseline_directory']/'request.json'
    baseline = json.loads(baseline_path.read_text())
    provenance = baseline['provenance']
    for path, digest in [(baseline['states_binary'], provenance['states_binary_sha256']),
                         (provenance['sphere_urdf'], provenance['sphere_urdf_sha256'])]:
        if sha(path) != digest:
            raise ValueError('State/sphere input changed')
    scene = ROOT/'assets/scenes/fanuc_01_local/scene.json'
    if sha(scene) != provenance['scene_manifest_sha256']:
        raise ValueError('Fixed scene changed')
    for name, record in json.loads((scene.parent/'checksums.json').read_text())['files'].items():
        if sha(scene.parent/name) != record['sha256']:
            raise ValueError('Fixed scene asset changed: '+name)
    parts = json.loads((ROOT/cfg['geometry_json']).read_text())['parts']
    if len(parts) != 288 or {p['id'] for p in parts} != {p['id'] for p in baseline['fixed_pieces']}:
        raise ValueError('Signed geometry differs from FCL pieces')
    for name, digest in json.loads((ROOT/'thirdparty/shua/source_manifest.json').read_text())['files_sha256'].items():
        if sha(ROOT/'thirdparty/shua'/name) != digest:
            raise ValueError('Frozen SHUA source changed: '+name)
    domain, plan = legacy.pinned_domain(cfg)
    if any(domain[k] != cfg[k] for k in ('source_geometry_sha256', 'source_model_sha256')):
        raise ValueError('Signed grid source differs from frozen query domain')
    return baseline_path, baseline, plan


def validate_field(path, cfg, plan):
    path = Path(path)
    if sha(path) != path.with_suffix('.json.sha256').read_text().strip():
        raise ValueError('Signed metadata seal changed')
    meta = json.loads(path.read_text())
    required = dict(complete=True, field_kind='static_signed_distance_bspline', dtype='float64',
        axis_order='z,y,x; x contiguous', data_file='controls.float64.bin', whole_dataset_field=True,
        resolution_m=cfg['resolution_m'], cap_m=cfg['cap_m'], cover_radius_m=0.,
        interpolation_correction_m=0., negative_distance_truncated=False,
        source_geometry_sha256=cfg['source_geometry_sha256'], source_model_sha256=cfg['source_model_sha256'],
        domain_metadata_sha256=cfg['sample_domain_metadata_sha256'], domain_coverage=plan)
    for key, value in required.items():
        if meta.get(key) != value:
            raise ValueError('Signed field mismatch: '+key)
    for key in ('control_lower', 'control_upper_exclusive', 'control_count', 'field_bytes'):
        if meta[key] != plan[key]:
            raise ValueError('Signed coverage mismatch: '+key)
    payload = path.parent/meta['data_file']
    if payload.stat().st_size != plan['field_bytes'] or sha(payload) != meta['data_sha256']:
        raise ValueError('Signed control checksum/size mismatch')
    return meta


def prepare(args, cfg):
    _, baseline, plan = validate_sources(cfg)
    output = args.output or ROOT/'reports/method_05_bspline_signed_preparation_20261027'
    output = output.resolve(); output.mkdir(parents=True, exist_ok=False)
    identity = dict(variant='signed_convex_samples', geometry=cfg['source_geometry_sha256'],
        model=cfg['source_model_sha256'], domain=cfg['sample_domain_metadata_sha256'],
        builder_sha256=sha(Path(__file__).with_name('signed_field.py')),
        config_sha256=sha(args.config), coverage=plan)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = ROOT/('artifacts/method_05/bspline_signed_2mm_'+key[:12])
    cache.mkdir(parents=True, exist_ok=False)
    save(output/'config.json', cfg); save(cache/'identity.json', identity)
    request = dict(field_directory=str(cache), geometry_json=str(ROOT/cfg['geometry_json']),
        source_geometry_sha256=cfg['source_geometry_sha256'], resolution_m=cfg['resolution_m'], cap_m=cfg['cap_m'],
        control_lower=plan['control_lower'], control_upper_exclusive=plan['control_upper_exclusive'],
        max_output_bytes=cfg['max_output_bytes'], threads=8, build_chunk_points=cfg['build_chunk_points'])
    save(output/'build_request.json', request)
    save(output/'progress.json', dict(complete=False, phase='building', field_directory=str(cache)))
    if shutil.disk_usage(ROOT).free < plan['field_bytes']+2**30:
        raise MemoryError('Insufficient disk for signed field and reserve')
    available = int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))*1024
    if available < cfg['worker_rss_limit_bytes']+cfg['reserve_available_bytes']:
        raise MemoryError('Insufficient RAM for signed worker budget and reserve')
    started = time.perf_counter()
    process = legacy.bounded_run([sys.executable, str(Path(__file__).with_name('signed_field.py')), str(output/'build_request.json')],
        env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', IGL_NUM_THREADS='1'),
        log=output/'build.log', memory_bytes=cfg['worker_rss_limit_bytes'], wall_seconds=cfg['build_wall_timeout_seconds'])
    meta = json.loads((cache/'field.unsealed.json').read_text())
    meta.update(source_model_sha256=cfg['source_model_sha256'], domain_metadata_sha256=cfg['sample_domain_metadata_sha256'],
        domain_coverage=plan, construction_report=str(output), field_cache_key=key,
        comparison_provenance=baseline['provenance'], method_config_sha256=sha(args.config),
        signed_builder_sha256=identity['builder_sha256'])
    save(cache/'field.json', meta)
    (cache/'field.json.sha256').write_text(sha(cache/'field.json')+'\n')
    validate_field(cache/'field.json', cfg, plan)
    selection = dict(field_metadata=str((cache/'field.json').relative_to(ROOT)), field_metadata_sha256=sha(cache/'field.json'),
        variant='signed_convex_samples', preparation_report=str(output.relative_to(ROOT)))
    save(ROOT/cfg['field_selection'], selection)
    source_paths = [Path(__file__), Path(__file__).with_name('signed_field.py'), args.config,
        *Path(__file__).with_name('native').glob('*'), Path(__file__).with_name('CMakeLists.txt')]
    snapshots = output/'source_snapshot'; snapshots.mkdir()
    sources = {}
    for path in source_paths:
        if path.is_file():
            relative = path.relative_to(ROOT); destination = snapshots/relative
            destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, destination)
            sources[str(relative)] = sha(path)
    save(output/'summary.json', dict(complete=True, construction_complete=True, field_directory=str(cache),
        field_metadata_sha256=sha(cache/'field.json'), field=meta, build_process=process,
        runner_elapsed_seconds=time.perf_counter()-started, implementation_source_sha256=sources,
        field_selection=selection, original_fields_modified=False, states_queried=0))
    save(output/'progress.json', dict(complete=True, phase='signed_field_sealed', field_directory=str(cache)))
    print(output, flush=True)


def query(args, cfg):
    baseline_path, baseline, plan = validate_sources(cfg)
    whole = args.all_states
    indices = legacy.state_query_indices(baseline, args.smoke_states, whole)
    prefix = 'formal' if whole else ('reference_smoke' if args.reference_query else 'smoke')
    output = (args.output or ROOT/f'reports/method_05_bspline_signed_{prefix}_20261027').resolve()
    output.mkdir(parents=True, exist_ok=False)
    selection_path = ROOT/cfg['field_selection']
    selection = json.loads(selection_path.read_text())
    field = ROOT/selection['field_metadata']
    if sha(field) != selection['field_metadata_sha256']:
        raise ValueError('Signed field selection seal changed')
    started = time.perf_counter()
    meta = validate_field(field, cfg, plan)
    bounds, status = legacy.load_bounds_cache(selection, field, meta)
    validation_seconds = time.perf_counter()-started
    states = Path(baseline['states_binary'])
    if not whole:
        states = output/'states.float64.bin'
        with Path(baseline['states_binary']).open('rb') as src, states.open('wb') as dst:
            for index in indices:
                src.seek(index*48); row = src.read(48)
                if len(row) != 48:
                    raise ValueError('Truncated state input')
                dst.write(row)
    request = dict(output_directory=str(output), state_count=len(indices), states_binary=str(states),
        baseline_state_indices=[] if whole else indices, baseline_request=str(baseline_path),
        model_json=str(ROOT/cfg['model_json']), field_metadata=str(field), field_metadata_sha256=sha(field),
        threads=8, repeats=1, batch_size=4096 if whole else 64, query_acceleration=not args.reference_query,
        coarse_mode='simd', selection_mode='compact', verified_bounds_certificate=bounds, bounds_cache_status=status,
        environment_margin_m=.012, self_margin_m=.001, whole_dataset_evaluation=whole,
        source_occupancy_reused=False, source_distance_fields_reused=False, field_build_seconds_this_run=0.)
    save(output/'config.json', cfg); save(output/'request.json', request)
    save(output/'progress.json', dict(complete=False, phase='signed_query_starting', completed=0, total=len(indices)))
    binary = BUILD/'bspline_states'
    process = legacy.bounded_run([str(binary), str(output/'request.json')],
        env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'),
        log=output/'query.log', memory_bytes=cfg['worker_rss_limit_bytes'], wall_seconds=cfg['formal_wall_timeout_seconds'])
    result = json.loads((output/'native_summary.json').read_text())
    t = time.perf_counter()
    rows = legacy.validate_query_csv(output/'results.csv', indices, .012)
    result.update(execution_complete=True, implementation_id='method_05_bspline_signed',
        query_process_supervisor=process, field_metadata_sha256=sha(field), field_directory=str(field.parent),
        source_model_sha256=cfg['source_model_sha256'], baseline_request_sha256=sha(baseline_path),
        states_binary_sha256=sha(states), results_csv_sha256=sha(output/'results.csv'),
        native_executable_sha256=sha(binary), config_sha256=sha(args.config),
        input_and_field_validation_seconds=validation_seconds, output_integrity_seconds=time.perf_counter()-t,
        output_rows_validated=rows, runner_elapsed_seconds=time.perf_counter()-started,
        full_field_reused=True, field_build_seconds_this_run=0., distance_error_acceptance_passed=None,
        source_occupancy_reused=False, source_distance_fields_reused=False,
        implementation_source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), *Path(__file__).with_name('native').glob('*')] if p.is_file()})
    result['bounds_cache_publication'] = legacy.publish_bounds_cache(selection_path, field, meta, output, result)
    save(output/'summary.json', result)
    save(output/'progress.json', dict(complete=True, phase='signed_query_complete', completed=rows, total=rows,
        query_outputs_valid=result['query_outputs_valid']))
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/method_05_bspline_signed.json')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare-only', action='store_true')
    group.add_argument('--all-states', action='store_true')
    group.add_argument('--query-smoke', action='store_true')
    group.add_argument('--build-native', action='store_true')
    parser.add_argument('--reference-query', action='store_true')
    parser.add_argument('--smoke-states', type=int, default=4096)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.build_native:
        legacy.build_native(False, BUILD)
    elif args.prepare_only:
        prepare(args, cfg)
    else:
        query(args, cfg)


if __name__ == '__main__':
    main()
