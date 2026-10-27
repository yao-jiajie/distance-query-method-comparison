"""Static DistanceBSpline construction, bounded trials and explicit formal queries."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'methods/method_04_lse'))
from supervise import run as bounded_run


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def atomic_bytes(path, data):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def reject_json_constant(value):
    raise ValueError('Nonfinite JSON constant: ' + value)


def load_bounds_cache(selection, field, meta, *, root=ROOT):
    """Optional pinned scan result; field/content validation must already pass."""
    record = selection.get('query_bounds_certificate')
    if record is None:
        return None, 'absent'
    try:
        relative = Path(record['path'])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to((root/'artifacts/method_05/query_bounds').resolve()):
            raise ValueError('Certificate path outside cache directory')
        with path.open('rb') as stream:
            raw = stream.read(65537)
        if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Certificate checksum/size changed')
        c = json.loads(raw, parse_constant=reject_json_constant)
        if (c['format'] != 'method05_actual_control_bounds_v1' or c['field_metadata_sha256'] != sha(field) or
                c['data_sha256'] != meta['data_sha256'] or type(c['controls_scanned']) is not int or
                c['controls_scanned'] != meta['control_count']):
            raise ValueError('Certificate field/content/count mismatch')
        difference = c['adjacent_difference_m']
        if not isinstance(difference, list) or len(difference) != 3:
            raise ValueError('Invalid adjacent differences')
        numeric = [*difference, c['coefficient_min_m'], c['coefficient_max_m'], c['support_deviation_m'],
                   c['arithmetic_guard_m'], c['preparation_seconds']]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in numeric):
            raise ValueError('Nonfinite cached bounds')
        if (any(v < 0 for v in difference) or c['coefficient_min_m'] > c['coefficient_max_m'] or
                c['coefficient_max_m'] > meta['cap_m'] or c['support_deviation_m'] < 0 or
                c['arithmetic_guard_m'] < 1e-8 or c['preparation_seconds'] < 0):
            raise ValueError('Invalid cached bound range')
        return c, 'verified'
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        return None, 'rejected: ' + str(error)


def publish_bounds_cache(selection_path, field, meta, report, result, *, root=ROOT):
    """Persist only a fresh complete scan; never mutate the field seal/data."""
    bounds = result.get('query_bounds')
    if bounds is None or result['bounds_cache_reused']:
        return dict(published=False, reason='no_new_scan')
    names = ['format','data_sha256','controls_scanned','threads','adjacent_difference_m',
             'coefficient_min_m','coefficient_max_m','support_deviation_m','arithmetic_guard_m','preparation_seconds']
    certificate = {name: bounds[name] for name in names}
    certificate.update(field_metadata_sha256=sha(field), producer_report=str(Path(report).relative_to(root)),
                       native_executable_sha256=result['native_executable_sha256'])
    if certificate['controls_scanned'] != meta['control_count'] or certificate['data_sha256'] != meta['data_sha256']:
        raise ValueError('Incomplete scan cannot be cached')
    raw = (json.dumps(certificate, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    digest = hashlib.sha256(raw).hexdigest()
    directory = root/'artifacts/method_05/query_bounds'/certificate['field_metadata_sha256'][:16]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/(digest + '.json')
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError('Existing certificate content mismatch')
    else:
        atomic_bytes(path, raw)
    record = dict(path=str(path.relative_to(root)), sha256=digest)
    current = json.loads(Path(selection_path).read_text())
    if current['field_metadata_sha256'] != certificate['field_metadata_sha256']:
        return dict(published=False, reason='field_selection_changed', certificate=record)
    current['query_bounds_certificate'] = record
    atomic_bytes(selection_path, (json.dumps(current, indent=2, ensure_ascii=False) + '\n').encode())
    return dict(published=True, certificate=record)


def control_box(center, shape, h, *, max_controls=65536):
    if len(center) != 3 or any(not math.isfinite(x) for x in center):
        raise ValueError('Require a finite xyz center')
    if len(shape) != 3 or any(type(x) is not int or x < 4 for x in shape) or math.prod(shape) > max_controls:
        raise ValueError(f'Bounded construction requires >=4 controls/axis and <={max_controls} total')
    if not math.isfinite(h) or h <= 0:
        raise ValueError('Invalid spacing')
    lower = [math.floor(x / h - .5) - n // 2 for x, n in zip(center, shape)]
    upper = [x + n for x, n in zip(lower, shape)]
    if any(abs(x) >= 2**30 - 1024 for x in lower + upper):
        raise ValueError('Control box exceeds supported integer grid')
    return lower, upper


def full_domain_plan(metadata, h, max_output_bytes):
    """Cover the TSDF world-coordinate range using native half-cell controls."""
    dims, origin = metadata['dims_xyz'], metadata['origin_m']
    spacing = metadata['resolution_m']
    if (not metadata['complete'] or metadata['requested_resolution_m'] != h or
            not math.isfinite(spacing) or not math.isclose(spacing, h, rel_tol=1e-7)):
        raise ValueError('Wrong completed reference lattice')
    if (len(dims) != 3 or len(origin) != 3 or any(type(x) is not int or x < 2 or x > 2**20 for x in dims)
            or any(not math.isfinite(x) for x in origin)):
        raise ValueError('Invalid reference grid geometry')
    world_upper = [o + (n - 1) * spacing for o, n in zip(origin, dims)]
    lower = [math.floor(o / h - .5) - 1 for o in origin]
    upper = [math.floor(o / h - .5) + 3 for o in world_upper]
    shape = [b - a for a, b in zip(lower, upper)]
    if (any(abs(x) >= 2**30 - 1024 for x in lower + upper) or any(x < 4 or x > 2**20 for x in shape)
            or math.prod(shape) > max_output_bytes // 8):
        raise ValueError('Complete control grid exceeds key/output budget')
    return dict(control_lower=lower, control_upper_exclusive=upper, controls_xyz=shape,
                control_count=math.prod(shape), field_bytes=math.prod(shape)*8,
                query_world_lower_m=origin, query_world_upper_m=world_upper,
                coordinate_policy='Native p_k=(k+0.5)*h, origin0; cover complete reference node range with four-control support')


def pinned_domain(cfg):
    path = ROOT / cfg['sample_domain_metadata']
    if sha(path) != cfg['sample_domain_metadata_sha256']:
        raise ValueError('Reference query-domain metadata changed')
    metadata = json.loads(path.read_text())
    return metadata, full_domain_plan(metadata, cfg['resolution_m'], cfg['max_output_bytes'])


def validate_source(cfg):
    source = ROOT / cfg['source_field']
    if sha(source) != cfg['source_field_sha256'] or sha(source) != source.with_suffix('.json.sha256').read_text().strip():
        raise ValueError('Source metadata identity changed')
    meta = json.loads(source.read_text())
    if not (meta['complete'] and meta['whole_scene_geometry'] and meta['closed_occupancy_set_certified']):
        raise ValueError('Require complete certified whole-geometry occupancy')
    if meta['resolution_m'] != cfg['resolution_m'] or len(meta['source_part_ids']) != 288:
        raise ValueError('Wrong source resolution or geometry scope')
    # Read occupancy/geometry bytes only; LSE program values are not used by M5.
    names = ['certificate.json', 'occupancy.json', 'occupancy_regions.int64.bin',
             'occupancy_masks.uint64.bin', 'geometry.json', 'model.json', 'voxelization_geometry.json']
    for name in names:
        if sha(source.parent / name) != meta['files_sha256'][name]:
            raise ValueError('Source artifact changed: ' + name)
    baseline = json.loads((ROOT / cfg['baseline_directory'] / 'request.json').read_text())
    provenance = baseline['provenance']
    scene = ROOT / 'assets/scenes/fanuc_01_local/scene.json'
    if sha(scene) != provenance['scene_manifest_sha256']:
        raise ValueError('Fixed scene changed')
    for name, record in json.loads((scene.parent / 'checksums.json').read_text())['files'].items():
        if sha(scene.parent / name) != record['sha256']:
            raise ValueError('Source scene mesh changed: ' + name)
    for path, key in [(provenance['sphere_urdf'], 'sphere_urdf_sha256'),
                      (baseline['states_binary'], 'states_binary_sha256')]:
        if sha(path) != provenance[key]:
            raise ValueError('Comparison input changed: ' + str(path))
    if set(meta['source_part_ids']) != {piece['id'] for piece in baseline['fixed_pieces']}:
        raise ValueError('Occupancy/FCL fixed pieces differ')
    for name, expected in json.loads((ROOT / 'thirdparty/lse/source_manifest.json').read_text())['files_sha256'].items():
        if sha(ROOT / 'thirdparty/lse' / name) != expected:
            raise ValueError('Pinned upstream code changed: ' + name)
    return source, meta, provenance


def validate_field(path, cfg, *, allow_build_profile=False, allow_full_field=False):
    path = Path(path)
    if sha(path) != path.with_suffix('.json.sha256').read_text().strip():
        raise ValueError('Field metadata checksum changed')
    m = json.loads(path.read_text())
    if (m.get('complete'), m.get('field_kind'), m.get('dtype'), m.get('axis_order'), m.get('data_file')) != (
            True, 'static_distance_bspline_lower_bound', 'float64', 'z,y,x; x contiguous', 'controls.float64.bin'):
        raise ValueError('Wrong static coefficient field format')
    if (m['resolution_m'], m['cap_m']) != (cfg['resolution_m'], cfg['cap_m']):
        raise ValueError('Field parameters changed')
    if m['source_field_metadata_sha256'] != cfg['source_field_sha256']:
        raise ValueError('Wrong source field')
    lower, upper = m['control_lower'], m['control_upper_exclusive']
    if len(lower) != 3 or len(upper) != 3 or any(type(x) is not int or abs(x) >= 2**30 - 1024 for x in lower + upper):
        raise ValueError('Invalid integer control bounds')
    shape = [b - a for a, b in zip(lower, upper)]
    scope = m.get('construction_scope', 'bounded_smoke')
    if scope == 'whole_dataset_controls':
        if not allow_full_field or not m['whole_dataset_field']:
            raise ValueError('Complete field requires an explicit matching scope')
        domain, expected = pinned_domain(cfg)
        if (lower != expected['control_lower'] or upper != expected['control_upper_exclusive'] or
                m['domain_metadata_sha256'] != cfg['sample_domain_metadata_sha256'] or
                m['domain_coverage'] != expected or m['source_geometry_sha256'] != domain['source_geometry_sha256'] or
                m['source_model_sha256'] != domain['source_model_sha256']):
            raise ValueError('Complete field does not cover the frozen query domain/source')
        limit = cfg['max_output_bytes']//8
    else:
        if m['whole_dataset_field'] or scope not in ('bounded_smoke', 'bounded_build_profile') or (scope == 'bounded_build_profile' and not allow_build_profile):
            raise ValueError('Build profile requires an explicit matching scope')
        limit = 67108864 if allow_build_profile and scope == 'bounded_build_profile' else 65536
    if any(x < 4 for x in shape) or math.prod(shape) > limit:
        raise ValueError('Invalid bounded controls')
    data = path.parent / m['data_file']
    if m['control_count'] != math.prod(shape) or m['field_bytes'] != 8 * math.prod(shape) or data.stat().st_size != 8 * math.prod(shape) or sha(data) != m['data_sha256']:
        raise ValueError('Control payload checksum/size changed')
    return m


def build_native(no_build, directory=None):
    directory = Path(directory) if directory is not None else ROOT / 'build/method_05_bspline'
    if not no_build:
        dependencies = Path('/home/yjj/geometry-simplification-comparison/thirdparty')
        configure = ['cmake', '-S', str(ROOT / 'methods/method_05_bspline'), '-B', str(directory), '-DCMAKE_BUILD_TYPE=Release', '-DBUILD_TESTING=ON',
                     '-DCGAL_DIR=' + str(dependencies / 'cgal_5_6_3/lib/cmake/CGAL'),
                     '-DGMP_INCLUDE_DIR=' + str(dependencies / 'cgal_sysroot/usr/include/x86_64-linux-gnu'),
                     '-DMPFR_INCLUDE_DIR=' + str(dependencies / 'cgal_sysroot/usr/include'),
                     '-DGMP_LIBRARIES=/lib/x86_64-linux-gnu/libgmp.so.10', '-DMPFR_LIBRARIES=/lib/x86_64-linux-gnu/libmpfr.so.6',
                     '-DBoost_DIR=' + str(dependencies / 'cgal_sysroot/usr/lib/x86_64-linux-gnu/cmake/Boost-1.74.0')]
        subprocess.run(configure, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(['cmake', '--build', str(directory), '-j2'], check=True)
    required = ['bspline_tool', 'bspline_checks', 'bspline_profile']
    if any(not (directory / name).is_file() for name in required):
        raise ValueError('Missing executable; run without --no-build')
    return directory


def prepare_full_field(args, cfg):
    """Build and seal one complete query-domain field; never query trajectories."""
    if args.center or args.controls:
        raise ValueError('--prepare-only derives its coverage from the frozen domain, without manual crops')
    domain, plan = pinned_domain(cfg)
    timestamp = datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S')
    output = (args.output or ROOT / ('reports/method_05_bspline_preparation_8t_' + timestamp)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cache = None
    def progress(phase, complete=False):
        value = dict(complete=complete, phase=phase, whole_dataset_evaluation=False,
                     whole_dataset_field=True, control_count=plan['control_count'],
                     field_directory=str(cache) if cache else None)
        save(output / 'progress.json', value)
        if cache:
            save(cache / 'progress.json', value)
    progress('preparing')
    save(output / 'config.json', cfg)
    try:
        binaries = build_native(args.no_build)
        binary = binaries / 'bspline_tool'
        started = time.perf_counter()  # build-tool compilation is outside field timing
        available = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))) * 1024
        if available < cfg['worker_rss_limit_bytes'] + cfg['reserve_available_bytes']:
            raise ValueError('Less than worker RSS allowance plus 2GiB reserve available')
        if shutil.disk_usage(ROOT).free < plan['field_bytes'] + 2**30:
            raise ValueError('Insufficient disk space for field plus 1GiB reserve')
        t = time.perf_counter()
        source, source_meta, provenance = validate_source(cfg)
        if any(domain[key] != source_meta[key] for key in ('source_geometry_sha256', 'source_model_sha256')):
            raise ValueError('Query domain and occupancy have different geometry/model')
        source_validation_seconds = time.perf_counter() - t
        identity = dict(source_field_metadata_sha256=sha(source), domain_metadata_sha256=cfg['sample_domain_metadata_sha256'],
                        native_executable_sha256=sha(binary), resolution_m=cfg['resolution_m'], cap_m=cfg['cap_m'], coverage=plan)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        candidate = ROOT / ('artifacts/method_05/bspline_2mm_cap200mm_' + key[:12])
        # A completed field is kept immutable; this entry creates a new build only.
        candidate.mkdir(parents=True, exist_ok=False)
        cache = candidate
        save(cache / 'identity.json', identity)
        save(cache / 'config.json', cfg)
        request = dict(output_directory=str(cache), occupancy_directory=str(source.parent),
                       resolution_m=cfg['resolution_m'], cap_m=cfg['cap_m'],
                       control_lower=plan['control_lower'], control_upper_exclusive=plan['control_upper_exclusive'],
                       whole_dataset_field=True, build_profile=False, threads=8,
                       max_workspace_bytes=cfg['max_workspace_bytes'], max_output_bytes=cfg['max_output_bytes'])
        save(output / 'build_request.json', request)
        save(cache / 'build_request.json', request)
        progress('building_controls')
        process = bounded_run([str(binary), 'build', str(output / 'build_request.json')],
                              env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                              log=output / 'build.log', memory_bytes=cfg['worker_rss_limit_bytes'], wall_seconds=cfg['wall_timeout_seconds'])
        progress('sealing_and_validating_field')
        t = time.perf_counter()
        meta = json.loads((cache / 'field.unsealed.json').read_text())
        meta.update(source_field_metadata_sha256=sha(source),
                    source_occupancy_files_sha256={name: source_meta['files_sha256'][name] for name in
                        ['occupancy.json', 'occupancy_regions.int64.bin', 'occupancy_masks.uint64.bin']},
                    original_mesh_to_occupancy_seconds=source_meta['native_mesh_to_occupancy_seconds'],
                    source_geometry_sha256=source_meta['source_geometry_sha256'], source_model_sha256=source_meta['source_model_sha256'],
                    domain_metadata_sha256=cfg['sample_domain_metadata_sha256'], domain_coverage=plan,
                    data_sha256=sha(cache / 'controls.float64.bin'), native_executable_sha256=sha(binary),
                    method_config_sha256=sha(args.config), comparison_provenance=provenance, field_cache_key=key,
                    construction_report=str(output), error_validation_performed=False)
        save(cache / 'field.json', meta)
        (cache / 'field.json.sha256').write_text(sha(cache / 'field.json') + '\n')
        validate_field(cache / 'field.json', cfg, allow_full_field=True)
        seal_seconds = time.perf_counter() - t
        summary = dict(complete=True, construction_complete=True, whole_dataset_field=True,
                       whole_dataset_evaluation=False, point_query_performed=False, query_complete=False,
                       field_directory=str(cache), field_metadata_sha256=sha(cache / 'field.json'), field=meta,
                       source_validation_seconds=source_validation_seconds, build_process=process,
                       seal_and_validation_seconds=seal_seconds, runner_elapsed_seconds=time.perf_counter()-started,
                       mesh_to_occupancy_seconds_this_run=0, source_occupancy_reused=True,
                       historical_mesh_to_occupancy_seconds=source_meta['native_mesh_to_occupancy_seconds'],
                       error_validation_performed=False,
                       implementation_source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), *(ROOT/'methods/method_05_bspline/native').glob('*')] if p.is_file()})
        save(output / 'summary.json', summary)
        progress('complete_domain_field_sealed', True)
        print(output)
        print(cache / 'field.json')
    except BaseException as error:
        progress('failed')
        save(output / 'FAILED.json', dict(error=str(error), whole_dataset_evaluation=False))
        raise


def smoke_state_indices(baseline, count):
    groups = baseline['source_groups']
    if count < 8 or count > 8192 or count % 8 or count % len(groups):
        raise ValueError('Real-state trial requires 8..8192 states divisible by 8 and source-group count')
    per_group = count // len(groups)
    indices = []
    for group in groups:
        if group['count'] < per_group:
            raise ValueError('Not enough rows for a distinct centered source block')
        first = group['offset'] + (group['count'] - per_group) // 2
        indices.extend(range(first, first + per_group))
    if len(set(indices)) != count or any(i < 0 or i >= baseline['state_count'] for i in indices):
        raise ValueError('Overlapping or out-of-range source selection')
    return indices


def state_query_indices(baseline, count, whole_dataset=False):
    if not whole_dataset:
        return smoke_state_indices(baseline, count)
    if baseline['state_count'] != 963979:
        raise ValueError('Formal query requires the original 963979-state dataset')
    offset = 0
    for group in baseline['source_groups']:
        if group['offset'] != offset or group['count'] <= 0 or group['source_indices'] != 'all':
            raise ValueError('Formal source groups must cover the original input in order')
        offset += group['count']
    if offset != baseline['state_count']:
        raise ValueError('Incomplete formal source groups')
    return range(offset)


def validate_query_csv(path, indices, margin):
    """Stream rows so formal output validation does not retain 963979 dicts."""
    count = 0
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            if count >= len(indices) or int(row['state_index']) != count or int(row['baseline_state_index']) != indices[count]:
                raise ValueError('Query output rows/indices changed')
            if int(row['function_gradient_valid']):
                names = ['function_value_m','gradient_x','gradient_y','gradient_z','environment_proxy_m','environment_barrier_m','sphere_radius_m']
                if not all(math.isfinite(float(row[key])) for key in names):
                    raise ValueError('Invalid reported function/gradient')
                if abs(float(row['function_value_m'])-float(row['sphere_radius_m'])-float(row['environment_proxy_m'])) > 1e-14:
                    raise ValueError('Radius subtraction changed')
                if abs(float(row['environment_proxy_m'])-margin-float(row['environment_barrier_m'])) > 1e-14:
                    raise ValueError('Safety constant changed')
            count += 1
    if count != len(indices):
        raise ValueError('Query output rows/indices changed')
    return count


def query_states(args, cfg):
    """One explicit full or bounded state traversal; never rebuild the field."""
    if args.center or args.controls:
        raise ValueError('State queries use the sealed complete field, without a crop')
    whole_dataset = args.all_states
    baseline_path = ROOT / cfg['baseline_directory'] / 'request.json'
    baseline = json.loads(baseline_path.read_text())
    indices = state_query_indices(baseline, args.smoke_states, whole_dataset)
    count = len(indices)
    prefix = 'reports/method_05_bspline_formal_8t_1r_' if whole_dataset else 'reports/method_05_bspline_state_smoke_8t_1r_'
    output = (args.output or ROOT / (prefix + datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S'))).resolve()
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'progress.json', dict(complete=False, phase='preparing_state_query', whole_dataset_evaluation=whole_dataset, completed=0, total=count, states=count))
    save(output / 'config.json', cfg)
    try:
        binaries = build_native(args.no_build)
        binary = binaries / 'bspline_states'
        if not binary.exists():
            raise ValueError('Missing state trial executable; omit --no-build')
        started = time.perf_counter()
        available = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))) * 1024
        if available < cfg['worker_rss_limit_bytes'] + cfg['reserve_available_bytes']:
            raise ValueError('Insufficient available RAM plus reserve')
        t = time.perf_counter()
        source, source_meta, _ = validate_source(cfg)
        for name, digest in json.loads((ROOT / 'thirdparty/shua/source_manifest.json').read_text())['files_sha256'].items():
            if sha(ROOT / 'thirdparty/shua' / name) != digest:
                raise ValueError('Frozen SHUA source changed: ' + name)
        selection = json.loads((ROOT / 'config/method_05_bspline_field.json').read_text())
        field = ROOT / selection['field_metadata']
        if sha(field) != selection['field_metadata_sha256']:
            raise ValueError('Published field selection changed')
        meta = validate_field(field, cfg, allow_full_field=True)
        if not meta['whole_dataset_field'] or meta['source_model_sha256'] != sha(source.parent / 'model.json'):
            raise ValueError('State trial requires the matched complete-domain field/model')
        cached_bounds, cache_status = (None, 'forced_rescan') if args.rescan_bounds else load_bounds_cache(selection, field, meta)
        validation_seconds = time.perf_counter() - t
        t = time.perf_counter()
        states = Path(baseline['states_binary']) if whole_dataset else output / 'states.float64.bin'
        if not whole_dataset:
            with Path(baseline['states_binary']).open('rb') as src, states.open('wb') as dst:
                for i in indices:
                    src.seek(i*48)
                    row = src.read(48)
                    if len(row) != 48:
                        raise ValueError('Truncated state input')
                    dst.write(row)
        preparation_seconds = time.perf_counter() - t
        request = dict(output_directory=str(output), state_count=count, states_binary=str(states),
                       baseline_state_indices=[] if whole_dataset else indices, baseline_request=str(baseline_path), model_json=str(source.parent/'model.json'),
                       field_metadata=str(field), threads=8, repeats=1, batch_size=4096 if whole_dataset else 64,
                       query_acceleration=not args.reference_query,
                       coarse_mode=args.coarse_mode,
                       selection_mode=args.selection_mode,
                       verified_bounds_certificate=cached_bounds, bounds_cache_status=cache_status,
                       field_metadata_sha256=sha(field),
                       environment_margin_m=cfg['environment_margin_m'], self_margin_m=cfg['self_margin_m'],
                       source_occupancy_reused=True, field_build_seconds_this_run=0, whole_dataset_evaluation=whole_dataset,
                       state_selection='All original saved states in order, fixed environment unchanged' if whole_dataset else
                           'One centered contiguous block from each original CSV, no trajectory time interpretation')
        save(output / 'request.json', request)
        save(output / 'progress.json', dict(complete=False, phase='query_starting', completed=0, total=count, states=count, whole_dataset_evaluation=whole_dataset))
        process = bounded_run([str(binary), str(output/'request.json')],
                              env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                              log=output/'query.log', memory_bytes=cfg['worker_rss_limit_bytes'],
                              wall_seconds=cfg['formal_wall_timeout_seconds'] if whole_dataset else cfg['wall_timeout_seconds'])
        result = json.loads((output/'native_summary.json').read_text())
        t = time.perf_counter()
        save(output/'progress.json',dict(complete=False,phase='output_integrity',completed=count,total=count,query_complete=True,whole_dataset_evaluation=whole_dataset))
        validated_rows = validate_query_csv(output/'results.csv', indices, cfg['environment_margin_m'])
        result.update(execution_complete=True, implementation_id='method_05_bspline', query_process_supervisor=process,
                      bounds_cache_pin=selection.get('query_bounds_certificate') if cached_bounds is not None else None,
                      field_metadata_sha256=sha(field), field_directory=str(field.parent),
                      source_model_sha256=source_meta['source_model_sha256'], baseline_request_sha256=sha(baseline_path),
                      states_binary_sha256=sha(states), results_csv_sha256=sha(output/'results.csv'),
                      native_executable_sha256=sha(binary), config_sha256=sha(args.config),
                      input_and_field_validation_seconds=validation_seconds, input_preparation_seconds=preparation_seconds,
                      output_integrity_seconds=time.perf_counter()-t, runner_elapsed_seconds=time.perf_counter()-started,
                      field_build_seconds_this_run=0, distance_error_acceptance_passed=None,
                      output_rows_validated=validated_rows, full_field_reused=True, mesh_to_occupancy_seconds_this_run=0,
                      implementation_source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__),ROOT/'methods/method_05_bspline/CMakeLists.txt',*(ROOT/'methods/method_05_bspline/native').glob('*')] if p.is_file()})
        if result['query_bounds'] is not None:
            result['query_bounds']['field_metadata_sha256'] = sha(field)
            save(output/'query_bounds.json', result['query_bounds'])
        cache_write_started = time.perf_counter()
        try:
            result['bounds_cache_publication'] = publish_bounds_cache(ROOT/'config/method_05_bspline_field.json',
                                                                     field, meta, output, result)
        except (OSError, ValueError, KeyError) as error:
            result['bounds_cache_publication'] = dict(published=False, error=str(error))
        result['bounds_cache_publication_seconds'] = time.perf_counter() - cache_write_started
        result['runner_elapsed_seconds'] = time.perf_counter() - started
        save(output/'summary.json',result)
        save(output/'progress.json',dict(complete=True,phase='formal_complete' if whole_dataset else 'state_trial_complete',states=count,
                                        completed=count,total=count,query_complete=True,query_outputs_valid=result['query_outputs_valid'],
                                        whole_dataset_evaluation=whole_dataset))
        print(output)
    except BaseException as error:
        previous=json.loads((output/'progress.json').read_text())
        save(output/'progress.json',dict(previous,complete=False,phase='failed',error=str(error),whole_dataset_evaluation=whole_dataset))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'config/method_05_bspline.json')
    parser.add_argument('--no-build', action='store_true')
    parser.add_argument('--check', action='store_true', help='Original-source software/formula checks only')
    parser.add_argument('--profile', action='store_true', help='Synthetic 512-state, 8-worker, one-pass profile of three paths')
    parser.add_argument('--build-profile', action='store_true', help='Build only, <=67108864 controls; no point or trajectory queries')
    parser.add_argument('--prepare-only', action='store_true', help='Build and seal the entire frozen query domain; no point or trajectory queries')
    parser.add_argument('--query-smoke', action='store_true', help='One bounded real-state query round on the published complete field')
    parser.add_argument('--all-states', action='store_true', help='One formal 8-thread pass over all 963979 states, reusing the sealed field')
    parser.add_argument('--smoke-states', type=int, default=4096, help='8..8192 real states; one centered block per source CSV')
    parser.add_argument('--reference-query', action='store_true', help='With --query-smoke: retain the original exhaustive 1037-sphere query')
    parser.add_argument('--coarse-mode', choices=['reference','scalar','simd'], default='simd',
                        help='With --query-smoke: original protected coarse loop, precomputed scalar, or four-sphere FP64 coarse')
    parser.add_argument('--selection-mode', choices=['reference','compact'], default='compact',
                        help='With --query-smoke: all support keys/scalar selection, or lazy keys/SIMD candidate selection')
    parser.add_argument('--rescan-bounds', action='store_true', help='With --query-smoke: force a fresh coefficient-bound scan')
    parser.add_argument('--center', type=float, nargs=3, help='Bounded real-source control crop center in m')
    parser.add_argument('--controls', type=int, nargs=3, help='Control counts, <=65536 normally or <=67108864 with --build-profile')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if (cfg['threads'], cfg['repeats'], cfg['resolution_m'], cfg['cap_m'], cfg['max_query_cache_controls']) != (8, 1, .002, .2, 131072):
        raise ValueError('Current policy: 8 workers, 1 pass, 2mm/200mm, 131072 cache slots')
    if sum([args.check, args.profile, args.build_profile, args.prepare_only, args.query_smoke, args.all_states]) > 1:
        raise ValueError('Select checks, kernel profile, build profile, complete-domain preparation or state trial')
    state_query = args.query_smoke or args.all_states
    if args.reference_query and not state_query:
        parser.error('--reference-query requires --query-smoke or --all-states')
    if args.coarse_mode != 'simd' and (not state_query or args.reference_query):
        parser.error('--coarse-mode requires a state query without --reference-query')
    if args.selection_mode != 'compact' and (not state_query or args.reference_query or args.coarse_mode == 'reference'):
        parser.error('--selection-mode requires a state query with a fast coarse mode')
    if args.rescan_bounds and (not state_query or args.reference_query):
        parser.error('--rescan-bounds requires a state query without --reference-query')
    if state_query:
        query_states(args, cfg)
        return
    if args.prepare_only:
        prepare_full_field(args, cfg)
        return
    lower, upper = control_box(args.center or cfg['smoke_center_m'], args.controls or cfg['smoke_controls_xyz'], cfg['resolution_m'],
                               max_controls=67108864 if args.build_profile else 65536)
    output = args.output or ROOT / ('reports/method_05_bspline_optimization_' + datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S'))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    save(output / 'config.json', cfg)
    save(output / 'progress.json', {'complete': False, 'whole_dataset_evaluation': False, 'phase': 'preparing'})
    try:
        binaries = build_native(args.no_build)
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        def run(command, name):
            return bounded_run([str(x) for x in command], env=env, log=output / (name + '.log'),
                               memory_bytes=cfg['worker_rss_limit_bytes'], wall_seconds=cfg['wall_timeout_seconds'])
        if args.check or args.profile:
            name = 'software_checks' if args.check else 'kernel_profile'
            supervised = run([binaries / ('bspline_checks' if args.check else 'bspline_profile'), output / (name + '.json')], name)
            summary = json.loads((output / (name + '.json')).read_text())
            summary.update(process_supervisor=supervised)
        else:
            import numpy as np
            available = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines() if row.startswith('MemAvailable:'))) * 1024
            if available < cfg['worker_rss_limit_bytes'] + cfg['reserve_available_bytes']:
                raise ValueError('Less than worker RSS allowance plus 2GiB reserve available')
            validation_start = time.perf_counter()
            source, source_meta, provenance = validate_source(cfg)
            source_validation_seconds = time.perf_counter() - validation_start
            request = dict(output_directory=str(output), occupancy_directory=str(source.parent), resolution_m=cfg['resolution_m'],
                           cap_m=cfg['cap_m'], control_lower=lower, control_upper_exclusive=upper, threads=8,
                           build_profile=args.build_profile,
                           max_workspace_bytes=cfg['max_workspace_bytes'], max_output_bytes=cfg['max_output_bytes'])
            save(output / 'build_request.json', request)
            build_process = run([binaries / 'bspline_tool', 'build', output / 'build_request.json'], 'build')
            meta = json.loads((output / 'field.unsealed.json').read_text())
            meta.update(source_field_metadata_sha256=sha(source), source_occupancy_files_sha256={name: source_meta['files_sha256'][name]
                        for name in ['occupancy.json', 'occupancy_regions.int64.bin', 'occupancy_masks.uint64.bin']},
                        original_mesh_to_occupancy_seconds=source_meta['native_mesh_to_occupancy_seconds'],
                        source_geometry_sha256=source_meta['source_geometry_sha256'], source_model_sha256=source_meta['source_model_sha256'],
                        data_sha256=sha(output / 'controls.float64.bin'), native_executable_sha256=sha(binaries / 'bspline_tool'),
                        method_config_sha256=sha(args.config), comparison_provenance=provenance)
            save(output / 'field.json', meta)
            (output / 'field.json.sha256').write_text(sha(output / 'field.json') + '\n')
            validate_field(output / 'field.json', cfg, allow_build_profile=args.build_profile)
            summary = dict(complete=True, field=meta, source_validation_seconds=source_validation_seconds,
                           build_process=build_process, point_query_performed=False)
            if not args.build_profile:
                # Points are interior to the crop, respecting four-control support.
                points = np.array([[(lower[a] + 2 + ((i * (a + 3)) % (upper[a] - lower[a] - 3)) + .25) * cfg['resolution_m']
                                    for a in range(3)] for i in range(32)], dtype='<f8')
                points.tofile(output / 'points.float64.bin')
                query = dict(output_directory=str(output), field_metadata=str(output / 'field.json'),
                             query_points_binary=str(output / 'points.float64.bin'), threads=8)
                save(output / 'query_request.json', query)
                query_process = run([binaries / 'bspline_tool', 'query', output / 'query_request.json'], 'query')
                actual = np.fromfile(output / 'function_values_gradients.float64.bin', dtype='<f8')
                if actual.size != 128 or not np.isfinite(actual).all():
                    raise ValueError('Point output shape/finite check failed')
                summary.update(point_query=json.loads((output / 'point_query.json').read_text()), query_process=query_process,
                               point_query_performed=True, raw_values_range_m=[float(actual[::4].min()), float(actual[::4].max())],
                               output_sha256=sha(output / 'function_values_gradients.float64.bin'))
        summary.update(whole_dataset_evaluation=False, error_validation_performed=False, runner_elapsed_seconds=time.perf_counter() - started,
                       implementation_source_sha256={str(path.relative_to(ROOT)): sha(path) for path in (ROOT / 'methods/method_05_bspline/native').glob('*') if path.is_file()})
        save(output / 'summary.json', summary)
        save(output / 'progress.json', {'complete': True, 'phase': 'bounded_operation_complete', 'whole_dataset_evaluation': False})
        print(output)
    except BaseException as error:
        save(output / 'progress.json', {'complete': False, 'phase': 'failed', 'error': str(error), 'whole_dataset_evaluation': False})
        raise


if __name__ == '__main__':
    main()
