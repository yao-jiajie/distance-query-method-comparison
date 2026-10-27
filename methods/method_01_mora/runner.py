"""Build and run Method 01 on the confirmed fixed scene (small sample by default)."""
from __future__ import annotations

import argparse
from array import array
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
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def moving_pieces(directory, component):
    urdf = directory / component['urdf']
    groups = []
    for link in ET.parse(urdf).getroot().findall('link'):
        pieces = []
        for ci, collision in enumerate(link.findall('collision')):
            for pi, mesh in enumerate(collision.findall('geometry/convex')):
                pieces.append({'id': component['component_id'] + '/' + link.get('name') + f'/collision_{ci}/convex_{pi}',
                    'mesh': str((urdf.parent / mesh.get('filename')).resolve())})
        if pieces:
            groups.append({'name': component['component_id'] + '/' + link.get('name'), 'pieces': pieces})
    return groups


def origin_matrix(element):
    xyz = [float(x) for x in element.get('xyz', '0 0 0').split()] if element is not None else [0.] * 3
    rpy = [float(x) for x in element.get('rpy', '0 0 0').split()] if element is not None else [0.] * 3
    if len(xyz) != 3 or len(rpy) != 3 or not all(math.isfinite(x) for x in xyz + rpy):
        raise ValueError('Invalid sphere collision origin')
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr, xyz[0]],
            [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr, xyz[1]],
            [-sp, cp*sr, cp*cr, xyz[2]], [0., 0., 0., 1.]]


def supplied_spheres(config_path, config, groups):
    model = config['sphere_model']
    if model['sphere_count'] != 1064:
        raise ValueError('Expected the provided 1064-sphere model')
    path = (config_path.parent / model['urdf']).resolve()
    if sha(path) != model['sha256']:
        raise ValueError('Supplied sphere URDF checksum changed')
    root = ET.parse(path).getroot()
    result = []
    expected = [27, 57, 303, 23, 272, 18, 20, 344]
    for group, count in zip(groups, expected, strict=True):
        link_name = group['name'].rsplit('/', 1)[1]
        link = root.find(f"link[@name='{link_name}']")
        if link is None:
            raise ValueError('Missing supplied sphere body: ' + link_name)
        spheres = []
        for ci, collision in enumerate(link.findall('collision')):
            origin = origin_matrix(collision.find('origin'))
            for pi, sphere in enumerate(collision.findall('geometry/sphere')):
                center = [float(x) for x in sphere.get('xyz').split()]
                radius = float(sphere.get('radius'))
                if len(center) != 3 or not all(math.isfinite(x) for x in center) or not math.isfinite(radius) or radius <= 0:
                    raise ValueError('Invalid supplied sphere')
                spheres.append({'id': group['name'] + f'/collision_{ci}/sphere_{pi:04d}',
                    'center_m': center, 'radius_m': radius, 'collision_origin': origin})
        if len(spheres) != count:
            raise ValueError('Unexpected sphere count for ' + link_name)
        result.append({'name': group['name'], 'spheres': spheres})
    return result, path


def prepare(project, config_path, output, args):
    t0 = time.perf_counter()
    config = json.loads(config_path.read_text())
    representation = config.get('moving_representation', 'convex')
    if representation not in ('convex', 'spheres'):
        raise ValueError('Unknown moving representation')
    if args.implementation is not None and args.implementation != representation:
        raise ValueError('--implementation and --config describe different implementations')
    if representation == 'spheres' and args.mode != 'full':
        raise ValueError('Sphere implementation provides FCL full distance; native MORA boolean mode uses convex geometry')
    if config.get('repeats', 1) != 1 or args.repeats != 1:
        raise ValueError('Only one query round is supported')
    selection_path = (config_path.parent / config['scene_config']).resolve()
    selection = json.loads(selection_path.read_text())
    manifest_path = (selection_path.parent / selection['scene_manifest']).resolve()
    if sha(manifest_path) != selection['scene_manifest_sha256']:
        raise ValueError('Confirmed scene manifest changed')
    scene = json.loads(manifest_path.read_text())
    directory = manifest_path.parent
    for name, record in json.loads((directory / 'checksums.json').read_text())['files'].items():
        if sha(directory / name) != record['sha256']:
            raise ValueError('Scene source asset changed: ' + name)
    environment = selection['fixed_environment']
    if environment['representation'] != 'source_convex_union' or environment['pieces_collection'] != 'static_collision_pieces':
        raise ValueError('Expected the confirmed source convex union')
    fixed = scene['static_collision_pieces']
    if len(fixed) != environment['piece_count'] or len(fixed) != 288:
        raise ValueError('Expected exactly 288 fixed pieces')
    if set(environment['component_ids']) != {r['component_id'] for r in fixed}:
        raise ValueError('Fixed environment component set changed')
    for ident, joints in environment['frozen_joint_positions_rad'].items():
        if joints != scene['frozen_positions_as_loaded_from_source'][ident]:
            raise ValueError('Frozen stage configuration changed')
    arm, tool = scene['dynamic_components']
    if arm['component_id'] != selection['moving_components']['robot_id'] or tool['component_id'] != selection['moving_components']['tool_id']:
        raise ValueError('Moving components changed')
    if tool['parent_link'] != 'link6' or tool['joints']:
        raise ValueError('Expected the rigid link6 tool')
    groups = moving_pieces(directory, arm)
    tool_groups = moving_pieces(directory, tool)
    groups.append({'name': tool['component_id'] + '/optical_module', 'pieces': [p for g in tool_groups for p in g['pieces']]})
    if len(groups) != 8 or sum(len(g['pieces']) for g in groups) != 278:
        raise ValueError('Expected seven robot bodies and one tool body, 278 pieces')
    sphere_groups, sphere_path = supplied_spheres(config_path, config, groups) if representation == 'spheres' else (None, None)
    implementation = 'method_01b_spheres_fcl' if representation == 'spheres' else 'method_01a_convex_fcl'
    fixed_rows = [{'id': r['component_id'] + '/' + r['link'] + f"/collision_{r['collision_index']}/convex_{r['primitive_index']}",
        'group': r['component_id'] + '/' + r['link'], 'mesh': str((directory / r['mesh']).resolve()),
        'scale': r['scale'], 'world_from_geometry': r['world_from_geometry']} for r in fixed]
    if len({p['id'] for p in fixed_rows}) != 288:
        raise ValueError('Duplicate fixed piece IDs')
    if config['robot']['input_joint_convention'] != 'MORA_internal_rad' or config['robot']['compensation'] != 'Full':
        raise ValueError('Unsupported joint convention/calibration mode')
    dh = config['robot']['calibrated_dh']
    if len(dh) != 7 or any(len(row) != 4 or not all(math.isfinite(v) for v in row) for row in dh):
        raise ValueError('Expected seven finite calibrated DH rows')
    validation_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    dataset_path = project / 'assets/joint_states/dongfeng2_collision_all_points.manifest.json'
    dataset = json.loads(dataset_path.read_text())
    source_dir = project / dataset['extracted_directory']
    source_groups = []
    count = 0
    binary = output / 'states.float64.bin'
    with binary.open('wb') as stream:
        for entry in dataset['csv_inventory']:
            if entry['role'] != 'active':
                continue
            if entry['robot_id'] != arm['component_id']:
                raise ValueError('Unexpected CSV robot ID')
            path = source_dir / entry['csv']
            if sha(path) != entry['sha256']:
                raise ValueError('CSV checksum differs: ' + entry['csv'])
            total = entry['rows']
            wanted = None if args.all_states else sorted({round(i * (total - 1) / max(1, args.sample_per_file - 1)) for i in range(args.sample_per_file)})
            wanted_set = set(wanted) if wanted is not None else None
            buffer = array('d')
            written = 0
            with path.open(newline='') as source:
                reader = csv.reader(source)
                if next(reader) != ['index', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6']:
                    raise ValueError('Unexpected CSV header')
                last = -1
                for row in reader:
                    last += 1
                    if wanted_set is not None and last not in wanted_set:
                        continue
                    if len(row) != 7 or int(row[0]) != last:
                        raise ValueError('CSV index/column mismatch')
                    values = [float(x) for x in row[1:]]
                    if not all(math.isfinite(v) for v in values):
                        raise ValueError('Nonfinite CSV state')
                    buffer.extend(values)
                    written += 1
                    if len(buffer) >= 6 * 4096:
                        if sys.byteorder != 'little': buffer.byteswap()
                        buffer.tofile(stream)
                        buffer = array('d')
                if last + 1 != total:
                    raise ValueError('CSV row count changed')
            if buffer:
                if sys.byteorder != 'little': buffer.byteswap()
                buffer.tofile(stream)
            if written != (total if wanted is None else len(wanted)):
                raise ValueError('Incomplete selected CSV states')
            source_groups.append({'csv': entry['csv'], 'sha256': entry['sha256'],
                'source_stage_angle_rad': entry['stage_angle_rad'], 'offset': count,
                'count': written, 'source_csv_rows': total, 'source_indices': 'all' if wanted is None else wanted})
            count += written
    input_seconds = time.perf_counter() - t0
    if count < 1:
        raise ValueError('No selected states')
    sdk = Path(config['sdk_prefix']).resolve()
    dependency = Path(config['dependency_prefix']).resolve()
    request = {'method_id': 'method_01_mora', 'backend': 'mora_fcl_full_distance_adapter',
        'implementation_id': implementation, 'moving_representation': representation,
        'mode': args.mode, 'output_directory': str(output), 'log_directory': str(output / 'mora_logs'),
        'states_binary': str(binary), 'state_count': count, 'source_groups': source_groups,
        'threads': config['threads'] if args.threads is None else args.threads,
        'batch_size': config['batch_size'] if args.batch_size is None else args.batch_size,
        'repeats': args.repeats, 'profile_stages': config['profile_stages'],
        'environment_margin_m': config['environment_margin_m'], 'self_margin_m': config['self_margin_m'],
        'fixed_stage_angle_rad': 0., 'fixed_pieces': fixed_rows, 'moving_groups': groups,
        'robot': {**config['robot'], 'urdf': str((directory / arm['urdf']).resolve()), 'base_transform': arm['world_root_home']},
        'tool': {'urdf': str((directory / tool['urdf']).resolve()), 'mount_transform': tool['mount_transform']},
        'validate': args.validate, 'audit_indices': [g['offset'] for g in source_groups],
        'reference_indices': sorted({round(i * (count - 1) / max(1, min(16, count) - 1)) for i in range(min(16, count))}),
        'input_validation_seconds': validation_seconds, 'input_preparation_seconds': input_seconds,
        'provenance': {'method_config_sha256': sha(config_path), 'scene_config_sha256': sha(selection_path),
            'scene_manifest_sha256': sha(manifest_path), 'dataset_manifest_sha256': sha(dataset_path),
            'states_binary_sha256': sha(binary), 'sdk_binary_sha256': sha(sdk / 'lib/libMORA.so'),
            'sdk_mir_binary_sha256': sha(sdk / 'local/lib/libmicroi_ruckig.so'),
            'fcl_binary_sha256': sha(dependency / 'lib/libfcl.so.0.7.0'),
            'source': config['provenance'], 'joint_convention': 'MORA_internal_rad'}}
    if sphere_groups is not None:
        request['sphere_groups'] = sphere_groups
        request['provenance']['sphere_urdf'] = str(sphere_path)
        request['provenance']['sphere_urdf_sha256'] = sha(sphere_path)
    if args.validate:
        fixture_path = project / 'methods/method_01_mora/reference_fk.json'
        fixture = json.loads(fixture_path.read_text())
        if (fixture['scene_manifest_sha256'] != sha(manifest_path)
                or fixture['robot_calibrated_dh'] != config['robot']['calibrated_dh']
                or fixture['robot_base_transform'] != arm['world_root_home']
                or fixture['tool_mount_transform'] != tool['mount_transform']):
            raise ValueError('The independent FK reference describes a different model')
        request['fk_reference_cases'] = fixture['cases']
        if sphere_groups is not None:
            # Independent URDF-origin composition checks the native binding,
            # including link6's collision rotation and tool mounting once.
            request['sphere_reference_cases'] = []
            for case in fixture['cases']:
                centers = []
                for pose, group in zip(case['link_poses'], sphere_groups, strict=True):
                    for sphere in group['spheres']:
                        local = sphere['center_m'] + [1.]
                        in_link = [sum(a*b for a, b in zip(row, local)) for row in sphere['collision_origin']]
                        world = [sum(a*b for a, b in zip(row, in_link)) for row in pose[:3]]
                        centers.append({'id': sphere['id'], 'center_world_m': world})
                request['sphere_reference_cases'].append({'q_internal_rad': case['q_internal_rad'], 'spheres': centers})
        request['provenance']['fk_reference_fixture_sha256'] = sha(fixture_path)
    for key in ('threads', 'batch_size', 'repeats'):
        if not 1 <= request[key] <= {'threads': 8, 'batch_size': 1000000, 'repeats': 20}[key]:
            raise ValueError('Invalid ' + key)
    if not 0 < request['environment_margin_m'] < 1 or not 0 < request['self_margin_m'] < 1:
        raise ValueError('Expected positive safety margins below one metre')
    save(output / 'request.json', request)
    return request, sdk, dependency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parents[2]
    parser.add_argument('--project-root', type=Path, default=project)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--implementation', choices=('convex', 'spheres'),
                        help='Method 1A original convex/FCL or Method 1B supplied 1064 spheres/FCL')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode', choices=('full', 'boolean'), default='full')
    parser.add_argument('--sample-per-file', type=int, default=8)
    parser.add_argument('--all-states', action='store_true')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--repeats', type=int, choices=(1,), default=1,
                        help='Run one query round; repeated timing rounds are disabled')
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--no-build', action='store_true')
    args = parser.parse_args()
    if args.sample_per_file < 1:
        parser.error('--sample-per-file must be positive')
    project = args.project_root.resolve()
    config_path = (args.config or project / ('config/method_01_mora_spheres.json'
        if args.implementation == 'spheres' else 'config/method_01_mora.json')).resolve()
    representation = json.loads(config_path.read_text()).get('moving_representation', 'convex')
    run_name = ('method_01b_spheres_fcl_' if representation == 'spheres' else 'method_01a_convex_fcl_') + args.mode + '_' + datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%d_%H%M%S')
    output = (project / (args.output or Path('reports') / run_name)).resolve()
    if output.exists():
        parser.error('Output already exists; choose a new --output directory')
    output.mkdir(parents=True)
    try:
        request, sdk, dependency = prepare(project, config_path, output, args)
        build = project / 'build/method_01_mora'
        environment = dict(os.environ)
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            environment[key] = '1'
        environment['LD_LIBRARY_PATH'] = ':'.join([str(sdk / 'local/lib'), str(sdk / 'lib'), str(dependency / 'lib')])
        if not args.no_build:
            subprocess.run(['cmake', '-S', str(project / 'methods/method_01_mora'), '-B', str(build),
                '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_PREFIX_PATH=' + ';'.join(map(str, (sdk, sdk / 'local', dependency)))], check=True, env=environment)
            subprocess.run(['cmake', '--build', str(build), '-j2'], check=True, env=environment)
        executable = build / 'mora_query'
        if args.validate:
            subprocess.run([str(build / 'mora_tests'), str(output / 'analytic_tests.json')], check=True, env=environment)
        started = time.perf_counter()
        subprocess.run([str(executable), str(output / 'request.json')], check=True, env=environment)
        report = json.loads((output / 'summary.json').read_text())
        report['native_process_seconds'] = time.perf_counter() - started
        report['input_validation_seconds'] = request['input_validation_seconds']
        report['input_preparation_seconds'] = request['input_preparation_seconds']
        report['provenance'] = request['provenance']
        report['native_executable_sha256'] = sha(executable)
        method_directory = project / 'methods/method_01_mora'
        report['implementation_source_sha256'] = {str(path.relative_to(project)): sha(path)
            for path in [method_directory / 'CMakeLists.txt', method_directory / 'runner.py',
                         method_directory / 'reference_fk.json',
                         *sorted((method_directory / 'native').glob('*.cpp')), *sorted((method_directory / 'native').glob('*.h'))]}
        report['results_csv_sha256'] = sha(output / 'results.csv')
        report['source_groups'] = request['source_groups']
        report['whole_dataset_evaluation'] = args.all_states
        save(output / 'summary.json', report)
        print(json.dumps({'report': str(output / 'summary.json'), 'states': request['state_count'],
            'implementation_id': request['implementation_id'],
            'mode': args.mode, 'threads': request['threads'], 'query_rounds': report['query_rounds'],
            'validation': report.get('validation')}, ensure_ascii=False, indent=2))
    except Exception as error:
        save(output / 'FAILED.json', {'error': str(error), 'complete': False})
        raise


if __name__ == '__main__':
    main()
