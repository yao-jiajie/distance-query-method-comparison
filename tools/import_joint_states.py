"""Import and inventory the original discrete joint-state CSV archive."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np


PDF_ARCHIVE_SHA256 = '8494fda8723f72390ab304ba2d72de34be36e6cad8aa55a8eb56afb8e1b902b4'
HEADER = ['index', 'j1', 'j2', 'j3', 'j4', 'j5', 'j6']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    project = args.project_root.resolve()
    archive_sha = sha(args.archive)
    if archive_sha != PDF_ARCHIVE_SHA256:
        raise ValueError('Archive does not match the PDF source hash')
    config_path = project / 'config/scene.json'
    config = json.loads(config_path.read_text())
    active = config['moving_components']['robot_id']
    passive = config['other_robot']['component_id']
    parent = project / 'assets/joint_states'
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / args.archive.stem
    with tempfile.TemporaryDirectory(prefix=args.archive.stem + '.importing-', dir=parent) as temp:
        staging = Path(temp)
        with zipfile.ZipFile(args.archive) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or any(Path(name).name != name or '\\' in name for name in names):
                raise ValueError('Unexpected archive paths')
            manifest = json.loads(archive.read('manifest.json'))
            expected = {row['csv'] for row in manifest} | {'manifest.json', 'capture_stats.json'}
            if set(names) != expected:
                raise ValueError('Archive entries differ from its source manifest')
            for name in names:
                with archive.open(name) as source, (staging / name).open('wb') as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        files = {name: {'bytes': (staging / name).stat().st_size, 'sha256': sha(staging / name)} for name in names}
        rows = []
        for item in manifest:
            name = item['csv']
            path = staging / name
            if path.open('r', encoding='utf-8-sig').readline().strip().split(',') != HEADER:
                raise ValueError('Unexpected CSV header: ' + name)
            data = np.loadtxt(path, delimiter=',', skiprows=1, dtype=np.float64, ndmin=2)
            if data.shape != (item['rows'], 7) or not np.isfinite(data).all():
                raise ValueError('Unexpected CSV shape or nonfinite values: ' + name)
            if not np.array_equal(data[:, 0], np.arange(len(data))):
                raise ValueError('CSV indices are not contiguous from zero: ' + name)
            if item['robot_id'] not in (active, passive):
                raise ValueError('Unexpected robot ID')
            filename_angle, filename_robot = Path(name).stem.rsplit('_', 1)
            if float(filename_angle) != item['stage_angle_rad'] or filename_robot != item['robot_id']:
                raise ValueError('Filename does not match the source manifest')
            q = data[:, 1:]
            constant = bool(np.all(q == q[0]))
            if item['robot_id'] == passive and not constant:
                raise ValueError('The PDF passive robot is not constant')
            row = {**item, 'role': 'active' if item['robot_id'] == active else 'fixed_other_robot',
                **files[name], 'index_first': int(data[0, 0]), 'index_last': int(data[-1, 0]),
                'all_joint_values_finite': True, 'constant_joint_state': constant,
                'first_joint_state_rad': q[0].tolist(),
                'joint_min_rad': q.min(axis=0).tolist(), 'joint_max_rad': q.max(axis=0).tolist()}
            rows.append(row)
            print(json.dumps({key: row[key] for key in ('csv', 'rows', 'role', 'constant_joint_state')}, ensure_ascii=False), flush=True)
            del q, data
        selected = sorted((r for r in rows if r['role'] == 'active'), key=lambda r:r['stage_angle_rad'])
        active_total = sum(r['rows'] for r in selected)
        if len(selected) != 4 or active_total != 963979 or sum(r['rows'] for r in rows) != 1927958:
            raise ValueError('Counts differ from the PDF benchmark')
        capture = json.loads((staging / 'capture_stats.json').read_text())
        if capture['calls'] != active_total or capture['missing'] != 0 or capture['errors'] != 0:
            raise ValueError('Capture counters differ from the source dataset')
        if destination.exists():
            if {p.name for p in destination.iterdir()} != set(files):
                raise ValueError('Existing dataset has different files')
            for name, info in files.items():
                if sha(destination / name) != info['sha256']:
                    raise ValueError('Existing dataset differs: ' + name)
        else:
            staging.rename(destination)
        archive_target = project / 'assets/archives' / args.archive.name
        archive_target.parent.mkdir(parents=True, exist_ok=True)
        if archive_target.exists() and sha(archive_target) != archive_sha:
            raise ValueError('Project archive differs from the uploaded archive')
        if not archive_target.exists():
            shutil.copy2(args.archive, archive_target)
        if sha(archive_target) != archive_sha:
            raise ValueError('Copied archive checksum differs')
        inventory = {
            'schema_version': 1, 'dataset_id': args.archive.stem,
            'archive': str(archive_target.relative_to(project)),
            'archive_sha256': archive_sha, 'matches_pdf_sha256': True,
            'extracted_directory': str(destination.relative_to(project)),
            'columns': HEADER, 'joint_angle_unit': 'rad', 'joint_convention': 'MORA_internal',
            'joint_convention_evidence': 'User-supplied SHUA benchmark PDF, section 6.1; CSV data do not themselves declare a convention.',
            'has_timestamps': False, 'has_trajectory_boundaries': False,
            'interpretation': 'Discrete collision-query input states, not a timed continuous trajectory.',
            'total_rows': sum(r['rows'] for r in rows), 'active_rows': active_total,
            'active_robot_id': active, 'fixed_other_robot_id': passive,
            'selected_active_csv_files': [r['csv'] for r in selected],
            'files': files, 'csv_inventory': sorted(rows, key=lambda r:(r['stage_angle_rad'],r['robot_id'])),
            'fixed_environment': {
                'config': 'config/scene.json', 'config_sha256_at_import': sha(config_path),
                'frozen_joint_positions_rad': config['fixed_environment']['frozen_joint_positions_rad'],
                'contains_exact_zero_stage_angle': any(r['stage_angle_rad'] == 0 for r in selected),
                'note': 'Source stage angles are preserved as metadata. Import does not change the confirmed fixed environment or reproduce source-scene collision labels.'},
        }
        save(parent / (args.archive.stem + '.manifest.json'), inventory)
    print(json.dumps({'imported_to': str(destination), 'active_rows': active_total,
        'total_rows': inventory['total_rows'], 'matches_pdf_sha256': True}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
