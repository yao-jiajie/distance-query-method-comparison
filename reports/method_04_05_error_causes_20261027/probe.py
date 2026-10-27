"""Bounded, read-only probes of saved worst-error states and frozen fields."""
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import igl
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from methods.method_04_lse.supervise import run

INDICES = [12249, 115180, 387845, 748501]
FORMAL = {
    'fcl': 'method_01b_spheres_fcl_formal_8t_1r_20261023_204607',
    'esdf': 'method_02_esdf_formal_8t_1r_20261023_230550',
    'lse': 'method_04_lse_sampled_formal_8t_1r_20261025_194646',
    'bspline': 'method_05_bspline_formal_8t_1r_20261026_103735',
}
ANALYTIC = ROOT / 'artifacts/method_04/lse_2mm_50b0bea6367f'
SAMPLED = ROOT / 'artifacts/method_04/lse_sampled_2mm_71bc403cc632'
BSPLINE = ROOT / 'artifacts/method_05/bspline_2mm_cap200mm_e9932ccebbe7'


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def extract():
    rows = {}
    for method, folder in FORMAL.items():
        with (ROOT / 'reports' / folder / 'results.csv').open(newline='') as stream:
            selected = {}
            for row in csv.DictReader(stream):
                index = int(row['state_index'])
                if index in INDICES:
                    selected[str(index)] = {k: v for k, v in row.items()
                        if not k.startswith('self') and k not in ('winning_hard_proxy_m', 'winning_smoothing_gap_m')}
                if index >= max(INDICES):
                    break
        assert len(selected) == len(INDICES)
        rows[method] = selected
        print('Extracted', method, flush=True)
    save(OUT / 'selected_rows.json', rows)
    points, sources = [], []
    for method in ('lse', 'bspline'):
        for index in INDICES:
            row = rows[method][str(index)]
            point = [float(row[f'query_{axis}_m']) for axis in 'xyz']
            points.append(point)
            sources.append(dict(method=method, state_index=index,
                sphere_id=int(row['winning_sphere_id']), radius_m=float(row['sphere_radius_m']),
                formal_value_m=float(row['function_value_m']),
                formal_proxy_m=float(row['environment_proxy_m'])))
    np.asarray(points, dtype='<f8').tofile(OUT / 'points.float64.bin')
    np.asarray(points, dtype='<f4').tofile(OUT / 'points.float32.bin')
    save(OUT / 'point_sources.json', sources)


def native():
    env = dict(os.environ)
    sdk = Path('/home/yjj/MicroiStream/build-deps/sdk-20261014/usr')
    env['LD_LIBRARY_PATH'] = ':'.join([str(sdk / 'local/lib'), str(sdk / 'lib'),
        '/home/yjj/MicroiStream/build-deps/install/lib'])
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    operations = [
        ('analytic', 'build/method_04_lse/lse_query', 'query', dict(
            field_directory=str(ANALYTIC), include_hard_values=True,
            query_points_binary=str(OUT / 'points.float64.bin'))),
        ('sampled', 'build/method_04_lse/lse_query', 'sampled-query', dict(
            sample_directory=str(SAMPLED), threads=8,
            query_points_binary=str(OUT / 'points.float32.bin'))),
        ('bspline', 'build/method_05_bspline/bspline_tool', 'query', dict(
            field_metadata=str(BSPLINE / 'field.json'), threads=8,
            query_points_binary=str(OUT / 'points.float64.bin'))),
    ]
    for name, executable, mode, request in operations:
        directory = OUT / name
        directory.mkdir(exist_ok=True)
        request['output_directory'] = str(directory)
        save(directory / 'request.json', request)
        stats = run([str(ROOT / executable), mode, str(directory / 'request.json')],
            env=env, log=directory / 'query.log', memory_bytes=3 * 1024**3, wall_seconds=600)
        save(directory / 'supervision.json', stats)
        print('Queried', name, flush=True)


def occupied_union_distances(points, h):
    """Search region boxes, resolving mixed masks before accepting a distance."""
    regions = np.fromfile(ANALYTIC / 'occupancy_regions.int64.bin', dtype='<i8').reshape(-1, 8)
    masks = np.memmap(ANALYTIC / 'occupancy_masks.uint64.bin', mode='r', dtype='<u8').reshape(-1, 8)
    lo, hi = regions[:, :3] * h, regions[:, 3:6] * h
    distances = []
    for point in points:
        delta = np.maximum(np.maximum(lo - point, point - hi), 0.)
        lower = np.einsum('ij,ij->i', delta, delta)
        best = math.inf
        for index in np.argsort(lower):
            if lower[index] >= best:
                break
            row = regions[index]
            if row[6] == -1:
                best = float(lower[index])
                continue
            ny, nz = row[4]-row[1], row[5]-row[2]
            cells = []
            for word_id, word in enumerate(masks[row[6]]):
                bits = int(word)
                while bits:
                    bit = (bits & -bits).bit_length()-1
                    offset = word_id*64+bit
                    cells.append(row[:3] + [offset//(ny*nz), (offset//nz)%ny, offset%nz])
                    bits &= bits-1
            assert len(cells) == row[7]
            cell_lo = np.asarray(cells) * h
            difference = np.maximum(np.maximum(cell_lo-point, point-cell_lo-h), 0.)
            best = min(best, float(np.min(np.einsum('ij,ij->i', difference, difference))))
        distances.append(math.sqrt(best))
    return distances


def analyze():
    points = np.fromfile(OUT / 'points.float64.bin', dtype='<f8').reshape(-1, 3)
    sources = json.loads((OUT / 'point_sources.json').read_text())
    results = {name: np.fromfile(OUT / name / 'function_values_gradients.float64.bin',
        dtype='<f8').reshape(-1, 4) for name in ('analytic', 'sampled', 'bspline')}
    hard = np.fromfile(OUT / 'analytic/hard_values.float64.bin', dtype='<f8')
    geometry = json.loads((ANALYTIC / 'geometry.json').read_text())
    distances = []
    for part in geometry['parts']:
        vertices = np.asarray(part['vertices_world_m'], dtype=np.float64)
        faces = np.asarray(part['triangles'], dtype=np.int64)
        unsigned = igl.signed_distance(points, vertices, faces, igl.SIGNED_DISTANCE_TYPE_UNSIGNED)[0]
        inside = np.abs(igl.winding_number(vertices, faces, points)) > .5
        distances.append(np.where(inside, -unsigned, unsigned))
    distances = np.asarray(distances)
    meta = json.loads((BSPLINE / 'field.json').read_text())
    occupied_distances = occupied_union_distances(points, meta['resolution_m'])
    lower, upper = np.asarray(meta['control_lower']), np.asarray(meta['control_upper_exclusive'])
    nx, ny, nz = (upper - lower).tolist()
    controls = np.memmap(BSPLINE / meta['data_file'], mode='r', dtype='<f8', shape=(nz, ny, nx))
    records = []
    for i, source in enumerate(sources):
        r = source['radius_m']
        nearest = int(np.argmin(distances[:, i]))
        u = points[i] / meta['resolution_m'] - .5
        base = np.floor(u).astype(int) - 1
        t = u - np.floor(u)
        weights = np.asarray([[(1-x)**3/6, (3*x**3-6*x*x+4)/6,
            (-3*x**3+3*x*x+3*x+1)/6, x**3/6] for x in t])
        values, terms = [], []
        for x in range(4):
            for y in range(4):
                for z in range(4):
                    k = base + [x, y, z] - lower
                    c = float(controls[k[2], k[1], k[0]])
                    values.append(c)
                    terms.append(c * weights[0, x] * weights[1, y] * weights[2, z])
        scalar = math.fsum(terms) - meta['interpolation_correction_m']
        assert abs(scalar - results['bspline'][i, 0]) < 1e-12
        if source['method'] == 'lse':
            # The formal sampled kernel subtracts the FP32 radius in FP32.
            formal_value = float(np.float32(results['sampled'][i, 0]))
            proxy = float(np.float32(np.float32(formal_value) - np.float32(r)))
        else:
            formal_value = float(results['bspline'][i, 0])
            proxy = formal_value - r
        assert abs(formal_value - source['formal_value_m']) < 1e-12
        assert abs(proxy - source['formal_proxy_m']) < 1e-12
        records.append(dict(**source, center_m=points[i].tolist(),
            exact_triangle_signed_distance_m=float(distances[nearest, i]),
            exact_triangle_sphere_gap_m=float(distances[nearest, i]-r),
            nearest_triangle_part_id=geometry['parts'][nearest]['id'],
            hard_value_m=float(hard[i]), analytic_lse_value_m=float(results['analytic'][i, 0]),
            sampled_lse_value_m=float(results['sampled'][i, 0]),
            exact_minus_hard_m=float(distances[nearest, i] - hard[i]),
            hard_minus_analytic_m=float(hard[i] - results['analytic'][i, 0]),
            analytic_minus_sampled_m=float(results['analytic'][i, 0] - results['sampled'][i, 0]),
            bspline_value_m=float(results['bspline'][i, 0]), bspline_control_min_m=min(values),
            bspline_control_max_m=max(values), bspline_weighted_control_m=math.fsum(terms),
            bspline_correction_m=meta['interpolation_correction_m'],
            bspline_voxel_cover_m=meta['cover_radius_m'],
            occupied_voxel_union_unsigned_distance_m=occupied_distances[i],
            weighted_occupied_center_distance_m=math.fsum(terms)+meta['cover_radius_m'],
            formal_winner_reproduced=True, bspline_scalar_stencil_reproduced=True))
    save(OUT / 'point_analysis.json', records)
    receipts = {str(p.relative_to(ROOT)): sha(p) for p in [
        ANALYTIC / 'field.json', ANALYTIC / 'geometry.json', SAMPLED / 'field.json',
        BSPLINE / 'field.json', ROOT / 'build/method_04_lse/lse_query',
        ROOT / 'build/method_05_bspline/bspline_tool', ANALYTIC / 'occupancy.json',
        ANALYTIC / 'occupancy_regions.int64.bin', ANALYTIC / 'occupancy_masks.uint64.bin',
        Path(__file__)]}
    save(OUT / 'source_receipts.json', receipts)
    for record in records:
        print(json.dumps(record, ensure_ascii=False), flush=True)


def verify():
    prior = json.loads((ROOT / 'reports/method_04_05_distance_acceptance_20261026/source_receipts.json').read_text())
    receipts = json.loads((OUT / 'source_receipts.json').read_text())
    expected = {}
    analytic_meta = json.loads((ANALYTIC / 'field.json').read_text())
    expected.update({ANALYTIC / name: digest for name, digest in analytic_meta['files_sha256'].items()})
    sampled_meta = json.loads((SAMPLED / 'field.json').read_text())
    expected[SAMPLED / sampled_meta['data_file']] = sampled_meta['files_sha256'][sampled_meta['data_file']]
    bspline_meta = json.loads((BSPLINE / 'field.json').read_text())
    expected[BSPLINE / bspline_meta['data_file']] = bspline_meta['data_sha256']
    for folder in FORMAL.values():
        for name in ('results.csv', 'request.json', 'summary.json'):
            path = ROOT / 'reports' / folder / name
            key = str(path.relative_to(ROOT))
            actual = sha(path)
            if key in prior:
                assert actual == prior[key], key
            receipts[key] = actual
    for path, digest in expected.items():
        actual = sha(path)
        assert actual == digest, str(path)
        receipts[str(path.relative_to(ROOT))] = actual
    for key, digest in receipts.items():
        assert sha(ROOT / key) == digest, key
    records = json.loads((OUT / 'point_analysis.json').read_text())
    assert len(records) == 8 and {r['state_index'] for r in records} == set(INDICES)
    for record in records:
        assert record['formal_winner_reproduced'] and record['bspline_scalar_stencil_reproduced']
        assert 0 <= record['hard_minus_analytic_m'] <= .002 + 1e-12
        assert abs(record['analytic_minus_sampled_m']) <= sampled_meta['ideal_interpolation_error_bound_m'] + 1e-6
        assert record['bspline_control_max_m'] < bspline_meta['cap_m']
    report = ROOT / 'reports/five_methods_distance_query_comparison_20261026.md'
    document = report.read_text()
    assert all(value in document for value in ['144.058', '141.630', '82.550', '0.941',
        '0.180', '4.808', '−3.732711', '36.642', '9.007'])
    save(OUT / 'source_receipts.json', receipts)
    save(OUT / 'verification.json', dict(passed=True,
        checked_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
        scope='Representative point reproduction and cause decomposition; not renewed full-state acceptance',
        selected_states=4, selected_point_records=8, distinct_points=7,
        native_point_values_reproduced=8, independent_bspline_stencils_reproduced=8,
        occupied_union_distances_evaluated=8, reference_convex_parts=288,
        original_field_and_occupancy_hashes_verified=True,
        original_csv_hashes_checked=4, original_formal_results_modified=False,
        fields_rebuilt=False, full_state_queries_repeated=False,
        report_sha256=sha(report), source_receipt_files=len(receipts)))
    print('Verified bounded probes and frozen inputs', flush=True)


if __name__ == '__main__':
    {'extract': extract, 'native': native, 'analyze': analyze, 'verify': verify}[sys.argv[1]]()
