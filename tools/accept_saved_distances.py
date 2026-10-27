#!/usr/bin/env python3
"""Audit saved Method 04/05 distances against the same-sphere FCL reference."""
import argparse
from contextlib import ExitStack
import csv
from datetime import datetime
import gzip
import hashlib
import heapq
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BASELINE = 'method_01b_spheres_fcl_formal_8t_1r_20261023_204607'
METHODS = {
    '4': 'method_04_lse_sampled_formal_8t_1r_20261025_194646',
    '5': 'method_05_bspline_formal_8t_1r_20261026_103735',
}
ENV_BUDGET = .002
SELF_BUDGET = .000005
REFERENCE_ENV_MARGIN = .012
SELF_MARGIN = .001


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def new_stats():
    return dict(states=0, environment_max_abs_error_m=0., self_max_abs_error_m=0.,
                environment_sum_abs=0., environment_sum_squared=0.,
                signed_reference_minus_proxy_min_m=None, signed_reference_minus_proxy_max_m=None,
                environment_rows_over_budget=0, self_rows_over_budget=0)


def accumulate(stats, reference_env, proxy, reference_self, actual_self):
    error, self_error = abs(reference_env - proxy), abs(reference_self - actual_self)
    signed = reference_env - proxy
    stats['states'] += 1
    stats['environment_max_abs_error_m'] = max(stats['environment_max_abs_error_m'], error)
    stats['self_max_abs_error_m'] = max(stats['self_max_abs_error_m'], self_error)
    stats['environment_sum_abs'] += error
    stats['environment_sum_squared'] += error * error
    for suffix, operation in [('min', min), ('max', max)]:
        key = f'signed_reference_minus_proxy_{suffix}_m'
        stats[key] = signed if stats[key] is None else operation(stats[key], signed)
    stats['environment_rows_over_budget'] += error > ENV_BUDGET
    stats['self_rows_over_budget'] += self_error > SELF_BUDGET


def finalize(stats):
    count = stats['states']
    stats['environment_mean_abs_error_m'] = stats.pop('environment_sum_abs') / count if count else None
    stats['environment_rmse_m'] = math.sqrt(stats.pop('environment_sum_squared') / count) if count else None
    return stats


def binary_flag(row, key):
    value = row[key]
    if value not in ('0', '1'):
        raise ValueError(f'Invalid Boolean field: {key}={value}')
    return int(value)


def scan_saved(reference_csv, method_csvs, margins, output, count, regular_indices):
    """Stream aligned rows; never infer acceptance from labels or proxy bounds."""
    started = time.perf_counter()
    results = {key: dict(overall=new_stats(), strata={name: new_stats() for name in
        ['reference_penetrating', 'reference_nonpenetrating', 'reference_environment_within_2mm_of_12mm']},
        unknown=0, invalid_outputs=0, label_mismatches=0, reference_unsafe_proxy_safe=0,
        reference_safe_proxy_unsafe=0, common_margin_label_mismatches=0,
        common_margin_reference_unsafe_proxy_safe=0, common_margin_reference_safe_proxy_unsafe=0)
        for key in method_csvs}
    fixed_cases = {}
    heaps = {}
    first_categories = {}
    rows_seen = 0
    with ExitStack() as stack:
        readers = [csv.DictReader(stack.enter_context(reference_csv.open(newline='')))]
        readers += [csv.DictReader(stack.enter_context(path.open(newline=''))) for path in method_csvs.values()]
        writers = {}
        for key in method_csvs:
            folder = output / f'method_{key}'
            folder.mkdir()
            stream = stack.enter_context(gzip.open(folder / 'differences.csv.gz', 'wt', newline=''))
            writer = csv.writer(stream)
            writer.writerow(['state_index', 'reference_environment_m', 'proxy_environment_m',
                'environment_abs_error_m', 'reference_self_m', 'actual_self_m', 'self_abs_error_m',
                'reference_safe', 'proxy_safe_original_margin', 'proxy_safe_common_12mm_margin'])
            writers[key] = writer
        for index, rows in enumerate(zip_longest(*readers)):
            if any(row is None for row in rows) or index >= count:
                raise ValueError('CSV row count mismatch or trailing rows')
            reference, *actuals = rows
            if int(reference['state_index']) != index:
                raise ValueError('Reference state ordering changed')
            re, rs = float(reference['environment_distance_m']), float(reference['self_distance_m'])
            if not all(map(math.isfinite, [re, rs])):
                raise ValueError('Nonfinite reference distance')
            old = binary_flag(reference, 'safe')
            if old != int(re >= REFERENCE_ENV_MARGIN and rs >= SELF_MARGIN):
                raise ValueError('Reference label does not match its frozen thresholds')
            case = dict(state_index=index, reference_environment_m=re, reference_self_m=rs,
                        reference_safe=old, methods={})
            scores = []
            categories = []
            for key, row in zip(method_csvs, actuals):
                if int(row['state_index']) != index or int(row['baseline_state_index']) != index:
                    raise ValueError('Method state ordering changed')
                result = results[key]
                unknown = binary_flag(row, 'unknown')
                new = binary_flag(row, 'safe')
                invalid = not binary_flag(row, 'function_gradient_valid') or not binary_flag(row, 'self_witness_valid')
                numeric = [float(row[name]) for name in ['environment_proxy_m', 'self_distance_m',
                    'environment_barrier_m', 'function_value_m', 'sphere_radius_m',
                    'query_x_m', 'query_y_m', 'query_z_m', 'gradient_x', 'gradient_y', 'gradient_z']]
                if unknown or invalid or not all(map(math.isfinite, numeric)):
                    result['unknown'] += unknown
                    result['invalid_outputs'] += bool(invalid or not all(map(math.isfinite, numeric)))
                    if new:
                        raise ValueError('Unknown/invalid output labelled safe')
                    continue
                proxy, actual_self, barrier = numeric[:3]
                if abs(barrier - (proxy - margins[key])) > 1e-12:
                    raise ValueError('Barrier does not match the frozen method margin')
                if new != int(proxy >= margins[key] and actual_self >= SELF_MARGIN):
                    raise ValueError('Method label does not match its frozen thresholds')
                common = int(proxy >= REFERENCE_ENV_MARGIN and actual_self >= SELF_MARGIN)
                accumulate(result['overall'], re, proxy, rs, actual_self)
                sign = 'reference_penetrating' if re < 0 else 'reference_nonpenetrating'
                accumulate(result['strata'][sign], re, proxy, rs, actual_self)
                if abs(re - REFERENCE_ENV_MARGIN) <= ENV_BUDGET:
                    accumulate(result['strata']['reference_environment_within_2mm_of_12mm'], re, proxy, rs, actual_self)
                error, self_error = abs(re - proxy), abs(rs - actual_self)
                case['methods'][key] = dict(proxy_environment_m=proxy, actual_self_m=actual_self,
                    environment_abs_error_m=error, self_abs_error_m=self_error,
                    safe_original_margin=new, safe_common_12mm_margin=common,
                    winning_sphere_id=int(row['winning_sphere_id']))
                for is_common, label in [(False, new), (True, common)]:
                    prefix = 'common_margin_' if is_common else ''
                    if label != old:
                        result[prefix + 'label_mismatches'] += 1
                        direction = 'reference_unsafe_proxy_safe' if label else 'reference_safe_proxy_unsafe'
                        result[prefix + direction] += 1
                        categories.append((key, prefix + direction))
                if error > ENV_BUDGET or self_error > SELF_BUDGET or new != old or common != old:
                    writers[key].writerow([index, re, proxy, error, rs, actual_self, self_error, old, new, common])
                scores.extend([((key, sign), error, 16), ((key, 'self'), self_error, 8)])
            if index in regular_indices:
                fixed_cases[index] = case
            for category in categories:
                selected = first_categories.setdefault(category, [])
                if len(selected) < 8:
                    selected.append(index)
                    fixed_cases[index] = case
            for key, score, limit in scores:
                heap = heaps.setdefault(key, [])
                item = (score, -index, case)
                if len(heap) < limit:
                    heapq.heappush(heap, item)
                elif item[:2] > heap[0][:2]:
                    heapq.heapreplace(heap, item)
            rows_seen += 1
            if rows_seen % 200000 == 0:
                print(f'Compared {rows_seen:,}/{count:,} states', flush=True)
        if rows_seen != count:
            raise ValueError('Incomplete CSV traversal')
    for heap in heaps.values():
        for _, _, case in heap:
            fixed_cases[case['state_index']] = case
    for key, result in results.items():
        result['overall'] = finalize(result['overall'])
        result['strata'] = {name: finalize(stats) for name, stats in result['strata'].items()}
        result.update(compared_states=count, environment_error_budget_m=ENV_BUDGET,
            self_error_budget_m=SELF_BUDGET, method_environment_margin_m=margins[key],
            reference_environment_margin_m=REFERENCE_ENV_MARGIN, self_margin_m=SELF_MARGIN,
            common_margin_reclassification_only=True, thresholds_relaxed=False,
            distance_error_acceptance_passed=(result['overall']['states'] == count and
                result['unknown'] == 0 and result['invalid_outputs'] == 0 and
                result['overall']['environment_rows_over_budget'] == 0 and result['overall']['self_rows_over_budget'] == 0),
            safety_label_equivalence_passed=(result['label_mismatches'] == 0 and
                result['unknown'] == 0 and result['invalid_outputs'] == 0))
        save(output / f'method_{key}' / 'comparison_to_method01b.json', result)
    selected = [fixed_cases[index] for index in sorted(fixed_cases)]
    save(output / 'selected_cases.json', selected)
    return results, selected, time.perf_counter() - started


def preflight(root, output):
    receipts = {}
    def load(path):
        receipts[str(path.relative_to(root))] = sha(path)
        return json.loads(path.read_text())
    def require(path, expected):
        actual = sha(path)
        if actual != expected:
            raise ValueError('Source hash changed: ' + str(path))
        receipts[str(path.relative_to(root)) if path.is_relative_to(root) else str(path)] = actual
    base_dir = root / 'reports' / BASELINE
    base = load(base_dir / 'summary.json')
    request = load(base_dir / 'request.json')
    if not base['complete'] or base['states'] != 963979 or base['implementation_id'] != 'method_01b_spheres_fcl':
        raise ValueError('Incomplete or wrong FCL reference')
    count = base['states']
    require(base_dir / 'results.csv', base['results_csv_sha256'])
    require(Path(request['states_binary']), base['provenance']['states_binary_sha256'])
    require(Path(base['provenance']['sphere_urdf']), base['provenance']['sphere_urdf_sha256'])
    scene = root / 'assets/scenes/fanuc_01_local/scene.json'
    require(scene, base['provenance']['scene_manifest_sha256'])
    for name, record in load(scene.parent / 'checksums.json')['files'].items():
        require(scene.parent / name, record['sha256'])
    cfg = load(root / 'config/method_01_mora_spheres.json')
    sdk, deps = Path(cfg['sdk_prefix']), Path(cfg['dependency_prefix'])
    for path, name in [(sdk / 'lib/libMORA.so', 'sdk_binary_sha256'),
        (sdk / 'local/lib/libmicroi_ruckig.so', 'sdk_mir_binary_sha256'),
        (deps / 'lib/libfcl.so.0.7.0', 'fcl_binary_sha256')]:
        require(path, base['provenance'][name])
    require(root / 'build/method_01_mora/mora_query', base['native_executable_sha256'])
    method_csvs, margins = {}, {}
    for key, name in METHODS.items():
        folder = root / 'reports' / name
        summary, query = load(folder / 'summary.json'), load(folder / 'request.json')
        if summary['states'] != count or not summary['query_complete'] or not summary['query_outputs_valid']:
            raise ValueError('Incomplete method query')
        require(folder / 'results.csv', summary.get('results_csv_sha256', summary.get('output_sha256')))
        require(Path(query['states_binary']), base['provenance']['states_binary_sha256'])
        if summary['baseline_request_sha256'] != sha(base_dir / 'request.json'):
            raise ValueError('Method uses a different baseline request')
        field_path = Path(summary['field_directory']) / 'field.json'
        require(field_path, summary['field_metadata_sha256'])
        field = load(field_path)
        expected = field['files_sha256'][field['data_file']] if key == '4' else field['data_sha256']
        require(field_path.parent / field['data_file'], expected)
        if query['self_margin_m'] != SELF_MARGIN or query['environment_margin_m'] != (.010 if key == '4' else .012):
            raise ValueError('Unexpected method thresholds')
        method_csvs[key], margins[key] = folder / 'results.csv', query['environment_margin_m']
    save(output / 'source_receipts.json', receipts)
    return base_dir, request, method_csvs, margins, count, sdk, deps


def recheck_fcl(root, output, baseline_request, selected, sdk, deps):
    """Requery selected states with the frozen FCL binary, plus eight exhaustive checks."""
    directory = output / 'fcl_recheck'
    directory.mkdir()
    states = directory / 'states.float64.bin'
    with Path(baseline_request['states_binary']).open('rb') as source, states.open('wb') as target:
        for case in selected:
            source.seek(case['state_index'] * 48)
            raw = source.read(48)
            if len(raw) != 48:
                raise ValueError('Truncated source state')
            target.write(raw)
    request = dict(baseline_request, output_directory=str(directory), log_directory=str(directory / 'mora_logs'),
        states_binary=str(states), state_count=len(selected), batch_size=4, repeats=1, validate=True,
        profile_stages=False, audit_indices=sorted({round(i * (len(selected) - 1) / 7) for i in range(8)}),
        reference_indices=[])
    save(directory / 'request.json', request)
    save(directory / 'global_state_indices.json', [case['state_index'] for case in selected])
    sys.path.insert(0, str(root / 'methods/method_04_lse'))
    from supervise import run
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        LD_LIBRARY_PATH=':'.join(map(str, [sdk / 'local/lib', sdk / 'lib', deps / 'lib'])))
    process = run([str(root / 'build/method_01_mora/mora_query'), str(directory / 'request.json')],
        env=env, log=directory / 'query.log', memory_bytes=3 * 2**30, wall_seconds=600)
    native = json.loads((directory / 'summary.json').read_text())
    maximum_env = maximum_self = 0.
    rows = list(csv.DictReader((directory / 'results.csv').open(newline='')))
    if len(rows) != len(selected) or not native['complete'] or not native['validation']['passed']:
        raise ValueError('Incomplete FCL recheck')
    for index, (case, row) in enumerate(zip(selected, rows)):
        if int(row['state_index']) != index:
            raise ValueError('Recheck ordering changed')
        maximum_env = max(maximum_env, abs(float(row['environment_distance_m']) - case['reference_environment_m']))
        maximum_self = max(maximum_self, abs(float(row['self_distance_m']) - case['reference_self_m']))
        if int(row['safe']) != case['reference_safe']:
            raise ValueError('FCL recheck label differs from frozen result')
    receipt = dict(passed=maximum_env <= 1e-6 and maximum_self <= 1e-6, states_checked=len(selected),
        exhaustive_states_checked=len(native['validation']['exhaustive_fcl_distances']),
        reference_environment_max_difference_m=maximum_env, reference_self_max_difference_m=maximum_self,
        reference_repeatability_tolerance_m=1e-6, process=process,
        scope='Fresh same-sphere FCL queries at regular, largest-error and label-difference states; eight exhaustive FCL/analytic sphere checks. No field rebuilt and no formal timing replaced.')
    save(directory / 'verification.json', receipt)
    if not receipt['passed']:
        raise ValueError('Saved FCL distances did not reproduce')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        save(output / 'policy.json', dict(environment_abs_error_budget_m=ENV_BUDGET, self_abs_error_budget_m=SELF_BUDGET,
            budget_basis='Same 2mm environment / 5um self numerical criterion as Methods 02/03; no proxy-specific relaxation',
            scope='All 963979 saved same-sphere state results versus saved Method 01B FCL; not continuous geometry or original convex model acceptance',
            original_margins_preserved=True, common_margin_labels='Diagnostic reclassification at 12/1mm only'))
        print('Checking frozen inputs, output CSV hashes, field files and FCL runtime', flush=True)
        base_dir, request, csvs, margins, count, sdk, deps = preflight(ROOT, output)
        regular = {g['offset'] + round(i * (g['count'] - 1) / 15) for g in request['source_groups'] for i in range(16)}
        result, selected, elapsed = scan_saved(base_dir / 'results.csv', csvs, margins, output, count, regular)
        print(f'Full comparison complete; rechecking {len(selected)} selected FCL states', flush=True)
        recheck = recheck_fcl(ROOT, output, request, selected, sdk, deps)
        for name, expected in json.loads((output / 'source_receipts.json').read_text()).items():
            path = Path(name)
            if sha(path if path.is_absolute() else ROOT / path) != expected:
                raise ValueError('Source changed during acceptance: ' + name)
        summary = dict(execution_complete=True, checked_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
            methods=result, full_csv_comparison_seconds=elapsed, fcl_recheck=recheck,
            total_supplement_seconds=time.perf_counter() - started, original_formal_results_modified=False,
            source_hashes_verified_before_and_after=True, tool_sha256=sha(Path(__file__)),
            geometry_fields_rebuilt=False, full_state_queries_repeated=False)
        save(output / 'summary.json', summary)
        print(json.dumps({key: dict(passed=r['distance_error_acceptance_passed'], **r['overall'],
            label_mismatches=r['label_mismatches'], common_margin_label_mismatches=r['common_margin_label_mismatches'])
            for key, r in result.items()}, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        save(output / 'failure.json', dict(execution_complete=False, error=str(error), elapsed_seconds=time.perf_counter() - started))
        raise


if __name__ == '__main__':
    main()
