"""Full signed-B-spline acceptance using the unchanged FCL numerical budgets."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import accept_saved_distances as audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, default=audit.ROOT/'reports/method_05_bspline_signed_formal_20261027')
    parser.add_argument('--output', type=Path, default=audit.ROOT/'reports/method_05_bspline_signed_acceptance_20261027')
    args = parser.parse_args()
    report, output = args.report.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        summary = json.loads((report/'summary.json').read_text())
        if summary['implementation_id'] != 'method_05_bspline_signed' or summary['field_kind'] != 'static_signed_distance_bspline':
            raise ValueError('Require the signed variant formal result')
        executable = audit.ROOT/'build/method_05_bspline_signed/bspline_states'
        if audit.sha(executable) != summary['native_executable_sha256']:
            raise ValueError('Signed query binary changed')
        audit.METHODS = {'5': str(report.relative_to(audit.ROOT/'reports'))}
        audit.save(output/'policy.json', dict(environment_abs_error_budget_m=.002, self_abs_error_budget_m=.000005,
            reference='Unchanged saved same-sphere Method 01B FCL', method='Signed-distance B-spline',
            states=963979, environment_margin_m=.012, self_margin_m=.001,
            thresholds_relaxed=False, original_formal_results_modified=False))
        base, request, csvs, margins, count, sdk, deps = audit.preflight(audit.ROOT, output)
        regular = {g['offset']+round(i*(g['count']-1)/15) for g in request['source_groups'] for i in range(16)}
        results, selected, seconds = audit.scan_saved(base/'results.csv', csvs, margins, output, count, regular)
        print(f'Signed comparison complete; rechecking {len(selected)} FCL states', flush=True)
        recheck = audit.recheck_fcl(audit.ROOT, output, request, selected, sdk, deps)
        for name, expected in json.loads((output/'source_receipts.json').read_text()).items():
            path = Path(name)
            if audit.sha(path if path.is_absolute() else audit.ROOT/path) != expected:
                raise ValueError('Input changed during acceptance: '+name)
        result = results['5']
        audit.save(output/'summary.json', dict(execution_complete=True,
            checked_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(), method=result,
            selected_report=str(report.relative_to(audit.ROOT)), full_csv_comparison_seconds=seconds,
            fcl_recheck=recheck, total_acceptance_seconds=time.perf_counter()-started,
            tool_sha256=audit.sha(Path(__file__)), comparison_tool_sha256=audit.sha(Path(audit.__file__)),
            source_hashes_verified_before_and_after=True, budgets_relaxed=False,
            original_formal_results_modified=False, complete_state_queries_repeated_for_acceptance=False))
        audit.save(output/'verification.json', dict(passed=True, scope='Acceptance execution integrity, not the numerical pass/fail outcome',
            states_checked=count, distance_error_acceptance_passed=result['distance_error_acceptance_passed'],
            fcl_reference_reproduced=recheck['passed'], fields_modified=False, thresholds_relaxed=False,
            source_hashes_verified_before_and_after=True))
        print(json.dumps(dict(passed=result['distance_error_acceptance_passed'], **result['overall'],
            label_mismatches=result['label_mismatches'], false_safe_vs_fcl=result['reference_unsafe_proxy_safe']), indent=2), flush=True)
    except BaseException as error:
        audit.save(output/'failure.json', dict(error=str(error), elapsed_seconds=time.perf_counter()-started))
        raise


if __name__ == '__main__':
    main()
