"""Check published rerun artifacts and the selected report, keeping numerical failure explicit."""
from datetime import datetime
import csv
import gzip
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

from update_comparison import ROOT, HERE, REPORT, ATTACH, load, save, sha

formal = ROOT/'reports/method_05_bspline_signed_formal_20261027'
acceptance = ROOT/'reports/method_05_bspline_signed_acceptance_20261027'
preparation = ROOT/'reports/method_05_bspline_signed_preparation_20261027'
f, a, p = [load(folder/'summary.json') for folder in (formal,acceptance,preparation)]
r, overall = a['method'], a['method']['overall']
metrics = load(ATTACH/'metrics.json')
assert metrics['methods']['5']['selected_report'] == str(formal.relative_to(ROOT))
assert metrics['methods']['5']['supplemental_distance_acceptance'] == r
assert metrics['methods']['5']['query_wall_seconds'] == f['query_wall_seconds']
assert metrics['historical_method_05_unsigned'] == load(HERE/'previous_metrics.json')['methods']['5']
assert not r['distance_error_acceptance_passed'] and overall['environment_rows_over_budget'] == 7
assert r['label_mismatches'] == 60 and r['reference_unsafe_proxy_safe'] == 51
assert f['states'] == f['output_rows_validated'] == overall['states'] == 963979
assert f['query_outputs_valid'] and f['unknown'] == f['truncated'] == f['outside'] == 0
assert a['fcl_recheck']['states_checked'] == 120 and a['fcl_recheck']['exhaustive_states_checked'] == 8
assert a['fcl_recheck']['reference_environment_max_difference_m'] == 0
assert a['fcl_recheck']['reference_self_max_difference_m'] == 0
assert load(HERE/'software_checks.json')['passed'] and len(load(HERE/'software_checks.json')['cases']) == 82
smoke = load(ROOT/'reports/method_05_bspline_signed_smoke_20261027/comparison_to_exhaustive.json')
assert smoke['passed'] and smoke['full_results_csv_bitwise_equal'] and smoke['states'] == 4096
diagnostics = load(acceptance/'remaining_state_diagnostics.json')
assert diagnostics['same_indices_as_methods_02_03'] and diagnostics['max_same_point_bspline_triangle_error_m'] < .000045

receipts = load(HERE/'previous_source_receipts.json')
for name, expected in receipts['sha256'].items():
    assert sha(ROOT/name) == expected, name
historical = load(HERE/'previous_metrics.json')['methods']['5']
old_formal = ROOT/historical['selected_report']
old_summary = load(old_formal/'summary.json')
assert sha(old_formal/'results.csv') == old_summary['results_csv_sha256']
old_field = Path(old_summary['field_directory'])/'field.json'
old_meta = load(old_field)
assert sha(old_field) == old_summary['field_metadata_sha256']
assert sha(old_field.parent/old_meta['data_file']) == old_meta['data_sha256']
for name, expected in f['implementation_source_sha256'].items():
    assert sha(ROOT/name) == expected, name
field = Path(f['field_directory'])/'field.json'
meta = load(field)
assert sha(field) == f['field_metadata_sha256'] == p['field_metadata_sha256']
assert sha(field.parent/meta['data_file']) == meta['data_sha256']
assert meta['cover_radius_m'] == meta['interpolation_correction_m'] == 0
assert meta['negative_distance_truncated'] is False and meta['source_distance_fields_reused'] is False

document, previous = REPORT.read_text(), (HERE/'previous_comparison.md').read_text()
tables = lambda text: [[list(map(str.strip,line.strip('|').split('|'))) for line in match.strip().splitlines()]
    for match in re.findall(r'(?:^\|[^\n]*\n)+',text,re.M)]
current_tables, previous_tables = tables(document), tables(previous)
assert len(current_tables) == len(previous_tables) == 9
for new, old in zip(current_tables,previous_tables):
    assert len(new) == len(old) and new[0] == old[0]
    assert all(len(row) == len(new[0]) for row in new)
    for actual, before in zip(new[2:],old[2:]):
        if before[0].startswith('法5'):
            continue
        if new[0][0].startswith('相对法1B保存结果') or new[0][0] == '按FCL环境距离分层':
            assert actual[:-1] == before[:-1]
        else:
            assert actual == before
assert current_tables[0][-1][1:4] == [f"{f['query_wall_seconds']:,.3f}",
    f"{f['query_wall_seconds']/963979*1e6:.3f}",f"{f['peak_process_rss_bytes']/2**30:.3f}"]
expected = ['963,979',f"{overall['environment_max_abs_error_m']*1000:.6f}",
    f"{overall['environment_mean_abs_error_m']*1000:.6f}",f"{overall['environment_rmse_m']*1000:.6f}",
    '7',f"{overall['self_max_abs_error_m']*1e6:.6f}",'51','9','60','60']
assert [row[-1] for row in current_tables[7][2:]] == expected
assert not re.search(r'\]\([^)]*\)',document)
links = 0
docs = [ROOT/'README.md',ROOT/'config/README.md',ROOT/'methods/method_05_bspline/README.md',REPORT,
    *[folder/'README.md' for folder in (HERE,formal,preparation,acceptance)]]
for path in docs:
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if re.match(r'[a-zA-Z]+:',target) or target.startswith('#'):
            continue
        assert (path.parent/target.split('#')[0]).exists(), (str(path),target)
        links += 1
with gzip.open(acceptance/'method_5/differences.csv.gz','rt') as stream:
    difference_rows = len(list(csv.DictReader(stream)))

files = [formal/'summary.json',formal/'request.json',formal/'results.csv',acceptance/'summary.json',
    acceptance/'verification.json',acceptance/'remaining_state_diagnostics.json',preparation/'summary.json',
    field,field.parent/meta['data_file'],ROOT/'config/method_05_bspline_signed.json',
    ROOT/'config/method_05_bspline_signed_field.json',ROOT/'build/method_05_bspline_signed/bspline_states',
    ROOT/'build/method_05_bspline_signed/bspline_tool',HERE/'summary.json',HERE/'software_checks.json']
receipts['checked_at'] = datetime.now(ZoneInfo('Asia/Singapore')).isoformat()
for path in files:
    receipts['sha256'][str(path.relative_to(ROOT))] = sha(path)
save(ATTACH/'source_receipts.json',receipts)
verification = dict(passed=True,scope='Artifact, source and report integrity; numerical acceptance outcome is separate',
    checked_at=receipts['checked_at'],report=str(REPORT.relative_to(ROOT)),report_sha256=sha(REPORT),
    markdown_tables_checked=9,table_columns_valid=True,unchanged_method_01_through_04_table_values=True,
    numeric_table_cells_checked=load(HERE/'previous_verification.json')['numeric_table_cells_checked'],
    document_citations=0,local_document_links_checked=links,source_receipt_files=len(receipts['sha256']),
    old_method_05_controls_and_formal_csv_unchanged=True,new_signed_field_complete=True,
    field_controls=202464000,formal_states=963979,native_checks=82,python_method_05_tests=18,
    python_acceptance_tests=12,smoke_exhaustive_csv_bitwise_equal=True,
    distance_error_acceptance_passed=False,environment_rows_over_budget=7,label_mismatches=60,
    fcl_reference_states=120,exhaustive_fcl_states=8,same_seven_indices_as_methods_02_03=True,
    same_point_triangle_max_difference_m=diagnostics['max_same_point_bspline_triangle_error_m'],
    difference_rows_saved=difference_rows,thresholds_relaxed=False,method_01_through_04_outputs_modified=False)
assert sha(REPORT) == load(HERE/'summary.json')['report_sha256']
save(HERE/'verification.json',verification)
save(ATTACH/'verification.json',verification)
print(json.dumps(verification,ensure_ascii=False,indent=2))
