"""Verify bounded Method 04 analysis and preserve every selected performance value."""
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np

from analyze import ROOT, HERE, FIELD, SAMPLED, FORMAL, OLD_AUDIT, sha, save


def load(path):
    return json.loads(path.read_text())


metrics=load(HERE/'summary.json')
conclusions=load(HERE/'conclusions.json')
records=load(HERE/'point_analysis.json')
assert len(records)==143 and sum(r['uniform_state'] for r in records)==64
assert all(r['formal_value_reproduced'] for r in records)
assert metrics['exterior']['points']==119
outside=[r for r in records if r['triangle_signed_distance_m']>1e-8 and r['occupied_euclidean_unsigned_m']>1e-8]
for r in records:
    assert -.000000000001<=r['hard_minus_lse_m']<=.002+1e-12
    assert abs(r['lse_minus_sampled_m'])<.001733
    assert -.00025-1e-12<=r['distance_softmin_minus_triangle_m']<=1e-12
for r in outside:
    d2,di=r['occupied_euclidean_unsigned_m'],r['occupied_infinity_unsigned_m']
    assert di<=d2+1e-12 and d2<=np.sqrt(3)*di+1e-12
    assert abs(r['hard_m']-di)<1e-12
assert conclusions['global_hard_equals_infinity_distance_proved'] is False
assert conclusions['minimum_possible_max_error_after_constant_shift_m']>.035
for example in conclusions['box_corner']:
    assert example['euclidean_minus_lse_m']>.014
analytic=np.fromfile(HERE/'analytic/function_values_gradients.float64.bin',dtype='<f8').reshape(-1,4)
assert np.max(np.linalg.norm(analytic[:,1:],axis=1))<=1+1e-9

# Match original independent seals, not only the analysis's own freshly read hashes.
formal=load(FORMAL/'summary.json')
sampled=load(SAMPLED/'field.json');analytic_meta=load(FIELD/'field.json')
expected={FORMAL/'results.csv':formal.get('results_csv_sha256',formal.get('output_sha256')),
    SAMPLED/'field.json':formal['field_metadata_sha256'],
    FIELD/'field.json':sampled['source_field_metadata_sha256'],
    SAMPLED/sampled['data_file']:sampled['files_sha256'][sampled['data_file']]}
expected.update({FIELD/name:digest for name,digest in analytic_meta['files_sha256'].items()})
previous_probe=load(ROOT/'reports/method_04_05_error_causes_20261027/source_receipts.json')
binary=ROOT/'build/method_04_lse/lse_query'
expected[binary]=previous_probe['build/method_04_lse/lse_query']
receipts={}
for path,digest in expected.items():
    assert digest and sha(path)==digest,str(path)
    receipts[str(path.relative_to(ROOT))]=digest
for path in [HERE/'analyze.py',Path(__file__),HERE/'point_sources.json',HERE/'point_analysis.json',
        HERE/'summary.json',HERE/'conclusions.json',OLD_AUDIT/'selected_cases.json',
        HERE/'points.float64.bin',HERE/'points.float32.bin',
        HERE/'analytic/function_values_gradients.float64.bin',HERE/'analytic/hard_values.float64.bin',
        HERE/'sampled/function_values_gradients.float64.bin']:
    receipts[str(path.relative_to(ROOT))]=sha(path)
save(HERE/'source_receipts.json',receipts)

report=ROOT/'reports/five_methods_distance_query_comparison_20261026.md'
previous=(HERE/'previous_comparison.md').read_text();document=report.read_text()
table_blocks=lambda text:re.findall(r'(?:^\|[^\n]*\n)+',text,re.M)
assert table_blocks(previous)==table_blocks(document) and len(table_blocks(document))==9
assert sha(HERE/'previous_comparison.md')==load(HERE/'previous_comparison_verification.json')['report_sha256']
assert not re.search(r'\]\([^)]*\)',document)
for value in ['119','143','0.248～1.137','0.606','35.382','59.080']:
    assert value in document,value
for block in table_blocks((HERE/'README.md').read_text()):
    rows=block.strip().splitlines()
    assert all(len(row.split('|'))==len(rows[0].split('|')) for row in rows)
own=dict(passed=True,checked_at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),
    scope='Finite-point metric decomposition; not a new field or state acceptance',
    native_points_reproduced=143,uniform_states=64,occupied_exterior_points=119,
    max_abs_hard_minus_occupied_infinity_m=metrics['exterior']['max_abs_hard_minus_occupancy_infinity_m'],
    global_hard_equals_signed_infinity_proved=False,original_source_hashes_matched=True,
    smoothing_and_sampling_bounds_satisfied_at_probes=True,report_numeric_tables_unchanged=9,
    original_field_or_formal_results_modified=False,new_variant_built=False,
    alternative_distance_softmin_only_evaluated_at_points=True,
    report_sha256=sha(report),source_receipt_files=len(receipts))
save(HERE/'verification.json',own)

attachment=ROOT/'reports/distance_query_comparison_20261026'
current_metrics=load(attachment/'metrics.json')
current_metrics['methods']['4']['error_cause_analysis']=dict(report=str(HERE.relative_to(ROOT)),
    native_points=143,exterior_points=119,
    observed_exterior_metric='Matches occupied-set infinity distance at sampled exterior points',
    max_hard_infinity_difference_m=metrics['exterior']['max_abs_hard_minus_occupancy_infinity_m'],
    original_field_changed=False,global_metric_identity_proved=False)
save(attachment/'metrics.json',current_metrics)
current_receipts=load(attachment/'source_receipts.json')
for name,digest in current_receipts['sha256'].items():
    assert sha(ROOT/name)==digest,name
for path in [HERE/'summary.json',HERE/'conclusions.json',HERE/'point_analysis.json',HERE/'verification.json',
        HERE/'source_receipts.json',HERE/'analyze.py',Path(__file__)]:
    current_receipts['sha256'][str(path.relative_to(ROOT))]=sha(path)
current_receipts['checked_at']=own['checked_at']
save(attachment/'source_receipts.json',current_receipts)
current_verification=load(attachment/'verification.json')
current_verification.update(checked_at=own['checked_at'],report_sha256=sha(report),
    source_receipt_files=len(current_receipts['sha256']),
    method_04_error_analysis=str((HERE/'verification.json').relative_to(ROOT)),
    method_04_native_points_reproduced=143,method_04_exterior_metric_checks=119,
    report_tables_unchanged_since_signed_method_05_rerun=True)
save(attachment/'verification.json',current_verification)
print(json.dumps(own,ensure_ascii=False,indent=2))
