import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('distance_acceptance', ROOT / 'tools/accept_saved_distances.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class SavedDistanceAcceptanceTests(unittest.TestCase):
    def run_case(self, reference, proxies, margin=.010, change=None, declared_count=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, actual = root / 'reference.csv', root / 'actual.csv'
            refs, rows = [], []
            for index, (ref, proxy) in enumerate(zip(reference, proxies)):
                refs.append(dict(state_index=index, safe=int(ref >= .012), environment_distance_m=ref, self_distance_m=.01))
                rows.append(dict(state_index=index, baseline_state_index=index, safe=int(proxy >= margin), unknown=0,
                    environment_proxy_m=proxy, environment_barrier_m=proxy-margin, self_distance_m=.01,
                    function_gradient_valid=1, self_witness_valid=1, function_value_m=proxy+.01, sphere_radius_m=.01,
                    query_x_m=0, query_y_m=0, query_z_m=0, gradient_x=1, gradient_y=0, gradient_z=0, winning_sphere_id=7))
            if change:
                change(rows)
            for path, values in [(source, refs), (actual, rows)]:
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=values[0])
                    writer.writeheader()
                    writer.writerows(values)
            result, selected, _ = audit.scan_saved(source, {'4': actual}, {'4': margin}, root,
                len(refs) if declared_count is None else declared_count, {0})
            return result['4'], selected

    def test_margin_difference_is_separate_from_distance_acceptance(self):
        result, _ = self.run_case([.011], [.0115])
        self.assertTrue(result['distance_error_acceptance_passed'])
        self.assertEqual(result['reference_unsafe_proxy_safe'], 1)
        self.assertEqual(result['common_margin_label_mismatches'], 0)

    def test_two_mm_budget_is_not_replaced_by_proxy_theory_bound(self):
        result, _ = self.run_case([.020], [.014])
        self.assertFalse(result['distance_error_acceptance_passed'])
        self.assertEqual(result['overall']['environment_rows_over_budget'], 1)
        self.assertEqual(result['label_mismatches'], 0)

    def test_budget_endpoint_is_inclusive(self):
        result, _ = self.run_case([.004], [.002])
        self.assertTrue(result['distance_error_acceptance_passed'])
        self.assertEqual(result['overall']['environment_rows_over_budget'], 0)

    def test_small_distance_error_can_still_change_common_margin_label(self):
        result, _ = self.run_case([.0121], [.0119], margin=.012)
        self.assertTrue(result['distance_error_acceptance_passed'])
        self.assertEqual(result['common_margin_reference_safe_proxy_unsafe'], 1)

    def test_self_error_can_fail_with_identical_environment(self):
        result, _ = self.run_case([.020], [.020], change=lambda rows: rows[0].update(self_distance_m=.01001))
        self.assertFalse(result['distance_error_acceptance_passed'])
        self.assertEqual(result['overall']['self_rows_over_budget'], 1)

    def test_penetration_stratum_is_not_mixed_with_separated_distance(self):
        result, selected = self.run_case([-.010, .020], [-.004, .019])
        self.assertEqual(result['strata']['reference_penetrating']['environment_rows_over_budget'], 1)
        self.assertEqual(result['strata']['reference_nonpenetrating']['environment_rows_over_budget'], 0)
        self.assertEqual(len(selected), 2)

    def test_bad_state_order_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'ordering'):
            self.run_case([.020], [.020], change=lambda rows: rows[0].update(baseline_state_index=1))

    def test_incomplete_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            self.run_case([.020], [.020], declared_count=2)

    def test_trailing_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            self.run_case([.020, .020], [.020, .020], declared_count=1)

    def test_incorrect_original_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'label'):
            self.run_case([.020], [.020], change=lambda rows: rows[0].update(safe=0))

    def test_invalid_output_does_not_receive_distance_pass(self):
        result, _ = self.run_case([.005], [.005], change=lambda rows: rows[0].update(unknown=1))
        self.assertFalse(result['distance_error_acceptance_passed'])
        self.assertEqual(result['unknown'], 1)
        self.assertFalse(result['safety_label_equivalence_passed'])

    def test_nonfinite_output_cannot_silently_pass(self):
        result, _ = self.run_case([.005], [.005], change=lambda rows: rows[0].update(environment_proxy_m=float('nan')))
        self.assertFalse(result['distance_error_acceptance_passed'])
        self.assertEqual(result['invalid_outputs'], 1)


if __name__ == '__main__':
    unittest.main()
