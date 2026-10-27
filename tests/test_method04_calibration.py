import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'methods/method_04_lse'))
from calibration import fit_parameters


def candidate(beta,train,held_out):
    rows=[{'split':split,'fcl_clearance_m':value,'unshifted_lse_clearance_m':0.}
          for split,values in [('train',train),('held_out',held_out)] for value in values]
    return {'beta_per_m':beta,'scalar_error_bound_m':.006/beta,'cases':rows}


class ParameterCalibrationTest(unittest.TestCase):
    def test_selects_feasible_training_fit_and_checks_holdout(self):
        result=fit_parameters([candidate(1,[.001,.009],[.002,.007]),
                               candidate(2,[.003,.006],[.0025,.0055])],0,.006,2e-7)
        self.assertTrue(result['passed'])
        self.assertEqual(result['selected']['beta_per_m'],2)
        self.assertAlmostEqual(result['selected']['field_value_offset_m'],.0015)
        self.assertFalse(result['global_error_bound_proved'])

    def test_holdout_does_not_choose_a_different_beta(self):
        result=fit_parameters([candidate(1,[.003,.006],[.020]),
                               candidate(2,[.003,.006],[.004])],0,.006,2e-7)
        self.assertEqual(result['selected']['beta_per_m'],1)
        self.assertFalse(result['passed'])

    def test_constant_offset_cannot_fit_an_excessive_error_span(self):
        result=fit_parameters([candidate(1,[.001,.020],[.003])],0,.006,2e-7)
        self.assertFalse(result['passed'])
        self.assertFalse(result['selected']['training_feasible'])
        lo,hi=result['selected']['training_offset_interval_m']
        self.assertGreater(lo,hi)


if __name__=='__main__':unittest.main()
