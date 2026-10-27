import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods/method_04_lse'))
from occupancy import save,sha
from theory_policy import apply_theory_policy,publish_theory_field,finalize_without_error_validation
import runner


def metadata():
    return {'complete':True,'strict_sign_certified':True,'field_cache_key':'test',
        'scalar_error_bound_m':.006,'lse_error_m':.006,'field_value_offset_m':0.,
        'resolution_m':.002,'whole_scene_geometry':True,'source_part_ids':['test'],
        'files_sha256':{},'parameter_calibration_passed':False,
        'parameter_calibration':{'passed':False}}


class TheoryPolicyTest(unittest.TestCase):
    def test_policy_preserves_source_and_does_not_claim_error_acceptance(self):
        original=metadata();before=deepcopy(original)
        result=apply_theory_policy(original,{'lse_error_m':.006})
        self.assertEqual(original,before)
        self.assertIsNone(result['distance_error_acceptance_passed'])
        self.assertIsNone(result['parameter_calibration_passed'])
        self.assertFalse(result['distance_error_validation_pending'])
        self.assertNotIn('parameter_calibration',result)
        with self.assertRaisesRegex(ValueError,'unshifted'):
            apply_theory_policy({**original,'field_value_offset_m':.002},{'lse_error_m':.006})

    def test_publication_preserves_old_failure_and_immutable_program(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);source=folder/'source';source.mkdir()
            (source/'program.bin').write_bytes(b'unchanged-program')
            save(source/'calibration.json',{'passed':False})
            original=metadata();original['files_sha256']={name:sha(source/name) for name in ('program.bin','calibration.json')}
            save(source/'field.json',original);digest=sha(source/'field.json')
            (source/'field.json.sha256').write_text(digest+'\n')
            target=publish_theory_field(source/'field.json',folder,{'lse_error_m':.006})
            result=json.loads((target/'field.json').read_text())
            self.assertEqual(sha(source/'field.json'),digest)
            self.assertFalse(result['source_parameter_calibration_passed'])
            self.assertEqual((target/'program.bin').read_bytes(),b'unchanged-program')
            self.assertNotIn('calibration.json',result['files_sha256'])
            self.assertEqual(sha(target/'field.json'),(target/'field.json.sha256').read_text().strip())

    def test_skipped_verification_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            summary={'states':2,'unknown':0,'invalid_function_gradients':0,
                'invalid_self_witnesses':0,'field':apply_theory_policy(metadata(),{'lse_error_m':.006})}
            self.assertEqual(finalize_without_error_validation(temporary,summary),0)
            result=json.loads((Path(temporary)/'summary.json').read_text())
            self.assertTrue(result['complete'])
            self.assertIsNone(result['numerical_acceptance_passed'])
            self.assertIsNone(result['distance_error_acceptance_passed'])
            self.assertFalse(result['validation']['performed'])
            self.assertIsNone(result['validation']['passed'])
            summary['unknown']=1
            self.assertEqual(finalize_without_error_validation(temporary,summary),2)
            self.assertFalse(summary['complete'])

    def test_runner_calls_only_query_and_skips_all_error_hooks(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);output=folder/'report';cache=folder/'field';cache.mkdir()
            states=folder/'states.bin';states.write_bytes(bytes(32*48))
            baseline={'source_groups':[{'offset':i*8,'count':8} for i in range(4)],
                'states_binary':str(states),'fk_reference_cases':[],'provenance':{}}
            baseline_request=folder/'baseline.json';save(baseline_request,baseline)
            cfg=json.loads((ROOT/'config/method_04_lse.json').read_text());cfg.pop('field_artifact',None)
            cfg['lse_error_m']=.006  # Match this test's synthetic field, independently of the application default.
            config=folder/'config.json';save(config,cfg)
            options={key:False for key in ('all_states','preflight_only','prepare_only','scene_validation','check')}
            options.update(config=config,output=output,no_build=True,field=cache/'field.json',
                query_points=None,acceleration_check=None,sphere_check=None,point_sources=None,
                reference_values=None,reuse_occupancy_report=None,profile_states=8)
            calls=[]
            def reuse(path,request,*args):
                request.update(field_directory=str(cache),field_cache_key='test',whole_scene_geometry=True,source_part_ids=['test'])
                return cache,metadata()
            def native(command,**kwargs):
                calls.append(command[1]);self.assertEqual(command[1],'run')
                save(output/'summary.json',{'states':8,'unknown':0,'invalid_function_gradients':0,
                    'invalid_self_witnesses':0,'field':json.loads((cache/'field.json').read_text())})
                (output/'results.csv').write_text('mock-query-output\n')
                return {'wall_seconds':.01}
            with patch.object(runner,'validate_inputs',return_value=(folder,baseline_request,baseline,folder,folder)),\
                 patch.object(runner,'reuse_frozen_field',side_effect=reuse),\
                 patch.object(runner,'bounded_run',side_effect=native),\
                 patch.object(runner.subprocess,'run',side_effect=AssertionError('Unexpected analytic check/build')),\
                 patch.object(runner,'calibrate_field',side_effect=AssertionError('Unexpected calibration')),\
                 patch.object(runner,'compare_saved',side_effect=AssertionError('Unexpected comparison')),\
                 patch.object(runner,'selected_indices',side_effect=AssertionError('Unexpected reference-error selection')):
                self.assertEqual(runner.run(argparse.Namespace(**options)),0)
            self.assertEqual(calls,['run'])
            request=json.loads((output/'request.json').read_text())
            self.assertEqual(request['validation_indices'],[])
            self.assertEqual(request['state_count'],8)
            self.assertEqual(request['batch_size'],1)
            self.assertEqual(request['baseline_state_indices'],[3,4,11,12,19,20,27,28])
            self.assertTrue(request['timing_profile_only'])
            self.assertFalse(request['whole_dataset_evaluation'])
            self.assertFalse((output/'analytic_tests.json').exists())


if __name__=='__main__':unittest.main()
