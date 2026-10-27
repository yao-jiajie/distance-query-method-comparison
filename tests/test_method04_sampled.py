import argparse
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'methods/method_04_lse'))
from sampled_field import grid_spec, sha, validate_sampled
import sampled_runner


class SampledFieldTest(unittest.TestCase):
    def test_domain_geometry_only_and_float32_spacing(self):
        domain = dict(origin_m=[-.176, -1.026, .024], dims_xyz=[573, 737, 472], resolution_m=.002)
        result = grid_spec(domain)
        self.assertEqual(result['grid_points'], 199326072)
        self.assertEqual(result['field_bytes'], 797304288)
        self.assertEqual(result['resolution_m'], struct.unpack('<f', struct.pack('<f', .002))[0])
        smoke = grid_spec(domain, smoke=True)
        self.assertEqual(smoke['sample_dims_xyz'], [5, 5, 5])
        self.assertEqual(smoke['field_bytes'], 500)
        self.assertEqual(domain['dims_xyz'], [573, 737, 472])
        with self.assertRaises(ValueError):
            grid_spec({**domain, 'resolution_m': .004})
        with self.assertRaises(ValueError):
            grid_spec({**domain, 'dims_xyz': [50000] * 3})

    def test_profile_is_bounded_and_keeps_shared_lattice(self):
        domain = dict(origin_m=[-.176, -1.026, .024], dims_xyz=[573, 737, 472], resolution_m=.002)
        profile = grid_spec(domain, smoke=True, profile_dims=[64, 16, 8])
        self.assertEqual(profile['grid_points'], 8192)
        self.assertEqual(profile['sample_origin_m'], grid_spec(domain)['sample_origin_m'])
        for dims in ([2, 5, 5], [100, 100, 100], [600, 3, 3]):
            with self.assertRaises(ValueError):
                grid_spec(domain, profile_dims=dims)

    def fixture(self, directory):
        path = directory / 'field.json'
        for name in ['field.float32.bin', 'model.json', 'preflight.json']:
            (directory / name).write_bytes(bytes(32) if name.endswith('.bin') else b'{}')
        meta = dict(complete=True, field_kind='sampled_lse_trilinear', dtype='float32',
            axis_order='z,y,x; x contiguous', data_file='field.float32.bin', field_bytes=32,
            dims_xyz=[2, 2, 2], resolution_m=.002, baseline_request_sha256='baseline',
            whole_scene_geometry=True, whole_dataset_field=False, source_smoothing_error_bound_m=.002,
            source_value_offset_m=0, files_sha256={name: sha(directory / name) for name in
                ['field.float32.bin', 'model.json', 'preflight.json']})
        self.seal(path, meta)
        return path, meta

    def test_profile_offset_is_bounded_and_explicitly_float32(self):
        domain=dict(origin_m=[-.176,-1.026,.024],dims_xyz=[573,737,472],resolution_m=.002)
        original=grid_spec(domain)
        result=grid_spec(domain,profile_dims=[32,16,16],profile_offset=[250,300,200])
        fp32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
        self.assertEqual(result['sample_origin_m'],[fp32(o+i*original['resolution_m'])
            for o,i in zip(original['sample_origin_m'],[250,300,200])])
        for offset in ([-1,0,0],[550,0,0],[0,0],[1.2,0,0]):
            with self.assertRaises(ValueError):grid_spec(domain,profile_dims=[32,16,16],profile_offset=offset)
        with self.assertRaises(ValueError):grid_spec(domain,profile_offset=[0,0,0])

    def seal(self, path, meta):
        path.write_text(json.dumps(meta))
        path.with_suffix('.json.sha256').write_text(sha(path))

    def test_sealed_grid_scope_input_and_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path, meta = self.fixture(Path(temp))
            self.assertEqual(validate_sampled(path, baseline_sha='baseline')['field_bytes'], 32)
            with self.assertRaisesRegex(ValueError, 'Small smoke'):
                validate_sampled(path, baseline_sha='baseline', full=True)
            with self.assertRaisesRegex(ValueError, 'reference changed'):
                validate_sampled(path, baseline_sha='other')
            (path.parent / 'model.json').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                validate_sampled(path, baseline_sha='baseline')

    def test_metadata_seal_and_budget_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            path, meta = self.fixture(Path(temp))
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'not sealed'):
                validate_sampled(path, baseline_sha='baseline')
            for change in [dict(source_smoothing_error_bound_m=.006), dict(source_value_offset_m=.01),
                           dict(whole_scene_geometry=False), dict(field_kind='tsdf')]:
                self.seal(path, {**meta, **change})
                with self.assertRaises(ValueError):
                    validate_sampled(path, baseline_sha='baseline')

    def test_tail_bound_and_original_smoothing_certificate(self):
        with tempfile.TemporaryDirectory() as temp:
            path, meta = self.fixture(Path(temp))
            valid = {**meta, 'tail_budget_m': .00005, 'analytic_approximation_error_bound_m': .00002,
                     'preserves_hard_proxy_smoothing_bound': True}
            self.seal(path, valid)
            self.assertEqual(validate_sampled(path, baseline_sha='baseline')['tail_budget_m'], .00005)
            for change in [dict(analytic_approximation_error_bound_m=.00006),
                           dict(analytic_approximation_error_bound_m=-1),
                           dict(tail_budget_m=float('nan')),
                           dict(preserves_hard_proxy_smoothing_bound=False)]:
                self.seal(path, {**valid, **change})
                with self.assertRaises(ValueError):
                    validate_sampled(path, baseline_sha='baseline')

    def test_full_evaluation_never_builds_a_field_implicitly(self):
        args = argparse.Namespace(config=ROOT / 'config/method_04_lse_sampled.json',
                                  all_states=True, field=None)
        with self.assertRaisesRegex(ValueError, 'prebuilt'):
            sampled_runner.run(args)


if __name__ == '__main__':
    unittest.main()
