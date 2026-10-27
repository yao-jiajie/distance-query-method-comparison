"""Resource/scope and sealed-control boundaries for the static spline adapter."""
import importlib.util
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('method05_runner', ROOT / 'methods/method_05_bspline/runner.py')
method05 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(method05)


class BSplineBoundaryTest(unittest.TestCase):
    def test_formal_selection_requires_full_original_order_without_materializing_indices(self):
        groups=[];offset=0
        for count in (264331,242825,184844,271979):
            groups.append(dict(offset=offset,count=count,source_indices='all'));offset+=count
        baseline=dict(state_count=offset,source_groups=groups)
        indices=method05.state_query_indices(baseline,4096,True)
        self.assertIsInstance(indices,range)
        self.assertEqual((len(indices),indices[0],indices[-1]),(963979,0,963978))
        for bad in ({**baseline,'state_count':8192},
                    {**baseline,'source_groups':[{**groups[0],'offset':1},*groups[1:]]},
                    {**baseline,'source_groups':[{**groups[0],'source_indices':'sample'},*groups[1:]]},
                    {**baseline,'source_groups':groups[:-1]}):
            with self.assertRaises(ValueError):method05.state_query_indices(bad,4096,True)
        with self.assertRaises(ValueError):method05.state_query_indices(baseline,963979,False)

    def test_streamed_result_validation_detects_omission_order_and_numeric_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'results.csv'
            rows=[dict(state_index=i,baseline_state_index=i,function_gradient_valid=1,function_value_m=.03,
                       gradient_x=0.,gradient_y=1.,gradient_z=0.,environment_proxy_m=.02,
                       environment_barrier_m=.008,sphere_radius_m=.01) for i in range(3)]
            def write(values):
                with path.open('w') as stream:
                    writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(values)
            write(rows);self.assertEqual(method05.validate_query_csv(path,range(3),.012),3)
            for bad in (rows[:-1],rows+[rows[0]],list(reversed(rows)),
                        [{**rows[0],'baseline_state_index':1},*rows[1:]],
                        [{**rows[0],'gradient_x':'nan'},*rows[1:]],
                        [{**rows[0],'sphere_radius_m':.02},*rows[1:]],
                        [{**rows[0],'environment_barrier_m':.02},*rows[1:]]):
                write(bad)
                with self.assertRaises(ValueError):method05.validate_query_csv(path,range(3),.012)

    def test_native_full_scope_is_explicit_and_keeps_trial_and_batch_limits(self):
        binary=ROOT/'build/method_05_bspline/bspline_states'
        if not binary.exists():self.skipTest('Build native state executable to check scope guards')
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'request.json'
            for whole,count,batch,threads in ((False,963979,64,8),(True,8192,4096,8),
                                              (True,963979,64,8),(True,963979,4096,1),(False,8,4096,8)):
                method05.save(path,dict(output_directory=temp,whole_dataset_evaluation=whole,state_count=count,
                                       batch_size=batch,threads=threads,repeats=1,environment_margin_m=.012,self_margin_m=.001))
                result=subprocess.run([str(binary),str(path)],capture_output=True,text=True,timeout=5)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('State policy:',result.stderr)

    def cache_fixture(self, directory):
        cfg, field, meta = self.fixture(directory)
        selection_path = directory/'selection.json'
        method05.save(selection_path, dict(field_metadata=field.name, field_metadata_sha256=method05.sha(field), sentinel='preserve'))
        bounds = dict(format='method05_actual_control_bounds_v1',data_sha256=meta['data_sha256'],
                      controls_scanned=64,threads=8,adjacent_difference_m=[.002]*3,
                      coefficient_min_m=0.,coefficient_max_m=0.,support_deviation_m=.0033,
                      arithmetic_guard_m=1.01e-8,preparation_seconds=.5)
        result = dict(query_bounds=bounds,bounds_cache_reused=False,native_executable_sha256='producer')
        published = method05.publish_bounds_cache(selection_path,field,meta,directory/'trial',result,root=directory)
        selection = json.loads(selection_path.read_text())
        return field,meta,selection_path,selection,published

    def test_scanned_bounds_publish_and_restore_with_field_and_content_pins(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);field,meta,path,selection,published=self.cache_fixture(root)
            self.assertTrue(published['published'])
            self.assertEqual(selection['sentinel'],'preserve')
            bounds,status=method05.load_bounds_cache(selection,field,meta,root=root)
            self.assertEqual(status,'verified')
            self.assertEqual(bounds['controls_scanned'],64)
            self.assertEqual(bounds['producer_report'],'trial')
            self.assertEqual(bounds['field_metadata_sha256'],method05.sha(field))

    def test_cache_tampering_and_paths_fall_back_to_rescan(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);field,meta,_,selection,_=self.cache_fixture(root)
            cache=root/selection['query_bounds_certificate']['path']
            cache.write_text(cache.read_text()+' ')
            bounds,status=method05.load_bounds_cache(selection,field,meta,root=root)
            self.assertIsNone(bounds);self.assertTrue(status.startswith('rejected:'))
            for path in ('../../escape.json',str(cache.resolve())):
                bad={**selection,'query_bounds_certificate':dict(path=path,sha256='bad')}
                self.assertIsNone(method05.load_bounds_cache(bad,field,meta,root=root)[0])
            self.assertEqual(method05.load_bounds_cache({},field,meta,root=root),(None,'absent'))

    def test_resealed_wrong_cache_identity_and_nonfinite_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);field,meta,_,selection,_=self.cache_fixture(root)
            cache=root/selection['query_bounds_certificate']['path'];original=json.loads(cache.read_text())
            for change in (dict(format='other'),dict(field_metadata_sha256='other'),dict(data_sha256='other'),
                           dict(controls_scanned=65),dict(controls_scanned=True),dict(adjacent_difference_m=[.002]*2),
                           dict(adjacent_difference_m=[-.002,0,0]),dict(coefficient_max_m=1.),
                           dict(coefficient_min_m=1.),dict(arithmetic_guard_m=0.),dict(preparation_seconds=-1),
                           dict(support_deviation_m=float('nan')),dict(unused=float('inf')),
                           dict(support_deviation_m=10**400)):
                raw=(json.dumps({**original,**change})+'\n').encode();cache.write_bytes(raw)
                record=dict(path=str(cache.relative_to(root)),sha256=hashlib.sha256(raw).hexdigest())
                self.assertIsNone(method05.load_bounds_cache({**selection,'query_bounds_certificate':record},field,meta,root=root)[0],change)

    def test_changed_selection_is_not_overwritten_by_cache_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);field,meta,path,_,_=self.cache_fixture(root)
            method05.save(path,dict(field_metadata_sha256='changed',user_value='keep'))
            bounds=dict(format='method05_actual_control_bounds_v1',data_sha256=meta['data_sha256'],controls_scanned=64,
                        threads=8,adjacent_difference_m=[.002]*3,coefficient_min_m=0.,coefficient_max_m=0.,
                        support_deviation_m=.0033,arithmetic_guard_m=1.01e-8,preparation_seconds=.6)
            result=dict(query_bounds=bounds,bounds_cache_reused=False,native_executable_sha256='producer')
            status=method05.publish_bounds_cache(path,field,meta,root/'later',result,root=root)
            self.assertFalse(status['published'])
            self.assertEqual(json.loads(path.read_text()),dict(field_metadata_sha256='changed',user_value='keep'))
            self.assertEqual(method05.publish_bounds_cache(path,field,meta,root/'later',dict(query_bounds=bounds,bounds_cache_reused=True),root=root)['reason'],'no_new_scan')

    def test_real_state_trial_is_bounded_and_preserves_source_blocks(self):
        baseline=dict(state_count=10000,source_groups=[dict(offset=i*2500,count=2500) for i in range(4)])
        indices=method05.smoke_state_indices(baseline,4096)
        self.assertEqual(len(indices),4096)
        self.assertEqual(len(set(indices)),4096)
        for i in range(4):
            block=indices[1024*i:1024*(i+1)]
            self.assertEqual(block,list(range(block[0],block[0]+1024)))
            self.assertTrue(all(2500*i <= x < 2500*(i+1) for x in block))
        for count in (0,7,4097,8193,963979):
            with self.assertRaises(ValueError):
                method05.smoke_state_indices(baseline,count)

    def test_bounded_crop_uses_original_centered_lattice(self):
        lower, upper = method05.control_box([0., -.001, .33], [32, 32, 32], .002)
        self.assertEqual([b - a for a, b in zip(lower, upper)], [32, 32, 32])
        self.assertTrue(all(type(x) is int for x in lower + upper))
        for center, shape in [([float('nan'), 0, 0], [32]*3), ([0]*3, [41]*3),
                              ([0]*3, [3, 32, 32]), ([0]*3, [4., 4, 4]), ([0]*2, [4]*3),
                              ([1e20]*3, [4]*3)]:
            with self.assertRaises(ValueError):
                method05.control_box(center, shape, .002)

    def fixture(self, directory):
        cfg = dict(resolution_m=.002, cap_m=.2, source_field_sha256='pinned')
        data = directory / 'controls.float64.bin'
        data.write_bytes(bytes(4**3 * 8))
        meta = dict(complete=True, field_kind='static_distance_bspline_lower_bound', dtype='float64',
                    axis_order='z,y,x; x contiguous', data_file=data.name, control_lower=[-2]*3,
                    control_upper_exclusive=[2]*3, control_count=64, field_bytes=512,
                    resolution_m=.002, cap_m=.2, source_field_metadata_sha256='pinned',
                    whole_dataset_field=False, data_sha256=method05.sha(data))
        path = directory / 'field.json'
        self.seal(path, meta)
        return cfg, path, meta

    def seal(self, path, meta):
        method05.save(path, meta)
        path.with_suffix('.json.sha256').write_text(method05.sha(path))

    def test_control_bytes_and_metadata_seal_are_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, path, meta = self.fixture(Path(temp))
            self.assertEqual(method05.validate_field(path, cfg)['control_count'], 64)
            path.write_text(path.read_text() + ' ')
            with self.assertRaises(ValueError):
                method05.validate_field(path, cfg)
            self.seal(path, meta)
            (path.parent / meta['data_file']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                method05.validate_field(path, cfg)

    def test_larger_build_profile_is_explicit_and_keeps_default_guard(self):
        with self.assertRaises(ValueError):
            method05.control_box([0.]*3, [575, 740, 64], .002)
        lower, upper = method05.control_box([0.]*3, [575, 740, 64], .002, max_controls=67108864)
        self.assertEqual([b-a for a,b in zip(lower,upper)], [575,740,64])
        with tempfile.TemporaryDirectory() as temp:
            cfg, path, meta = self.fixture(Path(temp))
            self.seal(path, {**meta, 'construction_scope': 'bounded_build_profile'})
            with self.assertRaises(ValueError):
                method05.validate_field(path, cfg)
            self.assertEqual(method05.validate_field(path, cfg, allow_build_profile=True)['control_count'],64)

    def test_resealed_wrong_field_semantics_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg, path, meta = self.fixture(Path(temp))
            for update in [dict(dtype='float32'), dict(axis_order='x,y,z'), dict(whole_dataset_field=True),
                           dict(source_field_metadata_sha256='other'), dict(data_file='../escape.bin'),
                           dict(control_lower=[-2.5]*3), dict(control_upper_exclusive=[2]*4),
                           dict(control_upper_exclusive=[100]*3), dict(field_bytes=64), dict(cap_m=.1)]:
                self.seal(path, {**meta, **update})
                with self.assertRaises(ValueError):
                    method05.validate_field(path, cfg)

    def test_source_metadata_is_pinned_before_payload_reads(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'field.json'
            path.write_text('{}')
            cfg = dict(source_field=str(path), source_field_sha256='not-the-source-hash')
            with self.assertRaises(ValueError):
                method05.validate_source(cfg)

    def test_complete_domain_has_four_control_support_with_original_phase(self):
        cfg = json.loads((ROOT / 'config/method_05_bspline.json').read_text())
        metadata = json.loads((ROOT / cfg['sample_domain_metadata']).read_text())
        plan = method05.full_domain_plan(metadata, .002, 2**31)
        self.assertEqual(plan['controls_xyz'], [576,740,475])
        self.assertEqual(plan['control_count'], 202464000)
        for point in [metadata['origin_m'], plan['query_world_upper_m']]:
            import math
            for axis in range(3):
                first = math.floor(point[axis]/.002-.5)-1
                self.assertGreaterEqual(first, plan['control_lower'][axis])
                self.assertLess(first+3, plan['control_upper_exclusive'][axis])
        with self.assertRaises(ValueError):
            method05.full_domain_plan(metadata, .002, 100)
        with self.assertRaises(ValueError):
            method05.full_domain_plan({**metadata, 'resolution_m': .004}, .002, 2**31)

    def test_complete_field_rejects_crop_or_wrong_domain_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            cfg, path, meta=self.fixture(directory)
            domain=dict(complete=True, dims_xyz=[2]*3, origin_m=[.001]*3,
                        requested_resolution_m=.002, resolution_m=.002,
                        source_geometry_sha256='mesh', source_model_sha256='model')
            domain_path=directory/'domain.json'
            method05.save(domain_path, domain)
            cfg.update(sample_domain_metadata=str(domain_path), sample_domain_metadata_sha256=method05.sha(domain_path),
                       max_output_bytes=2**31)
            plan=method05.full_domain_plan(domain,.002,2**31)
            data=directory/'controls.float64.bin'
            data.write_bytes(bytes(plan['field_bytes']))
            meta.update(control_lower=plan['control_lower'], control_upper_exclusive=plan['control_upper_exclusive'],
                        control_count=plan['control_count'], field_bytes=plan['field_bytes'], data_sha256=method05.sha(data),
                        whole_dataset_field=True, construction_scope='whole_dataset_controls',
                        domain_metadata_sha256=cfg['sample_domain_metadata_sha256'], domain_coverage=plan,
                        source_geometry_sha256='mesh', source_model_sha256='model')
            self.seal(path,meta)
            with self.assertRaises(ValueError):
                method05.validate_field(path,cfg)
            with self.assertRaises(ValueError):
                method05.validate_field(path,cfg,allow_build_profile=True)
            self.assertTrue(method05.validate_field(path,cfg,allow_full_field=True)['whole_dataset_field'])
            self.seal(path,{**meta,'control_lower':[0,-1,-1]})
            with self.assertRaises(ValueError):
                method05.validate_field(path,cfg,allow_full_field=True)
            self.seal(path,meta)
            domain_path.write_text(domain_path.read_text()+' ')
            with self.assertRaises(ValueError):
                method05.validate_field(path,cfg,allow_full_field=True)


if __name__ == '__main__':
    unittest.main()
