"""Numerical and provenance checks for Method02's actual parallel field builder."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'methods/method_02_esdf'))
from field import build, save


class FieldBuilderTest(unittest.TestCase):
    def make_case(self, directory):
        v = [[-.05,-.05,-.05],[.05,-.05,-.05],[.05,.05,-.05],[-.05,.05,-.05],
             [-.05,-.05,.05],[.05,-.05,.05],[.05,.05,.05],[-.05,.05,.05]]
        f = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
             [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
        save(directory/'geometry.json', {'parts': [{'id':'cube','vertices_world_m':v,'triangles':f}]})
        save(directory/'model.json', {'test':'no robot required for field generation'})
        pre = {'complete':True,'grid_points':729,'field_bytes':2916,'within_int32_gather':True,
               'dims_xyz':[9,9,9],'origin_m':[-.1,-.1,-.1],'resolution_m':.025,
               'requested_resolution_m':.025,'field_cache_key':'analytic-cube'}
        save(directory/'preflight.json',pre)
        request = {'field_cache_key':'analytic-cube','max_field_bytes':1024**2,
                   'memory_reserve_bytes':0,'build_chunk_points':64,
                   'builder_workers':2,'builder_workspace_per_worker_bytes':16*1024**2}
        return request

    def test_parallel_field_matches_closed_form_cube(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);request=self.make_case(directory);meta=build(directory,request)
            actual=np.fromfile(directory/'field.float32.bin',np.float32)
            z,y,x=np.indices((9,9,9));points=np.column_stack([x.ravel(),y.ravel(),z.ravel()])*.025-.1
            q=np.abs(points)-.05
            expected=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(axis=1),0)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-8)
            self.assertTrue(meta['complete']);self.assertTrue(meta['algorithm_validation']['max_abs_error_m']<1e-7)
            self.assertEqual(meta['geometry_parts'],1)
            self.assertEqual(build(directory,request)['data_sha256'],meta['data_sha256'])

    def test_changed_grid_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);request=self.make_case(directory);build(directory,request)
            with (directory/'field.float32.bin').open('r+b') as stream:
                byte=stream.read(1);stream.seek(0);stream.write(bytes([byte[0]^1]))
            with self.assertRaisesRegex(ValueError,'checksum'):
                build(directory,request)

    def test_changed_model_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder);request=self.make_case(directory);build(directory,request)
            save(directory/'model.json',{'test':'different model'})
            with self.assertRaisesRegex(ValueError,'source changed'):
                build(directory,request)


if __name__=='__main__':
    unittest.main()
