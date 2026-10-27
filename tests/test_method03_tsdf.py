"""Exercise independent mesh TSDF generation and sealed-cache rejection."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods/method_03_tsdf'))
from tsdf_field import build,save,sha


def inputs(directory):
    v=[[-.05,-.05,-.05],[.05,-.05,-.05],[.05,.05,-.05],[-.05,.05,-.05],[-.05,-.05,.05],[.05,-.05,.05],[.05,.05,.05],[-.05,.05,.05]]
    f=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
    save(directory/'geometry.json',{'parts':[{'id':'cube','vertices_world_m':v,'triangles':f}]})
    save(directory/'model.json',{'fixture':'no robot for field generation'})
    save(directory/'preflight.json',{'complete':True,'grid_points':729,'field_bytes':2916,'within_int32_gather':True,'dims_xyz':[9,9,9],'origin_m':[-.1,-.1,-.1],'resolution_m':.025,'requested_resolution_m':.025,'field_cache_key':'tsdf-test'})
    return {'truncation_m':.03,'field_cache_key':'tsdf-test','max_field_bytes':1024**2,'memory_reserve_bytes':0,'build_chunk_points':64,'builder_workers':2,'builder_workspace_per_worker_bytes':16*1024**2}


class TsdfTest(unittest.TestCase):
    def test_independent_mesh_matches_analytic_cube(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);request=inputs(d);meta=build(d,request)
            actual=np.fromfile(d/meta['data_file'],np.float32)
            z,y,x=np.indices((9,9,9));points=np.column_stack([x.ravel(),y.ravel(),z.ravel()])*.025-.1
            q=np.abs(points)-.05;distance=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(axis=1),0)
            np.testing.assert_allclose(actual,np.clip(distance/.03,-1,1),rtol=0,atol=1e-7)
            self.assertGreater(meta['positive_saturated_nodes'],0);self.assertGreater(meta['negative_saturated_nodes'],0)
            self.assertEqual(meta['sampling_mode'],'independent_mesh_sampling');self.assertIsNotNone(meta['independent_end_to_end_field_seconds'])
            self.assertEqual(build(d,request)['data_sha256'],meta['data_sha256'])

    def test_changed_tsdf_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);request=inputs(d);meta=build(d,request)
            with (d/meta['data_file']).open('r+b') as stream:stream.write(b'bad!')
            with self.assertRaisesRegex(ValueError,'checksum'):build(d,request)

    def test_changed_model_and_mu_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);request=inputs(d);build(d,request)
            other={**request,'truncation_m':.02}
            with self.assertRaisesRegex(ValueError,'parameters'):build(d,other)
            save(d/'model.json',{'fixture':'tampered'})
            with self.assertRaisesRegex(ValueError,'source changed'):build(d,request)

    def test_shared_sampling_is_explicit_and_does_not_claim_build(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);independent=d/'independent';independent.mkdir();request=inputs(independent);build(independent,request)
            target=d/'shared';target.mkdir();inputs(target)
            meta=build(target,request,reuse_samples=independent/'mesh_sampling')
            self.assertEqual(meta['sampling_mode'],'shared_esdf_samples_validation_only')
            self.assertIsNone(meta['independent_end_to_end_field_seconds'])
            with (independent/'mesh_sampling/field.float32.bin').open('r+b') as stream:stream.write(b'bad!')
            with self.assertRaisesRegex(ValueError,'checksum'):build(target,request,reuse_samples=independent/'mesh_sampling')

    def test_invalid_mu_rejected_before_allocation(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);request=inputs(d)
            for mu in [0,-1,float('nan'),1e-50,1e50]:
                with self.assertRaises(ValueError):build(d,{**request,'truncation_m':mu})

    def test_changed_cache_coordinates_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);request=inputs(d);meta=build(d,request)
            meta['origin_m'][0] += .025
            save(d/'field.json',meta)
            with self.assertRaisesRegex(ValueError,'lattice changed'):
                build(d,request)

    def test_invalid_lattice_rejected_before_sampling(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);request=inputs(d)
            pre=json.loads((d/'preflight.json').read_text())
            pre['dims_xyz'][0]=8
            save(d/'preflight.json',pre)
            with self.assertRaisesRegex(ValueError,'lattice dimensions'):
                build(d,request)

if __name__=='__main__':unittest.main()
