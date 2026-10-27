"""Geometric sign, immutable signed-field seals and coefficient semantics."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'methods/method_05_bspline'))
import signed_field
import signed_runner


class SignedFieldTest(unittest.TestCase):
    def cube(self):
        v = np.asarray([[x,y,z] for x in (-.01,.01) for y in (-.01,.01) for z in (-.01,.01)])
        hull = ConvexHull(v)
        return v, hull.simplices.astype(np.int64), hull.equations

    def test_signed_geometry_preserves_depth_and_euclidean_corner_distance(self):
        v, f, planes = self.cube()
        parts = [(v, f, planes, np.asarray([v.min(axis=0), v.max(axis=0)]))]
        points = np.asarray([[0.,0.,0.], [.005,-.009,0.], [.02,.02,0.], [.01,0.,0.]])
        actual = signed_field.direct_signed(points, parts, v, f)
        np.testing.assert_allclose(actual, [-.01,-.001,np.sqrt(.0002),0.], atol=1e-14, rtol=0.)

    def test_unsigned_worker_uses_half_cell_fp64_lattice_and_positive_cap(self):
        v, f, _ = self.cube()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); geometry = directory/'geometry.json'; output = directory/'data.bin'
            signed_field.save(geometry, dict(parts=[dict(vertices_world_m=v.tolist(),triangles=f.tolist())]))
            np.zeros(64,dtype='<f8').tofile(output)
            origin, h, cap = np.asarray([-.015]*3), .01, .005
            signed_field.worker_init(str(geometry),str(output),[4]*3,origin.tolist(),h,cap)
            self.assertEqual(signed_field.worker_chunk((0,64)),64)
            actual = np.fromfile(output,dtype='<f8')
            for i, value in enumerate(actual):
                p = origin + h*np.asarray([i%4,(i//4)%4,i//16])
                outside = np.maximum(np.abs(p)-.01,0.)
                expected = np.linalg.norm(outside) if np.any(outside) else np.min(.01-np.abs(p))
                self.assertAlmostEqual(value,min(cap,expected),places=14)

    def test_legacy_offsets_or_modified_signed_payload_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); path = directory/'field.json'; payload = directory/'controls.float64.bin'
            np.zeros(64,dtype='<f8').tofile(payload)
            cfg = dict(resolution_m=.002,cap_m=.2,source_geometry_sha256='geometry',
                source_model_sha256='model',sample_domain_metadata_sha256='domain')
            plan = dict(control_lower=[0]*3,control_upper_exclusive=[4]*3,control_count=64,field_bytes=512)
            meta = dict(complete=True,field_kind='static_signed_distance_bspline',dtype='float64',
                axis_order='z,y,x; x contiguous',data_file=payload.name,whole_dataset_field=True,
                resolution_m=.002,cap_m=.2,cover_radius_m=0.,interpolation_correction_m=0.,
                negative_distance_truncated=False,source_geometry_sha256='geometry',source_model_sha256='model',
                domain_metadata_sha256='domain',domain_coverage=plan,data_sha256=signed_field.sha(payload),**plan)
            def seal(value):
                signed_field.save(path,value)
                path.with_suffix('.json.sha256').write_text(signed_field.sha(path)+'\n')
            seal(meta)
            self.assertEqual(signed_runner.validate_field(path,cfg,plan)['field_kind'],meta['field_kind'])
            for change in [dict(field_kind='static_distance_bspline_lower_bound'),dict(cover_radius_m=.001732),
                    dict(interpolation_correction_m=.002),dict(negative_distance_truncated=True),dict(control_count=63)]:
                seal({**meta,**change})
                with self.assertRaises(ValueError):
                    signed_runner.validate_field(path,cfg,plan)
            seal(meta); payload.write_bytes(bytes(511))
            with self.assertRaises(ValueError):
                signed_runner.validate_field(path,cfg,plan)


if __name__ == '__main__':
    unittest.main()
