"""Compare compressed construction to an independent exhaustive voxel adapter."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'methods/method_04_lse'))
from occupancy import save, voxelize
from test_method04_lse import fixture, config


class CompressedConstructionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = ROOT / 'build/method_04_lse/lse_query'
        if not cls.binary.exists():
            raise unittest.SkipTest('Build lse_query first')
        cls.env = dict(os.environ)
        sdk = json.loads((ROOT / 'config/method_01_mora_spheres.json').read_text())
        cls.env['LD_LIBRARY_PATH'] = ':'.join([
            str(Path(sdk['sdk_prefix']) / 'local/lib'),
            str(Path(sdk['sdk_prefix']) / 'lib'),
            str(Path(sdk['dependency_prefix']) / 'lib'),
        ])

    def run_native(self, mode, request, folder):
        save(folder / 'request.json', request)
        result = subprocess.run([str(self.binary), mode, str(folder / 'request.json')],
                                env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)

    def test_calibrated_offset_preserves_gradient_and_acceleration(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);data=fixture()
            save(folder/'selected_geometry.json',data)
            save(folder/'voxelization_geometry.json',{
                **data,'parts':[{**p,'support_planes':ConvexHull(np.asarray(p['vertices_world_m'])).equations.tolist()} for p in data['parts']]})
            request={**json.loads((ROOT/'config/method_04_lse.json').read_text()),
                'field_directory':str(folder),'output_directory':str(folder),
                'field_cache_key':'offset-test','whole_scene_geometry':True,
                'source_part_ids':['box'],'query_points_binary':str(folder/'points.bin')}
            self.run_native('construct',request,folder)
            metadata=json.loads((folder/'field.unsealed.json').read_text())
            save(folder/'field.json',metadata)
            np.array([[.019,0,0],[.003,.001,-.002],[0,0,0]],dtype='<f8').tofile(folder/'points.bin')
            self.run_native('query',request,folder)
            original=np.fromfile(folder/'function_values_gradients.float64.bin',dtype='<f8').reshape(-1,4)
            save(folder/'field.json',{**metadata,'field_value_offset_m':.004})
            self.run_native('query',request,folder)
            shifted=np.fromfile(folder/'function_values_gradients.float64.bin',dtype='<f8').reshape(-1,4)
            np.testing.assert_allclose(shifted[:,0],original[:,0]+.004,rtol=0,atol=1e-14)
            np.testing.assert_array_equal(shifted[:,1:],original[:,1:])
            self.run_native('acceleration-check',request,folder)
            self.assertTrue(json.loads((folder/'acceleration_check.json').read_text())['passed'])

    def compare(self, data, check_signs=False):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            old = folder / 'reference'
            old.mkdir()
            save(old / 'selected_geometry.json', data)
            voxelize(data, old, {**config(), 'max_candidate_cells': 2000000})
            expected = np.fromfile(old / 'occupied.int64.bin', dtype='<i8').reshape(-1, 3)
            save(folder / 'selected_geometry.json', data)
            save(folder / 'voxelization_geometry.json', {
                **data, 'parts': [{**p, 'support_planes': ConvexHull(np.asarray(p['vertices_world_m'])).equations.tolist()} for p in data['parts']],
            })
            request = {
                **json.loads((ROOT / 'config/method_04_lse.json').read_text()),
                'lse_error_m': .0005,  # Fixed regression fixture, independent of calibration defaults.
                'output_directory': str(folder), 'field_directory': str(folder),
                'field_cache_key': 'test', 'whole_scene_geometry': True,
                'source_part_ids': [p['id'] for p in data['parts']],
            }
            self.run_native('construct', request, folder)
            records = np.fromfile(folder / 'occupancy_regions.int64.bin', dtype='<i8').reshape(-1, 8)
            masks = np.fromfile(folder / 'occupancy_masks.uint64.bin', dtype='<u8').reshape(-1, 8)
            keys = []
            for row in records:
                coordinates = np.array(list(itertools.product(*(range(row[a], row[a + 3]) for a in range(3)))))
                if row[6] >= 0:
                    bits = np.unpackbits(masks[row[6]].view(np.uint8), bitorder='little')[:len(coordinates)]
                    coordinates = coordinates[bits.astype(bool)]
                self.assertEqual(len(coordinates), row[7])
                keys.extend(map(tuple, coordinates))
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(set(keys), set(map(tuple, expected)))
            metadata = json.loads((folder / 'field.unsealed.json').read_text())
            self.assertTrue(metadata['distance_error_validation_pending'])
            self.assertFalse(metadata['strict_sign_certified'])
            program_bytes = (folder / 'program.bin').read_bytes()
            request['reuse_compressed_occupancy'] = True
            self.run_native('construct', request, folder)
            self.assertEqual((folder / 'program.bin').read_bytes(), program_bytes)
            reloaded = json.loads((folder / 'field.unsealed.json').read_text())
            self.assertTrue(reloaded['occupancy_cache_reused'])
            if not check_signs:
                return
            save(folder / 'field.json', metadata)
            lo, hi = expected.min(0) - 1, expected.max(0) + 2
            doubled = np.array(list(itertools.product(*(range(2 * lo[a], 2 * hi[a] + 1) for a in range(3)))))
            points = doubled.astype(float) * .001
            points.astype('<f8').tofile(folder / 'points.bin')
            request.update(query_points_binary=str(folder / 'points.bin'), include_hard_values=True)
            self.run_native('query', request, folder)
            hard = np.fromfile(folder / 'hard_values.float64.bin', dtype='<f8')
            values = np.fromfile(folder / 'function_values_gradients.float64.bin', dtype='<f8').reshape(-1, 4)
            occupied = set(keys)
            closed = []
            for point in doubled:
                neighbors = [[int(x // 2)] if x % 2 else [int(x // 2) - 1, int(x // 2)] for x in point]
                closed.append(any(key in occupied for key in itertools.product(*neighbors)))
            closed = np.array(closed)
            np.testing.assert_array_equal(hard <= 1e-12, closed)
            self.assertTrue(np.all(values[:, 0] <= hard + 1e-12))
            self.assertTrue(np.all(hard - values[:, 0] <= .0005 + 1e-12))
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.all(np.linalg.norm(values[:, 1:], axis=1) <= 1 + 1e-12))
            # Exercise the accelerated adapter on the same nested Phi DAG,
            # including grid faces and corners, with immediate plan creation.
            selected = points[np.linspace(0, len(points) - 1, min(128, len(points))).astype(int)]
            selected.astype('<f8').tofile(folder / 'acceleration_points.bin')
            request.update(query_points_binary=str(folder / 'acceleration_points.bin'),
                           query_region_min_queries=1, query_region_hierarchy_levels=2,
                           query_region_cell_size_m=.004)
            self.run_native('acceleration-check', request, folder)
            check = json.loads((folder / 'acceleration_check.json').read_text())
            self.assertTrue(check['passed'])
            self.assertLessEqual(check['value_max_abs_error_m'], 1e-12)
            self.assertLessEqual(check['gradient_max_abs_error'], 1e-12)

    def test_box_all_cell_face_edge_vertex_signs(self):
        self.compare(fixture(), check_signs=True)

    def test_overlap_and_disconnected_parts(self):
        data = fixture()
        for index, offset in enumerate([[.004, .002, 0], [.024, 0, 0]]):
            other = {**data['parts'][0], 'id': f'other{index}'}
            other['vertices_world_m'] = (np.array(other['vertices_world_m']) + offset).tolist()
            data['parts'].append(other)
        self.compare(data, check_signs=True)

    def test_rotated_convex_finite_triangle_distance(self):
        data = fixture()
        angle = .43
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        data['parts'][0]['vertices_world_m'] = (np.array(data['parts'][0]['vertices_world_m']) @ rotation.T).tolist()
        self.compare(data, check_signs=True)

    def test_real_fixed_part_adapter_equivalence(self):
        path = ROOT / 'tests/fixtures/method04_fixed_part_geometry.json'
        if not path.exists():
            self.skipTest('Local frozen geometry fixture is not installed')
        geometry = json.loads(path.read_text())
        part = next(p for p in geometry['parts'] if p['id'] == '2091346642614620160/base_link/collision_0/convex_0')
        self.compare({'parts': [part]})

    def test_triangle_soup_is_not_used_as_convex_support_planes(self):
        data = fixture()
        data['parts'][0]['triangles'][0] = [0, 2, 6]
        self.compare(data, check_signs=True)


if __name__ == '__main__':
    unittest.main()
