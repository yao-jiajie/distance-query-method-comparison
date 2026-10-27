from pathlib import Path
import sys,tempfile,json,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'methods/method_04_lse'))
from occupancy import preflight,voxelize,layout,save

def fixture():
    v=[[-.004,-.004,-.004],[.004,-.004,-.004],[.004,.004,-.004],[-.004,.004,-.004],[-.004,-.004,.004],[.004,-.004,.004],[.004,.004,.004],[-.004,.004,.004]]
    f=[[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
    return {'parts':[{'id':'box','vertices_world_m':v,'triangles':f}]}
def config():return {'resolution_m':.002,'roundoff_m':1e-8,'chunk_points':32,'max_occupied':10000,'max_candidate_cells':100000}
class OccupancyTest(unittest.TestCase):
    def test_box_conservative_cells_and_global_coordinates(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);data=fixture();save(d/'selected_geometry.json',data);r=voxelize(data,d,config())
            keys=np.fromfile(d/'occupied.int64.bin',dtype='<i8').reshape(-1,3);points=(keys+.5)*.002
            q=np.abs(points)-.004;dist=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(axis=1),0)
            self.assertTrue(np.all(dist<=np.sqrt(3)*.001+1e-8));self.assertEqual(len(keys),len(np.unique(keys,axis=0)))
            self.assertGreaterEqual(len(keys),64);self.assertTrue(r['complete']);self.assertGreater(r['layout']['all_sign_strata'],0)
    def test_duplicate_parts_preserve_union(self):
        with tempfile.TemporaryDirectory() as folder:
            data=fixture();data['parts'].append({**data['parts'][0],'id':'duplicate'})
            d=Path(folder);save(d/'selected_geometry.json',data);r=voxelize(data,d,config())
            original=preflight(fixture(),config());self.assertEqual(r['sampled_candidates'],2*original['candidate_cells_per_part_sum'])
            self.assertEqual(len(np.unique(np.fromfile(d/'occupied.int64.bin',dtype='<i8').reshape(-1,3),axis=0)),r['occupied_count'])
    def test_disconnected_components_remain_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            data=fixture();other={**data['parts'][0],'id':'second'}
            other['vertices_world_m']=(np.asarray(other['vertices_world_m'])+[.04,0,0]).tolist();data['parts'].append(other)
            d=Path(folder);save(d/'selected_geometry.json',data);voxelize(data,d,config())
            keys=np.fromfile(d/'occupied.int64.bin',dtype='<i8').reshape(-1,3)
            self.assertTrue(np.all((keys[:,0]<4)|(keys[:,0]>15)))
    def test_resource_supervisor_stops_only_its_child_group(self):
        import os,subprocess
        from supervise import run
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError,'time limit'):
                run([sys.executable,'-c','import time; time.sleep(5)'],env=dict(os.environ),log=Path(folder)/'log',memory_bytes=1024**3,wall_seconds=.05)
            self.assertEqual(subprocess.run([sys.executable,'-c','pass']).returncode,0)
    def test_candidate_guard_precedes_allocation(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);data=fixture();save(d/'selected_geometry.json',data)
            with self.assertRaisesRegex(ValueError,'Candidate cell guard'):voxelize(data,d,{**config(),'max_candidate_cells':1})
            self.assertFalse((d/'occupied.int64.bin').exists())
    def test_occupied_guard_no_completed_result(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);save(d/'selected_geometry.json',fixture())
            with self.assertRaisesRegex(MemoryError,'Occupied-key guard'):voxelize(fixture(),d,{**config(),'max_occupied':1})
            self.assertFalse((d/'occupancy.json').exists())
    def test_layout_of_solid_block(self):
        keys=np.array([[i,j,k] for i in range(3) for j in range(3) for k in range(3)],dtype=np.int64)
        self.assertEqual(layout(keys)['boundary_coordinate_counts'],[2,2,2]);self.assertEqual(layout(keys)['canonical_cells'],27)
    def test_invalid_geometry_rejected(self):
        d=fixture();d['parts'][0]['triangles'][0]=[0,0,0]
        with self.assertRaisesRegex(ValueError,'Degenerate'):preflight(d,config())
if __name__=='__main__':unittest.main()
