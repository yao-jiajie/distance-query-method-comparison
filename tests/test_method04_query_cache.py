import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'methods/method_04_lse'))
from runner import bind_query_cache


class QueryCacheIdentityTest(unittest.TestCase):
    def test_field_binary_and_query_options_invalidate_plans_but_margin_does_not(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary);field=directory/'field';field.mkdir()
            metadata=field/'field.json';metadata.write_text('{"beta":1}')
            binary=directory/'binary';binary.write_bytes(b'version-one')
            cfg={'query_plan_persistence':True,'query_region_cell_size_m':.05,
                 'environment_margin_m':.010}
            def identity(config):
                request={};bind_query_cache(request,config,field,binary)
                return request['query_plan_cache_identity']
            original=identity(cfg)
            self.assertEqual(original,identity({**cfg,'environment_margin_m':.012}))
            self.assertNotEqual(original,identity({**cfg,'query_region_cell_size_m':.02}))
            metadata.write_text('{"beta":2}')
            self.assertNotEqual(original,identity(cfg))
            metadata.write_text('{"beta":1}');binary.write_bytes(b'version-two')
            self.assertNotEqual(original,identity(cfg))
            request={};bind_query_cache(request,{'query_plan_persistence':False},field,binary)
            self.assertEqual(request,{})
            self.assertFalse((directory/'plans').exists())


if __name__=='__main__':unittest.main()
