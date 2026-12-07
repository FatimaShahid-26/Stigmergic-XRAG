import csv
import json
import tempfile
import unittest
from pathlib import Path
import app as module

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_root = module.ROOT
        module.ROOT = Path(self.temp.name)
        self.client = module.app.test_client()
        self.csv(module.PRED, [{'query_id':'demo','method':'Demo','prediction_text':'SUCCESS','explanation':'Synthetic example'}])
        self.csv(module.FILES['metrics'], [{'method':'Demo','macro_f1':'0.5'}])
        self.csv(module.FILES['grounding'], [{'method':'Demo','claims':2,'supported':1,'contradicted':0,'insufficient':1,'not_assessable':0,'responses':1}])
        self.csv(module.FILES['optimization'], [{'method':'Demo','fitness':'0.5'}])
        self.write(module.EVID, json.dumps({'query_id':'demo','method':'Demo','target_startup':{},'historical_peers':[]})+'\n')
        self.write(module.REPEAT, json.dumps({'execution_complete':True}))
        self.write(module.CROSS, json.dumps({'execution_complete':False}))
    def tearDown(self):
        module.ROOT = self.old_root
        self.temp.cleanup()
    def write(self, name, text):
        p=module.ROOT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
    def csv(self,name,rows):
        p=module.ROOT/name;p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    def test_health(self):
        self.assertEqual(self.client.get('/api/health').status_code,200)
        (module.ROOT/module.EVID).unlink()
        self.assertEqual(self.client.get('/api/health').status_code,503)
    def test_overview(self):
        self.assertEqual(self.client.get('/api/overview').json['pooled_grounding'],0.5)
    def test_prediction(self):
        self.assertEqual(self.client.get('/api/prediction?query_id=demo&method=Demo').json['prediction']['prediction_text'],'SUCCESS')
        self.assertEqual(self.client.get('/api/prediction').status_code,400)
        self.assertEqual(self.client.get('/api/prediction?query_id=none&method=Demo').status_code,404)
    def test_tables_and_reliability(self):
        self.assertEqual(self.client.get('/api/tables/metrics').status_code,200)
        self.assertEqual(self.client.get('/api/tables/unknown').status_code,404)
        self.assertFalse(self.client.get('/api/reliability').json['cross']['execution_complete'])
if __name__=='__main__': unittest.main()
