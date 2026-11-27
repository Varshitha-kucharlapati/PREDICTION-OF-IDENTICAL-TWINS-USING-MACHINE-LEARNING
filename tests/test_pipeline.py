import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
import joblib
import pandas as pd
from demo import fixture
from features import transform
from train import fit, prepare, partitions
from app import predict, make_handler

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.p = Path(cls.tmp.name)
        fixture().to_csv(cls.p/'demo.csv', index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.report = fit(cls.p/'demo.csv', cls.p, demo=True)
        cls.bundle = joblib.load(cls.p/'twins.joblib')
        cls.values = {'age':25,'ht1':1.65,'ht2':1.67,'wt1':60,'wt2':62}
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()
    def test_swap(self):
        f=fixture(10); s=f.copy(); s[['ht1','ht2']]=f[['ht2','ht1']].to_numpy(); s[['wt1','wt2']]=f[['wt2','wt1']].to_numpy()
        pd.testing.assert_frame_equal(transform(f), transform(s))
    def test_validation(self):
        for x in [0, float('nan'), float('inf')]:
            f=fixture(1); f['ht1']=x
            with self.assertRaises(ValueError): transform(f)
    def test_training_prediction(self):
        self.assertTrue(self.report['demo']); o=predict(self.bundle,self.values)
        self.assertTrue(o['demo']); self.assertEqual(len(o['predictions']),2)
        for v in o['predictions'].values(): self.assertTrue(0<=v['mz_score']<=1)
    def test_split(self):
        df,_=prepare(self.p/'demo.csv'); X=transform(df)
        for a,b in partitions(X,df.target,df.fam,5): self.assertFalse(set(df.fam.iloc[a])&set(df.fam.iloc[b]))
    def test_conflicting_labels(self):
        f=fixture(); row=f.iloc[[0]].copy(); row['zyg']=3 if row.zyg.iloc[0]==1 else 1
        p=self.p/'conflict.csv'; pd.concat([f,row]).to_csv(p,index=False)
        with self.assertRaises(ValueError): prepare(p)
    def test_report(self):
        self.assertIn(self.report['selected_model'],self.report['models'])
        self.assertEqual(self.report['baseline']['balanced_accuracy'],.5)
        for v in self.report['models'].values():
            self.assertEqual(sum(map(sum,v['confusion_matrix'])),self.report['test_rows'])
    def test_http(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(self.bundle)); t=threading.Thread(target=server.serve_forever,daemon=True); t.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            with urllib.request.urlopen(base+'/health') as r: self.assertEqual(json.load(r)['mode'],'demo')
            with urllib.request.urlopen(base+'/') as r: self.assertIn(b'TwinPair',r.read())
            with urllib.request.urlopen(base+'/metrics') as r: self.assertTrue(json.load(r)['demo'])
            def request(v): return urllib.request.Request(base+'/predict',json.dumps(v).encode(),{'Content-Type':'application/json'})
            with urllib.request.urlopen(request(self.values)) as r: self.assertEqual(len(json.load(r)['predictions']),2)
            with self.assertRaises(urllib.error.HTTPError) as err: urllib.request.urlopen(request({'age':10}))
            self.assertEqual(err.exception.code,400)
        finally: server.shutdown(); server.server_close(); t.join()
if __name__=='__main__': unittest.main()
