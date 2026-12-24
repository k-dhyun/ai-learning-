import unittest,json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from src import data,model,demo,report
from sklearn.metrics import roc_auc_score,average_precision_score

class Tests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads(Path('config.json').read_text())
        self.s=np.zeros(49,int)
        self.z=self.s.copy()

    def target(self):
        return data.target(self.s,self.z,3,self.c)

    def test_boundary(self):
        for m,y in [(4,1),(15,1),(16,0)]:
            self.s[:]=0
            self.s[m-1]=3
            self.assertEqual(self.target(),y)

    def test_payoff(self):
        self.z[5]=1
        self.s[6]=3
        self.assertEqual(self.target(),0)
        self.c['sensitivity']='exclude_payoff'
        self.assertEqual(self.target(),'payoff')

    def test_unknown(self):
        self.s[5]=-1
        self.assertEqual(self.target(),'gap')
        self.s[5]=-2
        self.assertEqual(self.target(),'RA')
        self.c['sensitivity']='ra'
        self.assertEqual(self.target(),1)

    def test_calendar(self):
        self.assertEqual(data.month(202501)-data.month(202412),1)
        self.assertEqual(data.cohort(data.month(202207),36,data.month(202606),self.c),'test')
        self.assertEqual(data.cohort(data.month(202208),36,data.month(202606),self.c),'immature')

    def test_future(self):
        b=np.ones(49)
        expected=data.features(self.s,b,3)
        self.s[3:]=3;b[3:]=0
        self.assertEqual(data.features(self.s,b,3),expected)

    def test_metrics(self):
        y=np.array([0,1,1,0,0])
        p=np.array([.5,.5,.9,.1,.7])
        v=report.ranks(y,p)(full=True)
        self.assertAlmostEqual(v['auc'],roc_auc_score(y,p))
        self.assertAlmostEqual(v['ap'],average_precision_score(y,p))
        self.assertTrue(np.isnan(report.ranks(y*0,p)()))

    def test_bootstrap(self):
        a=pd.DataFrame(dict(id=list('abcd'),y=[0,1,0,1],C=[1,2,3,4],D=[0,1,0,1]))
        tab=report.intervals({3:a,36:a.iloc[::-1]},100)
        self.assertEqual(tab.loc['early_minus_late','hi99'],0)

    def test_pipeline(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            demo.create(root)
            data.convert(data.sources(root),root)
            pf=root/'2015_perf.parquet'
            b=pd.read_parquet(pf)
            key=b.id.iloc[48]
            b.loc[(b.id==key)&(b.m==3),'status']=3
            b.to_parquet(pf)
            data.build(root,self.c)
            f=pd.concat([pd.read_parquet(p) for p in root.glob('panel_3_*.parquet')],ignore_index=True)
            self.assertNotIn(key,f.id.tolist())
            self.assertFalse(f.score.isna().any())
            self.assertEqual(f.iloc[0].upb,200000)
            self.assertEqual(f.iloc[0].occ,'P')
            model.check(f,3,12)
            for nn in [True,False]:
                pd.testing.assert_frame_equal(model.matrix(f,'D',nn).drop(columns='score'),model.matrix(f,'C',nn))
            with self.assertRaises(ValueError): model.check(pd.concat([f,f]),3,12)
            f.loc[f.split=='val','first']=data.month(201501)
            with self.assertRaises(ValueError): model.check(f,3,12)
