"""최종 집계표를 원격 개인 예측 자료에서 독립적으로 다시 계산한다."""
from pathlib import Path
import json,sys
from sklearn.metrics import roc_auc_score, average_precision_score
import pandas as pd
import numpy as np
from PIL import Image

def verify(root,kind):
    c=json.loads((root/'manifest.json').read_text())['config']
    months=c['months']
    full=root/(kind+'_test_'+'_'.join(map(str,months)))
    table=pd.read_csv(full/'metrics.csv').query("split=='test'")
    ci=pd.read_csv(full/'intervals.csv',index_col=0)
    results=[]
    for t in months:
        d=root/f'{kind}_{t}'
        fit=json.loads((d/'locked.json').read_text())
        assert fit['chosen']==int(max(fit['validation_auc'],key=fit['validation_auc'].get))
        v=pd.read_parquet(d/'val.parquet')
        z=pd.read_parquet(d/'test.parquet').query("split=='test'").copy()
        assert z.id.is_unique and set(v.id).isdisjoint(z.id)
        assert v['first'].max()+c['horizon']<z['first'].min()
        assert (z['first']//12==2022).all() and z['first'].max()<=2022*12+6
        src=pd.concat([pd.read_parquet(p,columns=['id','y','first'],filters=[('split','==','test')])
                       for p in sorted((root/'data').glob(f'panel_{t}_*.parquet'))],ignore_index=True)
        pd.testing.assert_frame_equal(src,z[['id','y','first']].reset_index(drop=True))
        for g in fit['groups']:
            row=table.query('t==@t and group==@g').iloc[0]
            assert len(z)==row.n and z.y.sum()==row.events
            assert z[g].between(0,1).all()
            np.testing.assert_allclose(z[g],z[[f'{g}_{s}' for s in c['seeds']]].mean(axis=1))
            np.testing.assert_allclose([roc_auc_score(z.y,z[g]),average_precision_score(z.y,z[g])],[row.auc,row.ap])
        if kind=='xgb':
            shap=json.loads((d/'D_17.shap.json').read_text())
            assert len(shap['score'])==300 and np.isfinite(shap['effect']).all()
            assert shap['method']=='interventional'
        for g in ('AC' if kind=='xgb' else 'C'):
            for seed in c['seeds']:
                cols=lambda k:json.loads((d/f'{k}_{seed}.done').read_text())['features']
                high=cols(chr(ord(g)+1))
                assert 'score' in high and [col for col in high if col!='score']==cols(g) and 'score' not in cols(g)
        r=ci.loc[f'history_{t}']
        auc0,auc1=roc_auc_score(z.y,z.C),roc_auc_score(z.y,z.D)
        assert np.isclose(auc1-auc0,r.delta)
        results.append(dict(model=kind,t=t,n=len(z),events=int(z.y.sum()),C=auc0,D=auc1,
                            delta=r.delta,lo99=r.lo99,hi99=r.hi99,chosen=fit['chosen']))
    assert ci.invalid.sum()==0
    for png in full.glob('*.png'):
        with Image.open(png) as im: im.verify()
    return pd.DataFrame(results)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        root=Path(arg)
        kind='xgb' if (root/'xgb_3').is_dir() else 'lstm'
        frame=verify(root,kind)
        print(frame.to_string(index=False))
        frame.to_csv(root/'verified.csv',index=False)
