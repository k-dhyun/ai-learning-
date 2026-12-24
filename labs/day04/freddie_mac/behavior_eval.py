"""월차별 동일 대출에 같은 가중치를 적용한 짝지은 부트스트랩. 각 구간은 탐색용이다."""
from behavior import out,base,months
from src.report import ranks
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from concurrent.futures import ThreadPoolExecutor
pairs={'none':('A','B'),'current':('currentC','currentD'),'late':('lateC','lateD'),
       'balance':('balanceC','balanceD'),'all':('C','D')}
def evaluate(t):
    f=pd.read_parquet(out/f'pred_{t}.parquet')
    funcs={k:ranks(f.y.to_numpy(),f[k].to_numpy()) for k in f.columns[2:]}
    rng=np.random.default_rng(17)
    def run(w):
        a={k:fun(w) for k,fun in funcs.items()}
        d={g:a[j]-a[i] for g,(i,j) in pairs.items()}
        return dict(**d,**{'loss_'+k:d['none']-v for k,v in d.items()},
                    late_vs_balance=d['balance']-d['late'],late_vs_current=d['current']-d['late'],
                    history_vs_score=a['C']-a['B'])
    central=run(np.ones(len(f)))
    for k,fun in funcs.items(): assert np.isclose(fun(),roc_auc_score(f.y,f[k]))
    refs=pd.read_csv(base/'xgb_test_3_6_12_24_36/intervals.csv',index_col=0)
    assert np.isclose(central['loss_all'],refs.loc[f'reduction_{t}','delta'])
    # 2,000회 안에서 점수 포함·제외와 다른 모든 변수군의 대출 ID를 똑같이 뽑는다.
    samples=pd.DataFrame([run(np.bincount(rng.integers(len(f),size=len(f)),minlength=len(f))) for _ in range(2000)])
    assert samples.notna().all().all()
    records=[]
    for k,v in central.items():
        lo,hi=samples[k].quantile([.025,.975])
        r=dict(month=t,n=len(f),events=f.y.sum(),metric=k,delta=v,lo95=lo,hi95=hi)
        if k in pairs:
            a,b=pairs[k]
            r.update(no_score=funcs[a](),with_score=funcs[b](),reduction_pct=100*(1-v/central['none']))
        records.append(r)
    return records
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=pd.DataFrame([r for rows in pool.map(evaluate,months) for r in rows])
    results.to_csv(out/'summary.csv',index=False)
    print(results.round(5).to_string(index=False))
