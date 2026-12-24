"""상위 5% 포착률의 차이. 주 분석을 보충하는 탐색적 비교다."""
from pathlib import Path
import pandas as pd,numpy as np,sys
def analyze(root,kind):
    rows=[]
    for t in [3,6,12,24,36]:
        f=pd.read_parquet(root/f'{kind}_{t}/test.parquet').query("split=='test'")
        y=f.y.to_numpy()
        n=len(f)
        k=int(np.ceil(.05*n))
        c,d=[np.argsort(-f[g].to_numpy(),kind='stable') for g in 'CD']
        def hits(order,w):
            # 재표집 중 한 대출이 여러 번 뽑히면 선발 한도 안에서만 횟수를 센다.
            mult=w[order]
            take=np.minimum(mult,np.maximum(k-np.cumsum(mult)+mult,0))
            return int(take@y[order])
        unit=np.ones(n,dtype=int)
        base,with_score=hits(c,unit),hits(d,unit)
        deltas=[]
        rng=np.random.default_rng(17)
        for _ in range(2000):
            w=np.bincount(rng.integers(n,size=n),minlength=n)
            if w@y: deltas.append((hits(d,w)-hits(c,w))/(w@y))
        lo,hi=np.quantile(deltas,[.025,.975])
        rows.append(dict(t=t,budget=k,events=y.sum(),C=base,D=with_score,
                         delta=(with_score-base)/y.sum(),lo95=lo,hi95=hi))
    a=pd.DataFrame(rows)
    a.to_csv(root/'capture.csv',index=False)
    print(a.to_string(index=False))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        root=Path(arg)
        analyze(root,'xgb' if (root/'xgb_3').exists() else 'lstm')
