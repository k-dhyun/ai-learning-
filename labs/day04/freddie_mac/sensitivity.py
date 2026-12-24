"""이미 확정한 테스트 예측에서 정상 완납을 제외하는 평가 집단 민감도 분석."""
import sys,json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np

def sensitivity(root,kind):
    data=root/'data'
    c=json.loads((root/'manifest.json').read_text())['config']
    groups=[]
    # 실행 연도와 첫 상환 연도는 다를 수 있으므로 전체 연도에서 해당 ID의 종료 월차를 찾는다.
    for p in sorted(data.glob('*_perf.parquet')):
        f=pd.read_parquet(p,columns=['id','m','exit'],filters=[('exit','==',1)])
        groups.append(f)
    exits=pd.concat(groups).groupby('id').m.min()
    rows=[]
    for t in c['months']:
        f=pd.read_parquet(root/f'{kind}_{t}/test.parquet').query("split=='test'")
        payoff=f.id.map(exits).between(t+1,t+c['horizon']) & f.y.eq(0)
        remain=f.loc[~payoff]
        effect=lambda group:roc_auc_score(group.y,group.D)-roc_auc_score(group.y,group.C)
        rows.append(dict(t=t,n=len(f),excluded=int(payoff.sum()),main=effect(f),without_payoff=effect(remain)))
    result=pd.DataFrame(rows)
    result.to_csv(root/'payoff_sensitivity.csv',index=False)
    print(result.to_string(index=False))

if __name__=='__main__':
    for arg in sys.argv[1:]:
        root=Path(arg)
        sensitivity(root,'xgb' if (root/'xgb_3').exists() else 'lstm')
