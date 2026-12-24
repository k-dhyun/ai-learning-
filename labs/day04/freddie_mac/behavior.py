"""후속 탐색 실험. 확정된 기준 모델과 같은 조건으로 이력 변수 묶음만 교체한다."""
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from src.model import matrix,check,tree
from src.data import HIST
base=Path('runs/SFLLD/adabd2d039b17866')
out=Path('runs/behavior_v1')
out.mkdir(exist_ok=True)
months=[3,6,12,24,36]

def experiment(t):
    root=base/f'xgb_{t}'
    lock=json.loads((root/'locked.json').read_text())
    cfg=lock['config']
    # 검증 집단에서 이미 확정한 트리 수를 모든 비교군에 적용한다.
    cfg['chosen']=cfg['trees']=lock['chosen']
    f=pd.concat([pd.read_parquet(p,filters=[('split','in',['train','val','test'])])
                 for p in sorted((base/'data').glob(f'panel_{t}_*.parquet'))],ignore_index=True)
    check(f,t,12)
    mask=f.split.eq('test').to_numpy()
    prior=pd.read_parquet(root/'test.parquet').query("split=='test'").reset_index(drop=True)
    pd.testing.assert_frame_equal(f.loc[mask,['id','y','first']].reset_index(drop=True),prior[['id','y','first']])
    pred=prior[['id','y','A','B','C','D']].copy()
    groups={'late':HIST[:-1], 'balance':['ratio'], 'current':['current']}
    assert HIST==['current','maximum','late','fraction','run','recent','ratio']
    checks={}
    for g in 'CD':
        x=matrix(f,g,False)
        # 이전 결과와 테스트 행 순서, 특성 순서, 예측값까지 대조한다.
        for seed in cfg['seeds']:
            old=tree(x,f,cfg,seed,'cpu',root/f'{g}_{seed}.ubj',False,False)[mask]
            np.testing.assert_allclose(old,prior[f'{g}_{seed}'],rtol=1e-6)
        for k,cols in groups.items():
            m=x.drop(columns=[a for a in HIST if a not in cols])
            if g=='C': checks[k]=m
            else: pd.testing.assert_frame_equal(m.drop(columns='score'),checks[k])
            # 점수를 제거한 모델도 처음부터 재학습한다. 세 시드의 확률 평균을 비교한다.
            seeds=[]
            for seed in cfg['seeds']:
                p=out/f'{t}_{k}_{g}_{seed}.ubj'
                if not p.exists(): tree(m,f,cfg,seed,'cpu',p,True,False)
                seeds.append(tree(m,f,cfg,seed,'cpu',p,False,False)[mask])
            pred[k+g]=np.mean(seeds,axis=0)
    pred.to_parquet(out/f'pred_{t}.parquet',index=False)
    print(t,{k:round(roc_auc_score(pred.y,pred[k]),5) for k in pred.columns[2:]},flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as ex: list(ex.map(experiment,months))
