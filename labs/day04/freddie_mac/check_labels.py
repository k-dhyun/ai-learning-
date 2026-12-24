"""모델에서 쓰는 target과 별도로 월별 자료를 집계해 최종 평가 정답과 입력을 대조한다."""
from pathlib import Path
import sys,pandas as pd,numpy as np

root=Path(sys.argv[1])
counts=[]
for t in (3,6,12,24,36):
    loans=events=0
    for p in sorted(root.glob(f'panel_{t}_*.parquet')):
        frame=pd.read_parquet(p,filters=[('split','==','test')]).set_index('id')
        if frame.empty: continue
        year=p.stem.split('_')[-1]
        b=pd.read_parquet(root/f'{year}_perf.parquet',columns=['id','m','status','exit','balance'])
        b=b[b.id.isin(frame.index)]
        past=b[b.m.between(1,t)]
        future=b[b.m.between(t+1,t+12)]
        assert past.groupby('id').size().eq(t).all()
        assert past.status.between(0,2).all() and past.exit.eq(0).all()
        assert frame['first'].between(2022*12,2022*12+6).all()
        # 독립 검사는 대출별로 미래 사건이 있던 ID 집합을 만든다.
        event_ids=set(future.loc[future.status.ge(3),'id'])
        assert event_ids==set(frame[frame.y.eq(1)].index)
        assert (set(future[future.m.eq(t+12)].id)|set(future[future.exit.eq(1)].id)|event_ids)==set(frame.index)
        # LSTM의 모든 과거 연체 단계와 XGBoost의 마지막 잔액 비율을 원자료와 비교한다.
        matrix=past.pivot(index='id',columns='m',values='status').reindex(frame.index)
        np.testing.assert_array_equal(matrix.values,np.stack(frame.sequence)[:,::2])
        balance=past[past.m.eq(t)].set_index('id').balance.reindex(frame.index)
        np.testing.assert_allclose(balance/frame.upb,frame.ratio,rtol=1e-6)
        loans+=len(frame);events+=len(event_ids)
    assert loans>0 and events>0
    counts.append(dict(t=t,n=loans,events=events))
print(pd.DataFrame(counts).to_string(index=False))
