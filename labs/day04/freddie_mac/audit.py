"""검증된 원본 캐시를 개인 식별자 없는 집계표로 요약한다."""
from pathlib import Path
import sys,json
import pandas as pd
root=Path(sys.argv[1])
if not (root/'panel.done').exists(): raise SystemExit('월차별 자료 생성 완료 후 실행')
dest=Path('results')/root.name
dest.mkdir(exist_ok=True,parents=True)
audits=[]
for p in sorted(root.glob('*_audit.json')):
    d=json.loads(p.read_text())
    audits.append(dict(year=p.name[:4],loans=d['orig']['rows'],records=d['perf']['rows'],
            end=d['last_report'],unmatched=d['unmatched'],without_history=d['without_history'],
            missing_score=d['missing']['score'],age_mismatch=d['age_mismatch']))
a=pd.DataFrame(audits)
a.to_csv(dest/'quality.csv',index=False)
print(a.to_string(index=False))
print(a.iloc[:,[1,2,4,5,6,7]].sum())
flows=[]
for p in root.glob('*_flow.json'):
    y,t,_=p.stem.split('_')
    flows.append(dict(year=int(y),t=int(t),**json.loads(p.read_text())))
pd.DataFrame(flows).fillna(0).sort_values(['year','t']).to_csv(dest/'flow.csv',index=False)
parts=[]
for p in root.glob('panel_*_*.parquet'):
    _,t,y=p.stem.split('_')
    a=pd.read_parquet(p,columns=['split','y','first','id'])
    a['t']=int(t)
    parts.append(a)
table=pd.concat(parts,ignore_index=True)
assert not table.duplicated(['id','t']).any()
g=table.groupby(['t','split']).y.agg(['size','sum','mean'])
print(g)
g.to_csv(dest/'counts.csv')
table.groupby(['t','split',table['first']//12]).y.agg(['size','sum','mean']).to_csv(dest/'cohorts.csv')
