"""월별 이력은 연도 단위로 처리한다. 미래 열은 정답 생성 함수에서만 사용한다."""
from pathlib import Path
import zipfile, re, json
from collections import Counter
import numpy as np
import pandas as pd

# Freddie Mac Standard 파일의 첫 열을 0으로 센다. 두 번째 점수(VantageScore)는 제외한다.
ORIG={0:'score',1:'first',7:'occ',9:'dti',10:'upb',11:'ltv',12:'rate',
      19:'id',20:'purpose',21:'term',22:'borrowers'}
PERF={0:'id',1:'month',2:'balance',3:'status',4:'age',8:'exit',9:'exit_date'}
BASE=['dti','upb','ltv','rate','term','borrowers','purpose','occ']
HIST=['current','maximum','late','fraction','run','recent','ratio']
def month(v):
    y,m=divmod(int(v),100)
    if not (1900<=y<=2100 and 1<=m<=12):
        raise ValueError(f'잘못된 연월 {v}')
    return y*12+m-1

def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str))
    tmp.replace(path)

def sources(raw):
    files={}
    for p in sorted(Path(raw).rglob('*')):
        if p.suffix.lower() not in ('.zip','.txt','.csv'): continue
        names=zipfile.ZipFile(p).namelist() if p.suffix.lower()=='.zip' else [p.name]
        for name in names:
            n=Path(name).name.lower()
            if not n.endswith(('.txt','.csv')): continue
            y=re.search('20(1[5-9]|2[0-6])',n+' '+p.name)
            k='orig' if 'orig' in n else 'perf' if 'perf' in n or 'svcg' in n else ''
            if not y or not k: continue
            pair=files.setdefault(int(y[0]),{})
            if k in pair: raise ValueError(f'중복 원본 {p} {k}')
            pair[k]=(p,name)
    return files

def read(pair,k,audit):
    p,name=pair[k]
    def stream():
        return zipfile.ZipFile(p).open(name) if p.suffix.lower()=='.zip' else p.open('rb')
    fields=ORIG if k=='orig' else PERF
    with stream() as f:
        width=len(f.readline().rstrip(b'\r\n').split(b'|'))
    audit[k]=dict(file=str(p),member=name,columns=width)
    if width not in ((31,33) if k=='orig' else (32,35)):
        raise ValueError(f'{name} 열 수 {width} 확인 필요. 배포판 명세 대조 후 진행')
    with stream() as f:
        data=pd.read_csv(f,sep='|',header=None,usecols=list(fields),encoding='latin1',
                         dtype=str,keep_default_na=False,quoting=3).rename(columns=fields)
    for c in data: data[c]=data[c].str.strip()
    audit[k]['rows']=len(data)
    if data.id.eq('').any() or data.duplicated(['id'] if k=='orig' else ['id','month']).any():
        raise ValueError(f'{name} 식별자 누락 또는 중복')
    return data

def convert(files,out):
    seen=set()
    for y,pair in files.items():
        if len(pair)!=2: raise ValueError(f'{y} 실행 또는 월별 파일 누락')
        audit={}
        a=read(pair,'orig',audit)
        b=read(pair,'perf',audit)
        if seen.intersection(a.id): raise ValueError('연도 간 중복 ID')
        seen.update(a.id)
        for c in ['score','dti','ltv','upb','rate','term','borrowers']:
            a[c]=pd.to_numeric(a[c].replace('',np.nan),errors='raise')
        a.loc[a.score.eq(9999),'score']=np.nan
        if (a.score.notna() & ~a.score.between(300,850)).any(): raise ValueError('점수 범위 오류')
        for c,code in [('ltv',999),('dti',999),('borrowers',99)]:
            a.loc[a[c].eq(code),c]=np.nan
        a[['occ','purpose']]=a[['occ','purpose']].replace({'9':'unknown','':'unknown'})
        a['first']=a['first'].map(month)
        if not (a.upb>0).all(): raise ValueError('최초 잔액 확인 필요')
        audit.update(first_report=b.month.min(),last_report=b.month.max(),
                     unmatched=int((~b.id.isin(a.id)).sum()),without_history=int((~a.id.isin(b.id)).sum()),
                     missing=a.isna().sum().to_dict(),status=b.status.value_counts().to_dict())
        if audit['unmatched']: raise ValueError(f'미연결 월별 행 {audit}')
        b['month']=b.month.map({x:month(x) for x in b.month.unique()})
        b['balance']=pd.to_numeric(b.balance.replace('',np.nan))
        b['exit']=b.exit.replace('','0').astype(int)
        b['status']=b.status.replace({'RA':'-2','XX':'-1','':'-1'}).astype(int)
        if not b.status.between(-2,99).all(): raise ValueError('연체 코드 오류')
        b['m']=b.month-b.id.map(a.set_index('id')['first'])+1
        audit['age_mismatch']=int((pd.to_numeric(b.age,errors='coerce')!=b.m).sum())
        if len(b)!=audit['perf']['rows']: raise ValueError('결합 행 수 오류')
        a.to_parquet(out/f'{y}_orig.parquet',index=False)
        b.to_parquet(out/f'{y}_perf.parquet',index=False)
        save(out/f'{y}_audit.json',audit)
        print(y,audit,flush=True)

def target(s,z,t,c):
    # 0부터 시작하는 배열에서 s[t]가 예측 다음 달이다. 사건이 먼저면 뒤의 누락은 무관하다.
    for i in range(t,t+c['horizon']):
        if i>=len(s): return 'gap'
        if s[i]==-2: return 1 if c['sensitivity']=='ra' else 'RA'
        if s[i]<0: return 'gap'
        if s[i]>=c['severity']: return 1
        if z[i]==1: return 'payoff' if c['sensitivity']=='exclude_payoff' else 0
        if z[i]!=0: return 'other_exit'
    return 0

def cohort(first,t,end,c):
    if first+t+c['horizon']-1>end: return 'immature'
    for part in ('train','val','test'):
        if first//12 in c[part]:
            if part=='test' and first+max(c['months'])+c['horizon']-1>end: return 'extra'
            return part
    return 'extra' if first//12>max(c['test']) else 'gap'

def features(s,b,t):
    # 과거 구간만 잘라서 연속 연체 길이를 계산한다.
    h=s[:t]
    late=h>0
    run=best=0
    for v in late:
        run=run+1 if v else 0
        best=max(best,run)
    return [h[-1],h.max(),late.sum(),late.mean(),best,late[-3:].sum(),b[t-1]]

def build(out,c):
    audits=sorted(out.glob('*_audit.json'))
    end=max(month(json.loads(p.read_text())['last_report']) for p in audits)
    width=max(c['months'])+c['horizon']
    for path in audits:
        year=path.name[:4]
        a=pd.read_parquet(out/f'{year}_orig.parquet').set_index('id')
        b=pd.read_parquet(out/f'{year}_perf.parquet')
        b=b[b.m.between(1,width)]
        # 행 순서 대신 달력 월차로 배치한다. 누락 월을 건너뛰면 미래 정보가 입력에 섞인다.
        ix=(a.index.get_indexer(b.id),b.m.to_numpy(dtype=int)-1)
        S=np.full((len(a),width),-1,dtype=np.int16)
        Z=np.zeros_like(S)
        B=np.full(S.shape,np.nan,dtype=np.float32)
        S[ix]=b.status; Z[ix]=b.exit; B[ix]=b.balance
        B/=a.upb.to_numpy()[:,None]
        for t in c['months']:
            stats=Counter(total=len(a))
            rows=[]
            for j,(first,score) in enumerate(zip(a['first'],a.score)):
                part=cohort(first,t,end,c)
                s,z,r=S[j],Z[j],B[j]
                stats[part+'_population']+=1
                if pd.isna(score): stats['no_score']+=1; continue
                stats['score_known']+=1
                if (s[:t]<0).any() or not np.isfinite(r[:t]).all(): stats['missing_history']+=1; continue
                stats['complete']+=1
                if z[:t].any() or s[:t].max()>=c['severity']: stats['prior_event_or_exit']+=1; continue
                stats['eligible']+=1
                if part in ('immature','gap'): continue
                y=target(s,z,t,c)
                if isinstance(y,str): stats[y]+=1; continue
                stats['labeled']+=1; stats['events']+=y
                rows.append([j,part,y,*features(s,r,t)])
            save(out/f'{year}_{t}_flow.json',stats)
            if not rows: continue
            f=pd.DataFrame(rows,columns=['j','split','y',*HIST])
            ids=f.pop('j').to_numpy()
            f=pd.concat([a.iloc[ids].reset_index(),f],axis=1)
            f['sequence']=list(np.stack([S[ids,:t],B[ids,:t]],axis=2).astype('float32').reshape(len(ids),-1))
            f.to_parquet(out/f'panel_{t}_{year}.parquet',index=False)
        print('panel',year,flush=True)
