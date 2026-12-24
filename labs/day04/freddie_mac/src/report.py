"""라이브러리 설치 없이도 검증 가능한 순위 지표와 대출 단위 재표집."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from .data import save

def ranks(y,p):
    # 동점 그룹을 한꺼번에 처리한다. 같은 점수인 양성·음성 쌍은 0.5점이다.
    order=np.argsort(-p,kind='stable')
    cuts=np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    yy=y[order]
    def calc(w=None,full=False):
        weight=np.ones(len(y)) if w is None else w[order]
        pos=np.add.reduceat(yy*weight,cuts)
        neg=np.add.reduceat((1-yy)*weight,cuts)
        P,N=pos.sum(),neg.sum()
        if not P or not N: return np.nan
        auc=((np.cumsum(pos)-.5*pos)*neg).sum()/(P*N)
        if not full: return auc
        ap=(pos*np.cumsum(pos)/np.cumsum(pos+neg)).sum()/P
        return dict(auc=auc,ap=ap,brier=np.mean((y-p)**2),
                    capture5=yy[:int(np.ceil(len(y)*.05))].sum()/P)
    return calc

def intervals(frames,n):
    # 모든 시점에 같은 대출별 가중치를 부여해 비교 쌍의 종속성을 보존한다.
    ids=pd.Index(pd.concat([f.id for f in frames.values()]).unique())
    prep={t:(ids.get_indexer(f.id),{g:ranks(f.y.to_numpy(),f[g].to_numpy()) for g in 'ABCD' if g in f})
          for t,f in frames.items()}
    def delta(weights):
        result={}
        for t,(ix,funcs) in prep.items():
            a={k:fn(weights[ix]) for k,fn in funcs.items()}
            result[f'history_{t}']=a['D']-a['C']
            if 'A' in a:
                result[f'base_{t}']=a['B']-a['A']
                result[f'reduction_{t}']=result[f'base_{t}']-result[f'history_{t}']
        if 3 in prep and 36 in prep: result['early_minus_late']=result['history_3']-result['history_36']
        return result
    rng=np.random.default_rng(17)
    point=delta(np.ones(len(ids)))
    reps=pd.DataFrame([delta(np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))) for _ in range(n)])
    table=reps.quantile([.005,.025,.975,.995]).T
    table.columns=['lo99','lo95','hi95','hi99']
    table['delta']=pd.Series(point)
    table['invalid']=reps.isna().sum()
    table['evidence']=np.where(table.lo99>0,'positive',np.where(table.hi99<0,'negative','uncertain'))
    table.loc[table.delta.isna(),'evidence']='undefined'
    return table

def report(out,c,kind,split,months):
    frames={}; metrics=[]; errors=[]; shap=[]
    root=out/(f'{kind}_{split}_'+'_'.join(map(str,months)))
    root.mkdir(exist_ok=True)
    for t in months:
        path=out/f'{kind}_{t}'
        allrows=pd.read_parquet(path/f'{split}.parquet')
        f=frames[t]=allrows[allrows.split==split]
        for part,sub in allrows.groupby('split'):
            for g in 'ABCD':
                if g not in sub: continue
                y=sub.y.to_numpy()
                v=ranks(y,sub[g].to_numpy())(full=True)
                seeds=[ranks(y,sub[f'{g}_{s}'].to_numpy())() for s in c['seeds']]
                metrics.append(dict(t=t,group=g,split=part,n=len(y),events=y.sum(),rate=y.mean(),
                                    seed_auc=seeds,sd=np.std(seeds),**(v if isinstance(v,dict) else {})))
        for band,sub in f.groupby('score_band'):
            errors.append(dict(t=t,band=band,n=len(sub),actual=sub.y.mean(),prediction=sub.D.mean(),
                               absolute_error=(sub.y-sub.D).abs().mean()))
        if split=='test':
            for p in path.glob('*.shap.json'):
                d=json.loads(p.read_text())
                shap.append((t,d))
    df=pd.DataFrame(metrics)
    df.to_csv(root/'metrics.csv',index=False)
    pd.DataFrame(errors).to_csv(root/'errors.csv',index=False)
    tab=intervals(frames,c['bootstrap'])
    tab.to_csv(root/'intervals.csv')
    fig,(ax,sub)=plt.subplots(2,1,figsize=(9,6),height_ratios=[3,1],layout='constrained')
    for key,label,color in [('history','With payment history','#00756a'),('base','Without history','#b15616')]:
        if f'{key}_{months[0]}' not in tab.index: continue
        z=tab.loc[[f'{key}_{t}' for t in months]]
        ax.plot(months,z.delta,'o-',label=label,color=color)
        ax.fill_between(months,z.lo95,z.hi95,color=color,alpha=.16)
    ax.axhline(0,color='grey',ls='--'); ax.legend()
    ax.set(xticks=months,ylabel='Change in ROC-AUC',title=f'{out.parent.name} | {kind} | {split} | paired 95% intervals')
    sub.axis('off')
    sub.table(cellText=[months,[len(f) for f in frames.values()],[f.y.sum() for f in frames.values()]],
              rowLabels=['Month','Loans','Events'],loc='center')
    fig.savefig(root/'contribution.png',dpi=150);plt.close(fig)
    if shap:
        fig,axes=plt.subplots(1,len(shap),figsize=(3*len(shap),4),sharey=True,squeeze=False,layout='constrained')
        for ax,(t,d) in zip(axes[0],shap):
            ax.scatter(d['score'],d['effect'],alpha=.5,s=8)
            ax.axhline(0,color='grey');ax.set(title=f'Month {t}',xlabel='Initial score')
        axes[0,0].set_ylabel('SHAP (log odds)')
        fig.suptitle(f'{out.parent.name} | {shap[0][1]["method"]}')
        fig.savefig(root/'shap.png',dpi=150);plt.close(fig)
    title='합성 자료 실행 점검 · 연구 결론에 사용 금지' if out.parent.name=='DEMO' else 'SFLLD 분석'
    lines=[f'# {title} · {kind} · {split}','','신용점수 포함 모델과 제외 모델의 ROC-AUC 차이를 비교했다.','',
           '|비교|차이|95% 구간|99% 구간|무효 반복|판정|','|---|---:|---|---|---:|---|']
    for k,r in tab.iterrows():
        verdict={'positive':'양의 차이 확인','negative':'음의 차이 확인','uncertain':'근거 불충분','undefined':'계산 불가'}[r.evidence]
        lines.append(f'|{k}|{r.delta:.4f}|{r.lo95:.4f} ~ {r.hi95:.4f}|{r.lo99:.4f} ~ {r.hi99:.4f}|{int(r.invalid)}|{verdict}|')
    lines+=['','![기여도](contribution.png)','',
            'history는 상환 기록을 반영한 차이, base는 최초 조건만 반영한 차이다. reduction은 base에서 history를 뺀 값이다. early_minus_late는 3개월과 36개월의 기여도 차이다.',
            '관측 집단과 경제 환경이 달라질 수 있어 인과관계와 정확한 만료 시점을 확정할 수 없다. 구간은 고정된 모델의 평가 표본 불확실성을 나타낸다.',
            '시드별 AUC와 사건 수는 metrics.csv, 점수 구간별 실제 연체율과 예측 오차는 errors.csv에 기록했다.']
    if shap: lines+=['','![신용점수 기여 방향](shap.png)']
    (root/'report.md').write_text('\n'.join(lines))
    print(root)
