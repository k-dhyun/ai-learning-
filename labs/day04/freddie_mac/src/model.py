import json
from sklearn.metrics import roc_auc_score
import numpy as np
import pandas as pd
import torch
from torch import nn
from .data import BASE,HIST,save

def check(f,t,h):
    parts=[f[f.split==k] for k in ['train','val','test']]
    if f.id.duplicated().any(): raise ValueError('월차 안에서 대출 ID 중복')
    for a,b in zip(parts,parts[1:]):
        if len(a) and len(b) and a['first'].max()+t-1+h>=b['first'].min()+t-1:
            raise ValueError('시간 분할 누수')
    for a in parts[:2]:
        if a.y.nunique()!=2: raise ValueError('학습/검증 양성 또는 음성 표본 부족')

def matrix(f,group,lstm):
    # 모델에 허용한 열만 고른다. 전체 자료로 평균이나 범주 목록을 구하면 평가 정보가 샌다.
    cols=BASE+([] if lstm or group in 'AB' else HIST)+(['score'] if group in 'BD' else [])
    train=f.split.eq('train')
    x=f[cols].copy()
    for k in ['purpose','occ']:
        x[k]=pd.Categorical(x[k],categories=sorted(x.loc[train,k].dropna().unique()))
    x=pd.get_dummies(x,dtype=float)
    x=x.fillna(x[train].median()).fillna(0.)
    if lstm:
        x=(x-x[train].mean())/x[train].std().replace(0,1).fillna(1.)
    return x.astype('float32')

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        # 매월 두 값(연체 단계와 잔액 비율)을 읽고 마지막 기억에 최초 조건을 결합한다.
        self.rnn=nn.LSTM(2,32,batch_first=True)
        self.head=nn.Linear(32+n,1)
    def forward(self,x,seq):
        _,(h,_)=self.rnn(seq)
        return self.head(torch.cat((h[-1],x),1)).squeeze(1)

def checkpoints(limit):
    return sorted({max(1,limit//3),max(1,2*limit//3),limit})

def neural(x,f,c,seed,device,path,fit):
    torch.manual_seed(seed)
    # 모델 입력 크기가 달라져도 두 실험군의 배치 순서는 동일하게 유지한다.
    rng=np.random.default_rng(seed)
    net=Net(x.shape[1]).to(device)
    X=torch.tensor(x.values,device=device)
    S=torch.tensor(np.stack(f.sequence).reshape(len(f),-1,2),dtype=torch.float32,device=device)
    Y=torch.tensor(f.y.to_numpy(),dtype=torch.float32,device=device)
    train=np.flatnonzero(f.split=='train')
    b=c['batch']
    if fit:
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        loss=nn.BCEWithLogitsLoss()
        curve={}
        val=np.flatnonzero(f.split=='val')
        for epoch in range(c['epochs']):
            order=rng.permutation(train)
            for j in range(0,len(order),b):
                i=order[j:j+b]
                opt.zero_grad(set_to_none=True)
                # sigmoid를 적용하지 않는다. BCEWithLogitsLoss가 내부에서 안정적으로 계산한다.
                err=loss(net(X[i],S[i]),Y[i])
                err.backward()
                opt.step()
            print(path.name,epoch+1,float(err.detach()),flush=True)
            if epoch+1 in checkpoints(c['epochs']):
                # 두 실험군에서 같은 학습 횟수를 고르기 위해 검증 AUC를 저장한다.
                with torch.no_grad():
                    ps=torch.cat([net(X[i],S[i]).sigmoid() for i in np.array_split(val,max(1,int(np.ceil(len(val)/b))))])
                    curve[epoch+1]=roc_auc_score(f.y.values[val],ps.cpu().numpy())
                torch.save(net.state_dict(),path.with_suffix(f'.{epoch+1}.pt'))
        save(path.with_suffix('.curve'),curve)
        torch.save(net.state_dict(),path)
        return np.array(list(curve.values()))
    else:
        net.load_state_dict(torch.load(path.with_suffix(f'.{c["chosen"]}.pt'),map_location=device,weights_only=True))
    net.eval()
    with torch.no_grad():
        return torch.cat([net(X[j:j+b],S[j:j+b]).sigmoid() for j in range(0,len(X),b)]).cpu().numpy()

def tree(x,f,c,seed,device,path,fit,explain):
    import xgboost as xgb
    tr=f.split.eq('train')
    mdl=xgb.XGBClassifier(max_depth=3,learning_rate=.05,n_estimators=c['trees'],tree_method='hist',
        device=device,n_jobs=c['threads'],random_state=seed,subsample=.9,eval_metric='logloss')
    if fit:
        mdl.fit(x[tr],f.loc[tr,'y'])
        mdl.save_model(path)
    else:
        mdl.load_model(path)
        mdl.set_params(device=device)
    def dm(a): return xgb.DMatrix(a,nthread=c['threads'])
    booster=mdl.get_booster()
    if fit:
        val=f.split.eq('val')
        dv=dm(x[val])
        curve={n:roc_auc_score(f.loc[val,'y'],booster.predict(dv,iteration_range=(0,n))) for n in checkpoints(c['trees'])}
        save(path.with_suffix('.curve'),curve)
        return np.array(list(curve.values()))
    booster=booster[:c['chosen']]
    if explain:
        # 배경은 학습 표본만 쓴다. interventional TreeSHAP의 출력은 확률 변환 전 로그 오즈다.
        bg=x[tr].sample(min(64,int(tr.sum())),random_state=17)
        test=x[f.split.eq('test')]
        sample=test.sample(min(300,len(test)),random_state=17)
        try:
            import shap
        except ImportError:
            # 내장 TreeSHAP은 트리의 학습 경로 통계를 배경으로 사용한다.
            con=booster.predict(dm(sample),pred_contribs=True)[:,:-1]
            method='tree_path_dependent'
        else:
            con=shap.TreeExplainer(booster,data=bg,model_output='raw',feature_perturbation='interventional').shap_values(sample)
            method='interventional'
        save(path.with_suffix('.shap.json'),dict(method=method,importance=dict(zip(x.columns,np.abs(con).mean(0).tolist())),
            score=sample.score.tolist(),effect=con[:,x.columns.get_loc('score')].tolist()))
    return booster.predict(dm(x))

def run(out,c,t,kind,stage,device,groups):
    fit=stage=='train'
    split='val' if stage=='validate' else 'test'
    root=out/f'{kind}_{t}'
    root.mkdir(exist_ok=True)
    marker=root/'locked.json'
    if not fit and not marker.exists(): raise ValueError('학습 완료 전 평가 불가')
    if stage=='evaluate' and not (root/'val.parquet').exists(): raise ValueError('검증부터 진행')
    dest=root/f'{split}.parquet'
    if not fit and dest.exists(): return
    fs=sorted((out/'data').glob(f'panel_{t}_*.parquet'))
    if not fs: raise ValueError('월차 자료 없음')
    parts=['train','val']+(['test','extra'] if stage=='evaluate' else [])
    f=pd.concat([pd.read_parquet(p,filters=[('split','in',parts)]) for p in fs],ignore_index=True)
    check(f,t,c['horizon'])
    take=f.split.isin([split]+(['extra'] if stage=='evaluate' else []))
    if not fit and not (f.split==split).any(): raise ValueError(f'{split} 표본 없음')
    pred=f.loc[take,['id','first','split','y']].copy()
    pred['score_band']=f.loc[take,'score']//50*50
    c=dict(c)
    if not fit: c['chosen']=json.loads(marker.read_text())['chosen']
    for group in groups:
        x=matrix(f,group,kind=='lstm')
        names=[]
        for seed in c['seeds']:
            name=f'{group}_{seed}'
            path=root/(name+('.pt' if kind=='lstm' else '.ubj'))
            ok=root/(name+'.done')
            if fit and ok.exists() and path.exists(): continue
            if kind=='lstm':
                values=neural(x,f,c,seed,device,path,fit)
            else:
                values=tree(x,f,c,seed,device,path,fit,stage=='evaluate' and group=='D' and seed==c['seeds'][0])
            if not np.isfinite(values).all(): raise ValueError('예측값 오류')
            if fit: save(ok,dict(features=list(x.columns),seed=seed,device=device))
            else:
                pred[name]=values[take.to_numpy()]
                names.append(name)
        if not fit: pred[group]=pred[names].mean(axis=1)
    if fit:
        # 모든 군과 시드의 검증 AUC 평균을 최대화하는 공통 반복 수를 확정한다.
        curves=[json.loads((root/f'{g}_{seed}.curve').read_text()) for g in groups for seed in c['seeds']]
        scores={k:float(np.mean([row[k] for row in curves])) for k in curves[0]}
        chosen=int(max(scores,key=scores.get))
        save(marker,dict(groups=groups,config=c,chosen=chosen,validation_auc=scores))
    else:
        tmp=dest.with_suffix('.tmp')
        pred.to_parquet(tmp,index=False)
        tmp.replace(dest)
