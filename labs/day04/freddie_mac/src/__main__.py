"""python -m src 로 모든 단계를 같은 설정으로 실행한다."""
import sys,os,platform,subprocess,hashlib,json,argparse,fcntl
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
from . import data,demo
import torch

def environment():
    versions={}
    for lib in ['numpy','pandas','pyarrow','torch','matplotlib','xgboost','scipy','shap']:
        try: versions[lib]=version(lib)
        except PackageNotFoundError: versions[lib]=None
    return dict(host=platform.node(),python=sys.version,packages=versions,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)

def probe(device):
    print(environment(),flush=True)
    print('torch',device,torch.ones(3,device=device).sum())
    try: import xgboost as xgb
    except ImportError:
        print('XGBoost 미설치');return
    x=xgb.DMatrix([[0.],[1.]],label=[0,1])
    model=xgb.train({'device':device,'tree_method':'hist','nthread':2},x,2)
    print('XGBoost',json.loads(model.save_config())['learner']['generic_param']['device'],model.predict(x))

def main():
    parser=argparse.ArgumentParser()
    stages=['inspect','prepare','panel','train','validate','evaluate','report']
    parser.add_argument('stage',choices=['env','all',*stages])
    parser.add_argument('--config',default='config.json')
    parser.add_argument('--demo',action='store_true')
    parser.add_argument('--model',choices=['lstm','xgb','both'],default='both')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--raw')
    parser.add_argument('--device',choices=['cuda','cpu'])
    args=parser.parse_args()
    c=json.load(open(args.config))
    device=args.device or c['device']
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(c['threads'])
    if args.stage=='env': return probe(device)
    raw=Path(args.raw or os.getenv('SFLLD_RAW') or c['raw'])
    if args.demo:
        raw=Path('data/synthetic_v1')
        demo.create(raw)
        c.update(epochs=2,trees=5,release='synthetic',download_date='n/a')
    files=data.sources(raw)
    print('자료',raw.resolve(),'연도',list(files),'누락',sorted(set(range(2015,2027))-files.keys()))
    if not files: raise SystemExit('입력 파일 없음. --raw 경로 확인')
    # 원본·설정·코드·라이브러리가 바뀌면 새 폴더에서 실행해 이전 모델 재사용을 막는다.
    stamp={str(p):[p.stat().st_size,p.stat().st_mtime_ns] for pair in files.values() for p,_ in pair.values()}
    meta=dict(config=c,device=device,environment=environment(),inputs=stamp,pilot=args.pilot,
              source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src').glob('*.py')})
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:16]
    out=Path('runs')/('DEMO' if args.demo else 'SFLLD')/key
    out.mkdir(exist_ok=True,parents=True)
    lock=(out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    data.save(out/'manifest.json',meta)
    print(out,device,flush=True)
    months=[12] if args.pilot else c['months']
    for stage in stages if args.stage=='all' else [args.stage]:
        print(stage,flush=True)
        if stage=='inspect':
            data.save(out/'inventory.json',files)
            continue
        from .cache import prepare
        cache=prepare(files,c,stage,stamp)
        if not (out/'data').exists(): (out/'data').symlink_to(cache.resolve(),target_is_directory=True)
        if stage in ('prepare','panel'): continue
        if not (cache/'panel.done').exists(): raise ValueError('panel 필요')
        from .model import run
        from .report import report
        for kind in ['xgb','lstm'] if args.model=='both' else [args.model]:
            groups='CD' if kind=='lstm' or args.pilot else 'ABCD'
            if stage=='evaluate' and args.pilot: continue
            if stage=='report':
                report(out,c,kind,'val' if args.pilot else 'test',months)
                continue
            def one(t):
                print(stage,kind,t,flush=True)
                run(out,c,t,kind,stage,device,groups)
            if kind=='xgb' and device=='cpu' and stage=='train':
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=3) as pool:
                    list(pool.map(one,months))
            else:
                for t in months: one(t)
if __name__=='__main__': main()
