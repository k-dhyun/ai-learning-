from .data import convert,build,save
from pathlib import Path
import hashlib,json,fcntl
def prepare(files,c,stage,stamp):
    # 모델 변경 때 원본을 재파싱하지 않도록 데이터 정의만 별도로 버전 관리한다.
    params={k:c[k] for k in ('months','horizon','severity','sensitivity','train','val','test','release')}
    digest=hashlib.sha256(Path('src/data.py').read_bytes()+json.dumps([stamp,params],sort_keys=True).encode()).hexdigest()[:16]
    out=Path('data/processed')/digest
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'data.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    print(out,flush=True)
    if stage in ['prepare','panel'] and not (out/'prepare.done').exists():
        convert(files,out)
        save(out/'prepare.done',stamp)
    if stage=='panel' and not (out/'panel.done').exists():
        build(out,c)
        save(out/'panel.done',params)
    return out
