"""원본, 개인별 예측, 체크포인트를 제외하고 연구 코드와 집계 자료만 묶는다."""
import sys,zipfile
from pathlib import Path
runs=[Path(p) for p in sys.argv[1:]]
summary=Path('results')/(runs[0]/'data').resolve().name
with zipfile.ZipFile(summary/'freddie_mac.zip','w',zipfile.ZIP_DEFLATED) as z:
    for pattern in ['*.py','src/*.py','tests/*.py','*.md','config.json','requirements.txt','run.sh','finish.sh','.gitignore']:
        for p in Path('.').glob(pattern):z.write(p,p.as_posix())
    for pattern in ['*.html','*.csv','*.md']:
        for p in summary.glob(pattern):z.write(p,'results/'+p.name)
    for r in runs:
        kind='xgb' if (r/'xgb_3').exists() else 'lstm'
        for p in r.glob('*.csv'):z.write(p,f'results/{kind}/'+p.name)
        for p in r.glob(kind+'_test_*/*'):
            if p.suffix in ['.md','.csv','.png']: z.write(p,f'results/{kind}/'+p.name)
with zipfile.ZipFile(summary/'freddie_mac.zip') as z:
    assert z.testzip() is None
    print('검증한 파일 수',len(z.namelist()))
