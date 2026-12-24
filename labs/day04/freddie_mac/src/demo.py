"""명세의 열 순서를 독립적으로 모사한 합성 자료. 성능 추정에는 사용하지 않는다."""
import zipfile
import numpy as np

def create(root):
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(911)
    for y in (2015,2020,2022,2025):
        p=root/f'sample_{y}.zip'
        if p.exists(): continue
        orig=[]; perf=[]
        for i in range(120):
            key=f'F{y%100}Q1{i:07d}'
            score=int(rng.integers(550,840))
            row=[score if i else 9999,y*100+1,'Y',205001,'',0,1,'P',80,35,200000,80,4.5,
                 'R','N','FRM','TX','SF','77000',key,'P',360,1]+['']*10
            orig.append('|'.join(map(str,row)))
            event=4+(i%45) if i%3==0 else 100
            for m in range(1,49 if y<2025 else 19):
                status=3 if m==event else int(rng.random()<(850-score)/2000)
                vals=[key,(y+(m-1)//12)*100+(m-1)%12+1,200000-300*m,f'{status:02}',m,360-m,'','','','']+['']*22
                perf.append('|'.join(map(str,vals)))
        with zipfile.ZipFile(p,'x',zipfile.ZIP_DEFLATED) as z:
            for k,lines in [('orig',orig),('perf',perf)]:
                z.writestr(f'sample_{k}_{y}.txt','\n'.join(lines))
