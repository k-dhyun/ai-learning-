import statistics
from collections import defaultdict

from PIL import Image, ImageDraw

from data import OUT, NAMES, read, table


def metrics(cm):
    classes = []
    for i,c in enumerate(NAMES):
        gt, pred, hit = int(cm[i].sum()), int(cm[:,i].sum()), int(cm[i,i])
        union = gt + pred - hit
        classes.append(dict(**{'class':c}, pixels=gt, iou=hit/union if union else None,
                            dice=2*hit/(gt+pred) if union else None))

    def mean(rows):
        values = [r['iou'] for r in rows if r['iou'] is not None]
        return statistics.mean(values) if values else None

    scores = dict(miou=mean(classes), foreground_miou=mean(classes[1:]),
                  pixel_accuracy=float(cm.trace()/cm.sum()))
    for row in classes:
        for k in ('iou','dice'):
            scores[k+'_'+row['class']] = row[k]
    return scores, classes


def chart(rows, path):
    canvas = Image.new('RGB',(820, 50+len(rows)*46),'#102438')
    draw = ImageDraw.Draw(canvas)
    draw.text((18,12),'SUIM   /   macro mIoU      0 - 100%     |     mean +/- sample SD',fill='white')
    for i,r in enumerate(rows):
        y = 42+i*46
        draw.text((18,y), f"{r['split']}  {r['mode']}  {r['condition']}",fill='white')
        mean = r['miou_mean']
        sd = r['miou_sd']
        draw.rectangle((180,y,680,y+16),fill='#253d52')
        draw.rectangle((180,y,180+500*mean,y+16),fill='#44d2bc')
        label = f'{100*mean:.2f}%' + (f' +/- {100*sd:.2f}' if sd is not None else '')
        draw.text((695,y),label,fill='white')
    canvas.save(path)


def summarize():
    groups = defaultdict(list)
    for path in sorted((OUT/'evaluations').glob('*/*/*/*/summary.json')):
        r = read(path)
        groups[r['split'],r['mode'],r['condition']].append(r)
    if not groups:
        raise SystemExit('No completed evaluations')
    runs = sum(groups.values(),[])
    if len({(r['manifest'],r['protocol']) for r in runs}) != 1:
        raise SystemExit('Incompatible splits or settings. Keep experiments in separate output folders.')
    folder = OUT/'reports'
    table(folder/'runs.csv',runs)
    result = []
    lines = ['# 수중 영상 색 보정과 분할 성능', '',
             '동일 전처리로 학습·평가한 matched와 원본 학습 모델의 입력만 바꾼 cross를 구분한다.',
             '동일한 seed 구성에서 A 대비 전체·객체 IoU 변화와 보정 비용을 함께 비교한다.', '',
             '|분할|실험|입력|시드|mIoU|표준편차|객체 mIoU|보정 ms|추론 ms|',
             '|---|---|---|---|---|---|---|---|---|']
    for (split,mode,cond), records in sorted(groups.items()):
        seeds = ','.join(map(str,sorted(r['seed'] for r in records)))
        row = dict(split=split,mode=mode,condition=cond,seeds=seeds)
        keys = ['miou','foreground_miou','pixel_accuracy','correction_ms','inference_ms','train_s']
        keys += [f'{metric}_{c}' for metric in ('iou','dice') for c in NAMES]
        for key in keys:
            if key not in records[0]:
                continue
            values = [r[key] for r in records if r[key] is not None]
            row[key+'_mean'] = statistics.mean(values) if values else None
            row[key+'_sd'] = statistics.stdev(values) if len(values)>1 else None
        result.append(row)
        values = [row[k] for k in ('miou_mean','miou_sd','foreground_miou_mean','correction_ms_mean','inference_ms_mean')]
        lines.append('|'+ '|'.join([split,mode,cond,seeds] + ['—' if v is None else f'{v:.4f}' for v in values])+'|')
    lines += ['', '## A 대비 평균 IoU 차이 (%p)', '',
              '|분할|실험|입력|전체|'+'|'.join(NAMES)+'|', '|---'*12+'|']
    baselines = {(r['split'],r['mode'],r['seeds']):r for r in result if r['condition']=='A'}
    for r in result:
        base = baselines.get((r['split'], r['mode'], r['seeds']))
        if not base or r['condition']=='A':
            continue
        keys = ['miou_mean'] + [f'iou_{c}_mean' for c in NAMES]
        diffs = ['—' if None in (r[k],base[k]) else f'{100*(r[k]-base[k]):+.2f}' for k in keys]
        lines.append('|'+'|'.join([r['split'],r['mode'],r['condition']]+diffs)+'|')
    lines += ['', '같은 분할·실험·시드 조합의 A가 있을 때만 차이를 표시한다. 양수는 개선을 뜻한다.']
    table(folder/'comparison.csv',result)
    chart(result,folder/'miou.png')
    lines += ['', '![mIoU](miou.png)', '', '## 해석과 한계', '',
              'comparison.csv에서 클래스별 IoU와 Dice를, evaluations에서 최저 IoU 사례를 확인한다.',
              '시드가 하나면 표준편차를 추정할 수 없다. 드문 범주와 작은 TEST 표본의 작은 차이는 일반화하기 어렵다.',
              '추론 시간은 장치와 동시 사용량에 영향을 받는다. 원본과 마스크 정렬 오차도 남을 수 있다.']
    (folder/'report.md').write_text('\n'.join(lines),encoding='utf8')
    from dashboard import build
    build(OUT)
    print(folder)
