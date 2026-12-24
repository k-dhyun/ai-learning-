import pandas as pd
from pathlib import Path
o=Path('runs/behavior_v1')
df=pd.read_csv(o/'summary.csv')
q=df.pivot(index='month',columns='metric',values='reduction_pct')
html="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>상환 이력과 신용점수</title>
<style>body{background:#eef3f7;color:#19354a;font:16px/1.65 system-ui;word-break:keep-all;margin:0}main{max-width:860px;margin:24px auto;padding:12px}section,header{background:white;margin:12px 0;border-radius:18px;padding:clamp(16px,4vw,32px)}header{background:#11344c;color:white}header b{color:#85edcc}h1,h2{line-height:1.35;margin:6px 0 14px;letter-spacing:-.04em}h1{font-size:clamp(24px,4vw,34px)}h2{font-size:21px}p{margin:10px 0}button{border:0;border-radius:14px;background:#eaf0f5;color:#203c54;padding:8px 10px;font-weight:bold;margin:2px;cursor:pointer}button[aria-pressed=true]{background:#106b62;color:white}article{display:grid;grid-template-columns:110px 1fr 60px;align-items:center;margin:14px 0;gap:8px;font-size:14px}aside{background:#eff3f6;border-radius:4px}i{display:block;height:17px;border-radius:4px}small{color:#46647a}table{width:100%;font-size:14px;text-align:right;border-collapse:collapse;white-space:nowrap}td,th{padding:9px;border-bottom:1px solid #dce6ed}th{background:#edf3f8}strong{color:#007565}</style>
<main><header><b>주택담보대출 연구　/　후속 실험</b><h1>연체 기록을 알고 있으면<br>신용점수가 얼마나 더 필요할까?</h1>36개월 차에는 상환 이력을 알면 신용점수를 추가해서 얻는 순위 예측 개선폭이 <b>82.9% 줄었어요.</b> 그중 가장 큰 차이를 보인 정보는 과거 연체 이력이에요.</header>
<section><h2>어떤 정보를 이미 알고 있나요?</h2><p>최초 대출 조건은 모든 모델에 공통으로 넣었어요. 월차를 선택하면 어떤 정보를 추가했을 때 신용점수의 기여도가 얼마나 줄었는지 보여줘요.</p>"""
for t in q.index: html+=f'<button onclick="pick({t})" id="b{t}">{t}개월</button>'
for t,r in q.iterrows():
    html+=f'<div id="m{t}" class="panel" {"hidden" if t!=36 else ""}>'
    for k,name,color in [('balance','잔액 비율만','#8497b7'),('current','현재 연체만','#5272c2'),('late','누적 연체 이력','#1266ac'),('all','이력과 잔액 모두','#08786b')]:
        html+=f'<article>{name}<aside><i style="width:{r[k]}%;background:{color}"></i></aside><b>{r[k]:.1f}%</b></article>'
    s=df[df.month==t].set_index('metric')
    html+=f'<p><strong>{t}개월 차</strong>　신용점수로 얻은 AUC 개선폭이 상환 이력 없이 +{s.loc["none","delta"]:.4f}, 상환 이력과 잔액을 모두 알 때 +{s.loc["all","delta"]:.4f}예요.</p></div>'
html+='''<small>각 막대는 별도 실험이라 더하면 안 돼요. 누적 연체 이력에는 현재 상태, 최대 연체 단계, 연체 횟수·비율, 최장 연속 기간, 최근 3개월 연체 횟수가 들어가요. 잔액 비율은 현재 잔액을 최초 원금으로 나눈 값이에요.</small></section>
<section><h2>점수와 이력 중 한쪽만 쓸 수 있다면?</h2>비교한 다섯 시점 중 <strong>12개월 차</strong>에 처음으로 상환 이력 쪽이 앞섰어요. 두 정보를 함께 쓴 모델의 성능이 모든 시점에서 가장 높았어요.<div style="overflow:auto"><table><tr><th>월차</th><th>신용점수</th><th>상환 이력</th><th>둘 다</th><th>평가 대출</th></tr>'''
for t in q.index:
    s=df[df.month==t].set_index('metric')
    html+=f'<tr><td>{t}개월</td><td>{s.loc["none","with_score"]:.4f}</td><td>{s.loc["all","no_score"]:.4f}</td><td><strong>{s.loc["all","with_score"]:.4f}</strong></td><td>{s.n.iloc[0]:,}</td></tr>'
html+='''</table></div><p>숫자는 연체한 대출과 그렇지 않은 대출을 하나씩 뽑았을 때 연체한 쪽을 더 위험하게 평가할 확률을 나타내요. 0.5는 무작위 수준이고 1에 가까울수록 더 잘 구분해요.</p></section>
<section><h2>어떻게 계산했나요?</h2>감소율 = (1 − 상환 정보가 있을 때의 점수 기여도 ÷ 없을 때의 점수 기여도) × 100<p>점수 기여도는 신용점수를 넣고 뺀 두 XGBoost 모델의 ROC-AUC 차이예요. 감소율을 신용점수 정보 자체의 대체 비율이나 연체 확률 감소로 해석할 수 없어요.</p><small>Freddie Mac SFLLD · 첫 상환 예정월 2022년 1~7월 집단 · 이후 12개월 내 최초 90일 이상 연체 · 동일 평가 집단을 다시 사용한 탐색 분석 · 시드 3개 · 월차별 대출 단위 2,000회 재표집. 시점마다 남은 대출과 경제 상황이 달라져요.</small></section></main>
<script>function pick(t){document.querySelectorAll('.panel').forEach(e=>e.hidden=e.id!='m'+t);document.querySelectorAll('button').forEach(e=>e.setAttribute('aria-pressed',e.id=='b'+t))}pick(36)</script></html>'''
(o/'behavior.html').write_text(html)
