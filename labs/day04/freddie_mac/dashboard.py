"""검증된 두 모델의 집계표를 한 페이지에서 비교한다. 외부 통신 없이 동작한다."""
from pathlib import Path
import csv, sys, json, base64

def rows(p):
    with p.open(encoding="utf-8") as f:
        return [{k:float(v) for k,v in row.items() if k!="model"} for row in csv.DictReader(f)]

roots=[Path(x) for x in sys.argv[1:]]
out=Path('results')/(roots[0]/'data').resolve().name
out.mkdir(exist_ok=True,parents=True)
data={}
for r in roots:
    k='XGBoost' if (r/'xgb_3').exists() else 'LSTM'
    series=rows(r/'verified.csv')
    for field,name in [('pay','payoff_sensitivity'),('cap','capture')]:
        bymonth={v['t']:v for v in rows(r/(name+'.csv'))}
        for v in series: v[field]=bymonth[v['t']]
    assert [v['t'] for v in series]==[3,6,12,24,36]
    data[k]=series
    if k=='XGBoost':
        png=base64.b64encode((r/'xgb_test_3_6_12_24_36/shap.png').read_bytes()).decode()
assert len(data)==2 and all(a['n']==b['n'] and a['events']==b['events'] for a,b in zip(data['XGBoost'],data['LSTM']))
assert all(x['lo99']>0 for s in data.values() for x in s), '새 결과에 맞춰 결론을 재검토하세요'
html="""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>신용점수는 언제까지 도움이 될까? | 미국 주택담보대출 연구</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:#162c43;font:16px/1.65 "Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;word-break:keep-all;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:28px 24px 64px}nav,.row,.legend,.head{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
nav{font-size:13px;font-weight:bold;letter-spacing:.04em;margin-bottom:18px;color:#43566c}
header,section,details{border:1px solid #dfe6ed;background:white;border-radius:20px;margin-bottom:18px;padding:28px 32px}
header{background:#102f49;color:white;padding:34px 36px;display:grid;grid-template-columns:1fr 210px;gap:26px;align-items:center}
h1,h2,h3,p{margin:0}h1{font-size:clamp(27px,3.25vw,39px);line-height:1.32;letter-spacing:-.055em;margin:8px 0 14px}h2{font-size:23px;line-height:1.42;letter-spacing:-.045em}h3{font-size:17px;letter-spacing:-.03em}
header p{color:#e0eaf4;max-width:660px}header b,header strong{color:#8df1d1}header strong{font-size:50px;letter-spacing:-.06em;line-height:1.3;display:block}
header aside{border-left:1px solid #47667b;text-align:center;color:#cde1ed;font-size:14px}
.tag{color:#126a60;font-weight:bold;font-size:13px;letter-spacing:.04em;margin-bottom:5px}
p{color:#40556b;margin-top:8px}small{font-size:14px;color:#50657a}strong{color:#143752}
.legend{justify-content:flex-start;gap:18px;font-size:14px;font-weight:bold}.dot{display:inline-block;width:12px;height:12px;margin-right:6px;background:var(--c);border-radius:3px;vertical-align:middle}
.a{--c:#087c70}.b{--c:#435ccd}
.chart{margin:18px 0 14px;display:grid;gap:4px}
.chart button{display:grid;grid-template-columns:74px 1fr;gap:10px;align-items:center;border:1px solid transparent;width:100%;padding:7px 10px;border-radius:10px;text-align:left}
button{cursor:pointer;background:transparent;font:inherit;font-size:15px;color:inherit;border:none}button:focus-visible,summary:focus-visible{outline:3px solid #cf7900}
.chart button:hover{background:#f3f7fb}.chart button[aria-pressed=true]{background:#eaf6f3;border-color:#9bd9c9}
.bar{display:flex;align-items:center;height:21px;gap:9px;font-size:14px;font-weight:bold;color:var(--c)}
.bar i{display:block;height:13px;width:var(--w);background:var(--c);border-radius:0 4px 4px 0}
.bars{border-left:1px solid #bccad7;padding-right:88px}
.info{background:#f1f5fa;border-radius:12px;padding:16px 20px;margin-top:16px;color:#223e5a}
.info p{font-size:15px;margin-top:4px}.info b{color:#006c5d}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:16px}
.card{border-top:4px solid var(--c);padding:16px 18px;background:#f6f8fb;border-radius:10px}
.card strong{color:var(--c);font-size:26px;letter-spacing:-.04em}.num{display:flex;align-items:baseline;gap:10px;margin:10px 0 4px;font-size:22px;font-weight:bold}
.num span{display:flex;flex-direction:column;line-height:1.4}.num small{font-weight:400;font-size:13px}.num em{color:#8192a4;font-weight:400;font-style:normal}
.select{display:flex;gap:4px;flex-wrap:wrap;margin-top:14px}.select button{padding:7px 14px;border-radius:22px;background:#edf1f6;font-size:14px;font-weight:bold}.select button[aria-pressed=true]{background:#123a53;color:white}
details{padding:18px 28px;margin-bottom:10px}summary{font-weight:bold;cursor:pointer}details p,li{font-size:15px}details h3{margin-top:22px}
.scroll{overflow-x:auto;margin:8px 0 14px}table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;white-space:nowrap}th,td{padding:10px;border-bottom:1px solid #dbe4ed}th{background:#eef4fa}td:first-child,th:first-child{text-align:left}img{width:100%;min-width:800px}footer{font-size:13px;color:#566a7c;margin:22px 4px}a{color:#126463}
@media(max-width:720px){main{padding:16px 10px}section,details,header{padding:18px 15px;border-radius:14px}header,.grid{grid-template-columns:1fr}header{gap:14px}header aside{display:none}nav{font-size:11px;margin:0 4px 10px}h2{font-size:20px}.legend{gap:12px}.chart button{padding:6px 3px;grid-template-columns:53px 1fr;gap:5px;font-size:13px}.bar{gap:5px;font-size:12px}.bars{padding-right:68px}.select button{padding:6px 9px;font-size:13px}.info{padding:12px}p,body{font-size:15px}}
@media print{*{print-color-adjust:exact}section,header,details{break-inside:avoid}.select{display:none}}
</style></head>
<body><main>
<nav><span>미국 주택담보대출 연구</span><span>Freddie Mac　·　2015–2026</span></nav>
<header><div><b>연구 질문</b><h1>대출 당시 신용점수는<br>언제까지 연체 예측에 도움이 될까?</h1>
<p>두 모델 모두 <b>3년 뒤에도</b> 당시 점수를 알면 연체 위험이 높은 대출을 더 잘 가려냈어요. 다만 예측력의 개선폭은 3개월 차보다 작았어요.</p></div>
<aside>마지막으로 확인한 시점<strong>36개월</strong>그 이후는 아직 몰라요</aside></header>
<section><div class="head"><div><div class="tag">01　시간에 따른 변화</div><h2>신용점수를 알면 얼마나 더 잘 맞힐까?</h2></div>
<div class="legend"><span class="a"><i class="dot"></i>XGBoost</span><span class="b"><i class="dot"></i>LSTM</span></div></div>
<p>앞으로 1년 안에 90일 이상 연체할 대출과 그렇지 않은 대출을 하나씩 뽑아요. 신용점수를 알면 둘 중 더 위험한 쪽을 맞힐 확률이 얼마나 올라갈까요?</p>
<div id="chart" class="chart" aria-label="시점별 위험 순위 예측 개선폭"></div>
<small>막대가 길수록 신용점수가 더 많이 도움이 됐어요. 막대를 누르면 아래 예시도 바뀌어요.</small>
<div class="info" id="example" aria-live="polite"></div>
</section>
<section id="focus"><div class="tag">02　실제 연체 건수로 보기</div><h2>위험도 상위 5%만 확인하면 몇 건을 찾을까?</h2>
<p>이번에는 전체 대출 중 모델이 가장 위험하다고 판단한 5%만 골라요. 그 안에 실제 연체 건이 몇 건 들어 있는지 비교했어요.</p>
<div id="tabs" class="select" aria-label="관측 시점"></div>
<div id="cases" aria-live="polite"></div>
</section>
<section><div class="tag">03　결과 해석</div><h2>36개월은 신용점수의 만료일이 아니에요</h2>
<p>36개월은 이번에 확인한 마지막 시점이에요. XGBoost에서는 신용점수의 도움이 꾸준히 줄었지만, LSTM에서는 24개월보다 36개월에 더 커졌어요. 언제부터 쓸모가 없어지는지는 이 결과만으로 알 수 없어요.</p>
<p>시간이 지나면서 대출을 다 갚거나 이미 크게 연체한 경우가 빠져요. 경기 상황도 달라져서, 상환 이력이 쌓인 것만으로 변화의 원인을 설명할 수는 없어요.</p></section>
<details><summary>어떤 대출을 어떻게 비교했나요?</summary>
<p>미국 주택담보대출 575,000건의 월별 기록 24,492,422행을 확인했어요. 대출 1건이 여러 달에 등장하므로 행 수와 대출 수는 달라요.</p>
<ol><li>첫 상환 예정월을 1개월 차로 정했어요. 3·6·12·24·36개월 차마다 유지 중인 대출 중 이전에 90일 이상 연체하지 않은 건을 골랐어요.</li>
<li>이후 12개월 안에 처음 90일 이상 연체하는지 예측했어요. 예를 들어 3개월 차에는 4~15개월 차를 봐요.</li>
<li>각 시점에서 같은 대출 조건과 상환 기록을 사용하고, 최초 신용점수를 알려주는 경우와 알려주지 않는 경우를 비교했어요.</li></ol>
<p><strong>XGBoost</strong>는 연체 횟수나 최장 연체 기간처럼 요약한 정보를 사용해요. <strong>LSTM</strong>은 매달의 연체 단계와 잔액 비율을 순서대로 읽어요.</p>
<p>첫 상환 예정월 기준으로 2015~2018년 대출을 학습에, 2020년 대출을 모델 설정 선택에 사용했어요. 최종 성능은 2022년 1~7월에 상환을 시작하도록 예정된 별도 집단에서 평가했어요. 기록은 2026년 6월까지예요.</p></details>
<details><summary>정확한 수치와 신뢰구간 보기</summary>
<p>첫 그래프는 ROC-AUC의 차이에 100을 곱해 퍼센트포인트(%p)로 표시했어요. ROC-AUC가 0.5면 무작위 수준, 1이면 모든 연체 대출을 비연체 대출보다 높게 평가한 거예요. 동점은 절반으로 계산해요.</p>
<p>대출 ID를 기준으로 2,000회 다시 뽑아 비교했어요. 차이의 99% 신뢰구간 전체가 0보다 높으면 추가 예측력이 확인됐다고 봤어요. 36개월 XGBoost의 하한은 0에 가까워요.</p>
<div id="tables"></div><p>완납 제외 열은 같은 모델로 평가할 때 정상 완납 건을 뺀 뒤의 AUC 차이예요. 상위 5% 포착률은 실제로 연체한 전체 대출 중 상위 5%에 포함된 비율이에요.</p></details>
<details><summary>신용점수가 개별 예측에 미친 영향 보기 · SHAP</summary><p>점 하나가 대출 한 건이에요. 오른쪽일수록 신용점수가 높고, 가로선 위의 점은 신용점수가 해당 대출의 예측 위험을 높이는 방향으로 작용했다는 뜻이에요.</p>
<div class="scroll"><img alt="월차별 XGBoost 신용점수의 SHAP 기여도" src="data:image/png;base64,__PNG__"></div><small>시점별 XGBoost 평가 표본 300건 · 학습 배경 64건 · 시드 17 · 세로축은 로그 오즈 기여도</small></details>
<footer>자료　<a href="https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset">Freddie Mac SFLLD Sample</a>　·　모델별 세 번의 예측 확률을 평균했어요.</footer>
</main>
<script>
const data=__DATA__, groups=Object.keys(data), series=data.XGBoost;
const el=id=>document.getElementById(id), num=x=>x.toLocaleString('ko-KR'), pct=x=>(100*x).toFixed(1)+'%', point=x=>'+'+(x*100).toFixed(1)+'%p';
const buttons=(i,body,label)=>'<button type="button" data-idx="'+i+'" aria-label="'+label+'" onclick="selectMonth('+i+')">'+body+'</button>';
el('chart').innerHTML=series.map((v,i)=>buttons(i,'<b>'+v.t+'개월</b><span class="bars">'+groups.map((g,j)=>{
const d=data[g][i].delta;return '<span class="bar '+(j?'b':'a')+'"><i style="--w:'+d*1000+'%"></i>'+point(d)+'</span>'}).join('')+'</span>',v.t+'개월 '+groups.map(g=>g+' '+point(data[g][i].delta)).join(' '))).join('');
el('tabs').innerHTML=series.map((v,i)=>buttons(i,v.t+'개월',v.t+'개월 선택')).join('');
function selectMonth(i){
document.querySelectorAll('button[data-idx]').forEach(b=>b.setAttribute('aria-pressed',Number(b.dataset.idx)===i));
const v=series[i],cap=v.cap;
el('example').innerHTML='<strong>'+v.t+'개월 차 · XGBoost로 읽어 보기</strong><p>연체할 쪽을 더 위험하게 평가할 확률이 <b>'+(100*v.C).toFixed(2)+'%'+' → '+(100*v.D).toFixed(2)+'%'+'</b>로 올라갔어요. 두 확률의 차이를 반올림하면 <b>'+point(v.delta)+'</b>예요. %p는 두 퍼센트 값의 차이를 뜻해요.</p>';
el('cases').innerHTML='<p><strong>'+v.t+'개월 차 대출 '+num(v.n)+'건</strong> 중 이후 12개월 안에 실제로 90일 이상 연체한 대출은 <strong>'+v.events+'건</strong>이에요. 모델별로 위험도 상위 '+num(cap.budget)+'건을 확인했어요.</p><div class="grid">'+groups.map((g,j)=>{
const r=data[g][i].cap, d=r.D-r.C;
return '<div class="card '+(j?'b':'a')+'"><h3>'+g+'</h3><div class="num"><span><small>점수 제외</small>'+r.C+'건</span><em>→</em><span><small>점수 포함</small>'+r.D+'건</span></div><strong>'+Math.abs(d)+'건 '+(d>0?'더':'덜')+' 찾음</strong><p>전체 연체 '+v.events+'건 중 '+pct(r.D/v.events)+'를 찾았어요.</p></div>'}).join('')+'</div><div class="info">'+(i===4?'36개월 차에는 두 모델의 결과가 엇갈렸어요. 전체 순위를 더 잘 매겨도 상위 5% 안에서 더 많이 찾는다는 보장은 없어요. 두 변화 모두 95% 신뢰구간에 0이 포함돼 방향을 단정하기 어려워요.':'이 시점에서는 두 모델 모두 신용점수를 넣었을 때 더 많이 찾았어요. 36개월을 눌러 보면 두 모델의 결과가 엇갈려요.')+'</div>';
}
el('tables').innerHTML=groups.map(g=>'<h3>'+g+'</h3><div class="scroll"><table><tr><th>월차</th><th>점수 제외 AUC</th><th>점수 포함 AUC</th><th>차이</th><th>차이의 99% 구간</th><th>완납 제외</th><th>상위 5% 포착률</th></tr>'+data[g].map(r=>'<tr><td>'+r.t+'개월</td>'+[r.C,r.D,r.delta].map(v=>'<td>'+v.toFixed(4)+'</td>').join('')+'<td>'+r.lo99.toFixed(4)+' ~ '+r.hi99.toFixed(4)+'</td><td>'+r.pay.without_payoff.toFixed(4)+'</td><td>'+pct(r.cap.C/r.events)+' → '+pct(r.cap.D/r.events)+'</td></tr>').join('')+'</table></div>').join('');
selectMonth(0);
</script></html>"""
(out/'summary.html').write_text(html.replace('__PNG__',png).replace('__DATA__',json.dumps(data,allow_nan=False)),encoding='utf-8')
print(out/'summary.html')
<<<<<<< HEAD

=======

>>>>>>> 2eb36b6 (day04: 신용점수의 유효기간에 대한 연구)
