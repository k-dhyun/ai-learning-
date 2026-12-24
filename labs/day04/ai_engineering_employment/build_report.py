from pathlib import Path
import base64,csv,json,re,html
root=Path(__file__).resolve().parent
o=root/'outputs'
def read(name):
    with (o/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
s=read('05_summary')
table=['| 전공 | 노출도 | 2024 | 자동화 | 기준 | 활용 |','|---|---:|---:|---:|---:|---:|']
for r in s:
    table.append('| '+r['전공']+' | '+f"{float(r['노출도']):.3f}"+' | '+' | '.join(f'{float(r[k]):.2f}' for k in ['관측2024','자동화우세','기준','활용우세'])+' |')
md=(root/'report_template.md').read_text(encoding='utf8').replace('{{TABLE}}','\n'.join(table))
(o/'report.md').write_text(md,encoding='utf8')
def inline(s):
    return re.sub(r'\[([^]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',html.escape(s)))
body=''
for block in md.split('\n\n'):
    if block.startswith('#'):
        for line in block.splitlines():
            n=len(line.split()[0])
            if n==1 or (n==2 and '국내 일반' not in line):
                body+=('</section>' if body else '')+f'<section><small>DAY 04　 /　 ENGINEERING　 +　 EMPLOYMENT　　 •　　 2015 — 2024</small>'
            body+=f'<h{n}>'+inline(line[n+1:])+f'</h{n}>'
    elif block.startswith('|'):
        body+='<table>'
        for i,line in enumerate(block.splitlines()):
            if i==1:continue
            body+='<tr>'+''.join('<td>'+inline(v.strip())+'</td>' for v in line.strip('|').split('|'))+'</tr>'
        body+='</table>'
    elif block.startswith('!'):
        alt,name=re.match(r'!\[(.*?)\]\((.+)\)',block).groups()
        body+=f'<img alt="{alt}" src="data:image/png;base64,'+base64.b64encode((o/name).read_bytes()).decode()+'">'
    elif block.startswith('- '):
        body+='<ul>'+''.join('<li>'+inline(line[2:])+'</li>' for line in block.splitlines())+'</ul>'
    else:body+='<p>'+inline(block)+'</p>'
css="""*{box-sizing:border-box}body{margin:0;background:#edf2f6;color:#152d43;font:15px/1.7 'Malgun Gothic',sans-serif;word-break:keep-all}section{max-width:900px;margin:24px auto;padding:5%;background:white;break-before:page}section:first-child{break-before:auto}small{color:#00756e;font-weight:700;letter-spacing:1px}h1{font-size:32px;line-height:1.35}h2{font-size:24px;border-bottom:2px solid #05867b;padding-bottom:10px}h1+h2{font-size:17px}h3,b,a{color:#006f6d}table{border-collapse:collapse;width:100%;font-size:90%}td{padding:6px;text-align:right;border-bottom:1px solid #dae1e8}td:first-child,section:first-child td{text-align:left}tr:first-child{background:#153751;color:white;font-weight:bold}img{display:block;max-width:100%;max-height:410px;margin:10px auto}ul{padding-left:16px}@page{size:A4;margin:15mm 16mm}@media print{body{font-size:9.7pt;line-height:1.55;background:white;-webkit-print-color-adjust:exact}section{margin:0;padding:0}h2{font-size:17pt}h1{font-size:22pt}img{max-height:91mm}td{padding:3.5px}h3{margin:12px 0 4px}p{margin:10px 0}}"""
(o/'report.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>공학계열 취업률 연구 보고서</title><style>'+css+'</style><body>'+body+'</section></body></html>',encoding='utf8')
template=root/'dashboard_template.html'
if template.exists():
    data={k:read(n) for k,n in dict(m='02_major_changes',y='02_trends',r='03_지역구분_majors',t='03_유형_majors',a='04_metrics',s='05_scenarios').items()}
    assert len(data['s'])==280 and len(data['m'])==20
    (o/'dashboard.html').write_text(template.read_text(encoding='utf8').replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/')),encoding='utf8')
    easy=root/'overview_template.html'
    if easy.exists():
        page=easy.read_text(encoding='utf8').replace('__DATA__',json.dumps(data,ensure_ascii=False).replace('</','<\\/'))
        page=page.replace('__REPORT__',base64.b64encode((o/'report.html').read_bytes()).decode())
        (o/'overview.html').write_text(page,encoding='utf8')
