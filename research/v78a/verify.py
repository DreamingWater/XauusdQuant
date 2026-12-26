from pathlib import Path
import sys,mistune,pandas as pd,numpy as np,re,zipfile
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
def r(k):return pd.read_csv(O/(k+'.csv'),dtype={'source_key':str},low_memory=False)
a=r('snapshot_audit');assert not a.duplicated(['source','source_key']).any()
for tag,table,key in [('V3','v3_trace','uid'),('box','box_geometry','D'),('R','R_geometry','id69')]:
 d=r(table);g=a[a.source==tag]
 keys=d[key].astype(str)
 if tag=='box':keys=keys+'_'+d.hours.astype(str)
 assert np.array_equal(keys.values,g.source_key.values)
 assert np.array_equal(d.D.values,g.decision_ms.values)
assert len(a)==131336 and a.year.between(2016,2025).all()
assert a.groupby('source').eligible_geometry.sum().to_dict()==dict(box=94850,V3=2504,R=128)
assert (a.loc[a.eligible_geometry,['space_raw','risk_raw','cushion']]>0).all().all()
assert r('annual').n.sum()==5728 and r('annual').bars.sum()==5725 and r('annual').ahead.sum()==1674
assert len(r('manifest'))==143 and len(r('ids'))==4578
assert r('box_audit').quoted.sum()==94850 and len(r('fields'))==18
s=(O/'report.md').read_text(encoding='utf-8-sig')
h=mistune.create_markdown(plugins=['table'])(s)
links=re.findall('href="(.*?)"',h)
assert all((O/k).is_file() for k in links)
h=h.replace('<table>','<section><table>').replace('</table>','</table></section>')
nav=[]
for i,k in enumerate(re.findall('<h2>(.*?)</h2>',h)):
 h=h.replace('<h2>'+k,f'<h2 id="s{i}">'+k)
 nav.append(f'<a href="#s{i}">'+['总表','母库','回踩','箱体与V3','风险','时间隔离','后续方案','文件'][i]+'</a>')
assert len(nav)==8
h=h.replace('</h1>','</h1><nav>'+'　'.join(nav)+'</nav>')
style="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.8A · 交易机会数据审计</title><style>
*{box-sizing:border-box}body{margin:0;background:#eef3f6;color:#18324a;font:17px/1.9 'Microsoft YaHei',sans-serif}main{max-width:1180px;background:white;margin:auto;padding:4% 5%}header,h2{color:#007164}h1{font-size:2em;line-height:1.4}h2{border-top:2px solid;padding-top:1em;margin-top:2em;font-size:1.4em}h3{font-size:1.18em}a{color:#175d97}main>p:first-of-type{background:#eef7f7;padding:1em;border-left:4px solid #128379}section{overflow:auto}table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.7}td,th{padding:9px;border-bottom:1px solid #d9e4eb}th{background:#183952;color:white;white-space:nowrap}tr:nth-child(even){background:#f4f7fa}li{margin:.45em 0}strong{color:#914316}@media print{body,main{padding:0;background:white;font-size:11pt}td,th{font-size:9pt;padding:4px}h2,h3{break-after:avoid}tr{break-inside:avoid}nav{display:none}*{print-color-adjust:exact}}</style><main><header>黄金 XAUUSD　/　2016–2025　/　只读数据审计</header>"""
(O/'report.html').write_text(style+h+'</main></html>',encoding='utf8')
with zipfile.ZipFile(O/'V78A.zip','w',zipfile.ZIP_DEFLATED) as f:
 for k in links+['report.html','report.md','verify.py']:f.write(O/k,k)
with zipfile.ZipFile(O/'V78A.zip') as f:assert f.testzip() is None
guard()
print('PASS',len(a),len(links),(O/'V78A.zip').stat().st_size)

