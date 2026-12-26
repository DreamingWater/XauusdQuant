from pathlib import Path
import pandas as pd,numpy as np,msvcrt,sys,json
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
lock=open(R/'tick.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
def load(k):return pd.concat([pd.read_csv(R/f'{k}-{y}-{m:02}.csv') for y in range(2021,2026) for m in range(1,13)],ignore_index=True)
p=load('path')
a=pd.read_csv(R/'audit.csv').merge(p,on=['uid','h'],validate='1:1').sort_values('decision')
e=load('exit')
rules=['T15','T30','T60','stop','target','pair','tight','be','trail']
v=e.pivot(index=['uid','h'],columns='rule',values='net')[rules]
a=a.join(v,on=['uid','h'])
assert len(a)==4746 and np.allclose(a.T60,a.result)
payload=a[['uid','h','side','decision','level','atr','lrBuySell','gbBuySell']+rules+[str(i) for i in range(1,121)]].to_json(orient='values',double_precision=5)
html="""<!doctype html><meta charset=utf-8><title>黄金关键位 · 逐笔复核</title>
<style>body{background:#101c26;color:#e2edf3;font:16px system-ui;max-width:1100px;margin:4% auto;padding:15px}small,p{color:#a8bfcb}button,select,input{background:#203544;color:white;border:1px solid #48606a;border-radius:6px;padding:9px;margin:4px}svg{width:100%;background:#152632}text{fill:#acc2ce;font:14px system-ui}b{color:#57dfbc}section{display:flex;flex-wrap:wrap;gap:10px}article{padding:12px;background:#203544;min-width:85px}</style>
<small>V7.7C　/　2021 — 2025　/　XAUUSD</small><h1>关键位触及后的可平仓路径</h1>
<select id=h><option value=60>等待 1 分钟</option><option value=0>立即</option><option value=300>等待 5 分钟</option></select>
<select id=s><option value=1>做多</option><option value=-1>做空</option></select>
<select id=m><option value=0>全部</option><option value=6>逻辑回归</option><option value=7>LightGBM</option></select>
<button id=prev>上一笔</button><select id=pick></select><button id=next>下一笔</button>
<p id=info></p><svg viewBox="0 0 1040 350" id=chart></svg>
<p>横轴为决策后分钟数，纵轴为按交易方向计算的浮动盈亏（ATR）。每 30 秒取最近可平仓报价，已含买卖价差。图中不扣额外费用，退出判断使用完整 Tick。</p>
<h3>同一入场的九种净收益 · 基点</h3><section id=cards></section>
<p>模拟延迟 1 秒，另扣 3 基点。单独止损 1 ATR，单独止盈 1.5 ATR，组合使用这两个阈值，紧组合为 0.5 / 1。保本与跟踪在浮盈达到 1 ATR 后启动，跟踪回撤为 0.75 ATR。最迟 60 分钟退出。所有备选规则仅供诊断。</p>
<script>
const data=PAYLOAD,$=id=>document.getElementById(id),labels=['15 分钟','30 分钟','60 分钟','单独止损','单独止盈','组合','紧组合','保本','跟踪'];let rows
function refresh(){rows=data.filter(r=>r[1]==$('h').value&&r[2]==$('s').value&&($('m').value==0||r[$('m').value]));$('pick').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+new Date(r[3]).toISOString().slice(0,19).replace('T',' ')+' UTC</option>').join('');draw()}
function draw(){let i=+$('pick').value,r=rows[i],p=r.slice(17),a=Math.min(-1,...p),b=Math.max(1.5,...p),y=v=>300-270*(v-a)/(b-a),g=''
$('info').textContent=(i+1)+' / '+rows.length+'　信号 '+r[0]+'　关键位 '+r[4]+'　ATR '+r[5]
for(let v of [a,0,b])g+='<path d="M78 '+y(v)+' H1000" stroke="#517082"/><text x="8" y="'+y(v)+'">'+v.toFixed(2)+'</text>'
for(let t=0;t<=60;t+=10)g+='<text x="'+(78+t*15.3)+'" y="330">'+t+'</text>'
$('chart').innerHTML=g+'<polyline fill="none" stroke="#59dcbf" stroke-width="2.5" points="'+p.map((v,j)=>v===null?'':(78+(j+1)*7.65)+','+y(v)).join(' ')+'"/>'
$('cards').innerHTML=labels.map((l,j)=>'<article>'+l+'<br><b style="color:'+(r[8+j]<0?'#ff978b':'#59dcbf')+'">'+r[8+j].toFixed(2)+'</b></article>').join('')}
for(let k of ['s','h','m'])$(k).onchange=refresh
$('pick').onchange=draw
for(let [id,n] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('pick').value=(+$('pick').value+n+rows.length)%rows.length;draw()}
refresh()</script>"""
with (R/'viewer.html').open('x',encoding='utf8') as f:f.write(html.replace('PAYLOAD',payload))
print(len(json.loads(payload)),len(json.loads(payload)[0]))
