from pathlib import Path
import pandas as pd,numpy as np,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'signals.csv',parse_dates=['time']);z=pd.read_csv(R/'nodes.csv')
g=d[d.focus & (d.status=='test')]
m=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
css='<meta charset="utf-8"><style>body{max-width:1170px;margin:auto;padding:24px;color:#15324a;font:16px/1.8 Microsoft YaHei}table{font-size:14px;width:100%;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%;break-inside:avoid}section{display:grid;grid-template-columns:1fr 1fr;gap:8px}a{color:#076c73}</style>'
def plot(r):
 h=z[z.id==r.id];t=m.reindex(pd.date_range(r.time-pd.Timedelta(minutes=55),periods=36,freq='5min'))
 v=np.array([(t['bid_'+k]+t['ask_'+k])/2 for k in ['open','high','low','close']]).T
 top=np.nanmax(v);bot=np.nanmin(v)
 Y=lambda a:218-(a-bot)/(top-bot)*156
 X=lambda j:81+(11+j/5)*16
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 396" style="font:15px Microsoft YaHei;background:white"><text x="14" y="24">#{r.id}　E{r.event} {"空" if r.side<0 else "多"}　{str(r.time)[:16]} UTC　退出 {r.AvgMin:.0f} 分　{r.Avg:+.2f} bp　到期 {r.base:+.2f}</text>'
 for price in [top,(top+bot)/2,bot]:
  s+=f'<path d="M73 {Y(price)}h580" stroke="#ddd"/><text x="5" y="{Y(price)+5}">{price:.2f}</text>'
 for l,(o,b,a,c) in enumerate(v):
  if not np.isfinite(o+b+a+c):continue
  k='#008575' if c>o else '#d65639';x=81+l*16
  s+=f'<path stroke="{k}" d="M{x} {Y(a)}V{Y(b)}"/><rect fill="{k}" x="{x-5}" y="{min(Y(o),Y(c))}" width="10" height="{max(1,abs(Y(o)-Y(c)))}"/>'
 for j in [0,30,60,90,120]:
  s+=f'<text x="{X(j)-10}" y="245">{j}分</text>'
 for j,k in [(0,'#175ca6'),(r.AvgMin,'#984bb2')]:
  s+=f'<path stroke="{k}" stroke-width="2" stroke-dasharray="4 3" d="M{X(j)} 42V226"/>'
 s+='<text x="10" y="278">分钟</text><text x="10" y="308">续持预测 bp</text><text x="10" y="338">风险 %</text><text x="10" y="368">即平 bp</text>'
 for l,q in enumerate(h.itertuples()):
  k='#ad3f21' if q.minute==r.AvgMin else '#a9b4be' if q.minute>r.AvgMin else '#163550'
  for j,w in enumerate([q.minute,round(q.valueAvg,2),round(q.failAvg*100,1),round(q.exit,1)]):
   s+=f'<text x="{126+l*70}" y="{278+j*30}" fill="{k}">{w}</text>'
 s+='</svg>';ET.fromstring(s);return s
legend='上图用买卖两侧同名价的均值画 M5，绿涨红跌，空白为缺棒。蓝线为入场信号，紫线为退出决策。下表为相对到期的续持预测（到期减即平）、再亏至少 20 bp 的预测概率和即时退出净收益。灰字为退出后的假设观察。'
if __name__=='__main__':
 out=css+'<h1>V7.1 ｜ 185 条重点行情</h1>'+legend+'<p>'
 for e in [7,6,5,8,1,2,3,4]:out+=f'<a href="#e{e}"> E{e} </a>　'
 for e in [7,6,5,8,1,2,3,4]:
  out+=f'<h2 id="e{e}">E{e}</h2><section>'+''.join(plot(r) for r in g[g.event==e].itertuples())+'</section>'
 assert out.count('<svg')==185 and 'nan' not in out
 (R/'gallery.html').write_text(out,encoding='utf8')
 print('ok')
