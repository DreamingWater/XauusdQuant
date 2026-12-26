from fitdata import *
import xml.etree.ElementTree as ET
m=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
p=pd.read_csv(R/'pairs.csv').sort_values(['event','dist'])
u=a.sort_values('delay').groupby('id')
css='<meta charset="utf-8"><style>body{max-width:1280px;margin:auto;padding:24px;color:#15324a;font:16px/1.75 Microsoft YaHei}table{font-size:14px;width:100%;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2,a{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%;break-inside:avoid}section{display:grid;grid-template-columns:1fr 1fr;gap:8px}article{break-inside:avoid}</style>'
legend='左右为延迟15分钟后净赚、净亏至少20 bp 的同类样本。绿涨红跌，阴影为信号后前三根 M5。横轴为相对信号分钟，纵轴为黄金价格，双侧同名价取均值，各图独立缩放。表格依次为不同入场时点的大行情分数、专项模型看涨分数和沿用事件方向的净收益。'
def plot(i):
 r=d.loc[i];h=u.get_group(i)
 v=m.reindex(pd.date_range(r.time-pd.Timedelta(minutes=55),periods=36,freq='5min'))
 o=np.array([(v['bid_'+k]+v['ask_'+k])/2 for k in ['open','high','low','close']]).T
 hi=np.nanmax(o);lo=np.nanmin(o);Y=lambda a:222-167*(a-lo)/(hi-lo)
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 385" style="font:15px Microsoft YaHei;background:white"><text x="12" y="24">#{i}　E{r.event} {"空" if r.side<0 else "多"}　{str(r.time)[:16]} UTC　15分入场 {h.orig.iloc[-1]:+.2f} bp</text><rect x="250" y="40" width="48" height="190" fill="#ffefba"/>'
 for b in [hi,(hi+lo)/2,lo]:
  s+=f'<path stroke="#d6e1e6" d="M70 {Y(b)}h575"/><text x="5" y="{Y(b)+4}">{b:.2f}</text>'
 for j,(op,b,l,c) in enumerate(o):
  if not np.isfinite(op+b+l+c):continue
  x0=74+16*j;k='#007766' if c>op else '#c04b38'
  s+=f'<path d="M{x0} {Y(b)}V{Y(l)}" stroke="{k}"/><rect x="{x0-5}" y="{min(Y(op),Y(c))}" width="10" height="{max(1,abs(Y(c)-Y(op)))}" fill="{k}"/>'
 for j in [0,15,30,60,90,120]:s+=f'<text x="{243+j*3.2}" y="247">{j}</text>'
 for k,w in enumerate(['入场分钟','波动分数','看涨分数','原方向净 bp']):s+=f'<text x="12" y="{275+30*k}">{w}</text>'
 for j,t in enumerate(h.itertuples()):
  for k,w in enumerate([t.delay,round(t.alert,3),round(t.special,3),round(t.orig,2)]):s+=f'<text x="{170+120*j}" y="{275+30*k}">{w}</text>'
 s+='</svg>';ET.fromstring(s);return s
def pair(t):return f'<article>匹配距离 {t.dist:.3f}<section>'+plot(t.plus)+plot(t.minus)+'</section></article>'
if __name__=='__main__':
 out=css+'<h1>V7.2 ｜ 469 对突破行情</h1>'+legend+'<p>'
 for e in [7,6,5,8]:out+=f'<a href="#e{e}"> E{e} </a>　'
 for e in [7,6,5,8]:
  out+=f'<h2 id="e{e}">E{e}</h2>'+''.join(pair(t) for t in p[p.event==e].itertuples())
 assert out.count('<svg')==938
 (R/'gallery.html').write_text(out,encoding='utf8')
 print('ok')
