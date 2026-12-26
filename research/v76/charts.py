from pathlib import Path
import pandas as pd,numpy as np,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent;P=R.parent
read=lambda k:pd.read_csv(R/(k+'.csv'),low_memory=False)
d=read('states');d.time=pd.to_datetime(d.time)
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
css='<meta charset="utf-8"><style>body{max-width:1250px;margin:auto;padding:20px;color:#15324a;font:16px/1.75 Microsoft YaHei}table{font-size:14px;width:100%;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2,a{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%;break-inside:avoid}section{display:grid;grid-template-columns:1fr 1fr;gap:9px}details{margin:12px}</style>'
g=d[(d.year==2025)&d.both&(d.Ltop.astype(str)=='True')&(d.Btop.astype(str)=='True')]
assert len(g)==51
def plot(r,foot=''):
 a=m.reindex(pd.date_range(r.time-pd.Timedelta(minutes=115),periods=48,freq='5min')).values
 top=np.nanmax(a);bot=np.nanmin(a);Y=lambda v:235-(v-bot)*175/(top-bot)
 label={0:'上行',1:'震荡',2:'下行',-1:'缺测'}
 model=f'M5 震荡 {r.Lr:.1%}　M15 震荡 {r.Br:.1%}' if r.year==2025 else '历史规则诊断'
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 710 332" style="background:white;font:15px Microsoft YaHei"><rect x="383" y="49" width="312" height="194" fill="#f0f6fa"/><text x="10" y="21">{str(r.time)[:16]} UTC　{model}</text><text x="10" y="42">过去 2 小时　{"稳定候选" if r.stable else "未达稳定条件"}　｜　右侧未来 15 / 30 / 60 / 120 分钟　{" / ".join(label[getattr(r,"y"+str(i))] for i in [15,30,60,120])}</text>'
 for price in [r.top,(r.top+r.bottom)/2,r.bottom]:
  s+=f'<path d="M71 {Y(price)}H695" stroke="#968969" stroke-dasharray="6 4"/><text x="5" y="{Y(price)+4}">{price:.2f}</text>'
 for j,(o,h,l,c) in enumerate(a):
  if not np.isfinite(o+h+l+c):continue
  x=77.5+j*13;k='#087b68' if c>=o else '#cc522e'
  s+=f'<path stroke="{k}" d="M{x} {Y(l)}V{Y(h)}"/><rect fill="{k}" x="{x-4}" y="{min(Y(c),Y(o))}" width="8" height="{max(1,abs(Y(c)-Y(o)))}"/>'
 s+='<path stroke="#3652ac" stroke-width="2" d="M383 49V243"/>'
 for i in range(-120,121,30):s+=f'<text x="{370+i*2.6}" y="265">{i}</text>'
 s+=f'<text x="12" y="292">未来 60 分钟　{"守住区间" if r.stay60 else "越界或缺测"}　背景　{label[1-r.state]}　{foot}</text></svg>'
 ET.fromstring(s);return s
def gallery(h):
 return '<section>'+''.join(plot(r) for r in h.itertuples())+'</section>'
legend='绿涨红跌，M5 买卖同名价均值。蓝线为决策时点，右侧阴影是事后行情，虚线是过去两小时高低和中轴。M15 分数另看八小时。未来分类只看各自新增时段。'
if __name__=='__main__':
 o=css+'<h1>双周期高分震荡 · 2025 年全部 51 例</h1>'+legend+gallery(g)
 a=read('touch');a=a[(a.horizon==60)&(a['pad']==.1)];a.time=pd.to_datetime(a.time)
 o+='<h1>区间边缘 · 全部 389 例</h1>中轴、外沿按可成交报价先后判断。'
 for year,h in d.merge(a[['time','first','net']]).groupby('year'):
  o+=f'<h2>{year}</h2><section>'
  for r in h.itertuples():
   name={1:'先到中轴',0:'到期',-1:'先破外沿'}[r.first]
   o+=plot(r,f'{name}　{r.net:+.2f} bp')
  o+='</section>'
 assert o.count('<svg')==440
 (R/'gallery.html').write_text(o,encoding='utf8')

