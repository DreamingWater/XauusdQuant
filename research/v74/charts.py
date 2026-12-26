from pathlib import Path
import pandas as pd,numpy as np,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent
read=lambda k:pd.read_csv(R/(k+'.csv'))
v=read('oos');p=np.load(R/'paths.npz')
css='<meta charset="utf-8"><style>body{max-width:1250px;margin:auto;padding:20px;color:#15324a;font:16px/1.75 Microsoft YaHei}table{font-size:14px;width:100%;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2,a{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%;break-inside:avoid}section{display:grid;grid-template-columns:1fr 1fr;gap:8px}article{break-inside:avoid}</style>'
legend='横轴为原信号后分钟，纵轴为中价相对起点的美元变动。虚线为上下突破界，三角为逐 Tick 触发，蓝圈为立即入场，橙圈为等两分钟入场，两个净值均按顺突破方向模拟。右图放大前 35 分钟。重点曲线每 30 秒采样，压缩附录每 5 分钟采样，标记来自真实 Tick，可能偏离曲线。未达条件的入场仅作比较。'
grid=pd.read_parquet(R.parent/'r7_run/grid.parquet');assert grid.index.max().year==2025
def plot(r,limit):
 step=.5 if r.focus else 5
 if r.focus:y=p[str(r.id)][:limit*2+1]-r.ref
 else:
  h=grid.reindex(pd.date_range(pd.Timestamp(r.time)+pd.Timedelta(seconds=1),periods=limit//5+1,freq='5min'))
  y=(h.ask+h.bid).values/2000-r.ref
 assert np.isfinite(y).all()
 L=max(abs(y).max(),r.D,abs(r.trigger-r.ref),abs(r.late-r.ref),abs(r.entry-r.ref))*1.1
 X=lambda t:58+t*568/limit
 Y=lambda a:158-100*a/L
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 364" style="background:white;font:15px Microsoft YaHei"><text x="8" y="20">#{r.id} · E{r.event}　{r.time[:16]} UTC　±{r.D:.2f} USD　{"上破" if r.direction>0 else "下破"}　{"双扫" if r.sweep else "未双扫"}</text><text x="8" y="43">预警 {r.alert:.2f}　双扫分 {r.sweepP:.2f}　延续分 {r.extendP:.2f}　{"二次加速" if r.accel else "无加速"}　{"压缩确认" if r.compress else ""}</text>'
 for a in [-r.D,0,r.D]:
  s+=f'<path d="M58 {Y(a)}H626" stroke="#879aa8" stroke-dasharray="5 4"/><text x="5" y="{Y(a)+4}">{a:.2f}</text>'
 s+='<polyline stroke="#087b6d" fill="none" stroke-width="1.8" points="'+' '.join(f'{X(i*step):.2f},{Y(j):.2f}' for i,j in enumerate(y))+'"/>'
 for t in range(0,limit+1,5 if limit==35 else 20):s+=f'<text x="{X(t)-7}" y="282">{t}</text>'
 s+=f'<path d="M{X(r.minute)} {Y(r.trigger-r.ref)-7}l-6 12h12Z" fill="#702681"/>'
 for t,a,c in [(r.entryMin,r.entry,'#1761b6'),(r.lateMin,r.late,'#db6610')]:s+=f'<circle cx="{X(t)}" cy="{Y(a-r.ref)}" r="6" stroke="{c}" stroke-width="2" fill="none"/>'
 s+=f'<text x="12" y="312" fill="#1761b6">立即 {r.entryMin:.2f} 分　{r.entry:.2f}　净 {r.net:+.2f} bp</text><text x="12" y="341" fill="#db6610">等待 {r.lateMin:.2f} 分　{r.late:.2f}　净 {r.lateNet:+.2f} bp</text></svg>'
 ET.fromstring(s);return s
def pair(r):return '<section>'+plot(r,120)+plot(r,35)+'</section>'
if __name__=='__main__':
 out=css+'<h1>V7.4 ｜ 重点信号与压缩案例</h1>'+legend
 for k in ['D5','D3','A1','A05']:
  h=v[(v.band==k)&v.focus];out+=f'<h2>{k}　{len(h)} 笔触发</h2>'+''.join(pair(r) for r in h.itertuples())
 t=v[(v.band=='D5')&v.compress&v.high];out+='<h2>D5 高预警压缩确认，全部 32 例</h2>'+''.join(pair(r) for r in t.itertuples())
 (R/'gallery.html').write_text(out,encoding='utf8')
 print(out.count('<svg'))
