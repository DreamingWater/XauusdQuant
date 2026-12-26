from pathlib import Path
import pandas as pd,numpy as np,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent
read=lambda k:pd.read_csv(R/(k+'.csv'))
v=read('oos');p=np.load(R/'paths.npz')
css='<meta charset="utf-8"><style>body{max-width:1240px;margin:auto;padding:24px;color:#15324a;font:16px/1.75 Microsoft YaHei}table{font-size:14px;width:100%;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2,a{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%;break-inside:avoid}section{display:grid;grid-template-columns:1fr 1fr;gap:8px}article{break-inside:avoid}</style>'
legend='曲线为每 30 秒抽样的黄金中价相对入场价变化（美元），横轴为信号后分钟。蓝线为入场后，灰线为入场前及退出后。虚线为双边目标。红点取逐 Tick 首触，空心圈为模拟成交时中价，可能偏离抽样曲线。未触及仅标到期。净值按模型强制选边，未应用筛选。'
names=dict(failed='跌回或升回区间',held='保持突破',test='边界附近',reclaim='回试后站回突破侧',other='非突破',initial='立即')
def plot(r):
 y=p[str(r.id)]-r.entry
 lim=max(abs(y).max(),r.D,abs(r.trigger-r.entry),abs(r.fill-r.entry))*1.12
 X=lambda m:61+m*4.9
 Y=lambda a:166-101*a/lim
 end=r.delay+r.minute
 title='先上' if r.first==1 else '先下' if r.first==-1 else '到期'
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 674 365" style="background:white;font:15px Microsoft YaHei"><text x="10" y="21">#{r.id}　E{r.event}　{r.time[:16]} UTC　{names[r.shape]}　{title}{" · 双扫" if r.both else ""}</text><text x="10" y="45">入场 {r.entry:.2f}　±{r.D:.2f}　预测{"多" if r.dir==1 else "空"}　净 {r.pred:+.2f} bp　预警 {r.alert:.2f}</text>'
 for a in [-r.D,0,r.D]:
  s+=f'<path d="M{X(r.delay)} {Y(a)}H650" stroke="#96a7b7" stroke-dasharray="5 4"/><text x="5" y="{Y(a)+4}">{a:.2f}</text>'
 for lo,hi,k in [(0,241,'#b8c2cb'),(r.delay*2,int(end*2)+1,'#076c97')]:
  s+=f'<polyline stroke="{k}" fill="none" stroke-width="2" points="'+' '.join(f'{X(i/2):.1f},{Y(y[i]):.1f}' for i in range(lo,min(241,hi)))+'"/>'
 if r.first:s+=f'<circle cx="{X(end)}" cy="{Y(r.trigger-r.entry)}" r="4" fill="#c43d22"/>'
 s+=f'<circle cx="{X(end+r.lag/60)}" cy="{Y(r.fill-r.entry)}" r="7" stroke="#66308c" fill="none" stroke-width="2"/>'
 for i in [0,15,30,60,90,120]:s+=f'<text x="{X(i)-12}" y="290">{i}</text>'
 s+=f'<text x="10" y="320">预测　上 {r.pu:.1%}　下 {r.pdn:.1%}　未触 {r.pn:.1%}　触及时长估计 {r.timeHat:.1f} 分</text><text x="10" y="347">实际等待 {r.minute:.2f} 分　成交延迟 {r.lag:.2f} 秒　方向沿用原信号 {r.origExit:+.2f} bp</text></svg>'
 ET.fromstring(s);return s
if __name__=='__main__':
 out=css+'<h1>V7.3 ｜ 185 条重点信号 · 370 张行情路径</h1>'+legend
 for e in [7,6,5,8,1,2,3,4]:
  out+=f'<h2>E{e}　左侧立即，右侧等待 15 分钟</h2>'
  for _,t in v[v.focus&(v.band=='D5')&(v.event==e)].groupby('id'):
   out+='<section>'+''.join(plot(r) for r in t.sort_values('delay').itertuples())+'</section>'
 assert out.count('<svg')==370
 (R/'gallery.html').write_text(out,encoding='utf8')
 print('ok')
