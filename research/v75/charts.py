from pathlib import Path
import pandas as pd,numpy as np,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent
read=lambda k:pd.read_csv(R/(k+'.csv'))
v=read('oos');p=np.load(R/'paths.npz')
css='<meta charset="utf-8"><style>body{max-width:1250px;margin:auto;padding:24px;color:#15324a;font:16px/1.75 Microsoft YaHei}table{font-size:14px;width:100%;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2,a{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%;break-inside:avoid}section{display:grid;grid-template-columns:1fr 1fr;gap:8px}</style>'
legend='每秒末可见中价，突破瞬间用触发 Tick。横轴为相对触发秒数，纵轴为黄金中价相对触发点的美元变化，未翻转空单。橙圈为模拟入场中价。底部为预测分数及实际加速标签，星号代表通过对应年度训练阈值。'
g=v[(v.band=='D5')&v.high&(v.tick120>=v.tickCut120)]
def plot(r):
 y=p[str(r.id)+r.band]-r.trigger;y[60]=0
 L=max(abs(y).max(),.1)*1.08
 X=lambda t:63+(t+60)*1.56
 Y=lambda a:157-103*a/L
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 660 378" style="font:15px Microsoft YaHei;background:white"><text x="8" y="21">#{r.id} · E{r.event}　{str(pd.Timestamp(r.stamp,unit="ms"))[:19]} UTC　{"上破" if r.direction>0 else "下破"}　{r.band}</text><text x="8" y="43">突破 {r.trigger:.3f}　入场点差 {r.inUSD:.3f}　120 秒净 {r.short120:+.2f} bp　到期 {r.net:+.2f} bp</text>'
 for t in [-60,0,30,60,120,180,240,300]:
  s+=f'<path stroke="#c2ced7" d="M{X(t)} 52V262"/><text x="{X(t)-9}" y="283">{t}</text>'
 for l in [0,L,-L]:s+=f'<path stroke="#b6c6cf" d="M63 {Y(l)}h562"/><text x="5" y="{Y(l)+4}">{l:.2f}</text>'
 s+='<polyline fill="none" stroke="#057c7a" stroke-width="1.8" points="'+' '.join(f'{X(i-60):.1f},{Y(m):.1f}' for i,m in enumerate(y))+'"/>'
 s+=f'<circle cx="{X(r.delay1000/1000)}" cy="{Y(r.entry-r.trigger)}" r="5" fill="none" stroke="#df6908" stroke-width="2"/>'
 for i,t in enumerate(['30','60','120','300']):
  score=getattr(r,'tick'+t);mark='*' if score>=getattr(r,'tickCut'+t) else '';hit='加速' if getattr(r,'y'+t) else '未加速'
  s+=f'<text x="{12+i*160}" y="317">{t}秒 {score:.1%}{mark}</text><text x="{12+i*160}" y="346">{hit}</text>'
 s+='</svg>';ET.fromstring(s);return s
if __name__=='__main__':
 out=css+'<h1>V7.5 ｜ D5 高预警、120 秒筛选的 633 笔</h1>'+legend
 for yr,t in g.groupby('year'):
  out+=f'<h2>{yr} · {len(t)} 笔</h2><section>'+''.join(plot(r) for r in t.itertuples())+'</section>'
 assert out.count('<svg')==633
 (R/'gallery.html').write_text(out,encoding='utf8')
 print('ok')
