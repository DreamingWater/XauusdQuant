from charts import *
z=np.load(P/'v63/data.npz');sel=np.load(P/'v64/split.npz')['a']
v=read('visual');v=v[v.model=='64mirrorF']
o=css+'<h1>V6.4 长周期复核 · 96 个原盲标时点</h1><p>蓝线为前 20 个交易日，绿线为最近 5 日。按有效小时收盘绘图，间断连接，不补价。每项依次显示模型类别、最高分与原视觉标签。</p><section>'
for j,ix in enumerate(sel):
 pos=z['idx'][ix,-1];b=z['D'][pos-24:pos+1,:,3].flatten()
 y=238-(b-np.nanmin(b))/np.ptp(b[np.isfinite(b)])*165
 labs=[]
 for k in ['20d','5d']:
  r=v[v.win==k].iloc[j]
  labs.append(f'{k}　{"涨震跌"[r.pred]} {r.conf:.1%} / 视觉{"涨震跌"[r.y]}')
 s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 270" style="font:16px Microsoft YaHei;background:white"><text x="16" y="22">{r.time}　UTC</text><text x="16" y="51">{"　　　".join(labs)}</text><path stroke="#9d8180" d="M506 65V248"/>'
 for start,end,k in [(0,460,'#2457ae'),(460,575,'#01775c')]:
  s+=f'<polyline fill="none" stroke="{k}" stroke-width="1.5" points="'+' '.join(f'{18+i*1.06:.1f},{y[i]:.1f}' for i in range(start,end) if np.isfinite(y[i]))+'"/>'
 s+='</svg>';ET.fromstring(s);o+=s
assert o.count('<svg')==96
(R/'long.html').write_text(o+'</section>',encoding='utf8')
