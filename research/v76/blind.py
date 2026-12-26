from charts import *
v=read('visual');z=np.load(P/'v59/data.npz');lab='涨震跌'
o=css+'<h1>短周期识别复核 · 2025 年 200 例</h1>左侧 8 小时 M15，右侧 1 小时 M5。仅画观察期，独立缩放。分数及两轮旧视觉标签均保留。'
for j in range(800,1000):
 o+='<section>'
 for key,B,n in [('B','B',32),('L','A',12)]:
  a,b=[v[v.model=='59'+key+str(i)].iloc[j-800] for i in [0,1]]
  assert pd.Timestamp(a.time).value==z['T'][j]
  w=z[B][j,-n:];y=np.r_[w[0,0],w[:,3]]
  y=220-(y-y.min())/np.ptp(y)*156
  s=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 240" style="font:16px Microsoft YaHei;background:white"><text x="10" y="27">{a.time[:16]} UTC　{a.win}　模型{lab[a.pred]} {a.conf:.1%}　两遍视觉 {lab[a.y]} / {lab[b.y]}</text><polyline fill="none" stroke="#146792" stroke-width="2" points="'+' '.join(f'{20+610*i/n:.1f},{u:.1f}' for i,u in enumerate(y))+'"/></svg>'
  ET.fromstring(s);o+=s
 o+='</section>'
(R/'blind.html').write_text(o,encoding='utf8')
