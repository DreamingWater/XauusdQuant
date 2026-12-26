from analysis_e import *
from PIL import Image,ImageDraw,ImageFont
s=b[b.cheap&(b.side==-1)]
c=pd.read_csv(O/'account.csv')
xx=c[(c.delay==1000)&(c.label=='shortHV')&(c.plan=='net')]
print('money',xx.profit.sum(),b.loc[b.index.intersection(xx.key)].net.sum(),len(b.index.intersection(xx.key)))
print(s[['net','c_net','win','c_win','na','c_na','midmove','reverse','body','goal','c_goal']].mean(),s.groupby('year').net.agg(['size','mean','sum']))
print(s.nlargest(3,'net')[['net','c_net','year']],s.nsmallest(2,'net')[['net','c_net','year']])
print(s.groupby('force').net.agg(['size','mean']),b[b.cheap&(b.side==1)].net.mean())
report(s,q).head(1) if False else None
s.groupby('year')[['net','c_net','delta','win','na']].mean().to_csv(O/'shortyear.csv')
print('per month',s.groupby('month').net.sum().nlargest(3))
print('daily first',s.sort_values('D').drop_duplicates('day').net.agg(['size','mean','sum']))
head="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>V7.8E · 黄金方向与随机对照</title><style>body{max-width:1130px;margin:3% auto;padding:0 4%;background:#f6f9fc;font:17px/1.85 'Microsoft YaHei',sans-serif;color:#1b3852}h2{border-top:3px solid teal;padding-top:12px}a,strong{color:#00665e}table{width:100%;border-collapse:collapse;background:white}th,td,summary{padding:6px;border-bottom:1px solid #d3dfe8}th{background:#183e55;color:white}img,svg{width:100%}summary{cursor:pointer}input{padding:12px;width:80%}</style><body>"""
html=[head+"""<h1>2,189 组入场后净值路径</h1><a href="report.html">报告</a><p>每分钟末可平仓净值除以入场前 ATR。蓝色为信号，灰色为相同方向随机时点，橙色为灰线均值。第 60 分钟末采样与延迟平仓略有差异。摘要为实际模拟净美元/盎司。</p><input placeholder="输入年份、编号、候选、低成本空或事件" oninput="for(let d of document.querySelectorAll('details'))d.hidden=!d.textContent.includes(this.value)">"""]
F=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
with np.load(O/'minute.npz') as h:V=dict(zip(h['keys'],h['values']))
examples=[s.net.idxmax(),s.net.idxmin(),s.sort_values('net').index[len(s)//2]]
print('examples',examples)
for k,r in b.sort_values('D').iterrows():
 t=q[q.key==k];z1=np.array([V[f'{k}-{i}'] for i in t.draw]);y=V[f'{k}-0']
 title=f'#{k}   E{r.event}   {pd.to_datetime(r.D,unit="ms")} UTC   '+('多' if r.side==1 else '空')+(' 低成本空' if k in s.index else '')+(' 候选' if r.focus else '')+f'   信号 {r.net:+.2f}   随机 {r.c_net:+.2f}'
 arr=[*z1,z1.mean(axis=0),y];limit=max(abs(np.array(arr)).max()*1.04,1)
 html.append(f'<details><summary>{title}</summary><svg viewBox="0 0 1100 440"><path d="M80 230h990" stroke="#555"/>')
 im=None
 if k in examples:
  im=Image.new('RGB',(1100,440),'white');pen=ImageDraw.Draw(im);pen.text((14,6),title,font=F,fill='#173553');pen.text((14,35),'净值 / ATR     蓝色  信号    橙色  同向对照均值    灰色  各随机路径    横轴  分钟',font=F,fill='#173553');pen.line((80,230,1070,230),'#888')
 for val,x,y0 in [(limit,6,66),(0,6,230),(-limit,6,394)]+[(i,80+16*i,418) for i in (1,15,30,45,60)]:
  label=f'{val:.2f}' if y0!=418 else str(val)
  html.append(f'<text x="{x}" y="{y0}">{label}</text>')
  if im:pen.text((x,y0),label,font=F,fill='#173553',anchor='lm')
 for j,line in enumerate(arr):
  pts=[(80+16*i,round(230-164*h/limit)) for i,h in enumerate(line,1)]
  color,width=('#115eb0',3) if j==len(arr)-1 else ('#dc7620',3) if j==len(arr)-2 else ('#bbc6cf',1)
  html.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="'+' '.join(f'{x},{y}' for x,y in pts)+'"/>')
  if im:pen.line(pts,color,width)
 html.append('</svg></details>')
 if im:im.save(O/f'K{k}.png')
(O/'atlas.html').write_text(''.join(html)+'</body></html>',encoding='utf8')
im=Image.new('RGB',(1100,510),'white');pen=ImageDraw.Draw(im)
pen.text((20,10),'单仓已平仓余额    蓝  高波动低成本做空    橙  同组压力    灰  全部原信号    绿  原18条候选',font=F,fill='#173553')
X=lambda v:100+round((v-1451606400000)/315619200000*965)
Y=lambda v:450-round((v-40000)/70000*385)
for n in range(40000,110001,10000):
 pen.text((10,Y(n)),str(n),font=F,fill='#173553',anchor='lm');pen.line((100,Y(n),1070,Y(n)),'#dee6ee')
for y in range(2016,2026):pen.text((X(pd.Timestamp(str(y)).value//1000000),463),str(y),font=F,fill='#173553')
for label,delay,col in [('all',1000,'#929da9'),('focus',1000,'#008878'),('shortHV',3000,'#dc7620'),('shortHV',1000,'#115eb0')]:
 g=c[(c.mult==1)&(c.label==label)&(c.delay==delay)&(c.plan=='net')]
 pts=[(100,Y(100000))]
 for r in g.itertuples():pts.extend([(X(r.end),pts[-1][1]),(X(r.end),Y(r.cash))])
 pen.line(pts+[(1065,pts[-1][1])],col,3)
im.save(O/'balance.png')
guard()
