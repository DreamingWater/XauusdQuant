from pathlib import Path
import numpy as np,pandas as pd,zipfile
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).parent;q=pd.read_csv(R/'compare.csv');d=np.load(R/'data.npz')
z=dict(u='上涨',d='下降',r='震荡');z['?']='未定'
def sheet(ids,name):
 im=Image.new('RGB',(1480,100+270*((len(ids)+1)//2)),'#edf2f7');g=ImageDraw.Draw(im)
 def text(x,y,s,n=19,c='#17304b'):g.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=c)
 text(22,10,'XAUUSD   /   2022.06    视觉标注与 Transformer 识别',30)
 text(22,59,'北京时间   ·   上图 M15 八小时，下图 M5 一小时，各自缩放   ·   旧版和新版均取三分类   ·   绿涨红跌')
 for j,i in enumerate(ids):
  r=q.iloc[i];x=12+j%2*735;y=96+j//2*270
  g.rounded_rectangle((x,y,x+720,y+257),12,fill='white')
  text(x+14,y+7,pd.Timestamp(r.utc).tz_convert('Asia/Shanghai').strftime('%m-%d %H:%M')+'    背景 '+z[r.B]+'    视觉 '+z[r.L]+'    新A '+z[r.Anew]+'    旧A '+z[r.Aforced],20,'#ae4531' if r.L!=r.Anew else '#183951')
  for h,w in enumerate([d['B'][100+i,-32:],d['A'][100+i,-12:]]):
   text(x+12,y+75+h*103,['M15','M5'][h],17)
   for l,(o,hi,lo,c) in enumerate(y+134+h*103-(w-w.min())/np.ptp(w)*88):
    xx=x+63+(l+.5)*635/len(w);co='#098275' if c<o else '#c94651'
    g.line((xx,hi,xx,lo),fill=co,width=2);g.line((xx,o,xx,c+(.8 if c>=o else -.8)),fill=co,width=[11,25][h])
 im.save(R/name);Image.open(R/name).verify()
ids=q.index[q.L!=q.Anew].tolist()
sheet(sorted(ids,key=lambda i:q.L[i]=='?'),'review.png')
for j in range(5):sheet(q.sort_values('utc').index[j*10:j*10+10],f'june{j}.png')
a=q[q.L!='?'];print(pd.crosstab(a.L==a.Aforced,a.L==a.Anew))
assert len(a)==45 and (a.L==a.Anew).sum()==42
