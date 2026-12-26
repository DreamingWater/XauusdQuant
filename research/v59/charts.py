from pathlib import Path
import pandas as pd,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).parent;g=pd.read_csv(R/'pred.csv');d=np.load(R/'data.npz');g=g[g.year==2025].copy()
g['next']=np.load(R/'after.npy')[g.index]-d['A'][g.index,-1,3]
g['follow']=np.sign(g.next)==np.where(g.Lnew==0,1,np.where(g.Lnew==2,-1,9))
g.to_csv(R/'audit25.csv',index=False)
for k in ['Snew','cascade']:
 print(k,g.groupby(k).follow.agg(['size','sum']))
m=pd.read_csv(R/'scores.csv');print(m[m.model.isin(['V57','V58','Lnew','Bnew','Snew','cascade'])][['target','model','acc','macro']].round(3))
print(pd.crosstab(g.S0,g.S1));print(pd.crosstab(g[g.L>=0].eval('V58==L'),g[g.L>=0].eval('Lnew==L')))
text=['涨','震','跌','—'];struct=['回调','反弹','延续','反转候选','其他','—']
fonts={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in [18,21,32]}
def sheet(ids,path):
 im=Image.new('RGB',(1540,104+318*((len(ids)+1)//2)),'#edf2f7');p=ImageDraw.Draw(im)
 def put(x,y,s,n=18,c='#17304b'):p.text((x,y),s,font=fonts[n],fill=c)
 put(22,9,'XAUUSD    /    2025    多层级形态识别     ·     V5.9',32)
 put(22,61,'北京时间    |    上图 M15 八小时，下图 M5 一小时，分别缩放。标签 → 模型，横线表示复标分歧。结构为规则弱标签。')
 for j,i in enumerate(ids):
  r=g.loc[i];x=12+j%2*765;y=99+j//2*318
  p.rounded_rectangle((x,y,x+749,y+305),12,fill='white')
  put(x+15,y+9,pd.Timestamp(r.time).tz_convert('Asia/Shanghai').strftime('%m-%d %H:%M')+f'   背景 {text[r.B]} → {text[r.Bnew]}     局部 {text[r.L]} → {text[r.Lnew]}',21)
  put(x+15,y+45,f'结构 {struct[r.S]} → {struct[r.Snew]}    串联 {struct[r.cascade]}     旧版局部  5.7 {text[r.V57]} / 5.8 {text[r.V58]}',18,'#ac493a' if r.S>=0 and r.S!=r.Snew else '#356b70')
  for h,w in enumerate([d['B'][i,-32:],d['A'][i,-12:]]):
   put(x+12,y+115+h*108,['M15','M5'][h])
   for l,(o,hi,lo,c) in enumerate(y+175+h*108-(w-w.min())/np.ptp(w)*91):
    xx=x+65+(l+.5)*660/len(w);co='#098275' if c<o else '#c94651'
    p.line((xx,hi,xx,lo),fill=co,width=2);p.line((xx,o,xx,c+(.8 if c>=o else -.8)),fill=co,width=[11,25][h])
 im.save(R/path);Image.open(R/path).verify()
sheet(g[g.S==3].index,'reverse.png')
sheet([i for k in range(4) for i in g[g.S==k].sort_values('time').index[:2]],'overview.png')
for j in range(20):sheet(g.sort_values('time').index[j*10:j*10+10],f'test{j:02}.png')
Image.open(R/'overview.png').resize((616,550)).save(R/'thumb.png')
