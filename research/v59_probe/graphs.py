from pathlib import Path
import pandas as pd,numpy as np
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).parent
font={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in [17,19,22,27,34]}
def txt(x,y,s,n=19,col='#192f45'):p.text((x,y),s,font=font[n],fill=col)
def page(s,sub,h):
 global im,p
 im=Image.new('RGB',(1540,h),'#edf3f8');p=ImageDraw.Draw(im)
 txt(30,20,s,34);txt(30,79,sub,22)
def candle(x,y,w,z,sz=640,h=137):
 for i,(o,hi,lo,c) in enumerate(y+h-(w-z.min())/np.ptp(z)*h):
  xx=x+(i+.5)*sz/len(w);color='#008671' if c<o else '#ce4252';f=sz/len(w)*.28
  p.line((xx,hi,xx,lo),fill=color,width=2);p.rectangle((xx-f,min(o,c),xx+f,max(o,c)+.8),fill=color)
g=pd.read_csv(R/'results.csv');lab=['涨','震','跌','未定']
page('01   同首尾、同实体与影线，交换中间各根出现的顺序','左为真实，右为实验重排。每行共用价格轴。概率依次为涨、震、跌。仅展示首轮重排中分类变化的例子，非真实交易信号。',1240)
for j,k in enumerate('LB'):
 a=np.load(R/(k+'example.npz'));m=np.where((a['p'].argmax(1)!=a['q'].argmax(1))&(g.year.values==2025))[0]
 print(k,len(m))
 for l,i in enumerate(m[:2]):
  y=135+(j*2+l)*267;z=np.vstack([a['w'][i],a['new'][i]])
  p.rounded_rectangle((15,y,1524,y+251),13,fill='white')
  txt(38,y+9,('M5' if not j else 'M15')+'    '+g.time[i][:16]+' UTC    起点 %.2f    终点 %.2f'%(z[0,0],z[-1,3]),22)
  for h,(key,key2) in enumerate([('w','p'),('new','q')]):
   x=60+745*h;candle(x,y+59,a[key][i],z);u=a[key2][i]
   txt(x,y+208,('真实    ' if not h else '重排    ')+lab[u.argmax()]+'    '+'  /  '.join('%.1f%%'%(100*q) for q in u),22)
im.save(R/'pairs.png')
w=np.load(R/'windows.npy');s=pd.read_csv(R/'structure.csv')
page('02   相同的反向运动，结构破坏程度不同','蓝色为此前7小时，绿色为最近1小时，橙色为随后1小时。横线为此前2小时收盘边界。每类取2025年首例，原价方向。',1260)
for j,(key,title) in enumerate(zip(['intact','reclaim','fresh','sustain'],['未越界','越界后收回','末价在界外，未连续3根','连续3根收在界外'])):
 i=s[(s.state==key)&(s.year==2025)].index[0];r=s.loc[i];v=w[i];y=132+j*271
 p.rounded_rectangle((16,y,1524,y+257),14,fill='white')
 txt(35,y+9,f'{title}    {r.time[:16]} UTC    回调比例 {r.pull:.1%}    位置 {r.pos:.2f}    破坏深度 {r.depth:.2f}',22)
 xx=np.linspace(135,1490,len(v));yy=y+235-(v-v.min())/np.ptp(v)*176
 level=(min if r.side==1 else max)(v[60:85]);y0=y+235-(level-v.min())/np.ptp(v)*176
 p.line((xx[60],y0,1490,y0),fill='#af7c90',width=2)
 for h in [84,96]:p.line((xx[h],y+50,xx[h],y+240),fill='#b9c5d3',width=2)
 for a,b,col in [(0,84,'#3261b7'),(84,96,'#008570'),(96,108,'#cc6911')]:p.line(list(zip(xx[a:b+1],yy[a:b+1])),fill=col,width=4)
 txt(30,y+50,'%.2f'%v.max());txt(30,y+212,'%.2f'%v.min())
im.save(R/'levels.png')
d=np.load(R.parent/'v59/data.npz')
for k,w in [('L',d['A'][:,-12:]),('B',d['B'][:,1:])]:
 ids=np.load(R/(k+'.npy'));assert len(ids)==sum(g[k]<0)
 for pageid in range(0,len(ids),12):
  page(('M5' if k=='L' else 'M15')+'   /   原分歧高清复核    %02d'%(pageid//12+1),'按复标顺序。旧标两次  |  新视觉标签  |  冻结模型。绿涨红跌，分格缩放，时间为 UTC。2021–24含训练和验证样本。',1590)
  for q,i in enumerate(ids[pageid:pageid+12]):
   x=16+760*(q%2);y=125+q//2*242;r=g.loc[i]
   p.rounded_rectangle((x,y,x+746,y+230),10,fill='white')
   txt(x+16,y+8,f'{pageid+q+1:03}    {r.time[:16]}     {lab[r[k+"0"]]} / {lab[r[k+"1"]]}     |    新 {lab[r[k+"hd"]]}     |    模型 {lab[r[k+"new"]]}',19)
   candle(x+25,y+53,w[i],w[i],695,156)
  im.save(R/f'HD{k}{pageid//12+1:02}.png')
for k in ['pairs','levels','HDL01']:
 Image.open(R/(k+'.png')).resize((616,504)).save(R/(k+'_small.png'))
