from evaluate import *
from PIL import Image,ImageDraw,ImageFont
def font(n):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
ink='#193752';blue='#1e57af';red='#b63722';green='#007563'
def txt(x,y,s,c=ink,n=20):d.text((x,y),str(s),font=font(n),fill=c)
def new(title,sub,h):
 global im,d
 im=Image.new('RGB',(1540,h),'#edf2f8');d=ImageDraw.Draw(im)
 txt(34,18,title,ink,34);txt(36,72,sub,blue,21)
def col(u,v):return green if u==v else red
new('V6.3   /   同一批 48 个收盘时点，四种观察范围','标尺 0 至 48。每项按三个种子的概率均值判断。S 只看本周期，F 联合四周期。蓝色为命中数。',890)
for l,n in enumerate(['1 日','5 日','10 日','20 日']):txt(375+300*l,129,n,blue,25)
for b,name in enumerate(['日内均值 + 2 层 S','日内均值 + 2 层 F','分层 2 层 S','分层 2 层 F','分层 4 层 S','分层 4 层 F','分层 6 层 S','分层 6 层 F','旧净位移规则','新趋势规则']):
 yy=192+67*b;txt(46,yy,name)
 for l,u in enumerate(df.iloc[b,2:6]):
  x=310+300*l;d.rectangle((x,yy+4,x+210,yy+28),'#d5dfec');d.rectangle((x,yy+4,x+210*u/48,yy+28),blue if b<8 else green);txt(x+220,yy,str(int(u)))
im.save(R/'compare.png')
D=z['D'];names='涨横跌';P=pred[best+'S'][q];F=pred[best+'F'][q]
for page in range(6):
 new('V6.3   /   行情判读与模型复核     '+str(page+1)+' / 6','每格从上到下依次为 1、5、10、20 日，纵轴各自缩放。灰色表示缺失小时。红字为分歧。模型 '+best+'，0 表示无日内编码器。',1670)
 for b,id0 in enumerate(np.argsort(i)[page*8:page*8+8]):
  x=25+b%2*750;top=125+b//2*384
  d.rounded_rectangle((x,top,x+735,top+370),15,'white')
  txt(x+13,top+10,'#'+str(i[id0]+1)+'   '+str(pd.to_datetime(T[q[id0]],utc=True))[:16]+' UTC',blue)
  for c,s in enumerate(['目视','单期','融合']):txt(x+522+69*c,top+10,s,ink,18)
  for l,n in enumerate([1,5,10,20]):
   yy=top+54+77*l;txt(x+10,yy+14,str(n)+'日',ink,17)
   u=D[z['idx'][a[id0],-n:]].reshape(-1,4);v=u[:,3];v=np.r_[u[np.where(np.isfinite(v))[0][0],0],v]
   prev=None
   for m,val in enumerate(v):
    xx=x+55+440*m/(len(v)-1)
    if not np.isfinite(val):
     d.line((xx,yy,xx,yy+60),'#d3dbe5');prev=None;continue
    pt=(xx,yy+60-59*(val-np.nanmin(v))/(np.nanmax(v)-np.nanmin(v)))
    if prev:d.line([prev,pt],['#007755','#345bb7','#7a3693','#b34d20'][l],2)
    prev=pt
   for c,h in enumerate([y,P,F]):txt(x+530+69*c,yy+12,names[h[id0,l]],ink if c==0 else col(h[id0,l],y[id0,l]),23)
 im.save(R/f'gallery{page}.png')
