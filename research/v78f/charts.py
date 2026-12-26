from stats_f import *
from PIL import Image,ImageDraw,ImageFont
m=pd.read_parquet(P/'v77d0/exact/M5.parquet')
assert m.index.year.max()==2025
T=m.index.asi8//1000000;V=m[['open','high','low','close']].values
fonts={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in [17,21]}
def text(x,y,msg,n=17,color='#193455'):pen.text((x,y),msg,font=fonts[n],fill=color,anchor='lm')
data=pd.concat([v,u[u.hv&(u.state!='mixed')]]).sort_values('D')
with np.load(O/'series.npz') as path:
 for i,r in enumerate(data.itertuples()):
  if i%250==0:guard()
  im=Image.new('RGB',(1150,515),'white');pen=ImageDraw.Draw(im)
  kind={'mixed':'混合','fade':'上涨衰竭','drive':'主动下跌'}[r.state]
  text(18,24,f'#{r.key}    {pd.to_datetime(r.D,unit="ms")} UTC    {kind}    60 分钟做空净值 {r.net:+.2f} 美元/盎司',21)
  text(18,64,f'前45分钟 {r.prior:+.2f} ATR     后15分钟 {-r.impulse:+.2f} ATR     30分钟最大净值 {r.mfe:+.2f} ATR    最低 {-r.mae:+.2f} ATR')
  j=T.searchsorted(r.D,'right')
  assert T[j-1]==r.D
  q=V[j-13:j+12]
  lo=q[:,2].min();hi=q[:,1].max()
  Y=lambda a:round(423-(a-lo)/(hi-lo)*303)
  pen.rectangle((80,100,620,445),'#edf4f8');pen.rectangle((620,100,1120,445),'#fbf3e8')
  for k,(o,H,L,c) in enumerate(q):
   x=100+41*k;col='#00836f' if c>=o else '#c3443a'
   pen.line((x,Y(H),x,Y(L)),col,2);pen.rectangle((x-12,Y(max(o,c)),x+12,Y(min(o,c))),col)
  for val in [lo,hi,(lo+hi)/2]:text(2,Y(val),f'{val:.2f}')
  pen.line((620,96,620,447),'#174a7a',3)
  for k in range(0,25,3):text(85+41*k,460,f'{(k-12)*5:+d}')
  text(20,494,'M5 收盘相对分钟    蓝底  已知行情    黄底  后续行情    分界前最后一根收盘为决策时刻    实际判定用 Tick')
  im.save(O/f'K{r.key}.png',compress_level=2)
  if r.key>0:assert len(path[str(r.key)])==360
data[['key','D','year','source','state','fast','clean','net']].to_csv(O/'gallery.csv',index=False)
a=pd.read_csv(O/'curves.csv')
im=Image.new('RGB',(1150,535),'white');pen=ImageDraw.Draw(im)
text(20,22,'两小时合并后   |   单仓已平仓余额（美元）',21)
text(20,60,'蓝  固定10盎司      绿  一倍上限      红  ATR无上限      橙  一倍上限压力情景')
X=lambda t:round(102+1000*(t-1451606400000)/315619200000)
Y=lambda x:round(477-376*(x-70000)/35000)
for price in range(70000,105001,5000):
 text(12,Y(price),str(price));pen.line((100,Y(price),1105,Y(price)),'#d4dfe9')
for year in range(2016,2026):text(X(pd.Timestamp(str(year)).value//1000000),505,str(year))
for lag,mode,col in [(1000,'fixed','#1466b4'),(1000,'cap','#008170'),(1000,'risk','#c34840'),(3000,'cap','#e18823')]:
 p=[(102,Y(100000))]
 for r in a[(a.lag==lag)&(a.set=='two')&(a['mode']==mode)].itertuples():p.extend([(X(r.end),p[-1][1]),(X(r.end),Y(r.cash))])
 pen.line(p+[(1105,p[-1][1])],col,3)
im.save(O/'balance.png');print(len(data),data[data.state=='fade'].head(1).key)
guard()
