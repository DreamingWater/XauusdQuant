from events import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(n):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
ink='#15314c';blue='#205dac';red='#b63326';green='#007467'
names=['上涨回调做多','下跌反弹做空','区间上沿做空','区间下沿做多','向上突破做多','向下突破做空','上涨破位做空','下跌破位做多']
def txt(x,y,s,n=20,c=ink):d.text((x,y),str(s),font=font(n),fill=c)
def start(title,sub,h):
 global im,d
 im=Image.new('RGB',(1600,h),'#eff4f9');d=ImageDraw.Draw(im)
 txt(36,18,title,36);txt(38,74,sub,21,blue)
s=pd.read_csv(R/'scores.csv');f=pd.read_parquet(R/'outcomes.parquet')
e=pd.read_parquet(R/'events.parquet').set_index('id')
start('V6.5   /   32 个事件与持仓期限组合','每笔平均净收益，单位 bp。包含历史双边价差和额外 3 bp。最后两列只看 2 小时组合。',920)
for j,title in enumerate(['30 分钟','1 小时','2 小时','4 小时','毛收益','仅扣点差']):txt(342+j*208,146,title,24)
for k in range(8):
 y=202+85*k;txt(33,y+16,'E%d   '%(k+1)+names[k],24)
 b=s[s.event==k+1];r=b.iloc[2]
 for j,val in enumerate([*b.net,r.gross,r.spreadOnly]):
  x=293+j*208;u=min(abs(val)/10,1)
  fill=tuple(int(250*(1-u)+c*u) for c in ([205,68,40] if val<0 else [15,136,114]))
  d.rounded_rectangle((x,y,x+190,y+69),7,fill)
  txt(x+50,y+14,'%+.2f'%val,27,'white' if u>.72 else ink)
im.save(R/'matrix.png')
annual=pd.read_csv(R/'annual.csv');start('逐年检验   /   2 小时固定到期','各年每笔净收益均值，单位 bp。红色亏损、绿色盈利，空白表示没有可评估交易。',880)
for j in range(10):txt(275+j*131,149,2016+j,23)
for k in range(8):
 y=201+81*k;txt(26,y+15,'E%d  '%(k+1)+names[k],21)
 for j in range(10):
  v=annual.query('event==@k+1 and year==2016+@j and h==120')['mean']
  if len(v):
   u=v.iloc[0];x=247+j*131;d.rounded_rectangle((x,y,x+124,y+65),6,'#fadbd6' if u<0 else '#c8e7de');txt(x+22,y+15,'%+.1f'%u,22,red if u<0 else green)
im.save(R/'annual.png')
x=pd.read_parquet(root/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
for page in range(4):
 start('实际行情   /   E%d 与 E%d'%(page*2+1,page*2+2),'每类按时间取 2 小时盈利组、亏损组的中位样本。蓝线为触发前收盘，橙线为触发后 4 小时，虚线标示此前 8 小时区间。',1280)
 for j in range(4):
  k=page*2+j//2+1;positive=j%2==0
  b=f[(f.event==k)&(f.h==120)&f.net.notna()&((f.net>0)==positive)]
  r=b.iloc[len(b)//2];a=e.loc[r.id];t=r.signal;xx=26+j%2*785;yy=130+j//2*565
  d.rounded_rectangle((xx,yy,xx+761,yy+545),14,'white')
  txt(xx+16,yy+14,'E%d  '%k+names[k-1]+('    盈利例' if positive else '    亏损例'),24,green if positive else red)
  txt(xx+17,yy+58,str(t)[:16]+' UTC    ID '+str(r.id)+'    背景分数 %+.2f'%a.score,19)
  grid=pd.date_range(t-pd.Timedelta(hours=8),t+pd.Timedelta(hours=4),freq='5min')
  c=x.reindex(grid);prices=(c.bid_close+c.ask_close).to_numpy()/2
  lo=min(np.nanmin(prices),a.lo);hi=max(np.nanmax(prices),a.hi)
  def py(v):return yy+389-(v-lo)/(hi-lo)*274
  def px(i):return xx+19+i*4.43
  for v in [a.lo,a.hi]:
   for u in range(xx+18,xx+656,12):d.line([u,py(v),u+6,py(v)],'#8c9eb0',2)
   txt(xx+662,py(v)-11,'%.2f'%v,17)
  for i in [96,120]:d.line([px(i),yy+96,px(i),yy+396],'#9da9b6',2)
  for i in range(1,len(prices)):
   if np.isfinite(prices[i-1:i+1]).all():d.line([px(i-1),py(prices[i-1]),px(i),py(prices[i])],blue if i<=96 else '#c1581b',3)
  for i,l in [(0,'−8h'),(48,'−4h'),(96,'信号'),(120,'+2h'),(144,'+4h')]:txt(px(i)-10,yy+400,l,17)
  txt(xx+18,yy+447,'到期净收益（bp）',19,blue)
  for u,v in enumerate(f[f.id==r.id].itertuples()):txt(xx+19+u*186,yy+487,'%dm  %+.2f'%(v.h,v.net),20,red if v.net<0 else green)
 im.save(R/f'events{page}.png')
im=Image.new('RGB',(800,620));im.paste(Image.open(R/'matrix.png').resize((800,460)));im.paste(Image.open(R/'events0.png').crop((0,0,1600,320)).resize((800,160)),(0,460));im.save(R/'preview.png')

