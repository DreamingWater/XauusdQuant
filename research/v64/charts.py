from eval64 import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(n):return ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
ink='#1a344f';blue='#205caa';red='#bd4527';green='#006758'
def txt(x,y,v,c=ink,n=19):d.text((x,y),str(v),fill=c,font=font(n))
k=pd.DataFrame(logs).groupby(0)[3].mean().idxmax()
def start(title,sub,h):
 global im,d
 im=Image.new('RGB',(1560,h),'#ecf2f8');d=ImageDraw.Draw(im)
 txt(30,18,title,ink,34);txt(31,70,sub,blue,21)
def card(u,idx):
 r=df.iloc[u];xx=25+idx%2*765;yy=116+idx//2*321
 d.rounded_rectangle((xx,yy,xx+745,yy+304),14,'white')
 txt(xx+12,yy+8,'#%03d   '%r.id+str(r.utc)[:10]+'     '+str(k),blue,20)
 b0=X[j[u]].reshape(-1,4);v=b0[:,3];v=np.r_[b0[np.isfinite(v[:,0]) if v.ndim==2 else np.isfinite(v),0][0],v]
 def py(a):return yy+206-148*(a-np.nanmin(v))/(np.nanmax(v)-np.nanmin(v))
 for price in [hi[j[u]],lo[j[u]]]:
  y0=py(price);d.line([xx+14,y0,xx+645,y0],'#bfcedf',2);txt(xx+650,y0-12,f'{price:.1f}',ink,16)
 d.line([xx+500,yy+44,xx+500,yy+214],'#8397ab',2)
 for st,en,color in [(0,461,blue),(460,576,red)]:
  pts=[(xx+14+486*m/460 if m<=460 else xx+500+(m-460)*143/115,py(v[m])) for m in range(st,en) if np.isfinite(v[m])]
  d.line(pts,color,2)
 for ii,(pr,label) in enumerate([('eye','盲判'),(k,'模型')]):
  vv=[r[pr+suffix] for suffix in ['20','5','Rel','X']]
  s0='涨横跌'[vv[0]]+' → '+'涨横跌'[vv[1]]+'   '+names[vv[2]]+('   反转候选' if vv[3] else '')
  txt(xx+14,yy+219+ii*38,label+'    '+s0,red if ii and (r.eye20!=vv[0] or r.eye5!=vv[1]) else ink)
 txt(xx+497,yy+225,'目视越界   '+('是' if r.eyeB else '否'),ink)
 txt(xx+497,yy+263,'收盘越界   '+{0:'否',1:'向上',-1:'向下'}[r.breakout],blue)
for page in range(12):
 start('V6.4   /   多周期行情复核      %02d / 12'%(page+1),'蓝色为前 20 个交易日，橙色为后 5 日，灰线为背景价格边界。按盲判编号排列，红字表示至少一个方向存在分歧。',1410)
 for ii,u in enumerate(np.argsort(first)[page*8:page*8+8]):card(u,ii)
 im.save(R/f'page{page}.png')
start('V6.4    /    长期下跌与结构识别','相同 96 个盲判样本。左列为判对下跌，中列为误报下跌，右列为五类关系命中数。各列刻度不同。',835)
for i0,title in enumerate(['下跌命中 / 20','误报下跌 / 76','结构命中 / 96']):txt(365+i0*401,144,title,blue,24)
for h0,r in enumerate(rows):
 y0=201+h0*68;txt(50,y0,r[0],ink,23)
 for ii,(vv,den) in enumerate(zip([r[3],r[4],r[7]],[20,76,96])):
  xx=310+ii*401
  d.rectangle((xx,y0+5,xx+310,y0+28),'#d4e0eb')
  if vv:d.rectangle((xx,y0+5,xx+310*vv/den,y0+28),[green,red,blue][ii])
  txt(xx+324,y0,vv)
im.save(R/'compare.png')

for i0,id0 in enumerate([29,25,51,1,23,35,33,64]):
 if i0==0:start('V6.4   /   下跌分歧与反转候选','前 3 幅为新规则漏判下跌。第 4 幅为反转误报。后 4 幅为盲判反转候选。这里展示 newRule 直接规则。',1410)
 k='newRule';card(np.where(first+1==id0)[0][0],i0)
im.save(R/'cases.png')
