from pathlib import Path
import pandas as pd,numpy as np,sys,random,hashlib
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;P=O.parent;R=P/'v78a2'
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
def read(n):return pd.read_csv(R/(n+'.csv'),float_precision='round_trip')
g=read('geometry').query('main_2').set_index('key')
assert len(g)==92 and g.year.between(2016,2025).all()
z=pd.read_parquet(R/'zone_history.parquet')
z=z[z.key.isin(g.index)&z.active&z.opposing].copy()
assert (z['asof']<=g.loc[z.key].D.values).all()
Z=z.set_index(['key','zone'])
tf=['M5','M15','H1','H4','D1']
data={}
for k in tf:
 d=pd.read_parquet(P/'v77d0/exact'/(k+'.parquet'))
 assert d.index.year.min()>=2016 and d.index.year.max()<=2025
 data[k]=(d.index.asi8//1000000,d[['open','high','low','close']].values)
rng=random.Random(78319)
def blind(items,n):
 rng.shuffle(items);r=list(items)+rng.sample(items,n);rng.shuffle(r);return r
def candles(im,k,r,rect,n,zone=None,marks=False,full=False):
 x,y,w,h=rect
 T,vals=data[k];j=T.searchsorted(r.D,'right');assert T[j-1]==r[k+'_ms'] and T[j-1]<=r.D
 q=vals[max(0,j-n):j];lo=q[:,2].min();hi=q[:,1].max()
 if zone is not None:lo=min(lo,zone.lo);hi=max(hi,zone.hi)
 if marks:lo=min(lo,r.invalid_ref,r.entry_ref);hi=max(hi,r.entry_ref,r.invalid_ref)
 a=(hi-lo)*.055;lo-=a;hi+=a
 Y=lambda v:int(y+(hi-v)/(hi-lo)*h)
 pen=ImageDraw.Draw(im)
 pen.rectangle((x,y,x+w,y+h),fill='#f6f9fc')
 if zone is not None:pen.rectangle((x,Y(zone.hi),x+w,Y(zone.lo)),fill='#ffdb96')
 for num,(o,H,L,c) in enumerate(q):
  X=int(x+w*(num+.5)/len(q));col='#008477' if c>=o else '#c34e43';bw=int(w/len(q)*.32)
  pen.line((X,Y(L),X,Y(H)),fill=col,width=1 if not full else 2)
  pen.rectangle((X-bw,Y(max(o,c)),X+bw,Y(min(o,c))),fill=col)
 if marks:
  for v,col in [(r.invalid_ref,'#8529bc'),(r.entry_ref,'#184bcb')]:
   for off in range(0,w,9):pen.line((x+off,Y(v),x+off+5,Y(v)),fill=col,width=2 if full else 1)
 if full:
  font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17)
  for h0 in [hi,(hi+lo)*.5,lo]:pen.text((x-8,Y(h0)),f'{h0:.2f}',fill='#33445a',font=font,anchor='rm')
def lab(im,x,y,s,size=17):
 ImageDraw.Draw(im).text((x,y),s,fill='#203956',font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),anchor='lm')
def draw():
 items=blind(list(g.index),12);pd.DataFrame(dict(key=items)).to_csv(O/'sealed_context.csv',index=False)
 for i in range(0,len(items),8):
  im=Image.new('RGB',(1144,1000),'white')
  for j,k in enumerate(tf):lab(im,64+217*j,17,k)
  for row,key in enumerate(items[i:i+8]):
   r=g.loc[key];y=34+row*120
   lab(im,3,y+52,f'{i+row+1:03}',16);lab(im,10,y+76,'↑' if r.side==1 else '↓',20)
   for j,k in enumerate(tf):candles(im,k,r,(50+217*j,y,211,110),36,marks=j==0)
  im.save(O/f'C{i//8+1:02}.png')
 # Blind paired zones on identical timeframe and history, one pair per event
 pool=[]
 for key,t in z.groupby('key'):
  options=[]
  for k,b in t.groupby('tf'):
   p=b[b.peak&(b.distance>0)];f=b[~b.peak&(b.overlap|(b.distance>0))]
   if len(p) and len(f):options.append((key,p.loc[p.distance.idxmin(),'zone'],f.loc[f.distance.abs().idxmin(),'zone']))
  if options:pool.append(rng.choice(options))
 print('paired pool',len(pool))
 base=rng.sample(pool,min(30,len(pool)));items=blind([(key,h) for key,l,u in base for h in [l,u]],12)
 pd.DataFrame(items,columns=['key','zone']).to_csv(O/'sealed_zones.csv',index=False)
 for i in range(0,len(items),12):
  im=Image.new('RGB',(1140,936),'white')
  for j,(key,h) in enumerate(items[i:i+12]):
   r=g.loc[key];u=Z.loc[(key,h)];x=j%3*380;y=j//3*234
   lab(im,x+7,y+16,f'Z{i+j+1:02}   '+('阻力' if r.side==1 else '支撑')+'    '+u.tf)
   candles(im,u.tf,r,(x+6,y+32,367,193),72,u)
  im.save(O/f'Z{i//12+1:02}.png')
 guard()
if __name__=='__main__':draw()
