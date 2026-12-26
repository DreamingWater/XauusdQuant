from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;P=O.parent
sys.path[:0]=[str(P/'v77g'),str(P/'v77d12')]
from current_guard import guard
guard()
def bars():
 m=pd.read_parquet(P/'v77d0/exact/M5.parquet')
 assert m.index.year.min()==2016 and m.index.year.max()==2025 and m.index.is_monotonic_increasing and m.index.is_unique
 return m
if __name__=='__main__':
 m=bars();c=m.close;h=m.high;l=m.low
 A=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
 f=pd.DataFrame(dict(D=m.index.asi8//1000000,atr=A,mid=c,vol=A/c*10000,body=(c-m.open)/A,wick=(h+l-m.open-c)/A))
 for n in [3,6,12,24]:
  f['r'+str(n*5)]=(c-c.shift(n))/A
  f['eff'+str(n*5)]=(c-c.shift(n)).abs()/c.diff().abs().rolling(n).sum()
 high=h.rolling(12).max();low=l.rolling(12).min()
 f['pos']=(c-low)/(high-low);f['width']=(high-low)/A
 f['utc']=m.index.strftime('%Y-%m-%d %H:%M')
 f['year']=m.index.year;f['phase']=m.index.minute
 f['trend']=np.where((f.r15.abs()>=1)&(f.r15*f.r60>0)&(f.eff15>=.6),np.sign(f.r15),0)
 f['reversal']=np.where((f.r15.abs()>=1)&(f.r15*(f.r60-f.r15)<0)&((f.r60-f.r15).abs()>=1),np.sign(f.r15),0)
 f['edge']=np.where((f.eff60<=.3)&((f.pos<=.2)|(f.pos>=.8)),np.sign(.5-f.pos),0)
 f['space']=np.where((f.width>=4)&(f.eff60<=.3)&(((f.pos<=.25)&(f.body>0))|((f.pos>=.75)&(f.body<0))),np.sign(.5-f.pos),0)
 valid=(f.D.diff(24)==7200000)&(A>0)
 grid=f[valid&f.phase.isin([0,30])].copy()
 grid.to_csv(O/'fixed.csv',index=False)
 up=(h.shift(-1).iloc[::-1].rolling(6).max().iloc[::-1]-c)/A
 dn=(c-l.shift(-1).iloc[::-1].rolling(6).min().iloc[::-1])/A
 ret=(c.shift(-6)-c)/A
 f['state']=np.select([(up>=3)&(dn>=3),(up>=3)&(dn<3),(dn>=3)&(up<3),(up<1.5)&(dn<1.5)&(ret.abs()<=.5)],['both','up','down','range'],default='other')
 f['up']=up;f['dn']=dn;f['ret']=ret
 f=f[valid&(f.D.shift(-6)-f.D==1800000)].copy()
 f['first']=f.groupby('state').D.diff().fillna(1e10)>1800000
 f.to_parquet(O/'scan.parquet',index=False)
 print(len(grid),f.state.value_counts(),f[f['first']].state.value_counts(),flush=True)
 from replay import quotes
 refs=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(refs)==120
 out=[]
 for i,ref in enumerate(refs.itertuples()):
  mo=f'{2016+i//12}-{i%12+1:02}'
  if i%12==0:guard();print(mo,flush=True)
  t,b,h=quotes(mo,ref)
  for r in grid[grid.utc.str.startswith(mo)].itertuples():
   j,u=t.searchsorted([r.D,r.D+1810001])
   if j==0 or r.D-t[j-1]>5000 or abs((b[j-1]+h[j-1])*.0005-r.mid)>1e-6 or h[j-1]<=b[j-1]:continue
   T=t[j:u]-r.D;B=b[j:u]*.001;H=h[j:u]*.001
   cost=((h[j-1]-b[j-1])*.001+r.mid*.0003)/r.atr
   for lag in [1000,3000]:
    k,end,n=T.searchsorted([lag,1800000,1800000+lag])
    if n>=len(T) or T[k]>lag+5000 or T[n]>1805000+lag or np.diff(np.r_[0,T[:n+1]]).max()>60000:continue
    row=[r.D,lag,cost,T[n]]
    for s,en,ex in [(1,B,H),(-1,H,B)]:
     E=en[k];y=(s*(E-ex)-E*(.0003 if lag==1000 else .0005))
     x=y[k:end]/r.atr
     hit=np.flatnonzero((x>=2)|(x<=-1))
     p=k+hit[0] if len(hit) else n
     q=T.searchsorted(T[p]+lag) if p<n else n
     row.extend([y[n],x.max(),-x.min(),np.sign(y[p]) if p<n else 0,y[q],T[q]])
    out.append(row)
  del t,b,h
 pd.DataFrame(out,columns=['D','lag','cost','end']+[s+n for s in ['S','L'] for n in ['net','mfe','mae','hit','bar','ms']]).to_csv(O/'ticks.csv',index=False)
 guard()
