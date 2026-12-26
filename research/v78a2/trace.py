from pathlib import Path
import sys
O=Path(__file__).resolve().parent
sys.path[:0]=[str(O.parent/'v77d12'),str(O.parent/'v77g')]
from replay import *
from current_guard import guard
guard()
e=pd.read_csv(P/'v78a/breakout_index.csv',usecols='id time D event side segment lo hi close edge'.split())
assert e.id.is_unique and len(e)==5728
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
assert m.available_utc.dt.year.between(2016,2025).all()
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
m.index=m.index.asi8//1000000
bars={k:((m['bid_'+k]+m['ask_'+k])/2).to_dict() for k in ['open','close']}
man=pd.read_csv(P/'R1_QA/train_2016_2025.csv');assert len(man)==120
for i,ref in enumerate(man.itertuples()):
 month=f'{2016+i//12}-{i%12+1:02}';dst=O/(month+'.parquet')
 if month=='2023-11':dst=O/'fixed-2023-11.parquet'
 if dst.exists():continue
 guard();t,b,a=quotes(month,ref);rows=[]
 for r in e[e.time.str.startswith(month)].itertuples():
  T=r.D;s=r.side;W=r.hi-r.lo
  j=t.searchsorted(T);first=through=None;armed=False
  for step in range(4):
   D=T+step*300000;u=t.searchsorted(D)
   assert u>0
   bid=b[u-1]*.001;ask=a[u-1]*.001
   mid=(bid+ask)/2
   gap=0;ext=extT=None;flag='origin';o=c=None
   if step:
    gap=np.diff(np.r_[T,t[j:u],D]).max()
    if u>j:
     p=s*((a[j:u]+b[j:u])*.0005-r.edge)
     h=np.flatnonzero(p<=.05*W)
     if len(h):first=t[j+h[0]]
     h=np.flatnonzero(p<=0)
     if len(h):through=t[j+h[0]]
     px=b[j:u] if s==1 else a[j:u];v=np.argmin(s*px)
     ext=px[v]*.001;extT=t[j+v]
    if D not in bars['close']:flag='missing_bar'
    else:
     o=bars['open'][D];c=bars['close'][D]
     if s*(c-r.edge)<-.1*W:flag='invalid_close'
     elif first is not None and s*(c-o)>0 and s*(c-r.edge)>1e-8:flag='confirmed'
     elif step==3:flag='timeout'
     else:flag='touched' if first is not None else 'waiting'
   rows.append([r.id,T,r.event,s,r.segment,r.edge,W,step,D,flag,o,c,first,through,ext,extT,t[u-1],bid,ask,D-t[u-1],gap,mid-(c if step else r.close) if c is not None or not step else np.nan,int(t[u-1]==t[max(0,u-2)] and (b[u-1]!=b[u-2] or a[u-1]!=a[u-2]))])
   if flag in ('confirmed','invalid_close','missing_bar','timeout'):break
 out=pd.DataFrame(rows,columns='id origin event side segment edge width step D status open close touch_ms cross_ms extreme extreme_ms quote_ms bid ask age_ms gap_ms mismatch conflict'.split())
 out.to_parquet(dst,index=False)
 del t,b,a
 if i%12==11:print(month,len(rows),flush=True)
guard()


