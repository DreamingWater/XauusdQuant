from pathlib import Path
import sys,pandas as pd,numpy as np,hashlib,json
O=Path(__file__).resolve().parent;P=O.parent;sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
manifest=[];metrics={}
def load(k):
 path=P/k
 df=pd.read_parquet(path) if k.endswith('.parquet') else pd.read_csv(path,low_memory=False)
 if 'year' in df:assert df.year.between(2016,2025).all()
 manifest.append([k,len(df),len(df.columns),hashlib.sha256(path.read_bytes()).hexdigest()])
 return df
def add(name,**values):
 metrics[name]={k:int(v) for k,v in values.items()};print(name,metrics[name],flush=True)
def save(d,n):
 d.to_csv(O/(n+'.csv'),index=False,encoding='utf-8-sig')
def ms(t):return pd.to_datetime(t,utc=True).astype('datetime64[ns, UTC]').astype('int64')//1000000
def bars(n):
 x=load(f'bars_checked/train_2016_2025/M{n}.parquet')
 assert x.available_utc.dt.year.between(2016,2025).all()
 x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_close&~x.ambiguous_open].copy()
 x.index=ms(x.available_utc)
 assert x.index.is_unique and x.index.is_monotonic_increasing
 for k in ['open','high','low','close']:x[k]=(x['ask_'+k]+x['bid_'+k])/2
 return x[['open','high','low','close','bid_close','ask_close']]
m=bars(5);b=bars(15)
e=load('v69/signals.csv');e['D']=ms(e.time)
assert e.D.is_unique and e.id.is_unique and (ms(e['asof'])<e.D).all()
assert np.allclose(e.lo,b.low.shift().rolling(32).min().loc[e.D]) and np.allclose(e.hi,b.high.shift().rolling(32).max().loc[e.D])
assert np.allclose(e.close,b.close.loc[e.D])
v=load('v65/events.csv')
v=v.merge(e[['time','id','event','side']],on=['time','event','side'],suffixes=('65','69'),validate='1:1')
add('IDs',all=len(e),first=len(v),different=(v.id65!=v.id69).sum())
save(v[['time','event','side','id65','id69']],'ids')
t=load('v66/signals.csv').rename(columns={'id':'id65'})
t=t.merge(v[['id65','id69','time','hi','lo','event','close']],on=['time','id65'],validate='m:1')
assert (t.E==t.event).all()
rr=t[(t['mode']=='R')&(t.E==5)].copy()
rr['D']=ms(rr.time)
rr['waitD']=rr.D+rr.wait*60000
rr['orderD']=ms(rr.order).where(rr.order.notna())
assert (rr.anchor==rr.hi).all() and (rr.loc[rr.status=='order','orderD']==rr.loc[rr.status=='order','waitD']).all()
rr['in15']=(rr.status=='order')&(rr.wait<=15)
rr['minM5']=np.nan
w=rr[rr.in15]
arr=np.stack([m.low.reindex(w.D.values+j*300000).values for j in range(1,4)],axis=1)
arr[np.arange(1,4)*5>w.wait.values[:,None]]=np.inf
assert np.isfinite(arr.min(1)).all()
rr.loc[w.index,'minM5']=arr.min(1)
add('R',events=len(rr),orders=(rr.status=='order').sum(),in15=rr.in15.sum(),onfirst=(rr.in15&(rr.wait==5)).sum(),invalid=(rr.status=='invalid').sum(),timeout=(rr.status=='timeout').sum(),gap=(rr.status=='gap').sum())
save(rr[['id65','id69','time','E','anchor','status','wait','orderD','in15','minM5']],'R_trace')
l=load('v77/levels.csv').query("method=='V3'").copy();l['D']=ms(l.time)
assert not l.duplicated(['D','side']).any()
def obstacle(d):
 a=pd.merge_asof(d.sort_values('D'),l.assign(side=-l.side)[['D','side','level']].rename(columns={'D':'sourceD','level':'opposite'}).sort_values('sourceD'),left_on='D',right_on='sourceD',by='side',direction='backward',tolerance=4*3600000)
 a['ahead']=(a.opposite-a.close)*a.side>0
 return a
c=e[e.event>=5][['id','time','D','event','side','segment','lo','hi','close']].copy()
c['edge']=np.where(c.side==1,c.hi,c.lo)
c['m5x3']=[all((D+j*300000) in m.index for j in range(1,4)) for D in c.D]
c=obstacle(c)
assert ((c.close-c.edge)*c.side>0).all()
save(c,'breakout_index')
save(c.assign(year=c.time.str[:4]).groupby(['year','event']).agg(n=('id','size'),bars=('m5x3','sum'),opp=('opposite','count'),ahead=('ahead','sum')).reset_index(),'annual')
for k,g in c.groupby('event'):add('E'+str(k),n=len(g),windows=g.m5x3.sum(),opp=g.opposite.count(),ahead=g.ahead.sum(),both=(g.m5x3&g.ahead).sum())
guard()

f=load('v77f/signals.csv')
assert not f.duplicated(['hours','D']).any()
for hours,g in f.groupby('hours'):
 n=hours*12
 assert np.allclose(m.low.shift().rolling(n).min().loc[g.D],g.L)
 assert np.allclose(m.high.shift().rolling(n).max().loc[g.D],g.H)
f['edge']=np.where(f.side==1,f.L,f.H)
f['center']=(f.L+f.H)/2
f['extreme']=f.edge+f.side*f.ext*(f.H-f.L)
f['ref']=f.edge+f.side*f.z*(f.H-f.L)
f['bid']=m.bid_close.loc[f.D].values;f['ask']=m.ask_close.loc[f.D].values
assert np.allclose(f.ref,(f.bid+f.ask)/2)
assert np.allclose(f.extreme,np.where(f.side==1,m.low.loc[f.D],m.high.loc[f.D]))
f['outside']=f.ext<0
f['room']=(f.center-f.ref)*f.side
f['distance']=(f.ref-f.extreme)*f.side
f['ordered']=(f.room>1e-8)&(f.distance>1e-8)
f['snapshot_ordered']=((f.center-np.where(f.side==1,f.ask,f.bid))*f.side>1e-8)&((np.where(f.side==1,f.bid,f.ask)-f.extreme)*f.side>1e-8)
fr=load('v77f/first.csv')
ft=load('v77f/trades.csv').query("sc=='main' and rule==1")
assert (ft.entry>ft.D).all() and (ft.exit>ft.entry).all()
f=f.merge(fr[['hours','D']].assign(retained=True),on=['hours','D'],how='left',validate='1:1').merge(ft[['hours','D']].assign(old_record=True),on=['hours','D'],how='left',validate='1:1')
add('F',n=len(f),distinct=f.D.nunique(),old=len(fr),trade=len(ft),outside=f.outside.sum(),ordered=f.ordered.sum(),both=f.snapshot_ordered.sum(),outside_both=(f.outside&f.snapshot_ordered).sum())
save(f.drop(columns=['old_record']),'box_geometry')
save(f.groupby('hours').agg(records=('D','size'),outside=('outside','sum'),ordered=('ordered','sum'),quoted=('snapshot_ordered','sum'),retained=('retained','count'),old_record=('old_record','count')).reset_index(),'box_audit')
guard()
h=load('v77h/features.csv')
assert h.uid.is_unique and (h.touch+900000==h.decision).all()
lv=load('v77/out.csv').loc[h.uid]
assert (lv.method=='V3').all() and np.allclose(lv.level,h.level) and (ms(lv.time).values<=h.touch).all()
j=load('v77j/labels.csv')
assert not j.duplicated(['uid','delay','h']).any()
assert (j.decision.values==h.set_index('uid').loc[j.uid].decision.values).all()
add('HJ',h=len(h),ready=h.ready.sum(),rows=len(j),id=j.uid.nunique(),entrybad=(j.entry<=j.decision).sum(),triggerbad=((j.trigger!=0)&(j.trigger<j.entry)).sum())
m0=load('v77m/paths.csv').query("delay==1000 and stage=='wait15'")
x=h[['uid','touch','decision','level','side','atr','ready']].merge(m0[['uid','D','mid','atr','recovery','valid']],on='uid',validate='1:1',suffixes=('H','M'))
assert (x.D==x.decision).all()
x['preExtreme']=x.mid-x.side*x.atrM*x.recovery
x['sourceD']=ms(lv.time).values
x=x.merge(l[['D','side','level']].assign(side=-l.side).rename(columns={'D':'sourceD','level':'opp'}),how='left',on=['sourceD','side'],validate='m:1')
x['ahead']=(x.opp-x.mid)*x.side>0
add('M',n=len(x),diffATR=(abs(x.atrH-x.atrM)>.000001).sum(),opp=x.opp.count(),ahead=x.ahead.sum(),checked=(x.ready&x.valid&x.ahead&(x.recovery>0)).sum())
save(x,'v3_trace')
d=load('v77d12/trades.csv').query("sc=='main' and mode==0")
orders=load('v77d12/orders.csv').query("sc=='main' and mode==0 and reason==1")
assert orders.uid.is_unique and (orders.ms>orders.request).all()
assert d.uid.is_unique and (d.decision.values==orders.set_index('uid').loc[d.uid].request.values).all()
add('D',n=len(d),over=(d.net< -100.000001).sum(),planned=(d.planned>100.000001).sum(),worst=abs(d.net.min())*100)
for file in ['v74/signals','v74/events','v77n/events','v77o/paths','v77p/events','v77q/events','v77q/scores']:
 a=load(file+'.csv')
 if file=='v74/signals': assert a.time.equals(e.time)
 if file=='v74/events': assert a.id.isin(e.id).all()
 if file=='v77n/events':assert (a.D==a.touch+900000).all()
 if file=='v77q/scores':assert (a['asof'].fillna(0)<=a.D).all()
 print(file,len(a))
save(pd.DataFrame(manifest,columns=['source','rows','columns','sha256']),'manifest')
(O/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
guard()
y=load('v77d0/exact/M15.parquet');assert y.index.year.max()==2025 and y.index.year.min()==2016
y.index=ms(y.index)
def tr(z):
 return pd.concat([z.high-z.low,(z.high-z.close.shift()).abs(),(z.low-z.close.shift()).abs()],axis=1).max(axis=1)
at=tr(b).rolling(14).mean().reindex(x.sourceD).values
assert np.allclose(x.atrH,tr(y).rolling(14).mean().reindex(x.sourceD).values,atol=1e-8,rtol=0)
assert np.allclose(x.atrM,at+tr(b).shift(14).reindex(x.sourceD).values/14,atol=1e-8,rtol=0)
print('ATR',np.quantile(x.atrM/x.atrH-1,[.05,.50,.95]),'feed changes',sum(abs(at-x.atrH)>1e-7))
old=[]
for yr in range(2016,2026):
 for mo in range(1,13):
  j0=load(f'v77j/{yr}-{mo:02}.csv')
  if len(j0):old.append(j0.query('delay==1000 and h==30')[['uid','mid','spread']])
x=x.merge(pd.concat(old),on='uid',suffixes=('','J'),validate='1:1')
assert np.allclose(x.midJ,x.mid,rtol=0,atol=1e-8)
x['bid']=x.mid-x.spread/2;x['ask']=x.mid+x.spread/2
x['quoted']=(x.side*(x.opp-x.mid)>x.spread/2)&(x.side*(x.mid-x.preExtreme)>x.spread/2)
x['review']=x.ready&x.valid&x.quoted
add('V3quotes',n=len(x),review=x.review.sum(),timebad=(x.sourceD>x.touch).sum(),zero=(x.spread<=0).sum())
save(x.drop(columns='midJ'),'v3_trace')
z=rr[rr.in15].copy();z['D']=z.orderD.astype('int64');z['side']=1
z['close']=m.close.reindex(z.D).values;z['bid']=m.bid_close.reindex(z.D).values;z['ask']=m.ask_close.reindex(z.D).values
assert np.allclose(z.preSpread,(z.ask-z.bid)*10000/z.close)
z=obstacle(z)
z['ordered']=(z.opposite>z.ask)&(z.minM5<z.bid)
add('E5quote',n=len(z),opp=z.opposite.count(),ahead=z.ahead.sum(),ordered=z.ordered.sum(),touchbelow=(z.minM5<z.anchor).sum())
save(z[['id65','id69','time','D','anchor','minM5','bid','ask','sourceD','opposite','ordered']],'R_geometry')
save(pd.DataFrame(manifest,columns=['source','rows','columns','sha256']),'manifest')
(O/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
guard()
