from events import *
guard()
e=pd.read_parquet(R/'events.parquet');f=pd.read_parquet(R/'outcomes.parquet');v=pd.read_parquet(R/'candidates.parquet');s=pd.read_csv(R/'scores.csv')
assert len(e)==4578 and len(f)==4*len(e) and not f.duplicated(['id','h']).any() and f.signal.dt.year.max()==2025
assert not e.duplicated(['event','date']).any() and e.time.is_monotonic_increasing
assert e[e.exclusive].time.diff().dropna().min()>=pd.Timedelta(minutes=242)
assert (e.time>e['asof']).all()
assert e.time.equals(v[v.event.gt(0)].drop_duplicates(['event','date']).time)
m=e.dropna(subset=['control']);g=v.set_index('time').loc[m.control].reset_index(drop=True);m=m.reset_index(drop=True)
assert (g.event==0).all() and (g.date!=m.date).all() and (g.slot==m.slot).all() and (g.quarter==m.quarter).all() and (g.state==m.state).all() and (g.width/m.width).between(2/3,1.5).all()
assert not g.assign(code=m.event).duplicated(['code','date']).any()
a=f[f.status.eq('ok')]
cash=np.where(a.side==1,a.exitBid-a.ask,a.bid-a.exitAsk)*20000/(a.bid+a.ask)-3
assert np.allclose(cash,a.net)
u=a.dropna(subset=['mfe']);assert (u.mfe>=u.net-1e-7).all() and (u.mae<=u.net+1e-7).all()
assert (u[u['first']=='none'].mfe<20).all() and (u[u['first']=='none'].mae>-20).all()
for left,right in [(30,60),(60,120),(120,240)]:
 p=u[u.h==left].merge(u[u.h==right],on='id')
 assert (p.mfe_y>=p.mfe_x).all() and (p.mae_y<=p.mae_x).all()
 assert (p.loc[p.first_x!='none','first_x']==p.loc[p.first_x!='none','first_y']).all()
assert s.net.max()<0 and not s.passed.any()
# independent spot check local box from past bars
x=pd.read_parquet(root/'bars_checked/train_2016_2025/M15.parquet').set_index('available_utc')
for r in e.iloc[::19].itertuples():
 b=x.loc[r.time-pd.Timedelta(hours=8):r.time].iloc[:-1];assert len(b)==32
 assert abs(((b.bid_high+b.ask_high)/2).max()-r.hi)<1e-7 and abs(((b.bid_low+b.ask_low)/2).min()-r.lo)<1e-7
print('checks ok',len(e.iloc[::19]),len(u),len(m),e.time.dt.hour.min(),e.time.dt.hour.max())
guard()
