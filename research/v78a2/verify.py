from levels import *
guard()
def read(n):return pd.read_csv(O/(n+'.csv'),low_memory=False,float_precision='round_trip')
s=read('snapshots');a=read('terminal');c=read('confirmations')
orig=pd.read_csv(P/'v78a/breakout_index.csv')
assert set(a.id)==set(orig.id) and len(a)==5728 and a.id.is_unique
assert s.key.is_unique and (s.D==s.origin+s.step*300000).all()
assert (s.groupby('id').step.count()==s.groupby('id').step.max()+1).all()
assert s.groupby('id').tail(1).key.tolist()==a.key.tolist()
assert (s.quote_ms<s.D).all() and (s.D<s.decision_ms).all()
assert pd.to_datetime(s.D,unit='ms').dt.year.between(2016,2025).all()
assert (s.status.isin(['confirmed','invalid_close','timeout','missing_bar']).sum()==len(a))
for k in ['touch_ms','extreme_ms','cross_ms']:
 v=s[s[k].notna()]
 assert ((v[k]>=v.origin)&(v[k]<v.D)).all()
assert ((c.side*(c.close-c.open)>0)&(c.side*(c.close-c.edge)>1e-8)&c.touch_ms.notna()).all()
assert (a[a.status=='timeout'].step==3).all()
assert ((c.ask>=c.bid)&(c.extreme.notna())).all()
u=c[c.geometry]
assert ((u.main_loss>0)&(u.space>0)&(u.cushion>0)&u.quality&~u.blocked).all()
assert np.allclose(u.risk,u.cushion+u.spread)
assert np.allclose(u.main_gain,u.space-.0003*u.mid)
assert np.allclose(u.main_ratio,u.main_gain/u.main_loss)
assert np.allclose(u.stress_slip_loss,u.risk+.0005*u.mid+u.spread)
assert (s.loc[~s.geometry,'main_ratio'].isna()).all()
assert (u.budget100_oz*u.stress_slip_loss).dropna().le(100+1e-8).all()
z=pd.read_parquet(O/'zones.parquet')
q=pd.read_parquet(O/'coverage.parquet')
assert not z.duplicated(['key','zone']).any() and len(q)==len(s)*5
assert (q['asof']<=s.set_index('key').D.loc[q.key].values).all()
assert (z['asof']<=s.set_index('key').D.loc[z.key].values).all()
assert (z.last_confirm<=z['asof']).all()
assert np.allclose(z[z.candidate].groupby('key').distance.min(),s.set_index('key').space.dropna().sort_index())
assert np.allclose(z[z.candidate].groupby('key').score.max(),s.set_index('key').strong_score.dropna().sort_index())
assert np.isfinite(z.score).all()
r=pd.read_csv(P/'v78a/R_trace.csv')
j=r.merge(a,left_on='id69',right_on='id',validate='1:1')
assert len(j)==954
j['agree']=(j.in15==j.status_y.eq('confirmed'))&(~j.in15|j.D.eq(j.orderD))
j[['id69','in15','orderD','D','status_y','agree']].to_csv(O/'old_compare.csv',index=False)
print('old',j.agree.sum(),j.in15.sum(),j.status_y.eq('confirmed').sum())
results=[]
for tf in ['M5','M15','H1','H4','D1']:
 guard();T,raw,A=frame(tf)
 bars=pd.read_parquet(O/(tf+'_bars.parquet'));l=pd.read_parquet(O/(tf+'_levels.parquet'))
 pv=pd.read_parquet(O/(tf+'_pivots.parquet'))
 assert (pv.formed<pv.known).all()
 assert np.allclose(A[T.searchsorted(bars['asof'])],bars.atr)
 for D in bars['asof'].iloc[[0,len(bars)//2,-1]]:
  pos=T.searchsorted(D)
  data=tuple(x[:pos+1] for x in raw)
  alt,_=detect(data,A[:pos+1],piv(data,A[:pos+1]),pos)
  want=l[l['asof']==D]
  assert len(alt)==len(want)
  for i,h in enumerate(alt):
   m=want.iloc[i]
   assert np.allclose([m.lo,m.hi,m.center,m.score],[h.low,h.high,h.center,h.score],atol=1e-8,rtol=0)
  results.append([tf,D,len(alt)])
pd.DataFrame(results,columns=['tf','cut_ms','matched_zones']).to_csv(O/'prefix_checks.csv',index=False)
print('ok',len(s),len(z),len(u))
guard()

