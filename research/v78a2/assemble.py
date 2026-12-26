from levels import *
guard()
def save(x,name):x.to_csv(O/(name+'.csv'),index=False,encoding='utf-8-sig')
files=[O/('fixed-2023-11.parquet' if i.name=='2023-11.parquet' else i.name) for i in sorted(O.glob('20??-??.parquet'))];assert len(files)==120
parts=[pd.read_parquet(k) for k in files]
for q in parts:
 for name in 'touch_ms cross_ms extreme extreme_ms open close'.split():q[name]=q[name].astype(float)
 for name in q.columns.difference(["status"]):q[name]=pd.to_numeric(q[name],errors="raise").astype("float64" if name in "edge width open close touch_ms cross_ms extreme extreme_ms bid ask mismatch".split() else "int64")
s=pd.concat(parts,ignore_index=True).sort_values(['id','step']).reset_index(drop=True)
s['key']=s.id*10+s.step
s['spread']=s.ask-s.bid;s['decision_ms']=s.D+1
s['entry_ref']=np.where(s.side==1,s.ask,s.bid)
s['exit_ref']=np.where(s.side==1,s.bid,s.ask)
s['quality']=(s.age_ms<=5000)&(s.gap_ms<=60000)&(s.mismatch.abs()<1e-7)&(s.conflict==0)&(s.spread>0)
s['quality']=s.groupby('id').quality.cummin()
assert s.key.is_unique
tfmap={'M5':5,'M15':15,'H1':60,'H4':240,'D1':1440}
T,raw,A=frame('M5')
levels=[];cov=[]
grid=np.arange(T[0],T[-1]+1,300000)
ny=pd.to_datetime(grid-1,unit="ms",utc=True).tz_convert("America/New_York")
valid=(ny.hour!=17)&(ny.dayofweek!=5)&~((ny.dayofweek==4)&(ny.hour>=17))&~((ny.dayofweek==6)&(ny.hour<18))
miss=grid[valid&~np.isin(grid,T)]
for tf,n in tfmap.items():
 guard()
 bt=pd.read_parquet(O/(tf+'_bars.parquet'))
 lv=pd.read_parquet(O/(tf+'_levels.parquet'))
 lv['zone']=tf+'_'+lv.index.astype(str)
 t,_,_=frame(tf);j=t.searchsorted(s.D.values,'right')-1
 ds=t[j];assert (ds<=s.D).all()
 bars=bt.set_index('asof').reindex(ds)
 s[tf+'_ms']=ds;s[tf+'_atr']=bars.atr.values
 status=[]
 for st,D in zip(ds,s.D):
  if st==D:status.append((np.nan,np.nan,0));continue
  l,r=T.searchsorted([st,D],'right');cs=raw[3][l:r]
  status.append((np.min(cs) if len(cs) else np.nan,np.max(cs) if len(cs) else np.nan,int(miss.searchsorted(D,"right")>miss.searchsorted(st,"right"))))
 a=s[['key','D','entry_ref','exit_ref','side']].rename(columns={'side':'direction'}).copy()
 a['asof']=ds;a[['bottom','top','holes']]=np.array(status)
 a['old']=a.D-a['asof']>=n*60000
 a['count']=bars['count'].values;a['tf']=tf;a['atr']=bars.atr.values
 cov.append(a[['key','tf','asof','count','old','holes','atr']])
 g=a.merge(lv,on='asof',validate='m:m')
 assert len(g)==bars['count'].sum()
 g['broken']=np.where(g.side==1,g.bottom<g.lo,g.top>g.hi)
 g['active']=~g.old&~g.broken&g.holes.eq(0)
 g['opposing']=g.direction!=g.side
 g['near']=np.where(g.direction==1,g.lo,g.hi)
 g['far']=np.where(g.direction==1,g.hi,g.lo)
 g['distance']=g.direction*(g.near-g.entry_ref)
 g['overlap']=(g.distance<=0)&(g.direction*(g.far-g.entry_ref)>=0)
 g['candidate']=g.active&g.opposing&g.peak&(g.distance>0)
 levels.append(g[['key','zone','tf','asof','side','lo','center','hi','score','peak','pivots','last_pivot','last_confirm','old','holes','broken','active','opposing','near','distance','overlap','candidate']])
 print(tf,len(g),int(g.candidate.sum()),flush=True)
c=pd.concat(cov);c.to_parquet(O/'coverage.parquet',index=False)
z=pd.concat(levels,ignore_index=True)
z.to_parquet(O/'zones.parquet',index=False)
s=s.set_index('key')
s['blocked']=s.index.isin(z.loc[z.active&z.opposing&z.peak&z.overlap,'key'])
s['tf_ok']=c[(c['count'].notna())&~c.old&(c.holes==0)].groupby('key').size().reindex(s.index,fill_value=0)
s['n_targets']=z[z.candidate].groupby('key').size().reindex(s.index,fill_value=0)
for prefix,k in [('nearest','distance'),('strong','score')]:
 a=z[z.candidate].sort_values(['key',k,'zone'],ascending=[True,k=='distance',True]).drop_duplicates('key').set_index('key')
 for col in ['zone','near','tf','asof','score']:s[prefix+'_'+col]=a[col]
s['invalid_ref']=s.extreme.where(s.touch_ms.notna())
s['target_ref']=s.nearest_near
s['space']=s.side*(s.target_ref-s.entry_ref)
s['risk']=s.side*(s.entry_ref-s.invalid_ref)
s['cushion']=s.side*(s.exit_ref-s.invalid_ref)
s['mid']=(s.bid+s.ask)/2
s['geometry']=s.status.eq('confirmed')&s.quality&~s.blocked&s.cushion.gt(1e-8)&s.space.gt(1e-8)&s.tf_ok.eq(5)
s['reason']=np.select([s.status!='confirmed',~s.quality,s.tf_ok<5,s.blocked,s.target_ref.isna(),s.cushion<=1e-8,s.space<=1e-8],[s.status,'quote_quality','incomplete_scales','in_opposing_zone','no_forward_peak','no_cushion','no_space'],default='geometry_only')
assert (s.geometry==s.reason.eq('geometry_only')).all()
for label,bp in [('quote',0),('main',3),('stress',5)]:
 cost=s.mid*bp/10000
 s[label+'_cost']=cost
 s[label+'_gain']=(s.space-cost).where(s.geometry)
 s[label+'_loss']=(s.risk+cost).where(s.geometry)
 s[label+'_ratio']=s[label+'_gain']/s[label+'_loss']
s['stress_slip_loss']=s.stress_loss+s.spread
s['stress_slip_gain']=s.stress_gain-s.spread
s['budget100_oz']=np.floor(100/s.stress_slip_loss).where(s.stress_slip_gain>0)
s=s.reset_index()
save(s,'snapshots');last=s.groupby('id',sort=False).tail(1)
save(last,'terminal');save(last[last.status=='confirmed'],'confirmations')
print(last.status.value_counts(),last.reason.value_counts(),last.geometry.sum())
save(last.groupby(['event','status']).size().reset_index(name='n'),'events')
save(last.assign(year=pd.to_datetime(last.D,unit='ms').dt.year).groupby('year').agg(events=('id','size'),confirmed=('status',lambda t:t.eq('confirmed').sum()),complete=('geometry','sum')) .reset_index(),'annual')
save(z.groupby('tf').agg(zone_rows=('key','size'),peak=('peak','sum'),broken=('broken','sum'),eligible=('candidate','sum')) .reset_index(),'levels_audit')
guard()


