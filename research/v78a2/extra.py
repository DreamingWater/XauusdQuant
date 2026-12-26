from levels import *
guard()
def read(n):return pd.read_csv(O/(n+'.csv'),float_precision='round_trip')
def save(x,n):x.to_csv(O/(n+'.csv'),encoding='utf-8-sig',index=False)
s=read('snapshots');c=s[s.status=='confirmed'].copy();g=c[c.geometry].copy()
g['year']=pd.to_datetime(g.D,unit='ms').dt.year
g['stress_slip_ratio']=g.stress_slip_gain/g.stress_slip_loss
g['near_diff']=g.strong_zone!=g.nearest_zone
g['touch_only']=g.cross_ms.isna()
for k in ['quote','main','stress','stress_slip']:g[k+'_2']=g[k+'_ratio']>=2
save(g,'geometry')
a=g.groupby('year').agg(quote2=('quote_2','sum'),main2=('main_2','sum'),stress2=('stress_2','sum'),extra2=('stress_slip_2','sum')).reset_index()
save(read('annual').merge(a,on='year'),'annual_detail')
clean=s.drop(columns=['segment','mismatch'])
assert not clean.columns.isin(['entry','exit','net','mfe','mae','label']).any()
clean.to_parquet(O/'asof_only.parquet',index=False)
cols=['key','id','step','status','decision_ms','event','side','reason','entry_ref','target_ref','invalid_ref','geometry','quality','blocked','tf_ok','risk','space','main_ratio']
save(c[cols],'decision_index')
print(a.to_string(index=False))
print(g.groupby('event')[['quote_2','main_2','stress_2','stress_slip_2']].sum())
print(g[g.main_2].segment.nunique(),g[g.main_2].touch_only.sum(),g[g.main_2].side.value_counts())
print(pd.crosstab(g.nearest_tf,g.side));print('steps',c.step.value_counts())
print(g[g.main_2][['id','entry_ref','invalid_ref','target_ref','risk','space','main_gain','main_loss','main_ratio','stress_ratio','stress_slip_ratio']].head(2).to_string())
print(c[c.reason=='incomplete_scales'].tf_ok.value_counts())
guard()
z=pd.read_parquet(O/'zones.parquet')
allopp=z[z.active&z.opposing]
a=allopp[allopp.distance>0].groupby('key').distance.min()
g['all_space']=g.key.map(a)
g['all_blocked']=g.key.isin(allopp.loc[allopp.overlap,'key'])
g['all_ratio']=((g.all_space-g.main_cost)/g.main_loss).where(~g.all_blocked)
g['all_2']=g.all_ratio>=2
print('sensitivity',g.all_2.sum(),(g.main_2&g.all_blocked).sum(),g.loc[g.main_2,'all_2'].sum())
print('high ratios',sum(g.main_ratio>=5),sum(g.main_2&(g.risk<=2*g.spread)),sum(g.main_2&(g.risk<=g.main_cost)))
save(g,'geometry')
q=pd.read_parquet(O/'coverage.parquet');q=q[q.key.isin(c.loc[c.reason=='incomplete_scales','key'])]
print(q[q.old|q.holes.eq(1)|q['count'].isna()].groupby('tf').size())
guard()
