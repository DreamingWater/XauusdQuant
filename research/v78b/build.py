from pathlib import Path
import sys,pandas as pd,numpy as np,json
O=Path(__file__).resolve().parent;P=O.parent;R=P/'v78a2'
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
a=pd.read_csv(R/'geometry.csv',float_precision='round_trip').query('geometry').set_index('key').sort_values('D')
assert len(a)==a.id.nunique()==468 and a.year.between(2016,2025).all()
a['utc']=pd.to_datetime(a.D,unit='ms')
assert (a.utc.dt.year==a.year).all() and (a.quote_ms<a.D).all() and (a.extreme_ms<a.D).all()
tfs=['M5','M15','H1','H4','D1']
z=pd.read_parquet(R/'zone_history.parquet')
z=z[z.key.isin(a.index)&z.active&z.opposing].copy()
assert (z.last_confirm<=z['asof']).all() and (z['asof']<=a.loc[z.key].D.values).all()
z['grade']=np.select([(z.peak&(z.pivots>=1))|(z.pivots>=2),z.peak|(z.pivots==1)],['A','B'],default='C')
z=z.sort_values(['key','lo','hi'])
z['cluster']=(z.lo>z.groupby('key').hi.cummax().groupby(z.key).shift().fillna(-np.inf)).cumsum()
cl=z.groupby(['key','cluster']).agg(lo=('lo','min'),hi=('hi','max'),sources=('zone','size'),frames=('tf','nunique'),best=('grade','min'))
cl.to_csv(O/'clusters.csv');z.to_csv(O/'levels.csv',index=False)
print(len(z),len(cl),sum(cl.frames>1),pd.crosstab(z.grade,z.peak))
E=a.entry_ref;s=a.side;c=a.mid*.0003
a['wide']=s*np.minimum(s*a.invalid_ref,s*a.edge-.1*a.width-a.spread/2)
bars=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
assert bars.available_utc.dt.year.between(2016,2025).all()
bars=bars[bars.full_minutes&bars.in_23h_window&~bars.ambiguous_close&~bars.ambiguous_open].set_index('available_utc')
bars.index=bars.index.asi8//1000000
assert bars.index.is_unique
charts={str(k):{} for k in a.index}
for tf in tfs:
 m=pd.read_parquet(P/'v77d0/exact'/(tf+'.parquet'))
 assert m.index.year.min()>=2016 and m.index.year.max()<=2025 and m.index.is_unique and m.index.is_monotonic_increasing
 T=m.index.asi8//1000000;v=m[['open','high','low','close']].values
 for k,r in a.iterrows():
  j=T.searchsorted(r.D,'right')
  assert T[j-1]==r[tf+'_ms']<=r.D
  charts[str(k)][tf]=v[max(0,j-72):j].round(4).tolist()
  if tf=='M5':
   times=r.origin-np.arange(23,-1,-1)*300000
   x=r.side*bars['bid_low' if r.side==1 else 'ask_high'].reindex(times).values
   for i in range(21,1,-1):
    if np.isfinite(x[i-2:]).all() and x[i]<min(x[i-2],x[i-1],x[i+1],x[i+2]) and x[i]<r.side*r.edge-r.spread/2:
     a.loc[k,'swing']=x[i]*r.side
     a.loc[k,'known']=times[i+2];break
a['deep']=s*np.minimum(s*a.wide,s*a.swing)
assert (a.known.dropna()<=a.origin[a.known.notna()]).all()
print('swing',a.swing.count())
for name,mask in {'peak':z.peak,'all':z.active,'AB':z.grade!='C','A':z.grade=='A','P2':z.peak|(z.pivots>=2)}.items():
 t=z[mask];hit=a.index.isin(t[t.overlap].key)
 near=t[t.distance>0].sort_values(['distance','zone']).drop_duplicates('key').set_index('key').reindex(a.index)
 a[name+'_hit']=hit;a[name+'_zone']=near.zone;a[name+'_target']=near.near.where(~hit)
 for kind,stop in [('base',a.invalid_ref),('wide',a.wide),('deep',a.deep)]:
  a[name+'_'+kind]=(s*(a[name+'_target']-E)-c)/(s*(E-stop)+c)
 print(name,hit.sum(),sum(~hit&near.near.isna()),[sum(a[name+'_'+k]>=2) for k in ['base','wide','deep']])
assert np.allclose(a.peak_base,a.main_ratio) and np.allclose(a.all_base,a.all_ratio,equal_nan=True)
a['stress']=(s*(a.AB_target-E)-a.mid*.0005-a.spread)/(s*(E-a.wide)+a.mid*.0005+a.spread)
a['weak']=a.index.isin(z[z.overlap&(z.grade=='C')].key)
a['soft_before']=a.index.isin(z[(z.grade=='C')&(z.overlap|((z.distance>0)&(z.distance<a.space.reindex(z.key).values)))].key)
a['pass2']=a.AB_wide>=2
a['risk_wide']=s*(E-a.wide)
a['room']=s*(a.AB_target-E)
a['dist_for_2']=2*a.risk_wide+3*c
a.to_csv(O/'audit.csv',encoding='utf-8-sig')
assert set(a[a.main_2].index)==set(pd.read_csv(P/'v78a3/review.csv').key)
print(a.groupby('year')[['id','main_2','AB_hit','pass2']].agg({'id':'size','main_2':'sum','AB_hit':'sum','pass2':'sum'}))
print(a.groupby('event').pass2.agg(['size','sum']),a[a.pass2][['weak','soft_before']].sum(),sum(a.stress>=2))
print(a[a.AB_deep>=2][['AB_deep','stress','weak']])
print('AB subsets',a[a.main_2].AB_hit.sum(),sum(a.main_2&~a.AB_hit&(a.AB_base<2)))
print('compare',a.groupby('pass2').risk_wide.median(),sum(a.room<=c),sum(a.pass2&(a.all_wide>=2)))
print(a[['risk','risk_wide','space','room']].median(),sum(a.wide!=a.invalid_ref))
(O/'bars.json').write_text(json.dumps(charts,allow_nan=False))
guard()
