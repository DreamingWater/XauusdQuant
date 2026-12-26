from pathlib import Path
import pandas as pd,numpy as np,sys
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/'v77g'))
from current_guard import guard
guard()
def rd(n):return pd.read_csv(O/(n+'.csv'))
def export(d,n):d.to_csv(O/(n+'.csv'),encoding='utf-8-sig',index=False)
a=rd('breakout_index')
assert a.id.is_unique
export(a[~a.m5x3],'window_gaps')
print(a.groupby('event').segment.nunique(),a.segment.nunique())
print(a.groupby('event').size())
print('same time',sum(a.D==a.sourceD), 'actual latest',sum(a.sourceD>a.D))
f=rd('box_geometry')
f['retained']=f.retained.eq(True)
x=rd('v3_trace')
z=rd('R_geometry')
print('R',z[z.ordered].groupby(z.time.str[:4]).size(),sum(z.ordered&(z.minM5<z.anchor)),sum(z.D==z.sourceD))
print('f',sum(f.retained&f.outside&f.snapshot_ordered),sum(f.retained&f.snapshot_ordered),sum(f.snapshot_ordered&~f.ordered))
print('years',pd.to_datetime(x.D,unit='ms').dt.year.value_counts().sort_index())
rows=[]
for name,u,sgn,stop,target in [('box',f,f.side,f.extreme,f.center),('R',z,1,z.minM5,z.opposite),('V3',x,x.side,x.preExtreme,x.opp)]:
 d=pd.DataFrame(dict(source=name,source_row=u.index,decision_ms=u.D,side=sgn,bid=u.bid,ask=u.ask,invalid_ref=stop,target_ref=target))
 assert (d.ask>=d.bid).all()
 d['entry_ref']=np.where(d.side==1,d.ask,d.bid)
 d['exit_ref']=np.where(d.side==1,d.bid,d.ask)
 d['space_raw']=d.side*(d.target_ref-d.entry_ref)
 d['risk_raw']=d.side*(d.entry_ref-d.invalid_ref)
 d['cushion']=d.side*(d.exit_ref-d.invalid_ref)
 d['ordered']=(d.space_raw>1e-8)&(d.cushion>1e-8)
 d['quality']=x.ready&x.valid if name=='V3' else True
 d['eligible_geometry']=d.ordered&d.quality
 print(name,len(d),d.ordered.sum(),d.eligible_geometry.sum(),sum(d.space_raw<=1e-8),sum(d.cushion<=1e-8))
 d['source_key']=(u.D.astype(str)+'_'+u.hours.astype(str)) if name=='box' else (u.id69 if name=='R' else u.uid).astype(str)
 assert d.source_key.is_unique
 rows.append(d)
o=pd.concat(rows,ignore_index=True)
o['year']=pd.to_datetime(o.decision_ms,unit='ms').dt.year
assert o.year.between(2016,2025).all()
export(o,'snapshot_audit')
export(o.groupby(['source','year']).agg(rows=('source','size'),quotes=('bid','count'),target=('target_ref','count'),ordered=('ordered','sum'),geometry=('eligible_geometry','sum')).reset_index(),'snapshot_years')
print(len(rd('manifest')))
guard()
