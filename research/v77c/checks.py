from pathlib import Path
import hashlib,msvcrt,sys,pandas as pd,numpy as np
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
lock=open(R/'tick.lock','a+b');msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
d=pd.read_csv(R/'audit.csv')
assert d.year.between(2021,2025).all() and d.gap.le(120).all()
d['kind']=np.select([d.wait.eq(0),d.pos.lt(-.2)],['initial','jump'],'approach')
d['win']=d.result.gt(0)
d['day']=d.time.str[:10]
d['votes']=d.M5+d.M15+d.H1+d.H4
d['speed']=pd.cut(d.move30,[-np.inf,-.2,0,np.inf],labels=['fast','slow','other'])
a=pd.concat([d.assign(group='all'),d[d.lrBuySell].assign(group='lr'),d[d.gbBuySell].assign(group='gb')])
for k in ['year','kind','votes','speed','reclaim','retest']:
 a.groupby(['h','side','group',k],observed=True).agg(n=('uid','size'),days=('day','nunique'),avg=('result','mean'),median=('result','median'),win=('win','mean')).to_csv(R/f'check_{k}.csv',mode='x')
print(d[d.h==0].kind.value_counts())
v=pd.read_csv(R.parent/'v77/out.csv',low_memory=False)
assert v.year.between(2016,2025).all()
f=pd.concat([pd.read_csv(i,usecols=['uid','net60','stamp','maxGap']) for i in R.glob('202[1-5]-??.csv')]).join(v[['method','time','side']],on='uid')
rows=[]
for method in ['ATR','Pivot','Random','H2']:
 p=d[d.h==0].merge(f[f.method==method][['time','side','net60','maxGap','stamp']],on=['time','side'],validate='1:1',suffixes=('','_ref'))
 p['diff']=p.result-p.net60_ref
 p['offset']=(p.stamp-p.stamp_ref).abs()/60000
 rows.append(p.assign(controlMethod=method)[['controlMethod','uid','side','year','offset','diff','result','net60_ref','maxGap_ref']])
q=pd.concat(rows)
q.to_csv(R/'matched.csv',index=False,mode='x')
print(q.groupby('controlMethod').diff if False else q.groupby('controlMethod')['diff'].agg(['size','mean']))
