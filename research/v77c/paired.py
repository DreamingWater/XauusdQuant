from pathlib import Path
import pandas as pd,numpy as np,sys
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 21:30Z')
x=pd.concat([pd.read_csv(R/f'exit-{y}-{m:02}.csv') for y in range(2021,2026) for m in range(1,13)])
d=pd.read_csv(R/'audit.csv')
z=x.merge(d.query('h==60')[['uid','h','side','year','time','result']],on=['uid','h'],validate='m:1')
z['week']=pd.to_datetime(z.time.str[:10]).dt.to_period('W')
z['diff']=(z.net-z.result).round(10)
out=[]
rng=np.random.default_rng(7703)
for (side,k),g in z.groupby(['side','rule']):
 a=g.groupby('week')['diff'].agg(['sum','size']).to_numpy()
 boot=a[rng.integers(len(a),size=(10000,len(a)))].sum(axis=1)
 v=g.net
 gain=v[v>0].mean();loss=v[v<=0].mean()
 out.append([side,k,len(v),g['diff'].mean(),*np.quantile(boot[:,0]/boot[:,1],[.025,.975]),(g.reason!='time').mean(),gain,loss,-loss/(gain-loss),v[v<=v.quantile(.05)].mean(),v.nlargest(len(v)-5).mean(),v.nsmallest(len(v)-5).mean(),(g.groupby('year')['diff'].mean()>0).sum()])
t=pd.DataFrame(out,columns='side rule n delta loDelta hiDelta triggered gain loss breakEven es5 dropWorst5 dropBest5 betterYears'.split())
t.to_csv(R/'paired_verified.csv',index=False,mode='x')
print(t.query('side==1').round(2).to_string(index=False))

