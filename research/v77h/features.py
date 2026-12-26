from pathlib import Path
import sys,pandas as pd,numpy as np,torch as t
from torch import nn
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
guard()
t.set_grad_enabled(False);t.set_num_threads(2)
R=P/'v59'
src=(R/'train.py').read_text(encoding='utf-8-sig')
exec((src[src.index('def feat'):src.index('A=feat')]+src[src.index('class Net'):src.index('rows=[]')]).replace("device='cuda'","device='cpu'"))
def bars(n):
 m=pd.read_parquet(P/f'bars_checked/train_2016_2025/M{n}.parquet')
 assert m.available_utc.dt.year.max()<=2025
 m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
 return pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
m=bars(5);b=bars(15)
def window(m,D,n,steps):
 time=D[:,None]//(n*60000)*(n*60000)+np.array(steps)*n*60000
 return m.reindex(pd.to_datetime(time.ravel(),unit='ms',utc=True)).values.reshape(len(D),-1,4)
d=pd.read_csv(P/'v77e/universe.csv').query("direction==1").copy()
assert len(d)==2734*3 and d.year.between(2016,2025).all()
q=d.query("sc=='main'").set_index('uid').copy()
D=q.decision.values;S=q.side.values;U=q.atr.values
assert (D==q.touch+900000).all()
w=window(m,D,5,[-2,-1,0]);c=w[:,:,3]
q['ready']=np.isfinite(w).all((1,2))&q.ok
q['move']=S*(c[:,2]-c[:,0])/U
q['last']=S*(c[:,2]-c[:,1])/U
q['eff']=abs(c[:,2]-c[:,0])/np.maximum(np.abs(np.diff(c)).sum(1),1e-8)
q['body']=(S[:,None]*(w[:,1:,3]-w[:,1:,0])).sum(1)/np.maximum((w[:,1:,1]-w[:,1:,2]).sum(1),1e-8)
q['pull']=np.where(S==1,w[:,1:,1].max(1)-c[:,2],c[:,2]-w[:,1:,2].min(1))/U
q['recover']=S*(c[:,2]-q.level)/U>=.1
q['force']=q.recover&(q.move>=.3)&(q['last']>0)&(q.eff>=.65)&(q.body>=.3)&(q.pull<=.25)
q['multi']=q.periods>=3
def infer(D):
 global A,B
 a0=window(m,D,5,range(-48,1));b0=window(b,D,15,range(-32,1))
 mask=np.isfinite(a0).all((1,2))&np.isfinite(b0).all((1,2))
 A=feat(a0[mask]).reshape(-1,4);B=feat(b0[mask]).reshape(-1,4)
 res={}
 for k in 'LBS':
  probs=[]
  for seed in [58,59,60]:
   net=Net(k);net.load_state_dict(t.load(R/f'{k}{seed}.pt',map_location='cpu',weights_only=True));net.eval()
   probs.append(t.cat([net(j).softmax(1) for j in t.arange(len(A)//48).split(256)]).numpy())
  res[k]=np.mean(probs,axis=0)
 return mask,res
sel=q.year>=2024
mask,res=infer(D[sel]);idx=q.index[sel][mask]
for k,v in res.items():
 q.loc[idx,k+'new']=v.argmax(1)
 q.loc[idx,k+'conf']=v.max(1)
q['cov']=q.Lnew.notna()
q['align']=(q.Lnew==1-S)&(q.Bnew!=1+S)
q['struct']=q.Snew.isin([2,3])&(q.Lnew==1-S)
q['joint']=q.force&q.multi&q['align']
future=window(m,D,5,[6,12])[:,:,3]
q['r30']=S*(future[:,0]-q.entryPrice)/U;q['r60']=S*(future[:,1]-q.entryPrice)/U
q['label']=np.select([~np.isfinite(future).all(1),(q.r30>=.25)&(q.r60>=.5),q.r60<=0],['missing','sustain','fail'],'mixed')
q.to_csv(O/'features.csv')
print(q.groupby('year')[['ready','force','cov','joint']].sum())
guard()
prior=window(m,q.touch.values,5,[-6,0])[:,:,3]
q['approach']=S*(prior[:,1]-prior[:,0])/U<=-.3
q['bounce']=q.recover&(q.move>0)
q['turn']=q.approach&q.bounce
q['burst']=q.turn&q.force
q['short']=q.bounce&(q.r60<=0)
q['oldAlign']=(q.L==1-S)&(q.B!=1+S)
q['g61']=q.box&q.ok
q.to_csv(O/'features.csv')
old=pd.read_csv(P/'v77g/original61.csv')
test=d.merge(old[['uid','sc','net','entry','exit']],on=['uid','sc'],suffixes=('','Old'))
assert len(test)==183 and np.allclose(test.net/test.oz,test.netOld) and (test.entry==test.entryOld).all() and (test.exit==test.exitOld).all()
assert set(old.uid)==set(q[q.g61].index)
assert (d.entry>d.decision).all() and np.allclose(d.net,(d.exitPrice-d.entryPrice)*d.side*d.oz-d.fee)
sets={'base':q.ready,'old61':q.g61,'bounce':q.ready&q.bounce,'turn':q.ready&q.turn,'burst':q.ready&q.burst,'force':q.ready&q.force,'multi':q.ready&q.force&q.multi,'cov':q.ready&q['cov'],'old':q.ready&q['cov']&q.oldAlign,'align':q.ready&q['align'],'struct':q.ready&q.struct,'force24':q.ready&q.force&q['cov'],'fusion':q.ready&q.force&q['align'],'joint':q.ready&q.joint}
rows=[];logs=[];ann=[]
rng=np.random.default_rng(778)
for key,mask in sets.items():
 for sc,g in d[d.uid.isin(q.index[mask])].sort_values('decision').groupby('sc'):
  last=0;ids=[]
  for r in g.itertuples():
   if r.decision>last:ids.append(r.Index);last=r.exit
  z=g.loc[ids].copy()
  for k in 'net spread fee localDD low high floating margin'.split():z[k]/=z.oz
  z.oz=1;z['tag']=key
  z['nav']=1e5+z.net.cumsum()
  pre=z.nav-z.net
  peak=np.maximum.accumulate(np.r_[1e5,(pre+z.high).values[:-1]])
  z['draw']=np.maximum(peak-pre-z.low,z.localDD)
  assert (pre+z.low>z.margin).all()
  logs.append(z)
  h=q.loc[z.uid];h=h[h.label!='missing']
  yy=z.groupby('year').net.agg(['size','sum'])
  for yr,j in yy.iterrows():ann.append([key,sc,yr,j['size'],j['sum']])
  w=z.groupby(pd.to_datetime(z.day).dt.to_period('W')).net.agg(['size','sum'])
  ix=rng.integers(len(w),size=(2000,len(w)))
  lo,hi=np.quantile(w['sum'].values[ix].sum(1)/w['size'].values[ix].sum(1),[.025,.975])
  rows.append([key,sc,len(g),len(z),len(h),100*(h.label=='sustain').mean(),100*(h.label=='fail').mean(),z.net.sum(),z.net.mean(),100*(z.net>0).mean(),z.draw.max(),z.floating.max(),(z.net+z.fee+z.spread).sum(),z.spread.sum(),z.fee.sum(),(yy['sum']>0).sum(),len(yy),lo,hi,z.net[z.year==2025].sum(),sum(z.year==2025)])
s=pd.DataFrame(rows,columns='tag sc candidates n labels sustain fail net avg win dd floating gross spread fee positive years lo hi late n25'.split())
s.to_csv(O/'summary.csv',index=False)
pd.concat(logs).to_csv(O/'accounts.csv',index=False)
pd.DataFrame(ann,columns='tag sc year n net'.split()).to_csv(O/'annual.csv',index=False)
print(s.query("sc=='main'")[['tag','n','sustain','fail','net','avg','dd','gross','n25','late']].round(3).to_string(index=False))
print(s.query('net>0')[['tag','sc','net']])
guard()
def auc(x,y):
 n=y.sum()
 if n==0 or n==len(y):return np.nan
 return (x.rank()[y].sum()-n*(n+1)/2)/(n*(len(y)-n))
rows=[]
h=q.loc[idx].copy()
h['localScore']=res['L'][np.arange(len(idx)),(1-h.side).astype(int)]
h['bgScore']=res['B'][np.arange(len(idx)),(1-h.side).astype(int)]
h['structureScore']=res['S'][:,2:4].sum(1)
h['combo']=(h.localScore+h.bgScore+h.structureScore)/3
h[['localScore','bgScore','structureScore','combo']].to_csv(O/'scores.csv')
for year,z in [('十年',q),('2024',h[h.year==2024]),('2025',h[h.year==2025])]:
 z=z[z.ready&z.turn&(z.label!='missing')].copy()
 z['retain']=-z.pull
 for col in ['move','body','eff','retain','localScore','bgScore','structureScore','combo']:
  if col in z:
   rows.append([year,col,len(z),auc(z[col],z.label=='sustain'),auc(z[col],z.net>0)])
scores=pd.DataFrame(rows,columns=['period','score','n','sustain','profit'])
scores.to_csv(O/'auc.csv',index=False)
print(scores.round(3).to_string(index=False))
