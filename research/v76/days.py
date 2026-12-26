from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent;P=R.parent
z=np.load(P/'v63/data.npz');sel=np.load(P/'v64/split.npz')['sel'];yr=z['year'];test=sel[yr[sel]>=2022];D=z['D'];dates=pd.to_datetime(z['dates']);end=z['idx'][test,-1]
assert dates.max().year==2025
rows=[]
for mode in ['base','gap','aug','mirror','deep']:
 prob=np.mean([np.load(P/f'v64/{mode}{i}.npz')['p'] for i in [58,59,60]],0)
 for j in range(4 if mode in ['mirror','deep'] else 2):
  pred=prob[:,j].argmax(1);score=prob[:,j].max(1)
  for days in [1,5,10,20]:
   valid=end+days<len(D)
   ix=end[valid,None]+np.arange(1,days+1)
   a=D[ix].reshape(len(ix),-1,4);c=a[:,:,3];v=np.isfinite(c)
   first=a[np.arange(len(a)),v.argmax(1),0]
   ran=np.nanmax(a[:,:,1],1)-np.nanmin(a[:,:,2],1)
   net=(c[:,-1]-first)/ran
   ok=v[:,-1]&(v.sum(1)>=days*20)
   y=np.where(net>.30,0,np.where(net<-.30,2,1))
   for state in [0,1,2]:
    tr=(yr[test]==2022)&(pred==state)
    cut=np.quantile(score[tr],.8) if tr.any() else 2
    b=ok&(yr[test][valid]>2022)&(pred[valid]==state)
    top=b&(score[valid]>=cut)
    rows.append([mode+('F' if j>1 else ''),[20,5][j%2],days,state,b.sum(),top.sum(),(y[ok&(yr[test][valid]>2022)]==state).mean(),(y[b]==state).mean() if b.any() else np.nan,(y[top]==state).mean() if top.any() else np.nan])
s=pd.DataFrame(rows,columns='model window future state n high prior rate selected'.split());s.to_csv(R/'days.csv',index=False)
print(s[(s.model=='mirrorF')&(s.state==1)].round(3).to_string(index=False))
