from analysis import *
guard()
def diagnose():
 out=[]
 for r0 in main.itertuples():
  with np.load(O/f'{r0.key}.npz') as p:t=p['t'];b=p['b']*.001;h=p['h']*.001
  s=r0.side;j=np.searchsorted(t,1000);l=t.searchsorted(3600000,'right')
  E=(h if s==1 else b)[j]
  g=(b if s==1 else h)
  n=s*(g[j:l]-E)-E*.0003
  assert np.allclose([n.max(),-n.min()],[r0.mfe,r0.mae])
  stop=np.where(s*(g[j:l]-r0.wide)<=0)[0]
  before=n[:stop[0]+1] if len(stop) else n
  k=j
  for i in range(j,l):
   if n[i-j]>n[k-j]:k=i
   if s*(g[i]-r0.wide)<=0 or (n[k-j]>=r0.M5_atr and n[k-j]-n[i-j]>=.75*r0.M5_atr):break
  else:i=l
  trigger=int(t[i]) if i<l else 3600000
  idx=t.searchsorted(trigger+1000)
  assert t[idx]==r0.exitms and abs(s*(g[idx]-E)-E*.0003-r0.pnl)<1e-6
  out.append([r0.key,before.max(),n.max(),r0.R,s*((h[idx]+b[idx]-h[j]-b[j])/2),(h[idx]-b[idx]+h[j]-b[j])/2,E*.0003,r0.pnl])
 d=pd.DataFrame(out,columns='key before full R mid grossSpread fee net'.split());d.to_csv(O/'diagnostic.csv',index=False)
 print('1R',sum(d.full>=d.R),sum(d.before>=d.R),'pos',sum(d.before>0))
 print(d.mean())
def account():
 curves=[]
 for (sc,mode),g in r[(r.H==60)&(r['mode'].isin(['time','trail','atr','stop','protect','oneR']))].groupby(['scenario','mode']):
  for focus in [True,False]:
   group=g[g.focus] if focus else g
   end=0;cash=100000
   for h in group.sort_values(['D','key']).itertuples():
    if h.D<end:continue
    size=min(cash*.005/(h.risk+h.mid*(.0003 if sc=='base' else .0005)),cash/h.entry_ref)
    cash+=size*h.pnl;end=h.D+h.exitms
    curves.append([sc,mode,focus,h.key,end,size,cash,h.pnl])
   u=pd.DataFrame([v for v in curves if v[0:3]==[sc,mode,focus]])
   c=np.r_[100000,u[6].values]
   print(sc,mode,focus,len(u),round(100*(u[7]>0).mean(),2),round(cash,2),round(((cash/100000)**.1-1)*100,4),round((1-c/np.maximum.accumulate(c)).max()*100,2))
 pd.DataFrame(curves,columns='scenario mode focus key exitUTCms ounces balance pnlPerOz'.split()).to_csv(O/'account.csv',index=False)
if __name__=='__main__':
 account()
 print('sub',group(main.assign(group=np.select([(main.costATR<=.5)&(main.bodyATR>=.5),main.costATR<=.5],['both','cheap'],default='other')),['group']).round(3))
 print('focus',group(x[(x.H==60)&x.focus&(x['mode']=='trail')],['scenario']).round(3))
 print('2025',main[main.focus].groupby('year').pnl.sum())
 diagnose();guard()
