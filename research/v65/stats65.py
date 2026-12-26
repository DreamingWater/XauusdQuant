from events import *
rng=np.random.default_rng(650);b=rng.integers(0,120,(20000,40));weights=np.zeros((20000,120))
for k in range(3):np.add.at(weights,(np.arange(len(b))[:,None],(b+k)%120),1)
def ci(m,q):
 sm=np.bincount(m,weights=q,minlength=120);n=np.bincount(m,minlength=120)
 d=weights@n;v=(weights@sm)/np.maximum(d,1)
 return np.quantile(v,[.025/32,1-.025/32])
d=pd.read_parquet(R/'endpoints.parquet');e=pd.read_parquet(R/'events.parquet');paths=pd.read_parquet(R/'paths.parquet')
c=d[d.control==1][['id','h','net','status']].rename(columns={'net':'matched','status':'control_status'})
f=d[d.control==0].merge(c,how='left',on=['id','h']).merge(paths,how='left',on=['id','h']).sort_values(['id','h'])
f['diff']=f.net-f.matched;f['spreadOnly']=f.net+3;f['stress']=f.net-3
f['year']=f.signal.dt.year;f['mon']=(f.year-2016)*12+f.signal.dt.month-1
f['signedMove']=np.sign(f.gross);f['profitable']=np.where(f.net.isna(),np.nan,(f.net>0).astype(float))
f.to_csv(R/'outcomes.csv',index=False);f.to_parquet(R/'outcomes.parquet')
f[f.status.ne('ok')|f['first'].eq('gap')].to_csv(R/'exceptions.csv',index=False)
annual=f.groupby(['event','h','year']).net.agg(['count','mean','sum']).reset_index();annual.to_csv(R/'annual.csv',index=False)
rows=[]
for (i,h),g in f.groupby(['event','h']):
 t=g[g.net.notna()];p=t[t['diff'].notna()];y=t.groupby('year').net.mean()
 lo,hi=ci(t.mon,t.net);pl,ph=ci(p.mon,p['diff']);early=t[t.year<=2020].net.mean();late=t[t.year>2020].net.mean();cover=len(t)/len(g);pair=len(p)/len(g)
 n=t.net;win=n[n>0];lose=n[n<0]
 passed=len(t)>=200 and cover>=.98 and sum(y>0)>=7 and min(early,late,t.stress.mean(),t.delay.mean(),lo,pl)>0 and pair>=.6
 rows.append(dict(event=i,h=h,total=len(g),n=len(t),coverage=cover,gross=t.gross.mean(),spread=t.spread.mean(),spreadOnly=t.spreadOnly.mean(),net=n.mean(),med=n.median(),stress=t.stress.mean(),delay=t.delay.mean(),win=(n>0).mean(),profitFactor=win.sum()/-lose.sum(),early=early,late=late,posYears=(y>0).sum(),lo=lo,hi=hi,pairs=len(p),pairCover=pair,pairedEvent=p.net.mean(),control=p.matched.mean(),diff=p['diff'].mean(),pairLo=pl,pairHi=ph,exclusive=t[t.exclusive].net.mean(),paths=t.mfe.count(),mfe=t.mfe.mean(),mae=t.mae.mean(),TP=sum(t['first']=='TP'),SL=sum(t['first']=='SL'),none=sum(t['first']=='none'),passed=passed))
s=pd.DataFrame(rows);s.to_csv(R/'scores.csv',index=False)
print(s.loc[s.h==120,['event','n','gross','spread','net','win','posYears','diff','mfe','mae','TP','SL']].round(2).to_string(index=False))
print(s[['gross','spreadOnly','net','stress','delay','posYears','exclusive','pairLo','pairCover','early','late','diff']].agg(['min','max']).round(3).T)
print(s.nlargest(3,'net')[['event','h','net','spreadOnly','lo','hi','early','late','posYears','diff','pairLo','pairHi']].round(3).to_string(index=False))
blind=e.set_index('id').loc[np.load(R/'blind_ids.npy')].copy();blind['eye']=[{'d':-1,'r':0,'u':1}[x] for x in (R/'blind.txt').read_text(encoding='utf-8-sig').split()];print('eye',sum(blind.eye==blind.state))
blind.to_csv(R/'blind.csv');print('passes',s.passed.sum(),'gross+',sum(s.gross>0),'only+',sum(s.spreadOnly>0),'diff+',sum(s['diff']>0))
print('exclusive',f[f.exclusive].groupby('h').net.agg(['mean','count']))
print('missing',f.delay.isna().sum(),len(f[f.matched.notna()]))
