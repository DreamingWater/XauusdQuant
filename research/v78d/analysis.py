from sim import *
raw=pd.read_csv(O/'runs.csv')
r=raw.merge(a,on='key',validate='m:1')
valid=r[r['mode']=='time'].groupby('key').size()
x=r[r.key.isin(valid[valid==8].index)]
b=x[x.scenario=='base']
main=b[(b.H==60)&(b['mode']=='trail')]
def summarize(u):
 return pd.Series(dict(n=len(u),wins=(u.pnl>0).sum(),rate=(u.pnl>0).mean()*100,avg=u.pnl.mean(),med=u.pnl.median(),avgR=u.multiple.mean(),sum=u.pnl.sum(),positiveYears=(u.groupby('year').pnl.sum()>0).sum(),lag=(u.lag>5000).sum()))
def group(u,c):
 return pd.DataFrame([dict(zip(c,k if isinstance(k,tuple) else [k]),**summarize(g)) for k,g in u.groupby(c)])
def go():
 q=pd.read_csv(O/'quality.csv');print(pd.crosstab([q.scenario,q.H],q.reason))
 m=group(x,['scenario','H','mode']);m.to_csv(O/'summary.csv',index=False)
 print(m[m.scenario=='base'].pivot(index='mode',columns='H',values='avg').round(3))
 print(m[(m.scenario=='base')&(m.H==60)].round(3).to_string(index=False))
 path=[]
 for H,u in b[b['mode']=='time'].groupby('H'):
  path.append([H,len(u),u.mfe.median(),u.mae.median(),(u.mfe>0).mean()*100,(u.mfe>=u.R).mean()*100,((u.mfe>0)&(u.pnl<=0)).mean()*100,u.favtime.median()])
 d=pd.DataFrame(path,columns='H n MFE MAE positive reachedR giveback tPeak'.split());print(d.round(2));d.to_csv(O/'space.csv',index=False)
 print(group(main,['reason']).round(3).to_string(index=False))
 print('stress',m[(m.scenario=='stress')&(m.H==60)].avg.round(3).tolist())
 f=[]
 for col in ['costATR','volBP','bodyATR','aheadATR','rangeATR','riskATR','step','side','spread']:
  diff=lambda z:z[z.pnl>0][col].median()-z[z.pnl<=0][col].median()
  years=[diff(v) for _,v in main.groupby('year')]
  f.append([col,main[main.pnl>0][col].median(),main[main.pnl<=0][col].median(),sum(np.sign(i)==np.sign(diff(main)) for i in years),*years])
 F=pd.DataFrame(f,columns=['factor','win','nonwin','agree',*range(2016,2026)]);F.to_csv(O/'features.csv',index=False);print(F.iloc[:,:4].round(3))
 print(group(main,['event']).round(3))
 group(x,['scenario','H','mode','year']).to_csv(O/'annual.csv',index=False)
 group(x,['scenario','H','mode','reason']).to_csv(O/'cohort.csv',index=False)
 print('18',group(b[(b.H==60)&b.focus],['mode']).round(3))
 print('lag max',x.lag.max(),'full',raw.lag.max())
if __name__=='__main__':go()
