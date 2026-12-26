from build import *
a=pd.read_csv(O/'fixed.csv')
f=pd.read_parquet(O/'scan.parquet')
t=pd.read_csv(O/'ticks.csv')
g=t.merge(f,on='D',validate='m:1').sort_values('D')
g['hv']=(g.vol>=10)&(g.cost<=.5)
g['middle']=g.year.between(2021,2023)
g['session']=g.D//14400000%6
b=g[g.lag==1000]
rules=['trend','reversal','edge','space']
def side(x,r,field):
 return np.where(x[r]>0,x['L'+field],x['S'+field])
def calc():
 metrics=[];account=[];curves=[]
 for lag,y in g.groupby('lag'):
  for rule in rules+['long','short']:
   z=y.copy()
   if rule in ['long','short']:z[rule]=1 if rule=='long' else -1
   z=z[z[rule]!=0].copy()
   for col in ['net','bar','hit','mfe','mae','ms']:z[col]=side(z,rule,col)
   z['win']=z.net>0
   for name,x in {'all':z,'hv':z[z.hv],'other':z[~z.hv],'middle':z[z.middle],'middleHV':z[z.hv&z.middle],'00':z[z.phase==0],'30':z[z.phase==30],'buy':z[z[rule]>0],'sell':z[z[rule]<0],**{str(yr):p for yr,p in z.groupby('year')}}.items():
    if not len(x):continue
    metrics.append([lag,rule,name,len(x),100*x.win.mean(),x.net.mean(),x.net.median(),(x.net/x.atr).mean(),x.mfe.mean(),x.mae.mean(),(x.hit==1).mean()*100,(x.hit==-1).mean()*100,x.bar.mean(),(x.bar>0).mean()*100,(x.groupby('year').net.sum()>0).sum(),x.net.sum()-x.net.nlargest(3).sum()])
    if name not in ['all','hv'] or rule in ['long','short']:continue
    for plan in ['net','bar']:
     cash=1e5;end=0;eq=[cash];wins=0
     for r in x.itertuples():
      if r.D<end:continue
      end=r.D+(r.end if plan=='net' else r.ms)
      p=getattr(r,plan)*min(cash/r.mid,.005*cash/r.atr)
      cash+=p;eq.append(cash);wins+=int(p>0)
      curves.append([lag,rule,name,plan,r.D,end,cash])
     eq=np.array(eq)
     account.append([lag,rule,name,plan,len(eq)-1,100*wins/(len(eq)-1),cash,100*((cash/1e5)**.1-1),100*(1-eq/np.maximum.accumulate(eq)).max()])
 m=pd.DataFrame(metrics,columns='lag rule group n win avg med R mfe mae goal stop bar barWin goodYears omit3'.split())
 m.to_csv(O/'metrics.csv',index=False)
 ac=pd.DataFrame(account,columns='lag rule group plan n win cash annual DD'.split());ac.to_csv(O/'accounts.csv',index=False)
 pd.DataFrame(curves,columns='lag rule group plan D end cash'.split()).to_csv(O/'curves.csv',index=False)
 print(m[(m.lag==1000)&m.group.isin(['all','hv','middle'])].round(3).to_string(index=False))
 print(ac[(ac.lag==1000)&(ac.plan=='net')].round(3).to_string(index=False))
 print('max',ac.annual.max(),ac.win.max())
 print('counts',len(f),len(a),len(t),len(b),b.hv.sum())
 print(pd.crosstab(b.state,b.middle))
 print(pd.crosstab(f.state,f['first']))
 print(b.groupby('state')[['r15','r30','r60','r120','vol','eff60','width','pos','cost']].median().round(3))
 guard()
if __name__=='__main__':calc()
