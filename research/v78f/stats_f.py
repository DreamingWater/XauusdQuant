from freeze import *
g=pd.read_csv(O/'fixed.csv')
res=pd.read_csv(O/'results.csv')
d=res.merge(g,on='key',validate='m:1').sort_values(['D','key'])
d['hv']=(d.atr/d.mid>=.001)&(d.cost<=.5)
d['month']=d.date.str[:7]
d['pre']=d.prior.ge(1).map({True:'rising',False:'other'})
d.loc[d.prior<=-1,'pre']='falling'
d['yr']=np.select([d.year<2021,d.year<=2023],['early','middle'],default='late')
d['win']=d.net>0
d['tail']=d.net.where(d.net>0,0)
s=d[(d.key>0)&(d.lag==1000)]
v=s[s['first']==True]
u=d[(d.key<0)&(d.lag==1000)]
def summary(x):
 return [len(x),x.fast.sum(),x.clean.sum(),x.win.mean()*100,x.net.sum(),x.net.mean(),x.net.median(),x.R.mean(),x.barrier.mean(),(x.groupby('year').net.sum()>0).sum()]
def groups(x):
 return dict(raw=x,one=x[x.solo==True],two=x[x['first']==True],four=x[x.four==True],daily=x[x.daily==True])
names='n fast clean win sum avg median R barrier goodYears'.split()
def stats():
 rows=[]
 for lag,block in d.groupby('lag'):
  for tag,y in {**groups(block[block.key>0]),'grid':block[block.key<0],'gridHV':block[(block.key<0)&block.hv]}.items():
   for col in ['state','yr','year','pre']:
    for name,b in y.groupby(col):rows.append([lag,tag,col,name,*summary(b)])
   rows.append([lag,tag,'all','all',*summary(y)])
 h=pd.DataFrame(rows,columns=['lag','set','col','value',*names]);h.to_csv(O/'metrics.csv',index=False)
 print(h[(h.lag==1000)&((h.col=='all')|(h.set.isin(['two','grid','gridHV'])&(h.col=='state'))|((h.set=='two')&(h.col=='year')))].round(3).to_string(index=False))
 print('n',len(v),v.date.nunique())
 print(v[v.fast][['minute','minBefore']].describe())
 print('peak',v.nlargest(4,'net')[['key','date','net','state']],v.nsmallest(2,'net')[['key','date','net','state']])
 print('by state middle')
 print(v[v.yr=='middle'].groupby('state').net.agg(['size','mean','sum']))
 print('impact',v.groupby('month').net.sum().nlargest(5))
 print('fees',v[v.cost>=1].shape)
 d.to_csv(O/'joined.csv',index=False)
 guard()
if __name__=='__main__':stats()
