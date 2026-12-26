from analysis_e import *
s=b[b.cheap&(b.side==-1)]
print(s.nlargest(3,'net')[['D','net']].assign(utc=lambda x:pd.to_datetime(x.D,unit='ms')))
print(s.loc[122232,['net','c_net']])
for tag,mask in [('raw',np.ones(len(q),bool)),('strict',(q.vol>=10)&(q.cost<=.5)),('prior',q.pre)]:
 v=q[mask&q.key.isin(s.index)]
 x=s.loc[v.key.unique()].copy()
 for col in cols:x['c_'+col]=v.groupby('key')[col].mean()
 x['n']=v.groupby('key').size();x['delta']=x.net-x.c_net
 print(tag,len(x),x.net.mean(),x.c_net.mean(),x.delta.mean(),x.groupby('year').delta.mean().gt(0).sum())
 print(report(x,v).iloc[0][['lo','hi']])
g=s[~s.month.isin(['2025-12','2025-10'])]
print('omit',g.net.sum(),g.net.mean(),g.delta.mean())
print('median body',s.groupby('force').net.median())
s.to_csv(O/'short.csv')
print('all',b['midmove'].mean(),b.c_midmove.mean())
print('n',z[(z.draw==0)&(z.delay==1000)&(z.mult==1)&(z.side==-1)&(z.vol>=10)&(z.cost<=.5)].shape)

