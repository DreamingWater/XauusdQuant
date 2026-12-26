from match import *
d=pd.read_csv(O/'frozen.csv')
z=pd.read_csv(O/'out.csv').merge(d,on=['key','draw'],validate='m:1')
z['win']=(z.net>0)*100;z['na']=z.net/z.atr;z['ba']=z.bracket/z.atr
z['goal']=(z.hit==1)*100;z['stop']=(z.hit==-1)*100
z['month']=pd.to_datetime(z.D,unit='ms').dt.strftime('%Y-%m')
z['pre']=z.D<z.key.map(a.set_index('key').D)
z['day']=z.D//86400000
z['bw']=(z.bracket>0)*100
cols='net win na mfe mae goal stop bracket ba bw midmove vol cost body'.split()
def pair(delay=1000,prior=False,strong=False):
 t=z[(z.delay==delay)&(z.mult==1)]
 s=t[t.draw==0].set_index('key')
 q=t[(t.draw>0)&t.key.isin(s.index)]
 if prior:q=q[q.pre]
 if strong:q=q[(q.body-q.key.map(s.body)).abs()<=.3]
 m=q.groupby('key')[cols].mean()
 b=s.loc[m.index].join(m.add_prefix('c_')).join(a.set_index('key')[['year','focus','geometry','event','reason','bodyATR','aheadATR','step']])
 b['n']=q.groupby('key').size()
 b['reverse']=z[(z.delay==delay)&(z.mult==-1)&(z.draw==0)].set_index('key').net
 b['delta']=b.net-b.c_net;b['deltaATR']=b.na-b.c_na
 b['cheap']=(b.vol>=10)&(b.cost<=.5);b['force']=b.body>=.5
 return b,q
b,q=pair()
def groups(b):
 return {'all':b,'long':b[b.side==1],'short':b[b.side==-1],'high':b[b.vol>=10],'lowcost':b[b.cost<=.5],'both':b[b.cheap],'strong':b[b.force],'bothstrong':b[b.cheap&b.force],'weak':b[~b.force],'geo':b[b.geometry],'focus':b[b.focus],**{'E'+str(g):v for g,v in b.groupby('event')}}
def report(b,q):
 rng=np.random.default_rng(781)
 rows=[]
 for name,u in groups(b).items():
  v=q[q.key.isin(u.index)].copy()
  v['w']=1/v.key.map(u.n)
  ix=pd.period_range('2016-01','2025-12',freq='M').astype(str)
  diff=u.groupby('month').net.sum().reindex(ix,fill_value=0)-(v.net*v.w).groupby(v.month).sum().reindex(ix,fill_value=0)
  assert np.isclose(diff.sum(),u.delta.sum())
  weights=rng.multinomial(120,[1/120]*120,size=3000)
  counts=u.groupby('month').size().reindex(ix,fill_value=0).values
  l,h=np.quantile((weights@(diff.values-u.delta.mean()*counts))/len(u)+u.delta.mean(),[.025,.975])
  rows.append(dict(group=name,n=len(u),lo=l,hi=h,years=(u.groupby('year').delta.mean()>0).sum(),**u[cols+['c_'+k for k in cols]+['reverse','delta','deltaATR']].mean().to_dict()))
 return pd.DataFrame(rows)
if __name__=='__main__':
 print('coverage',len(b),len(q),q.D.nunique(),b.n.value_counts().to_dict())
 print('balance',b[['vol','c_vol','cost','c_cost','body','c_body']].mean())
 print('ratio',np.quantile(abs(np.log(q.vol/q.key.map(b.vol))),[.5,.95]))
 b.to_csv(O/'pairs.csv')
 g=report(b,q);g.to_csv(O/'groups.csv',index=False)
 print(g['group n win c_win net c_net delta lo hi reverse years'.split()].round(3).to_string(index=False))
 print(g.iloc[[0,5,7,10,11]]['group mfe c_mfe mae c_mae goal c_goal stop c_stop bracket c_bracket ba bw midmove'.split()].round(3).to_string(index=False))
 print(b.groupby('year').agg({'delta':['size','mean'],'net':'mean','c_net':'mean'}).round(3))
 print('sensitivity')
 for n,(u,v) in [('stress',pair(3000)),('prior',pair(prior=True)),('body',pair(strong=True))]:
  print(n,len(u),u.net.mean(),u.c_net.mean(),u.delta.mean())
  report(u,v).to_csv(O/(n+'.csv'),index=False)
 print('bothstrong',b[b.cheap&b.force].groupby('year').net.mean())
 print('ex2025',b[b.year<2025][['net','delta','bracket']].mean())
 guard()
