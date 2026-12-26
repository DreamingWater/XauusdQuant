from paths import *
p=pd.read_csv(O/'paths.csv')
v=p[p.primary&p.valid];w=v[v.touch].copy()
t=pd.read_csv(O/'trades.csv').merge(a,on=['key','year'])
def stats():
 print('valid',v.key.nunique(),len(p))
 for (i,g),x in w.groupby(['inside','grade']):
  print(i,g,len(v[(v.inside==i)&(v.grade==g)]),len(x),x.width.median().round(2),x.dist.median().round(2),x.reaction.value_counts().to_dict(),*[int(x[c].sum()) for c in ['cross','cross_first','hold','reclaim','isolated']],*[sum(x[c]=='reverse') for c in ['small','large','early']])
 print('t',t.groupby(['scenario','mode']).size())
 for scenario,x in t.groupby('scenario'):
  for name,b in [('all',x[x['mode']=='now']),('92',x[x.main_2&(x['mode']=='now')]),('31',x[(x.AB_base>=2)&(x['mode']=='now')]),('18',x[x.pass2&(x['mode']=='now')]),('5',x[x.key.isin(focus[focus.joint>=2].key)&(x['mode']=='now')]),('wait',x[x['mode']=='wait'])]:
   print(scenario,name,len(b),sum(b.net60>0),round(b.net60.mean(),3),sum(b.net30>0),round(b.net30.mean(),3),sum(b.bracket>0),round(b.bracket.mean(),3),b.result.value_counts().to_dict())
 print(t[(t.scenario=='base')&t.pass2][['key','net60','bracket','result','mode']].round(3).to_string(index=False))
 print(pd.crosstab(w[w.grade=='C'].year,[w.inside,w.reaction]))
if __name__=='__main__':stats()
