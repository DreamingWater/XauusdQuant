from study import *
from scipy.spatial import cKDTree
def match():
 rows=[];rng=np.random.default_rng(7807)
 for (yr,ss),u in b.groupby(['year','session']):
  for kind in ['up','down','range']:
   p=u[u.state==kind];n=u[u.state==({'up':'down','down':'up','range':'up'}[kind])] if kind!='range' else u[u.state.isin(['up','down'])]
   if len(n)==0:continue
   def matrix(x):return np.column_stack([np.log(x.vol)*4,np.log(x.cost)*4,x.r15,x.r60/2,x.r120/3])
   dist,ix=cKDTree(matrix(n)).query(matrix(p),k=16)
   used=set()
   for i in rng.permutation(len(p)):
    r=p.iloc[i]
    for l,j in zip(dist[i],ix[i]):
     if l>1.5:break
     if j in used:continue
     h=n.iloc[j]
     if r.utc[:10]==h.utc[:10] or not (.8<=r.vol/h.vol<=1.25 and .8<=r.cost/h.cost<=1.25):continue
     used.add(j)
     rows.append([kind,yr,r.D,h.D,l,r.utc,h.utc]+[r[col]-h[col] for col in ['r15','r30','r60','r120','eff15','eff60','width','body','pos','wick']]);break
 df=pd.DataFrame(rows,columns='kind year positive negative distance utc other r15 r30 r60 r120 eff15 eff60 width body pos wick'.split())
 df.to_csv(O/'pairs.csv',index=False)
 print(df.groupby('kind').size(),df.groupby('kind').mean(numeric_only=True).iloc[:,3:].round(3).to_string())
 print(df.groupby(['kind','year'])[['eff60','pos','body','wick']].mean().gt(0).groupby('kind').sum())
 print(df[df.year.between(2021,2023)].groupby('kind').size())
 print('sample',df[df.year.between(2021,2023)].sort_values('distance').groupby('kind').first().iloc[:,:6])
 guard()
if __name__=='__main__':match()
