from metrics import *
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
r=np.load(R/'rep.npz');a=r['year']<2024;b=r['year']==2024;c=r['year']==2025
print(a.sum());u=r['truth'];out=[]
for k in ['end']+K:
 pro=[]
 for tag in ([k] if k=='end' else [k+str(s) for s in (58,59,60)]):
  x=StandardScaler().fit(r[tag][a]).transform(r[tag]);pred=[]
  for alpha in (1,100,1000):
   m=Ridge(alpha=alpha).fit(x[a],u[a]);pred.append(m.predict(x))
  choice=np.argmax([r2_score(u[b],q[b],multioutput='raw_values') for q in pred],0)
  pro.append(np.stack([pred[j][c,i] for i,j in enumerate(choice)],1))
 out.append([k,*r2_score(u[c],np.mean(pro,0),multioutput='raw_values')])
df=pd.DataFrame(out,columns=['model','pull','shock','turns']);print(df);df.to_csv(R/'transfer.csv',index=False)
s=np.load(R/'stress.npz');Y=s['Y'];assert np.array_equal(Y[0],y)
rows=[]
for k in K:
 p=s[k];row=[k]
 for i,j in [(1,0),(2,1),(5,1),(3,2),(4,2)]:
  h=Y[0,:,j]!=Y[i,:,j];correct=p[:,:,j]==Y[:,:,j]
  row.extend([h.sum(),(correct[0]&correct[i])[h].mean()])
 rows.append(row)
pd.DataFrame(rows,columns=['model','n1','rough','n2','double','n3','half','n4','early','n5','late']).to_csv(R/'pairs.csv',index=False)
# Paired resampling by UTC week
week=(ts-ts[0]).days//7
weights=np.random.default_rng(605).multinomial(week.max()+1,np.ones(week.max()+1)/(week.max()+1),2000)
def boot(p):
 vals=[]
 for j in range(3):
  h=np.bincount(week*9+y[:,j]*3+p[:,j],minlength=weights.shape[1]*9).reshape(-1,9)
  cm=(weights@h).reshape(-1,3,3)
  vals.append((2*cm.diagonal(axis1=1,axis2=2)/np.maximum(cm.sum(1)+cm.sum(2),1)).mean(1))
 return np.mean(vals,0)
scoresB={k:boot(s[k][0]) for k in K}
pd.DataFrame([[i+' - '+j,*np.quantile(scoresB[i]-scoresB[j],[.025,.975])] for i,j in [('Aplus','A'),('B','Aplus'),('C','B'),('C4','C'),('D','C')]],columns=['diff','lo','hi']).to_csv(R/'ci.csv',index=False)
