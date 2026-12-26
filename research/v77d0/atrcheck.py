from build import *
import build
from src.srlab.data import true_range
def exact(h,l,c,p=14):
 tr=true_range(h,l,c)
 return pd.Series(tr).rolling(p,min_periods=1).mean().values
def verify():
 rows=[]
 for key in TF:
  b=pd.read_parquet(R/f'{key}.parquet')
  h,l,c=[b[k].values for k in ['high','low','close']]
  old=atr_series(h,l,c,14);new=exact(h,l,c)
  tr=true_range(h,l,c)
  assert np.allclose(old[14:]-new[14:],tr[:-14]/14,rtol=0,atol=1e-8)
  assert np.allclose(new[13:],np.convolve(tr,np.ones(14)/14,'valid'))
  rows.append([key,len(b),*np.quantile(old[29:]/new[29:]-1,[.05,.5,.95])])
 d=pd.DataFrame(rows,columns=['tf','bars','p05','median','p95']);print(d)
 d.to_csv(R/'atr_check.csv',index=False,mode='x')
if __name__=='__main__':guard();verify()
