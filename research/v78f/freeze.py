from pathlib import Path
import sys,pandas as pd,numpy as np
O=Path(__file__).resolve().parent;P=O.parent
sys.path[:0]=[str(P/'v77g'),str(P/'v77d12')]
from current_guard import guard
guard()
if __name__=='__main__':
 m=pd.read_parquet(P/'v77d0/exact/M5.parquet')
 assert m.index.year.min()==2016 and m.index.year.max()==2025 and m.index.is_monotonic_increasing and m.index.is_unique
 c=m.close;h=m.high;l=m.low
 A=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
 f=pd.DataFrame(dict(D=m.index.asi8//1000000,atr=A,mid=c,prior=(c.shift(3)-c.shift(12))/A,impulse=(c.shift(3)-c)/A,pull=(h.rolling(4).max()-c)/A,down=(c.diff()<0).rolling(3).sum(),body=(m.open-c)/A))
 f['continuous']=f.D.diff(12)==3600000
 f['state']=np.select([~f.continuous,(f.prior>=1)&(f.pull>=1)&(f.impulse>0),(f.prior<=0)&(f.impulse>=1)&(f.down>=2)],['gap','fade','drive'],default='mixed')
 f['year']=m.index.year;f['date']=m.index.strftime('%Y-%m-%d')
 a=pd.read_csv(P/'v78e/frozen.csv').query('draw==0 and side==-1 and vol>=10 and cost<=0.5').sort_values(['D','key'])
 sig=a[['key','D']].merge(f,on='D',validate='m:1')
 assert len(sig)==373 and np.allclose(sig.atr,a.atr)
 sig['first']=sig.D.diff().fillna(1e12)>7200000
 sig['cluster']=sig['first'].cumsum()
 sig['daily']=~sig.date.duplicated()
 sig['solo']=sig.D.diff().fillna(1e12)>3600000
 sig['four']=sig.D.diff().fillna(1e12)>14400000
 sig['source']='signal'
 grid=f[f.continuous&(m.index.minute==30)&(m.index.hour%2==0)&A.gt(0)].copy()
 grid['key']=-np.arange(1,len(grid)+1);grid['source']='grid'
 d=pd.concat([sig,grid],ignore_index=True).sort_values('D')
 d.to_csv(O/'fixed.csv',index=False)
 print(sig.state.value_counts(),sig['first'].sum(),grid.state.value_counts())
 guard()
