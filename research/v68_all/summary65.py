from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M15.parquet');x=x[x.full_minutes&x.in_23h_window]
c=(x.ask_close+x.bid_close)/2;c=c[c.index.year>=2021]
d=pd.read_csv(R/'three.csv');d=d[d.year>=2021].copy();d['period']=np.where(d.year<2024,'21-23','24-25')
days=pd.read_csv(R/'daily.csv',index_col=0).loc['2021':]
rows=[]
for y,g in c.groupby(c.index.year):
 z=g.groupby(g.index.date).last();b=days.loc[str(y)+'-01':str(y)+'-12-31'].three
 rows.append([y,g.iloc[0],g.iloc[-1],100*(g.iloc[-1]/g.iloc[0]-1),100*abs(z.iloc[-1]-z.iloc[0])/z.diff().abs().sum(),len(b),b.mean(),(b==0).sum(),(b==1).sum(),b.between(2,3).sum(),(b>=4).sum()])
m=pd.DataFrame(rows,columns='year start end pct efficiency days avg zero one twoThree more'.split());m.to_csv(R/'annual.csv',index=False);print(m.round(2).to_string(index=False))
d['rank']=np.minimum(d.seq,4);d['win']=d.n120.gt(0).where(d.n120.notna()).astype(float)
for k in ['rank','state','event','pass50']:
 g=d.groupby(['period',k]).agg(n=('n120','size'),net=('n120','mean'),win=('win','mean'),C=('Cnet','mean'),R=('Rnet','mean'));print(g.round(2));g.to_csv(R/(k+'.csv'))
print(d[['n120','Cnet','Rnet']].agg(['count','mean']))
print(d.groupby('same').n120.agg(['size','mean']).iloc[:3]);print(days.sum(),(days.three>=3).sum())
print(d[d.pass50.eq(True)].n120.mean(),d[d.seq>1].n120.mean(),d[d.seq==1].n120.mean())

