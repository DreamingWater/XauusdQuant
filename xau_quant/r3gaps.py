"""Recheck two historical outages without substituting bid/ask prices."""
import pandas as pd,numpy as np
from .r3data import R,Q,ROOT
def gaps():
    g=pd.read_csv(R/'gaps.csv')
    e=pd.read_parquet(R/'endpoints.parquet')
    old=pd.read_parquet(Q/'trades.parquet')
    u=old[old.status>1].copy()
    gaps=[]
    for day,file in [('2021-03-29','2021-03-05_2021-04-03'),('2025-04-04','2025-03-31_2025-04-14')]:
        row=g[g.start.str.startswith(day)].iloc[0]
        l=pd.Timestamp(row.start);r=pd.Timestamp(row.end)
        a,b=l.value//10**6,r.value//10**6
        mir=pd.read_parquet(ROOT/'cross'/f'{file}.parquet',filters=[('timestamp','>=',a),('timestamp','<=',b)])
        assert list(mir.timestamp)==[a,b] and np.allclose(mir.bidPrice*1000,[row.bid0,row.bid1],rtol=0,atol=.001)
        assert np.allclose(mir.askPrice*1000,[row.ask0,row.ask1],rtol=0,atol=.001)
        ref=pd.read_parquet(next((ROOT/'cross').glob('OANDA*_'+day[:7]+'-01_to_*.parquet')))
        j=pd.to_datetime(ref.time,unit='s',utc=True)
        w=ref.loc[(j>l)&(j+pd.Timedelta(minutes=1)<=r)]
        gaps.append(dict(start=l,end=r,seconds=row.seconds,matched_edges=2,inside_ticks=len(mir)-2,
            other_minutes=len(w),other_min=w.low.min(),other_max=w.high.max()))
    pd.DataFrame(gaps).to_csv(R/'outages.csv',index=False)
    z=e.loc[u.decision]
    for tag in ['short','main']:
        u[tag+'_status']=z[tag+'_status'].values
        u[tag+'_gap']=z[tag+'_gap'].values
        u[tag+'_bp']=np.where(u.side==1,z[tag+'_buy'],z[tag+'_sell'])
    u[['decision','model','side','short_status','short_gap','short_bp','main_status','main_gap','main_bp']].to_csv(R/'outage_counterfactual.csv',index=False)
    print(pd.DataFrame(gaps).to_string(index=False))
    print(u.drop_duplicates('decision')[['decision','short_bp','main_bp','main_status']])
    print(e.groupby(e.index.year).agg({'main_gap':'sum','short_gap':'sum','main_status':lambda x:(x>0).sum()}))
if __name__=='__main__':gaps()
