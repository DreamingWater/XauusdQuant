from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
g=pd.read_csv(R/'events.csv.gz')
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M1.parquet',columns=['ask_open','bid_open','bid_close','ask_close','ambiguous_open'])
i=x.index.get_indexer(pd.to_datetime(g.time,utc=True))
assert i.min()>=0
s=x.iloc[i].reset_index(drop=True);e=x.iloc[i+9].reset_index(drop=True)
g['net']=np.where(g.current=='U',s.bid_open-e.ask_close,e.bid_close-s.ask_open)
g['gross']=np.where(g.current=='U',1,-1)*(s.bid_open+s.ask_open-e.ask_close-e.bid_close)/2
g['win']=g.net>0
g=g[~s.ambiguous_open & g.current.isin(['U','D'])]
a=g.groupby(['current','year'])[['gross','net','win']].mean()
print(g.groupby('current')[['gross','net','win']].mean(),(a.net>0).groupby(level=0).sum())
a.to_csv(R/'reverse.csv')
print(pd.read_csv(R/'results.csv').query("state=='R' and target=='R' and period=='all'").to_string(index=False))
