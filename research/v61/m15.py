import pandas as pd,numpy as np
from pathlib import Path
R=Path(__file__).resolve().parent
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M15.parquet')
x=x[x.full_minutes&x.in_23h_window&~x.ambiguous_open&~x.ambiguous_close]
t=pd.DatetimeIndex(x.available_utc).asi8
q=np.load(R/'work.npz')['time'];i=t.searchsorted(q,'right')-1
print((q-t[i]).max()/6e10,((q-t[i-32])/36e11).max())
a=np.stack([(x['bid_'+k]+x['ask_'+k]).values/2 for k in ['open','high','low','close']],1)
np.save(R/'m15.npy',a[i[:,None]+np.arange(-32,1)])
