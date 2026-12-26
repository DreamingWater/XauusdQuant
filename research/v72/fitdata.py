from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'all.csv',parse_dates=['time'])
z=pd.read_csv(R/'pred.csv')
x=pd.read_parquet(R/'features.parquet')
a=z[z.end==120].copy()
assert np.allclose(a[a.delay==0].orig,d.loc[a[a.delay==0].id,'base'])
