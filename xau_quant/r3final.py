"""Run the same sealed evaluation pipeline on the restored quote version."""
from . import r3fit,r3cal,r3eval,r3stats,r3verify
from .r3correct import R,D
import numpy as np,pandas as pd
def evaluate():
    for module in (r3fit,r3cal,r3eval,r3stats,r3verify):module.R=D
    r3cal.run()
    r3eval.evaluate()
    p=pd.read_parquet(D/'signals.parquet')
    r3stats.stats(p)
    r3verify.audit()
    ref=pd.read_parquet(R/'signals.parquet')
    assert p.index.equals(ref.index) and np.array_equal(p[['up','opportunity']],ref[['up','opportunity']])
    print('revised exit decisions',np.sum(p.early!=ref.early),'calibrated entries revised',np.sum((p.eligible&(p.cal>0))!=(ref.eligible&(ref.cal>0))))
    cols=['requests','closed','unknown','net_bp','drawdown_bp']
    a=pd.read_csv(R/'results.csv',index_col=0)[cols]
    b=pd.read_csv(D/'results.csv',index_col=0)[cols]
    a.join(b,lsuffix='_old',rsuffix='_restored').to_csv(D/'revision.csv')
if __name__=='__main__':evaluate()
