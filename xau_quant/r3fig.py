"""Comparison charts and audit manifest."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from .r3correct import R,D,ROOT
from .r3data import digest
def charts():
    m=pd.read_csv(D/'monthly.csv',index_col=0)
    lab={'R1_XGB':'R1 XGB','R2_pool':'R2 pooled','primary':'R3 calibrated','R2_pool_exit':'R2 entries + R3 exit','unfiltered':'R3 without EV filter','unfiltered15':'15 min','unfiltered30':'30 min'}
    colors=['#516883','#007e7d','#cf5419','#7658a0']
    fig,axes=plt.subplots(2,1,figsize=(11,7.3),layout='constrained')
    for ax,keys,title in zip(axes,[['R1_XGB','R2_pool','R2_pool_exit','primary'],['unfiltered15','unfiltered30','unfiltered']],
        ['XAUUSD    /    Cumulative net basis points at month-end','Exit comparison    /    Same R3 requests before expected-return filter']):
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#e2e8f0')
        ax.axhline(0,color='#72849a',lw=.9)
        for i,key in enumerate(keys):
            ax.plot(range(61),np.r_[0,m[key].cumsum()],color=colors[i],lw=2.1,label=lab[key])
        ax.set_xticks(range(0,61,12),[str(i) for i in range(2021,2026)]+['End'])
        ax.set_xlim(0,60)
        ax.set_title(title,loc='left',weight='bold')
        ax.legend(ncol=2,frameon=False)
    fig.savefig(D/'comparison.png',dpi=155)
    plt.close(fig)
    table=pd.read_csv(D/'deciles.csv')
    t=table[table.group=='eligible']
    if len(t):
        fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
        ax.bar(t.decile,t.actual,color='#c5d5e5',label='Observed')
        ax.plot(t.decile,t.raw,'o-',label='Raw 30 min',color='#bf521e')
        ax.plot(t.decile,t.cal,'o-',label='Calibrated policy',color='#007e7d')
        ax.axhline(0,color='#61758a',lw=.8)
        ax.spines[:].set_visible(False)
        ax.set_title('R3    /    Mean net bp by calibrated forecast decile, before EV filter',loc='left',weight='bold')
        ax.set_xticks(range(1,11));ax.legend(frameon=False,ncol=3)
        fig.savefig(D/'calibration.png',dpi=155)
    files=[f for f in R.rglob('*') if f.is_file() and f.suffix not in ['.part','.tmp'] and f.name!='hashes.csv']
    files+=list((ROOT/'xau_quant').glob('r3*.py'))+[ROOT/'xau_tests/test_r3.py']
    pd.DataFrame([dict(file=str(f.relative_to(ROOT)),sha256=digest(f)) for f in files]).to_csv(R/'hashes.csv',index=False)
if __name__=='__main__':charts()
