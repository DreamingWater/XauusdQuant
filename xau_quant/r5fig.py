"""Figures and metric tables for the non-overlap study."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from .r5data import ROOT,R,PRIOR,digest
def run():
    sampling=pd.read_csv(R/'sampling.csv')
    sam=sampling[sampling.year>=2021].groupby('name').sum().drop(columns='year')
    sam.to_csv(R/'sample_summary.csv')
    f=pd.read_parquet(R/'trades.parquet')
    new=pd.read_parquet(R/'top_trades.parquet')
    for model,g in new.groupby('model'):
        key=model.replace('_score','_all')
        original=f[f.model==key].set_index('decision').loc[g.decision]
        assert np.array_equal(original.status,g.status) and np.array_equal(original.side,g.side) and np.allclose(original.bp,g.bp,equal_nan=True)
    print('checked top subset',len(new))
    mon=pd.read_csv(R/'monthly.csv',index_col=0)
    years=mon.groupby(mon.index.str[:4]).sum().T
    prev=pd.read_csv(PRIOR/'four_rounds.csv',index_col=0)
    pd.concat([prev,years.loc[['event60_primary','event60_all','event240_all','grid60_all','overlap60_all']]]).to_csv(R/'five_rounds.csv')
    fig,axes=plt.subplots(2,1,figsize=(11,7.8),layout='constrained')
    for ax in axes:
        ax.spines[:].set_visible(False);ax.grid(axis='y',color='#e4e7eb');ax.set_axisbelow(True)
    a=axes[0]
    names=['event30','event60','event240']
    for j,(k,color) in enumerate([('raw','#93acc5'),('kept','#04776f')]):
        bars=a.bar(np.arange(3)+(j-.5)*.32,sam.loc[names,k],.32,color=color,label=['Candidate events','Non-overlapping decisions'][j])
        a.bar_label(bars,padding=2,labels=[f'{n:,}' for n in sam.loc[names,k]])
    a.set_xticks(range(3),['30 min','60 min','4 hours'])
    a.set_ylim(0,sam.raw.loc[names].max()*1.25)
    a.legend(frameon=False,ncol=2,loc='upper left')
    a.set_title('XAUUSD   /   Independent time windows, 2021–2025',loc='left',weight='bold')
    a=axes[1]
    d=pd.read_csv(R/'deciles.csv')
    v=d[d.name=='event60']
    a.bar(v.decile,v.actual,color='#a8bed4',label='Realized net bp')
    a.plot(v.decile,v.avg_pred,'o-',color='#bc511c',label='Estimated net bp')
    a.axhline(0,color='#4b5766',lw=1)
    a.set_xticks(range(1,11))
    a.legend(frameon=False,ncol=2,loc='lower left')
    a.set_title('60 min   /   Chosen side before filtering, sorted by forecast decile',loc='left',weight='bold')
    a.set_xlabel('Lowest forecast to highest forecast')
    fig.savefig(R/'overview.png',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.5,4.6),layout='constrained')
    ax.spines[:].set_visible(False);ax.grid(axis='y',color='#e4e7eb')
    for key,label,c in [('event60_all','Event training','#007866'),('overlap60_all','Overlapping training','#bf531e'),
                        ('event60_r4','R4 direction','#556b92')]:
        ax.plot(range(61),np.r_[0,mon[key].cumsum()],lw=2,color=c,label=label)
    ax.set_xticks(range(0,61,12),[str(i) for i in range(2021,2026)]+['End'])
    ax.set_title('Same non-overlapping 60 min events   /   Forced trades, cumulative net bp',loc='left',weight='bold')
    ax.legend(frameon=False);fig.savefig(R/'controls.png',dpi=150)
def manifest():
    files=[f for f in R.iterdir() if f.is_file() and f.name!='hashes.csv']
    files+=list((ROOT/'xau_quant').glob('r5*.py'))+[ROOT/'xau_tests/test_r5.py']
    pd.DataFrame([dict(file=str(f.relative_to(ROOT)),sha256=digest(f)) for f in files]).to_csv(R/'hashes.csv',index=False)
if __name__=='__main__':run();manifest()
