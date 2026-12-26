"""Visual comparison and diagnostics for the four nested input sets."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
from .r4eval import R,ARMS,H,VAL
from .r4data import ROOT,digest
def run():
    data=pd.read_csv(R/'skill.csv')
    mon=pd.read_csv(R/'monthly.csv',index_col=0)
    results=pd.read_csv(R/'results.csv',index_col=0)
    colors=['#58647a','#0669a0','#098b78','#c35220']
    titles=['G   Gold','D   + Daily markets','S   + Spot silver','M   + Mined signals']
    labels=['15 min','30 min','60 min','4 hours']
    fig,axes=plt.subplots(2,1,figsize=(10.5,7.3),layout='constrained')
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dbe4eb')
    for i,key in enumerate(ARMS):
        y=data[(data.arm==key)&(data['sample']=='all')].set_index('h').loc[list(H),'auc']
        axes[0].plot(np.arange(4),y,marker='o',lw=2,color=colors[i],label=titles[i])
        axes[1].plot(np.arange(61),np.r_[0,mon[f'{key}_240_cal'].cumsum()],lw=2,color=colors[i],label=titles[i])
    axes[0].set_xticks(range(4),labels);axes[0].set_ylim(min(data.loc[data['sample']=='all','auc'].min()-.004,.492),.525)
    axes[0].axhline(.5,color='#666',ls='--',lw=.9)
    axes[0].set_title('XAUUSD   /   Direction AUC over matched decision times',loc='left',weight='bold')
    axes[0].legend(ncol=4,frameon=False,loc='upper center')
    axes[1].set_xticks(range(0,61,12),[str(y) for y in range(2021,2026)]+['End'])
    axes[1].set_xlim(0,60);axes[1].axhline(0,color='#666',lw=.8)
    axes[1].set_title('Four-hour calibrated policies   /   Cumulative net basis points',loc='left',weight='bold')
    fig.savefig(R/'comparison.png',dpi=160)
    plt.close(fig)
    rows=[]
    for a in ARMS:
        f=pd.read_parquet(R/f'{a}_trades.parquet')
        for k,g in f.groupby('model'):
            x=g.dropna(subset=['bp'])
            net=x.bp.sum()
            years=mon[k].groupby(mon.index.str[:4]).sum()
            rows.append(dict(model=k,largest5=x.bp.nlargest(5).sum(),drop_top5=net-x.bp.nlargest(5).sum(),
                without_best_year=net-years.max(),without_gap=net-x.loc[x.gap,'bp'].sum(),
                active_months=g.month.nunique(),long_count=(x.side==1).sum(),short_count=(x.side==-1).sum(),
                max_win=x.bp.max(),max_loss=x.bp.min()))
    pd.DataFrame(rows).to_csv(R/'concentration.csv',index=False)
    f=pd.read_csv(R/'factors.csv')
    f['agree']=f.aligned>0
    f.groupby('h').agg(n=('year','size'),unique=('spec','nunique'),agreement=('agree','mean'),
                       average=('aligned','mean'),median=('aligned','median')).to_csv(R/'factor_summary.csv')
    previous=pd.read_csv(ROOT/'r3_run/corrected/monthly.csv',index_col=0)
    assert mon.index.equals(previous.index)
    cross=previous[['R1_main','R1_XGB','R2_pool','R2_expert','primary','R2_pool_exit']].join(mon[['M_30_cal','M_240_cal','D_240_cal']])
    cross.groupby(cross.index.str[:4]).sum().T.to_csv(R/'four_rounds.csv')
def manifest():
    files=[f for f in R.rglob('*') if f.is_file() and f.suffix not in ['.part','.tmp'] and f.name!='hashes.csv']
    files+=list((ROOT/'xau_quant').glob('r4*.py'))+[ROOT/'xau_tests/test_r4.py']
    pd.DataFrame([dict(file=str(f.relative_to(ROOT)),sha256=digest(f)) for f in files]).to_csv(R/'hashes.csv',index=False)
if __name__=='__main__':run();manifest()
