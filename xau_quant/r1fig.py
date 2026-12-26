import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from .r1data import P

def charts():
    m=pd.read_csv(P/'monthly.csv',index_col=0)
    lab={'ridge':'Ridge','xgb':'XGBoost','cat':'CatBoost','lgb':'LightGBM','mine':'+ factors','gmm':'+ GMM','both':'+ GMM + HMM','ensemble':'Tree average','lstm':'LSTM','transformer':'Transformer','momentum':'Momentum'}
    colors=['#217c98','#c56d34','#655298','#00866e','#ad4468']
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    for ax,group in zip(axes,[['ridge','xgb','cat','lgb','ensemble'],['lgb','mine','gmm','both']]):
        ax.axhline(0,color='#556574',lw=1)
        for i,key in enumerate(group):
            ax.plot(np.arange(61),np.r_[0,m[key].cumsum()],color=colors[i],lw=2,label=lab[key])
        ax.set_xticks(np.arange(0,61,12),['Jan 2021','Jan 2022','Jan 2023','Jan 2024','Jan 2025','End 2025'])
        ax.set_xlim(0,60)
        ax.set_ylabel('Cumulative net bp')
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(alpha=.15)
        ax.legend(ncol=len(group),loc='lower left',fontsize=9,frameon=False,bbox_to_anchor=(0,1))
    fig.suptitle('XAUUSD   /   Walk-forward validation   •   Closed trades only',fontweight='bold')
    fig.savefig(P/'curves.png',dpi=155)
    plt.close(fig)
    a=m.both.to_numpy().reshape(5,12)
    fig,ax=plt.subplots(figsize=(11,3.6),layout='constrained')
    v=max(abs(a).max(),1)
    ax.imshow(a,cmap='RdBu',vmin=-v,vmax=v,aspect='auto')
    for i,j in np.ndindex(a.shape):
        ax.text(j,i,f'{a[i,j]:.0f}',ha='center',va='center',color='white' if abs(a[i,j])>.58*v else '#1c2f3e')
    ax.set_xticks(range(12),'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split())
    ax.set_yticks(range(5),range(2021,2026))
    ax.spines[:].set_visible(False)
    ax.set_title('LightGBM + factors + both states    /    Monthly closed P&L in bp',pad=14,weight='bold')
    fig.savefig(P/'months.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':charts()

