import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from .r2data import Q,ROOT,digest
def charts():
    m=pd.read_csv(Q/'monthly.csv',index_col=0)
    fig,(a,b)=plt.subplots(2,1,figsize=(11,7),layout='constrained',height_ratios=[1.5,1])
    for ax in [a,b]:
        ax.axhline(0,color='#72849a',lw=.9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e8f0')
    years=range(2021,2026)
    for i,(key,color,label) in enumerate([('R1_main','#8897ae','R1 LightGBM'),('R1_XGB','#007879','R1 XGBoost'),('primary','#c55921','R2 regime XGBoost')]):
        a.plot(np.arange(61),np.r_[0,m[key].cumsum()],color=color,lw=2.25,label=label)
        b.bar(np.array(list(years))+(i-1)*.24,m[key].values.reshape(5,12).sum(1),width=.23,color=color)
    a.set_xticks(range(0,61,12),[str(y) for y in years]+['End'])
    a.set_xlim(0,60)
    a.legend(frameon=False,ncol=3,loc='best')
    a.set_title('XAUUSD    /    Cumulative net basis points at month-end',loc='left',weight='bold')
    b.set_title('Annual net basis points',loc='left',weight='bold')
    b.set_xticks(list(years))
    fig.savefig(Q/'comparison.png',dpi=155)
    f=pd.concat([pd.read_csv(Q/f'mining_{y}.csv').assign(year=y+1) for y in range(2020,2025)])
    sel=f[f.selected].copy()
    sel['agree']=np.sign(sel.ic)==np.sign(sel.validation)
    sel.to_csv(Q/'factor_validation.csv',index=False)
    print(len(sel),sel.spec.nunique(),sel.agree.sum(),sel.validation.abs().median())
    print(sel.groupby('spec').agg(n=('spec','size'),ic=('validation','mean')).sort_values('n',ascending=False).head())
    files=[p for p in Q.rglob('*') if p.is_file() and p.name!='hashes.csv' and 'check' not in p.parts]
    files+=list((ROOT/'xau_quant').glob('r2*.py'))+[ROOT/'xau_tests/test_r2.py']
    pd.DataFrame([dict(file=str(p.relative_to(ROOT)),sha256=digest(p)) for p in files]).to_csv(Q/'hashes.csv',index=False)
if __name__=='__main__':charts()
