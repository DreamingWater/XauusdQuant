from forecast import *
fore=pd.read_parquet(R/'forecast.parquet')
trades=[];summ=[];annual=[];actions=[]
def choose(a,mode):
    a=a.copy()
    if mode=='direction':
        a['score0']=a.score.abs()
        a['side']=np.sign(a.score)
        valid=a.score0>a.cut
    else:
        cols=['buyRaw','sellRaw'] if mode=='uncal' else ['buy','sell']
        a['score0']=a[cols].max(axis=1)
        a['side']=np.where(a[cols[0]]>=a[cols[1]],1,-1)
        valid=a.score0>(0 if mode=='uncal' else a.valueCut)
    z=a.loc[valid].reset_index().sort_values(['time','score0','h'],ascending=[True,False,True])
    z=z.drop_duplicates(subset=['time']).set_index('time')
    return z[~z.index.normalize().duplicated()]
def simulate(m,mode,h,a):
    f=choose(a,mode)
    assert f.index.is_unique and len(f)==f.index.normalize().nunique()
    f=f.join(d[['t0','b0','a0','t30','b30','a30']])
    for k in hours:
        flag=f.h==k
        for col in 'tba':f.loc[flag,col+'exit']=d.loc[f.index[flag],col+str(k*3600)].values
    et=f.index.as_unit('ms').asi8
    for key,tm in [('t0',et),('t30',et+30000),('texit',et+f.h*3600000)]:
        delta=f[key]-tm
        assert (delta.isna()|delta.between(1,60000)).all()
    assert (f.texit.isna()|(f.texit//86400000==et//86400000)).all()
    def ret(b,a,side):
        x=np.where(side>0,f.bexit-a,b-f.aexit)
        return x*20000/(a+b)-3
    f['net']=ret(f.b0,f.a0,f.side)
    f['long']=ret(f.b0,f.a0,1)
    f['delay']=ret(f.b30,f.a30,f.side)
    f['gross']=((f.aexit+f.bexit)/(f.b0+f.a0)-1)*1e4*f.side
    spread=(f.aexit-f.bexit+f.a0-f.b0)*1e4/(f.b0+f.a0)
    assert np.allclose(f.net,f.gross-spread-3,equal_nan=True)
    f['strategy']=mode;f['term']=h
    f['expected']=np.where(f.side>0,f.buyRaw,f.sellRaw) if mode=='uncal' else np.where(f.side>0,f.buy,f.sell)
    if len(f):trades.append(f)
    v=f.net.dropna()
    lo,hi=ci(v) if len(v) else (np.nan,np.nan)
    ann=v.groupby(v.index.year).mean()
    for yr in range(2020,2026):
        g=f[f.index.year==yr]
        annual.append(dict(model=m,mode=mode,h=h,year=yr,n=g.net.count(),net=g.net.mean(),sum_bp=g.net.sum(),expected=g.expected.mean()))
    pf=v.clip(lower=0).sum()/max(1e-10,-v.clip(upper=0).sum()) if len(v) else np.nan
    row=dict(model=m,mode=mode,h=h,n=len(v),miss=len(f)-len(v),gross=f.gross.mean(),only=v.mean()+3,net=v.mean(),total=v.sum(),win=100*(v>0).mean(),pf=pf,years=(ann>0).sum(),long_pct=(f.side>0).mean()*100,long=f.long.mean(),lo=lo,hi=hi,delay=f.delay.mean(),double=v.mean()-3,expected=f.expected.mean(),one=(f.h==1).sum(),two=(f.h==2).sum(),four=(f.h==4).sum())
    row['passed']=len(v)>=300 and row['miss']==0 and row['years']>=5 and pf>=1.2 and lo>0 and row['delay']>0 and row['double']>0
    summ.append(row)
for m in prior+names:
    a=fore[fore.model==m]
    for h in hours:
        b=a[a.h==h]
        assert b.index.equals(ts[ts.year>=2020])
        simulate(m,'direction',h,b)
        if m in names:
            simulate(m,'value',h,b)
    if m in names:
        simulate(m,'value',0,a)
        simulate(m,'uncal',0,a)
q=pd.DataFrame(summ)
base0=pd.read_csv(ROOT/'factor_deep2/summary.csv').set_index('model')
for m in prior:
    a=q[(q.model==m)&(q['mode']=='direction')&(q.h==2)].iloc[0]
    for k in ['net','n','gross','win','pf','delay','long']:
        assert np.isclose(a[k],base0.at[m,k]),(m,k,a[k],base0.at[m,k])
q.to_csv(R/'trading.csv',index=False)
pd.DataFrame(annual).to_csv(R/'pnl_year.csv',index=False)
pd.concat(trades).to_parquet(R/'trades.parquet')
print(q.loc[(q.h==0)|(q.model=='Delta')|q.passed,['model','mode','h','n','miss','net','gross','expected','years','passed']].round(3).to_string(index=False))
guard()
