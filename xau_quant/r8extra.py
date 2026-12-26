from .r8eval import *
def run():
    x=pd.read_parquet(R/'features.parquet')
    clock=pd.read_parquet(R/'clock.parquet')
    pred=pd.read_parquet(R/'predictions.parquet')
    rows=[];risk=[];phase=[]
    for h,t in pred.groupby('hours'):
        if h>8:continue
        signed=np.sign(t.estimate)
        edge=t.estimate.abs()-3-t.estspread
        risk.append(dict(h=h,count=len(t),max_edge=edge.max(),max_buffered=(edge-.15*t.amplitude).max(),
                 mean_spread=t.spread.mean(),corr=t.estimate.corr(t.gross),hit=(signed[t.status==0]==np.sign(t.gross[t.status==0])).mean(),
                 forced=account(t,signed).bp.sum()))
        g=clock[clock.hours==h].copy()
        f=x.loc[g.index]
        state=f.state
        trend=state.where(state.abs()==1,0)
        usd=f.dxy_20*trend<0
        real=f.real10_20*trend<0
        signal=(f.move1*trend>0)&(f.move4*trend>0)
        for name,side in dict(Trend=trend,Price=trend*signal,USD=trend*signal*usd,Real=trend*signal*real,Rule=trend*signal*usd*real).items():
            if name=='Rule': assert np.array_equal(side.loc[t.index],t.Rule)
            for hour in [2,11]:
                for start in [2016,2021]:
                    mask=(g.index.hour==hour)&(g.index.year>=start)&(g.index.year<start+5)
                    w=account(g[mask],side[mask])
                    z=w.dropna(subset=['bp'])
                    rows.append(dict(h=h,hour=hour,period=start,book=name,n=len(z),unknown=(w.status>1).sum(),net=z.bp.sum(),mean=z.bp.mean(),
                            buy=z.loc[z.side>0,'bp'].sum(),sell=z.loc[z.side<0,'bp'].sum()))
        for state,v in t.groupby('state'):
            valid=v[v.status==0]
            phase.append(dict(hours=h,state=state,n=len(valid),unknown=(v.status>1).sum(),change=valid.gross.mean(),movement=valid.gross.abs().mean(),
                buy=account(valid,valid.Long).bp.mean(),sell=account(valid,-valid.Long).bp.mean(),rmse=np.sqrt(((valid.gross-valid.estimate)**2).mean())))
    pd.DataFrame(rows).to_csv(R/'ablation.csv',index=False)
    pd.DataFrame(risk).to_csv(R/'diagnostics.csv',index=False)
    pd.DataFrame(phase).to_csv(R/'regime.csv',index=False)
if __name__=='__main__':run()
