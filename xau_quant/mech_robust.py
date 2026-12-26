"""Additional descriptive comparison including the event candle. Not a trading rule."""
from .mech_eval import *
def run():
    z=pd.read_parquet(R/'signals.parquet')
    d=pd.read_parquet(R/'execution.parquet')
    grid=pd.read_parquet(ROOT/'r7_run/grid.parquet')
    late=pd.read_parquet(R/'delay.parquet')
    b=loadbars(15)
    z['current']=((b.h-b.l)/b.c*10000).clip(lower=.01)
    rows=[];allrows=[]
    def bins(i):return (i.year*4+i.quarter)*1500+i.hour*60+i.minute
    for k in ['I','N']:
        evt=d[(d.key==k)&(d.hours==2)]
        pool=z[z[k]==0]
        by={key:(v.index,np.log(v[['vol','current']].to_numpy())) for key,v in pool.groupby(bins(pool.index))}
        seen=set();pairs=[]
        for i,bucket in zip(evt.index,bins(evt.index)):
            if bucket not in by:continue
            ix,both=by[bucket]
            err=np.abs(both-np.log(z.loc[i,['vol','current']].to_numpy(dtype=float)))
            dist=err.sum(axis=1)
            for j in np.argsort(dist):
                if err[j].max()>np.log(1.5) or ix[j].date()==i.date() or ix[j].date() in seen:continue
                seen.add(ix[j].date());pairs.append([i,ix[j]]);break
        table=pd.DataFrame(pairs,columns=['decision','match']).set_index('decision')
        t=evt.loc[table.index]
        w=pnl(grid,late,pd.DatetimeIndex(table.match),t.side.values,2)
        table['key']=k
        table['range_ratio']=z.current.loc[t.index].values/z.current.loc[table.match].values
        table['move_gap']=t.gross.abs()-np.abs(w['gross'])
        table['net_gap']=t.net-w['net']
        allrows.append(table)
        for label,v in [('all',table)]+list(table.groupby(table.index.year)):
            rows.append(dict(key=k,year=label,n=v.move_gap.count(),ratio=v.range_ratio.median(),
                move_gap=v.move_gap.mean(),net_gap=v.net_gap.mean()))
    pd.concat(allrows).to_csv(R/'robust_pairs.csv')
    pd.DataFrame(rows).to_csv(R/'robust.csv',index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
if __name__=='__main__':run()
