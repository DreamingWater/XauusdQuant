import xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from .r6signals import ROOT,loadbars,development,digest
from .r6execute import lock
from sklearn.ensemble import ExtraTreesRegressor
import joblib
R=ROOT/'r8_run'
H=[1,2,4,8,24,72,119]
def macro():
    f=ROOT/'r4_run/daily.csv'
    assert digest(f)=='0f9dfe7f9fefeb1754dd2e895e7c20a978cb43ba2118bfac2695b3617fcf0695'
    d=pd.read_csv(f,index_col=0,parse_dates=True)
    assert d.index.year.max()==2025
    hashes=pd.read_csv(ROOT/'r4_run/hashes.csv',index_col=0).iloc[:,0]
    real=[];bills=[]
    for y in range(2016,2026):
        source=ROOT/f'r4_run/raw/treasury_{y}.xml'
        assert digest(source)==hashes.loc[str(source.relative_to(ROOT))]
        for file,rows,fields in [(R/f'real{y}.xml',real,['TC_5YEAR','TC_10YEAR']),(source,bills,['BC_3MONTH'])]:
            data=ET.parse(file).findall('.//{*}properties')
            assert len(data)>=245
            for row in data:
                dt=pd.Timestamp(row.findtext('{*}NEW_DATE'))
                assert dt.year==y
                rows.append([dt]+[float(row.findtext('{*}'+k)) for k in fields])
    a=pd.DataFrame(real,columns=['date','real5','real10']).set_index('date')
    rate=pd.DataFrame(bills,columns=['date','bill']).set_index('date')
    assert a.index.is_unique and a.index.equals(rate.index)
    a=a.join(rate).join(d[['ten','curve']])
    a['breakeven']=a.ten-a.real10
    assert not a.isna().any().any()
    return a,d[['dxy']].dropna()
def attach(v,ix,lag=1):
    assert v.index.is_unique and v.index.is_monotonic_increasing
    vals=v.copy()
    for c in v:
        for k in [5,10,20,60]:
            vals[c+'_'+str(k)]=(v[c].pct_change(k,fill_method=None)*10000 if c=='dxy' else v[c].diff(k)*100)
    vals.index=(v.index+pd.Timedelta(days=lag,hours=6)).tz_localize('America/New_York').tz_convert('UTC')
    vals['ready_'+v.columns[0]]=vals.index
    return vals.reindex(ix,method='ffill',tolerance=pd.Timedelta(days=7))
def market(b,ix):
    p=b.c.reindex(ix)
    g=pd.DataFrame(index=ix)
    group=p.groupby(ix.hour)
    for n in [5,10,20,60]:
        g['gold'+str(n)]=(p/group.shift(n)-1)*1e4
    ret=(p/group.shift()-1)*1e4
    g['vol']=ret.groupby(ix.hour).transform(lambda a:a.rolling(20,min_periods=15).std())
    g['strength']=g.gold20/(g.vol*np.sqrt(20))
    g['state']=np.select([g.strength.abs()<.65,g.gold5*g.strength<0,g.strength>0],[0,2,1],-1)
    for n in [1,4,8]:
        prev=b.c.reindex(ix-pd.Timedelta(minutes=15*n)).set_axis(ix)
        g['move'+str(n)]=(p/prev-1)*1e4
    for n in [1,4]:
        hi=b.h.rolling(n).max().reindex(ix)
        lo=b.l.rolling(n).min().reindex(ix)
        g['range'+str(n)]=(hi-lo)/p*10000
        g['position'+str(n)]=(p-lo)/(hi-lo).clip(lower=.001)
    g['spread']=(b.a-b.c).reindex(ix)/p*1e4
    g['clock']=ix.hour
    return g
def prepare():
    f=ROOT/'r7_run/grid.parquet'
    assert digest(f)=='5bcd0e4bbac2fe81eb5eaaa8cd279803d8cf3ffe43902e3ee3727856d63da192'
    grid=pd.read_parquet(f)
    development(grid.index)
    a,d=macro()
    a.join(d,how='outer').to_csv(R/'daily.csv')
    print(len(a),len(d),flush=True)
    days=pd.bdate_range('2016-01-01','2025-12-31',tz='UTC')
    ix=(days.repeat(2)+pd.to_timedelta(np.tile([2,11],len(days)),unit='h')+pd.Timedelta(seconds=1))
    g=market(loadbars(15),ix)
    x=g.join(attach(a,ix)).join(attach(d,ix))
    slow=g.join(attach(a,ix,2)).join(attach(d,ix,2))
    ready=['ready_real5','ready_dxy']
    x=x.dropna()
    slow=slow.reindex(x.index)
    for v in (x,slow):
        for col in ready:
            assert ((v[col]<=v.index)|v[col].isna()).all()
    x.to_parquet(R/'features.parquet');slow.to_parquet(R/'lagged.parquet')
    frames=[]
    for h in H:
        z=x.index
        due=z+pd.Timedelta(hours=h)
        keep=(due.weekday<5)&(due.year==z.year)
        if h>8:keep&=z.hour==11
        i=z[keep]
        i=i[lock(i,np.full(len(i),60*h))]
        due=i+pd.Timedelta(hours=h)
        deadline=i.normalize()+pd.Timedelta('20h50min1s') if h<=8 else i+pd.Timedelta('119h55min')
        end=grid.dropna().index
        j=end.searchsorted(due)
        candidate=end.take(j.clip(max=len(end)-1))
        good=(j<len(end))&(candidate<=deadline)&(candidate.year==i.year)
        actual=due.where(~good,candidate)
        t=grid.loc[i].rename(columns={'when':'entry','bid':'eb','ask':'ea'})
        q=grid.loc[actual].set_axis(i)
        t['due']=due;t['fill_clock']=actual;t['exit']=q.when
        t['xb']=q.bid;t['xa']=q.ask
        t['status']=np.select([t.entry.isna(),t.exit.isna()],[1,2],0)
        t['hours']=h
        t['days']=(actual.normalize()-i.normalize()).days
        t['plan']=(due.normalize()-i.normalize()).days
        t['delay']=(actual-due).total_seconds()/60
        t['bill']=x.bill
        mid=(t.ea+t.eb)/2
        t['gross']=((t.xa+t.xb)/2-mid)*10000/mid
        t['spread']=(t.ea-t.eb+t.xa-t.xb)*5000/mid
        busy=-1;ids=[]
        for k,r in enumerate(t.itertuples()):
            if r.Index.value<=busy:continue
            ids.append(k)
            busy=((r.fill_clock+pd.Timedelta(minutes=1)) if r.status!=2 else (r.Index+pd.Timedelta(hours=120) if h>8 else r.Index.normalize()+pd.Timedelta(days=1))).value
        frames.append(t.iloc[ids])
    obs=pd.concat(frames)
    obs.to_parquet(R/'clock.parquet')
    return x.drop(columns=ready),slow.drop(columns=ready),g.columns.tolist(),obs
def financing(bill,days,side):
    return (2+side*bill)*100*days/365
def orders(t,score,risk):
    direction=np.sign(score[:,0])
    edge=np.abs(score[:,0])-score[:,2]-3-financing(t.bill.values,t.plan.values,direction)
    return np.where(edge>risk*score[:,1],direction,0).astype(int)
def run():
    x,slow,g,obs=prepare()
    logs=[];pred=[]
    cols=[c for c in x if not c.startswith(('real','breakeven'))]
    for h,t in obs.groupby('hours'):
        t=t.copy()
        t['state']=x.state
        t['Long']=1
        t['Rule']=np.where((t.state.abs()==1)&(x.loc[t.index,'dxy_20']*t.state<0)&(x.loc[t.index,'real10_20']*t.state<0)&(x.loc[t.index,'move4']*t.state>0)&(x.loc[t.index,'move1']*t.state>0),t.state,0)
        for key,v in [('Gold',x[g]),('Dollar',x[cols]),('Full',x),('Lag',slow)]:
            w=v.loc[t.index]
            ok=w.notna().all(axis=1)
            scores=np.full((len(t),3),np.nan)
            labels=np.c_[t.gross,t.gross.abs(),t.spread]
            for cut in pd.date_range('2021-01-01','2025-10-01',freq='QS',tz='UTC'):
                train=(t.exit<cut.value//1000000)&(t.status==0)&ok&(t.due+pd.Timedelta(minutes=1)<cut)
                test=(t.index>=cut)&(t.index<cut+pd.DateOffset(months=3))&ok
                assert train.sum()>100 and not (train&test).any()
                model=ExtraTreesRegressor(n_estimators=80,max_depth=5,min_samples_leaf=max(12,int(train.sum()*.03)),max_features=.65,random_state=81,n_jobs=1)
                model.fit(w[train],labels[train])
                if test.any():scores[test]=model.predict(w[test])
                logs.append(dict(hours=h,model=key,cut=cut,n=train.sum(),latest=t.exit[train].max(),valid=test.sum()))
            assert np.isfinite(scores[(t.index.year>=2021)&ok]).all()
            t[key]=orders(t,scores,.15)
            if key=='Full':
                t['LongGate']=np.maximum(t.Full,0)
                t['NoBuffer']=orders(t,scores,0)
                t[['estimate','amplitude','estspread']]=scores
                joblib.dump(model,R/f'last_{h}.joblib',compress=2)
        pred.append(t[t.index.year>=2021])
        print(h,'complete',flush=True)
    pd.concat(pred).to_parquet(R/'predictions.parquet')
    pd.DataFrame(logs).to_csv(R/'folds.csv',index=False)
if __name__=='__main__':run()

