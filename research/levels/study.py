from guard import *
import numpy as np,pandas as pd,io,pyarrow.parquet as pq
groups=list('FWBCKPSL')
H=[5,15,60,300,900,3600,7200,14400]
def bars():
    def read(n):
        x=pd.read_parquet(ROOT/f'bars_checked/train_2016_2025/M{n}.parquet')
        assert x.index.is_unique and x.index.is_monotonic_increasing and x.index.year.min()==2016 and x.index.year.max()==2025
        x=x.set_index('available_utc')
        return x[['bid_open','bid_high','bid_low','bid_close']].rename(columns=lambda k:k[4:]).where(x.full_minutes&~x.same_ms_conflict,axis=0).asfreq(f'{n}min')
    x=read(5)
    o,h,l,c=x.open,x.high,x.low,x.close
    r=h-l
    def box(k):
        return h.rolling(k).max(),l.rolling(k).min()
    u,v=box(12);hh,ll=box(48)
    w=u-v
    z=pd.DataFrame(dict(u=u,v=v,drift=(c-o.shift(47))/(hh-ll)),index=c.index)
    z=z.where(c.rolling(48).count()==48,axis=0)
    ok=z.drift.shift().notna()&c.notna()
    m=r.rolling(12).mean().shift()
    def side(long,short):return np.select([long&~short,short&~long],[1,-1],0)
    f=side((l<=v.shift()-.1*m)&(c>o)&(h<u.shift()),(h>=u.shift()+.1*m)&(c<o)&(l>v.shift()))*((c>v.shift())&(c<u.shift()))
    wick=((f==1)&(v.shift()==ll.shift())&(o-l>=.5*r))|((f==-1)&(u.shift()==hh.shift())&(h-o>=.5*r))
    b=side((c>u.shift())&(c>o),(c<v.shift())&(c<o))*((c-o).abs()>=.6*r)
    comp=(w.shift()<=.7*(w.shift(13)+w.shift(25)+w.shift(37))/3)&(r>=1.5*m)
    k=((b==1)&(c>hh.shift()))|((b==-1)&(c<ll.shift()))
    y=read(15)
    body=y.close-y.open;rang=y.high-y.low
    valid=(body.abs()>=.6*rang)&(rang>=rang.rolling(12).mean().shift())&(body*(y.close-y.close.shift(4))>0)
    def align(a):return a.reindex(c.index).shift()
    mid=align((y.close+y.open)/2);start=align(y.open);sg=align(body.where(valid))
    p=side((sg>0)&(l<=mid)&(c>mid)&(l>=start),(sg<0)&(h>=mid)&(c<mid)&(h<=start))
    a=pd.DataFrame(dict(F=f,W=f*wick,B=b,C=b*comp,K=b*comp*k,P=p,drift=z.drift.shift()))
    a=a[ok&(c.index.hour>=5)&(c.index.hour<16)&(c.index.dayofweek<5)]
    return a,z
def readtick(path,month,gold):
    buf=path.read_bytes()
    digest=hashlib.sha256(buf).hexdigest()
    q=pq.read_table(io.BytesIO(buf),columns=['timestamp','bid','ask'],use_threads=False)
    t,b,a=[q[k].to_numpy().astype('int64' if k=='timestamp' else 'int32',copy=False) for k in q.column_names]
    del q,buf
    if gold:
        assert digest==gold.sha256 and len(t)==gold.rows
        if str(month)=='2021-03':
            v=pd.read_parquet(ROOT/'r3_run/recovered.parquet')
            assert len(v)==9 and (v.timestamp.dt.strftime('%Y-%m')=='2021-03').all()
            t=np.r_[t,v.time];j=np.argsort(t,kind='stable')
            t,b,a=t[j],np.r_[b,v.bid][j],np.r_[a,v.ask][j]
    lo=month.start_time.value//1000000;hi=(month+1).start_time.value//1000000
    assert t.min()>=lo and t.max()<hi and (np.diff(t)>=0).all() and (a>=b).all() and b.min()>0,(path,t.min(),t.max(),(a<b).sum())
    eq=np.flatnonzero(t[1:]==t[:-1])
    assert np.array_equal(b[eq],b[eq+1]) and np.array_equal(a[eq],a[eq+1]),path
    return (t,b,a),digest
def sync(month,z,g,s):
    idx=pd.date_range(month.start_time,(month+1).start_time,freq='10s',inclusive='left',tz='UTC')
    idx=idx[(idx.hour>=5)&(idx.hour<16)&(idx.dayofweek<5)]
    d=idx.as_unit('ms').asi8
    hist=z.reindex(idx,method='ffill',tolerance=pd.Timedelta('299s')).set_axis(idx)
    good=hist.drift.notna().to_numpy()
    def changes(q):
        t,b,a=q
        i=t.searchsorted(d)-1;j=t.searchsorted(d-10000)-1
        ok=(j>=0)&(d-t[i]<=2000)&(d-10000-t[j]<=2000)
        return ok,(b[i]/b[j]-1)*1e4,(a[i]/a[j]-1)*1e4,((a[i]+b[i])/(a[j]+b[j])-1)*1e4,b[i]/1000,t[i],t[j]
    ok,db,da,_,_,sn,sp=changes(s)
    kg,_,_,move,price,gn,gp=changes(g)
    sign=np.select([(db>=3)&(da>=3),(db<=-3)&(da<=-3)],[1,-1],0)
    at=(price-hist.v)/(hist.u-hist.v)
    eligible=good&ok&kg
    select=eligible&(sign!=0)&(abs(move)<1)
    zone=at.between(0,1)&((at-.5)*sign<=-.25)
    a=pd.DataFrame(dict(S=sign,L=sign*zone,drift=hist.drift,loc=at,db=db,da=da,move=move,sn=sn,sp=sp,gn=gn,gp=gp),index=idx)
    return a[select],dict(grid=len(d),history=good.sum(),sync=eligible.sum(),events=select.sum(),days=idx[eligible].normalize().nunique())
def fill(frame,q):
    t,b,a=q
    d=frame.index.as_unit('ms').asi8
    sign=frame.sign.to_numpy()
    out={}
    def get(tm,name):
        i=t.searchsorted(tm,side='right').clip(max=len(t)-1)
        valid=(t[i]>tm)&(t[i]<=tm+10000)
        for k,x in zip(['t','b','a'],[t,b,a]):out[name+k]=np.where(valid,x[i],np.nan)
    get(d+1000,'in');get(d+3000,'slow')
    for h in H:get(d+h*1000,'x'+str(h))
    h=np.where(frame.book.isin(['S','L']),60,7200)
    get(d-604800000+1000,'prev');get(d-604800000+h*1000,'end')
    return pd.concat([frame,pd.DataFrame(out,index=frame.index)],axis=1)
def run():
    guard()
    a,z=bars()
    qa=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    past=None;rows=[];audit=[]
    for i,month in enumerate(pd.period_range('2016-01','2025-12',freq='M')):
        if i%6==0:guard()
        path=R/'raw'/f'{month}.parquet'
        for wait in range(70):
            if path.exists() and path.stat().st_size>0:break
            time.sleep(3)
        assert path.exists(),month
        time.sleep(.3)
        s,hs=readtick(path,month,None)
        g,hg=readtick(ROOT/'ticks/development'/path.name,month,next(qa.iloc[[i]].itertuples()))
        external,record=sync(month,z,g,s)
        local=a[(a.index.year==month.year)&(a.index.month==month.month)]
        packs=[]
        for k in groups:
            x=external if k in 'SL' else local
            x=x.loc[x[k]!=0].copy()
            x['sign']=x[k];x['book']=k
            x['first']=~x.index.normalize().duplicated()
            packs.append(x)
        frame=pd.concat(packs).sort_index()
        combined=g if past is None else tuple(np.r_[p,f] for p,f in zip(past,g))
        rows.append(fill(frame,combined))
        cut=g[0].searchsorted((month+1).start_time.value//1000000-604800000)
        past=tuple(v[cut:].copy() for v in g)
        audit.append(dict(month=str(month),gold=len(g[0]),silver=len(s[0]),sha_gold=hg,sha_silver=hs,local=len(local),**record))
        del g,s,combined
        if i%6==5:
            print(month,len(rows),record)
            pd.concat(rows).rename_axis('time').to_parquet(R/f'chunk_{month}.parquet')
            pd.DataFrame(audit).to_csv(R/f'check_{month}.csv',index=False)
            rows=[];audit=[]
    guard()
if __name__=='__main__':run()

