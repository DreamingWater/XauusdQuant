from guard import *
import pandas as pd,numpy as np,pyarrow.parquet as pq,io
def checked(p,h):
    assert sha(p)==h
    x=pd.read_parquet(p)
    assert x.index.year.min()>=2016 and x.index.year.max()<=2025
    return x
def signals():
    return checked(ROOT/'mechanism_run/signals.parquet','4b1563040979334da5c9b54109a8864c5ab8a428f1ffa04fc40079aebdef34f8')
def feature(t,b,a,end):
    assert t[-1]<end and t[0]>=end-300000
    out=[]
    for sec in [10,60,300]:
        j=t.searchsorted(end-sec*1000)
        m=b[j:]+a[j:]
        dy=np.diff(m)
        n=np.count_nonzero(dy)
        pressure=np.sign(dy).sum()/n if n else 0.
        out.extend([len(m),n,pressure])
        if sec==60:
            eff=dy.sum()/max(1,np.abs(dy).sum())
            spread=(a[j:]-b[j:])*20000./m
            db=np.diff(b[j:]);da=np.diff(a[j:])
            out.extend([eff,spread.max(),spread[-1],end-t[-1],(np.sign(db).sum()-np.sign(da).sum())/max(1,len(dy)),np.diff(t[j:]).max(initial=0)])
    return out
def run():
    guard()
    tab=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    ix=signals().index
    assert ix.is_unique and len(tab)==120
    series=[];checks=[]
    for k,month in enumerate(pd.period_range('2016-01','2025-12',freq='M')):
        if k and k%6==0:guard()
        path=ROOT/'ticks/development'/f'{month}.parquet'
        assert str(path)==tab.file[k]
        buf=path.read_bytes()
        assert hashlib.sha256(buf).hexdigest()==tab.sha256[k]
        r=pq.read_table(io.BytesIO(buf),columns=['timestamp','bid','ask'],use_threads=False)
        t,b,a=[r[c].to_numpy().astype('int64' if c=='timestamp' else 'int32',copy=False) for c in r.column_names]
        del r,buf
        assert len(t)==tab.rows[k]
        if str(month)=='2021-03':
            v=pd.read_parquet(ROOT/'r3_run/recovered.parquet')
            assert len(v)==9 and (v.timestamp.dt.strftime('%Y-%m')=='2021-03').all()
            t=np.r_[t,v.time];j=np.argsort(t,kind='stable')
            t,b,a=t[j],np.r_[b,v.bid][j],np.r_[a,v.ask][j]
        assert t.min()>=month.start_time.value//1000000 and t.max()<(month+1).start_time.value//1000000
        assert (np.diff(t)>=0).all() and (a>=b).all() and b.min()>0
        eq=np.flatnonzero(t[1:]==t[:-1])
        assert np.array_equal(b[eq],b[eq+1]) and np.array_equal(a[eq],a[eq+1])
        if len(eq):
            keep=np.r_[True,t[1:]!=t[:-1]]
            t,b,a=t[keep],b[keep],a[keep]
        ii=ix[(ix.year==month.year)&(ix.month==month.month)]
        d=ii.as_unit('ms').asi8
        rows=[]
        for lo,hi,end in zip(t.searchsorted(d-300000),t.searchsorted(d),d):
            if hi<=lo or t[hi-1]<end-60000:rows.append([np.nan]*15)
            else:rows.append(feature(t[lo:hi],b[lo:hi],a[lo:hi],end))
        y=pd.DataFrame(rows,index=ii,columns='n10 m10 ti10 n60 m60 ti60 eff peak last age asym gap n300 m300 ti300'.split())
        for sec in [0,10,30,60,300,900,1800,3600,7200,14400]:
            due=d+sec*1000
            j=t.searchsorted(due,side='right')
            safe=j.clip(max=len(t)-1)
            ok=(j<len(t))&(t[safe]-due<=60000)
            assert (t[safe[ok]]>due[ok]).all()
            for name,arr in zip('tba',[t,b,a]):y[name+str(sec)]=np.where(ok,arr[safe],np.nan)
        series.append(y)
        checks.append(dict(month=str(month),raw=tab.rows[k],used=len(t),duplicates=len(eq),opportunities=len(ii),sha256=tab.sha256[k]))
        del t,b,a,arr
        if k%12==11:print(month,len(ii),flush=True)
        time.sleep(.24)
    guard()
    x=pd.concat(series)
    assert x.index.equals(ix)
    for f in ['ticks.parquet','months.csv']:assert not (R/f).exists()
    x.to_parquet(R/'ticks.parquet')
    pd.DataFrame(checks).to_csv(R/'months.csv',index=False)
    print('ok',len(x))
if __name__=='__main__':run()
