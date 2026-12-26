"""Tick execution for confirm/limit entries and path-dependent exits."""
import numpy as np,pandas as pd
from .r6signals import R,NAMES,MONTHS,allowed,digest,ROOT,PRIOR,record
from .r4data import read
from .r4fit import getlabels
from .r5data import DAY
HOR={'S1':60,'S2':30,'S3':60,'S4':60,'S5':30,'S6':60,'S7':30}
WOOL=['S8','A','B','S8_full','S8_news']
def lock(ix,minutes):
    t=ix.as_unit('ms').asi8
    out=[];busy=-1
    for i,d in enumerate(t):
        if d>busy:
            out.append(i);busy=d+(int(minutes[i])+1)*60000
    return np.array(out,dtype=int)
def plans(s):
    out={}
    for k in NAMES[:7]+WOOL:
        if k in HOR:
            side=s[k].values.astype(int)
            lim=np.zeros(len(s),bool)
            hold=np.full(len(s),HOR[k])
        else:
            l=s.A.values.astype(int) if k!='B' else np.zeros(len(s),int)
            b=s.B.values.astype(int) if k!='A' else np.zeros(len(s),int)
            assert not ((l!=0)&(b!=0)).any()
            lim=l!=0
            side=l+b
            if k!='S8_news':side=np.where(np.where(lim,s.blockA,s.blockB),0,side)
            hold=np.full(len(s),60)
        window=hold+45*lim
        valid=(side!=0)&np.where(lim,allowed(s.index,105),allowed(s.index,int(hold[0])))
        ids=np.flatnonzero(valid)
        ids=ids[lock(s.index[ids],window[ids])]
        f=s.iloc[ids][['atr','mid','full','guard','price','spread','trend','boxwidth']].copy()
        f['side']=side[ids];f['hold']=hold[ids];f['limit_order']=lim[ids]
        f['window']=window[ids];f['book']=k
        f['branch']=k if k in HOR else np.where(lim[ids],'A','B')
        f['limit']=np.where(lim[ids],f.full if k=='S8_full' else f.mid,np.nan)
        out[k]=f
    return pd.concat(out.values()).sort_index()
def simulate(t,b,a,gaps,d,s,h,limit,guard,expiry,tp,sl):
    # Money in thousandths of USD. Limit orders are executable only against the opposite quote.
    n=len(t)
    i=t.searchsorted(d,'right')
    if i>=n or t[i]>d+60000:return 1,0,0,np.nan,np.nan,'no_entry'
    endgap=gaps[gaps.searchsorted(i,'right')]
    en,ex=(a,b) if s==1 else (b,a)
    if np.isfinite(limit):
        stop=min(endgap,t.searchsorted(expiry,'left'))
        touches=np.flatnonzero((en[i:stop]-limit*1000)*s<=0)
        if not len(touches):
            if endgap<n and t[endgap-1]+120000<expiry:return 4,0,0,np.nan,np.nan,'pending_gap'
            return 1,0,0,np.nan,np.nan,'expired'
        i+=touches[0]
        if (b[i]-guard*1000)*s<0:return 1,0,0,np.nan,np.nan,'invalidated'
        due=t[i]+h*60000
    else:due=d+h*60000
    j=t.searchsorted(due,'right')
    path=(ex[i+1:min(j,endgap)]-en[i])*s
    hit=np.flatnonzero((path>=tp*1000)|(path<=-sl*1000))
    if len(hit):
        when=t[i+1+hit[0]]
        k=t.searchsorted(when,'right')
        reason='tp' if path[hit[0]]>0 else 'sl'
    else:when=due;k=j;reason='time'
    if k>=endgap or k>=n or t[k]-when>60000:
        return 3 if endgap<n and k>=endgap else 2,t[i],0,np.nan,np.nan,'unknown'
    mid=(int(b[i])+int(a[i]))/2
    net=(ex[k]-en[i])*s*10000/mid-3
    return 0,t[i],t[k],net,mid/1000,reason
def barrier(q):
    trend=pd.read_parquet(R/'trend.parquet')
    rt=trend.index.as_unit('ms').asi8;rv=trend.direction.values
    manifest=pd.read_csv(ROOT/'R1_QA/train_2016_2025.csv')
    raw=[];cur=read(0)
    for k,m in enumerate(MONTHS):
        file=ROOT/'ticks/development'/f'{m}.parquet'
        assert digest(file)==manifest.sha256[k]
        nxt=read(k+1) if k<119 else None
        if nxt:
            size=nxt[0].searchsorted((m+1).start_time.value//10**6+107*60000,'right')
            cur=tuple(np.r_[v,z[:size]] for v,z in zip(cur,nxt))
        t,b,a=cur
        gaps=np.r_[np.flatnonzero(np.diff(t)>120000)+1,len(t)]
        month=q[(q.index.year==m.year)&(q.index.month==m.month)]
        cache={}
        for r in month.itertuples():
            d=r.Index.value//1000000
            expiry=d+45*60000
            if r.limit_order:
                start=rt.searchsorted(d,'right');stop=rt.searchsorted(expiry,'left')
                flip=np.flatnonzero(rv[start:stop]!=r.side)
                if len(flip):expiry=rt[start+flip[0]]
            tp,sl=(2*r.atr,1.5*r.atr) if r.book in HOR else (5.,5.)
            key=(d,r.side,r.hold,r.limit if r.limit_order else None,tp,sl)
            if key not in cache:
                cache[key]=simulate(t,b,a,gaps,d,r.side,r.hold,r.limit,r.guard,expiry,tp,sl)
            raw.append(cache[key])
        print(m,len(month),flush=True)
        cur=nxt
    assert len(raw)==len(q)
    return pd.DataFrame(raw,columns=['status','entry','exit','bp','mid_entry','reason'],index=q.index)
def quarantine(f):
    until=-1;take=[]
    for j,r in enumerate(f.itertuples()):
        d=r.Index.value//1000000
        if d<=until:continue
        take.append(j)
        if r.status>=2:until=((d+(r.window+1)*60000)//DAY+1)*DAY-1
    return f.iloc[take]
def build():
    s=pd.read_parquet(R/'signals.parquet')
    q=plans(s);q.to_parquet(R/'orders.parquet')
    paths=barrier(q)
    src=record(PRIOR/'gold.parquet')
    assert paths.index.equals(q.index)
    f=pd.concat([q,paths],axis=1);f['gap']=f.status==3
    result=[]
    for k,g in f.groupby('book'):
        if k in HOR:
            result.append(quarantine(g.assign(book=k+'_atr')))
            y=getlabels(src,HOR[k]).loc[g.index]
            ok=g.reason=='time'
            v=np.where(g.side==1,y.buy,y.sell)
            assert np.allclose(v[ok],g.bp[ok])
            g=g.copy()
            for col in ['status','gap','entry','exit']:g[col]=y[col]
            g['bp']=v;g['mid_entry']=np.nan
            g['reason']=np.select([g.status==1,g.status==2],['no_entry','unknown'],default='time')
        result.append(quarantine(g))
    x=pd.concat(result)
    assert (x.loc[x.status==0,'exit']<(pd.Timestamp('2026-01-01',tz='UTC').value//1000000)).all()
    x.index.name='decision'
    x.to_parquet(R/'execution.parquet')
    print(x.groupby(['book','status']).size().unstack(fill_value=0))
if __name__=='__main__':build()

