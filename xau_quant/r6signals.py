"""R6. Signal generation uses closed bars only, execution handles all later observations."""
import re
import pandas as pd,numpy as np
from .r4data import ROOT,MONTHS,allowed,development,digest
from .data import TRAIN
from .r5data import record,PRIOR
R=ROOT/'r6_run'
NY='America/New_York'
NAMES=[f'S{i}' for i in range(1,9)]
def calendar():
    folder=R/'calendar'
    nfp=(folder/'nfp.txt').read_text().split()
    assert len(set(nfp))==len(nfp)==119
    # Remove press releases unrelated to scheduled rate votes and unscheduled emergency announcements.
    fed=set()
    for f in folder.glob('*.html'):
        fed.update(re.findall(r'monetary(20\d{6})a\.htm',f.read_text(encoding='utf8')))
    fed=sorted(x for x in fed if '2016'<=x[:4]<='2025' and x not in {'20191011','20200303','20200315','20200323','20200331','20200827','20250822'})
    assert len(fed)==79
    z=[]
    for kind,dates,clock in [('nfp',nfp,'08:30'),('fomc',fed,'14:00')]:
        for day in dates:
            z.append(dict(event=kind,utc=pd.Timestamp(day+' '+clock,tz=NY).tz_convert('UTC')))
    return pd.DataFrame(z).sort_values('utc')
def blackouts(ix,window,events):
    q=pd.DatetimeIndex(events.utc).as_unit('ms').asi8
    t=ix.as_unit('ms').asi8
    return q.searchsorted(t-1800000,'left')!=q.searchsorted(t+(window+31)*60000,'right')
def loadbars(n):
    f=ROOT/'bars_checked'/TRAIN/f'M{n}.parquet'
    assert digest(f)=={5:'b11d0b455f3851e7761bee6e138a37e45641365f90d0d3d490c20903c0bc6679',15:'2d5a5d7c2644b59f6bb8f7f9419045d3ec6c6c993c4e67902f1f9a782fc8ba89'}[n]
    b=pd.read_parquet(f)
    development(b.index)
    assert b.index.is_unique and (b.available_utc==b.index+pd.Timedelta(minutes=n)).all()
    ok=b.full_minutes&~b.ambiguous_close&~b.ambiguous_open&~b.same_ms_conflict
    x=b[['bid_open','bid_high','bid_low','bid_close','ask_close']].where(ok)
    x.columns=['o','h','l','c','a']
    x.index=pd.DatetimeIndex(b.available_utc)+pd.Timedelta(seconds=1)
    x=x.loc[x.index<pd.Timestamp('2026-01-01',tz='UTC')].copy()
    tr=pd.concat([x.h-x.l,(x.h-x.c.shift()).abs(),(x.l-x.c.shift()).abs()],axis=1).max(axis=1)
    x['atr']=tr.shift().rolling(14).mean()
    x['fast']=x.c.ewm(span=20,adjust=False,min_periods=20).mean()
    x['slow']=x.c.ewm(span=50,adjust=False,min_periods=50).mean()
    return x
def levels(b,key,mask,minbars):
    q=b.loc[mask].groupby(key[mask]).agg(hi=('h','max'),lo=('l','min'),op=('o','first'),cl=('c','last'),n=('c','count'))
    return q.where(q.n>=minbars).reindex(key).set_axis(b.index)
def direct(long,short):
    return (long&~short).astype('i1')-(short&~long).astype('i1')
def signals(b,t):
    ix=b.index
    development(ix);development(t.index)
    close=ix-pd.Timedelta(seconds=1)
    utc_day=close.normalize()
    ny=close.tz_convert(NY);lon=close.tz_convert('Europe/London')
    nm=ny.hour*60+ny.minute;lm=lon.hour*60+lon.minute
    c,o,l,h=b.c,b.o,b.l,b.h
    atr=b.atr;buf=.1*atr;span=(h-l).clip(lower=.001)
    up=c>o;dn=c<o
    lw=(np.minimum(c,o)-l)/span;uw=(h-np.maximum(c,o))/span
    prev=c.shift()
    def cont(k):return ix.to_series().diff(k)==pd.Timedelta(minutes=k*5)
    def hi(k):return h.shift().rolling(k).max().where(cont(k))
    def lo(k):return l.shift().rolling(k).min().where(cont(k))
    trend=direct((t.fast>t.slow)&(t.fast>t.fast.shift(3)),(t.fast<t.slow)&(t.fast<t.fast.shift(3)))
    trend=trend.where(t.c.notna()&t.slow.notna()&(t.index.to_series().diff(3)==pd.Timedelta(minutes=45)))
    regime=trend.reindex(ix,method='ffill',tolerance=pd.Timedelta(minutes=14))
    ans=pd.DataFrame(index=ix)
    asia=levels(b,utc_day,(close.hour*60+close.minute>0)&(close.hour*60+close.minute<=360),68)
    market=(lm>480)&(lm<=660)
    ans['S1']=direct(market&(c>asia.hi+buf)&(prev<=asia.hi+buf),market&(c<asia.lo-buf)&(prev>=asia.lo-buf))
    high=hi(12);low=lo(12)
    inside=c.between(low,high)
    ans['S2']=direct((l<low-buf)&inside&up&(lw>=.25),(h>high+buf)&inside&dn&(uw>=.25))
    avg=b.fast.shift()
    ans['S3']=direct((regime==1)&(prev>avg)&(l<=avg)&(c>avg)&up,(regime==-1)&(prev<avg)&(h>=avg)&(c<avg)&dn)
    width=(high-low)/prev
    tight=width<=width.shift().rolling(144,min_periods=100).quantile(.2)
    ans['S4']=direct(tight&(c>high+buf),tight&(c<low-buf))
    z=(prev-c.shift(2).rolling(36).mean())/c.shift(2).rolling(36).std().clip(lower=.001)
    ans['S5']=direct(cont(37)&(z<=-2.5)&up&(c>prev),cont(37)&(z>=2.5)&dn&(c<prev))
    london=levels(b,utc_day,(lm>480)&(lm<=720),46)
    us=levels(b,utc_day,(nm>480)&(nm<=495),3)
    change=london.cl/london.op-1
    window=(nm>495)&(nm<=600)&(lm>720)
    ans['S6']=direct(window&(change>=.003)&(c>us.hi)&(prev<=us.hi),window&(change<=-.003)&(c<us.lo)&(prev>=us.lo))
    session=(ny.tz_localize(None)-pd.Timedelta(hours=18,seconds=1)).normalize()
    hist=b.groupby(session).agg(hi=('h','max'),lo=('l','min'),count=('c','count'))
    prior=hist.where(hist['count']>=250).shift().reindex(session).set_axis(ix)
    ans['S7']=direct((prev>prior.lo)&((l-prior.lo).abs()<=.15*atr)&(c>prior.lo)&up,
                     (prev<prior.hi)&((h-prior.hi).abs()<=.15*atr)&(c<prior.hi)&dn)
    body=t.c-t.o
    ref=(body.abs()>=.8*t.atr)&(body.abs()>=.55*(t.h-t.l))&(trend==np.sign(body))
    ans['A']=trend.where(ref,0).reindex(ix).fillna(0)
    ans['mid']=((t.o+t.c)/2).reindex(ix)
    ans['full']=((t.h+t.l)/2).reindex(ix)
    ans['guard']=pd.Series(np.where(trend>0,t.l,t.h),index=t.index).reindex(ix)
    upper=hi(24);lower=lo(24)
    box=(regime==0)&c.between(lower,upper)&(upper-lower>=5+b.a-c+.0003*c)
    ans['B']=direct(box&((l-lower).abs()<=.25*atr)&(lw>=.25)&up,
                    box&((h-upper).abs()<=.25*atr)&(uw>=.25)&dn)
    ans['atr']=atr
    ans['trend']=regime
    ans['z']=z
    ans['width']=width
    ans['atr15']=t.atr.reindex(ix,method='ffill',tolerance=pd.Timedelta(minutes=14))
    ans['boxwidth']=upper-lower
    ans['spread']=b.a-b.c
    ans['price']=c
    return ans,trend
def build():
    e=calendar();e.to_csv(R/'calendar/events.csv',index=False)
    b=loadbars(5);t=loadbars(15)
    s,regime=signals(b,t)
    idx=record(PRIOR/'gold.parquet').index
    s=s.loc[idx].copy()
    assert s.atr.notna().all()
    for k in ['S1','S6']:
        active=s[k]!=0
        s.loc[active&(active.groupby(idx.normalize()).cumsum()>1),k]=0
    s['blockA']=blackouts(idx,105,e);s['blockB']=blackouts(idx,60,e)
    s.to_parquet(R/'signals.parquet')
    regime.to_frame('direction').to_parquet(R/'trend.parquet')
    print(s[NAMES[:7]+['A','B']].ne(0).sum())
if __name__=='__main__':build()

