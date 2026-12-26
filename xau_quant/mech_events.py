from .mech_quotes import *
from .r6signals import loadbars
K=list('IFQCSXLN')
def check(name,h):
    f=ROOT/name
    assert digest(f)==h
    return pd.read_parquet(f)
def q(x,v):
    return x.shift().rolling(480,min_periods=360).quantile(v)
def features(b,silver):
    i=b.index
    development(i)
    c=b.c
    def cont(n):return i.to_series().diff(n)==pd.Timedelta(minutes=15*n)
    r=(c/c.shift()-1).where(cont(1))*10000
    u=r.abs()
    sp=(b.a-c)/c*10000
    hi=b.h.rolling(4).max().shift()
    lo=b.l.rolling(4).min().shift()
    width=((hi-lo)/c.shift()*10000).where(cont(4))
    buf=.1*b.atr
    ok=width.gt(0)&c.notna()&buf.notna()&q(u,.95).notna()&r.notna()
    z=pd.DataFrame(index=i)
    z['vol']=width
    z['price']=c;z['spread0']=sp;z['move']=r
    z['I']=np.sign(r).where(u>q(u,.95),0)
    z['F']=-z.I
    z['Q']=-np.sign(r.shift()).where((sp.shift()>q(sp,.95).shift())&(sp<=q(sp,.5))&(u.shift()>q(u,.75).shift()),0)
    def br(h,l):return (c>h+buf).astype(int)-(c<l-buf).astype(int)
    z['C']=br(hi,lo).where(width<q(width,.20),0)
    top=b.h>hi+buf;bot=b.l<lo-buf
    z['S']=np.sign(r).where(((top&~bot&(r<0))|(bot&~top&(r>0)))&c.between(lo,hi),0)
    si=silver.close
    sr=si.pct_change(3,fill_method=None).where(si.index.to_series().diff(3)==pd.Timedelta(minutes=15))*10000
    sr.index+=pd.Timedelta(minutes=10,seconds=1)
    z['silver']=sr.reindex(i)
    sx=z.silver.abs()
    z['X']=np.sign(z.silver).where((sx>q(sx,.95))&(u<sx/3),0)
    def mins(idx):return idx.hour*60+idx.minute
    day=i.normalize()
    ny=mins(i.tz_convert('America/New_York'));lon=mins(i.tz_convert('Europe/London'))
    for key,mask,n,active in [('L',(mins(i)>0)&(mins(i)<=360),24,(lon>480)&(lon<=600)),
                              ('N',(ny>480)&(ny<=510),2,(ny>510)&(ny<=630))]:
        v=b[mask].groupby(day[mask]).agg(high=('h','max'),low=('l','min'),count=('c','count'))
        a=v.reindex(day).set_axis(i)
        z[key]=br(a.high,a.low)
        z['ok'+key]=active&(a['count']==n)
    for key in K:
        use=ok.copy()
        if key in 'LN':use&=z['ok'+key]
        if key=='X':use&=sx.notna()&q(sx,.95).notna()
        if key=='C':use&=q(width,.2).notna()
        if key=='Q':use&=q(sp,.95).shift().notna()&q(u,.75).shift().notna()&r.shift().notna()
        z[key]=z[key].where(use)
    return z[(i.weekday<5)&(mins(i)>=120)&(mins(i)<=900)&ok].copy()
def first(z,key):
    t=z[z[key].fillna(0)!=0]
    return t[~t.index.normalize().duplicated()]
def match(z,k):
    t=first(z,k)
    # Do not condition the signal on control availability.
    def ids(i):return (i.year*4+i.quarter)*1500+i.hour*60+i.minute
    pool=z[z[k]==0]
    by={key:(v.index,np.log(v.vol.values)) for key,v in pool.groupby(ids(pool.index))}
    taken=set();pairs=[]
    for d,stamp,vol in zip(t.index,ids(t.index),np.log(t.vol)):
        other=pd.NaT
        if stamp in by:
            ix,v=by[stamp];diff=np.abs(v-vol)
            for j in np.argsort(diff,kind='stable'):
                if diff[j]>np.log(1.5):break
                day=ix[j].date()
                if day==d.date() or day in taken:continue
                other=ix[j];taken.add(day);break
        pairs.append(other)
    f=t[['vol','price','spread0','move','silver','state']].copy()
    f['side']=t[k].astype(int);f['key']=k;f['control']=pd.to_datetime(pairs,utc=True)
    f['control_vol']=z.vol.reindex(f.control).values
    return f
def inputs():
    b=loadbars(15)
    silver=check('r4_run/xag.parquet','ce110315a3d1e145977343525532ed159d04499f7f6c272ca0de0e5a2c59a9e3')
    development(silver.index)
    return b,silver
def build():
    b,s=inputs()
    z=features(b,s)
    state=check('r8_run/features.parquet','354169731449628153bfe037459365e858daaebb59cf30a644edf36a20c1097c').state
    development(state.index)
    z['state']=state.reindex(z.index,method='ffill',tolerance=pd.Timedelta(hours=12)).fillna(9).astype(int)
    z.to_parquet(R/'signals.parquet')
    events=pd.concat([match(z,k) for k in K])
    events.to_parquet(R/'events.parquet')
    print(events.groupby('key').control.agg(['size','count']))
if __name__=='__main__':build()

