import json,xml.etree.ElementTree as ET
import numpy as np,pandas as pd
from .r4data import R,RAW,MONTHS,development
NY='America/New_York'
def yahoo(name):
    r=json.loads((RAW/(name+'.json')).read_text())['chart']['result'][0]
    ix=pd.to_datetime(r['timestamp'],unit='s',utc=True).tz_convert(NY).tz_localize(None).normalize()
    s=pd.Series(r['indicators']['quote'][0]['close'],index=ix,name=name).dropna()
    assert s.index.is_monotonic_increasing and s.index.is_unique and s.index.year.min()==2016 and s.index.year.max()==2025 and s.min()>0
    return s
def daily():
    rows=[]
    for yr in range(2016,2026):
        a=ET.parse(RAW/f'treasury_{yr}.xml').findall('.//{*}properties')
        assert len(a)>=245
        for v in a:
            dt=pd.Timestamp(v.findtext('{*}NEW_DATE'))
            assert dt.year==yr
            rows.append((dt,float(v.findtext('{*}BC_2YEAR')),float(v.findtext('{*}BC_10YEAR'))))
    u=pd.DataFrame(rows,columns=['date','two','ten']).set_index('date')
    assert u.index.is_unique and u.index.is_monotonic_increasing and (u.values>0).all()
    u['curve']=u.ten-u.two
    z=pd.concat([u,yahoo('dxy'),yahoo('silver'),yahoo('tnx')],axis=1)
    z.to_csv(R/'daily.csv')
    print(z.count().to_dict(),'TNX median abs bp',100*(z.ten-z.tnx).abs().median())
    return z
def align(frame,ix,lag=1):
    assert frame.index.is_monotonic_increasing and frame.index.is_unique
    src=frame.index
    ready=(src+pd.Timedelta(days=lag,hours=6)).tz_localize(NY).tz_convert('UTC')
    a=frame.set_axis(ready).reindex(ix,method='ffill',tolerance=pd.Timedelta(days=6))
    ts=pd.Series(ready,index=ready).reindex(ix,method='ffill',tolerance=pd.Timedelta(days=6))
    ok=ts.notna()
    assert (ts[ok]<=ix[ok]).all()
    return a,ts
def macro(z,ix,lag=1):
    features=[];audit={}
    for key in ['dxy','silver','two','ten','curve']:
        v=z[key].dropna()
        f=pd.DataFrame(index=v.index)
        for k in [1,5,20]:
            f[key+str(k)]=v.pct_change(k)*10000 if key in ('silver','dxy') else v.diff(k)*100
        f[key+'z']=(v-v.rolling(20).mean())/v.rolling(20).std().clip(lower=.00001)
        a,ts=align(f,ix,lag)
        features.append(a)
        audit[key]=ts
    return pd.concat(features,axis=1).astype('f4'),pd.DataFrame(audit)
def silver(ix):
    rows=[]
    for m in MONTHS:
        a=pd.read_parquet(RAW/f'XAG{m}.parquet')
        a.index=pd.to_datetime(a.time,unit='s',utc=True)
        assert a.index.min()>=m.start_time.tz_localize('UTC') and a.index.max()<(m+1).start_time.tz_localize('UTC')
        rows.append(a)
    a=pd.concat(rows).sort_index()
    development(a.index)
    assert a.index.is_unique and (a.time%300==0).all()
    ok=(a.low>0)&(a.high>=a[['open','close']].max(axis=1))&(a.low<=a[['open','close']].min(axis=1))&(a.volume>0)
    print('bars',len(a),'invalid',(~ok).sum())
    a=a[ok]
    a.to_parquet(R/'xag.parquet')
    t=a.index.to_series()
    features={}
    for n in (1,3,6,12,48):
        features[f'xag{n}']=(a.close.pct_change(n)*10000).where(t.diff(n)==pd.Timedelta(minutes=n*5))
    features['xag_vol']=features['xag1'].rolling(12).std()
    features['xag_range']=(a.high-a.low)*10000/a.close
    features['xag_flow']=np.log1p(a.volume)
    f=pd.DataFrame(features)
    f['src']=a.index
    f.index+=pd.Timedelta(minutes=10)
    f=f.reindex(ix,method='ffill',tolerance=pd.Timedelta(seconds=299))
    src=f.pop('src')
    assert ((src.dropna()+pd.Timedelta(minutes=10))<=src.dropna().index).all()
    return f.astype('f4'),src
def prepare():
    x=pd.read_parquet(R/'gold.parquet').iloc[:,:68]
    f,a=macro(daily(),x.index)
    print(f.notna().mean().min())
    f.to_parquet(R/'macro.parquet');a.to_parquet(R/'daily_clock.parquet')
def finish():
    x=pd.read_parquet(R/'gold.parquet').iloc[:,:68]
    f,src=silver(x.index)
    f['relative15']=x.m5_momentum-f.xag3
    f['relative30']=x.m5_drift6*6-f.xag6
    f['relative60']=x.m5_drift12*12-f.xag12
    f['ratio_vol']=x.m5_risk12/(1+f.xag_vol)
    src.to_frame('xag_start').to_parquet(R/'silver_clock.parquet')
    f.to_parquet(R/'spot.parquet')
    print(f.notna().mean())
if __name__=='__main__':prepare()
