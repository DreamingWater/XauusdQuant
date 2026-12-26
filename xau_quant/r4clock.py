"""Clock and data audits. Cross-correlations are diagnostics only, never used to shift a signal."""
import numpy as np,pandas as pd
from .r4data import R,RAW,MONTHS
from .r4external import NY
def audit():
    x=pd.read_parquet(R/'gold.parquet',columns=['m5_return_bp'])
    ix=x.index
    a=pd.read_parquet(R/'xag.parquet')
    r=a.close.pct_change(fill_method=None).where(a.index.to_series().diff()==pd.Timedelta(minutes=5))*10000
    ref=ix-pd.Timedelta(minutes=5,seconds=1)
    z=pd.read_parquet(R/'spot.parquet')
    times=pd.read_parquet(R/'silver_clock.parquet').xag_start
    assert times.index.equals(ix)
    ok=times.notna()
    assert ((ix[ok]-times[ok])==pd.Timedelta(minutes=10,seconds=1)).all()
    assert np.allclose(r.reindex(ref-pd.Timedelta(minutes=5)).values,z.xag1,equal_nan=True,rtol=1e-5)
    clk=pd.read_parquet(R/'daily_clock.parquet')
    assert clk.index.equals(ix)
    for c in clk:
        ts=clk[c].dropna()
        assert (ts<=ts.index).all() and (ts.dt.tz_convert(NY).dt.hour==6).all()
        assert ((ts.index-ts)<=pd.Timedelta(days=6)).all()
    checks=[]
    for lag in range(-3,4):
        s=pd.Series(r.reindex(ref+pd.Timedelta(minutes=5*lag)).values,index=ix)
        for yr in range(2016,2026):
            k=ix.year==yr
            checks.append(dict(year=yr,offset=lag,corr=x.m5_return_bp[k].corr(s[k]),n=s[k].count()))
    table=pd.DataFrame(checks).pivot(index='year',columns='offset',values='corr')
    print(table.round(3))
    table.to_csv(R/'clock_correlation.csv')
    daily=pd.read_csv(R/'daily.csv',index_col=0,parse_dates=True)
    report=[]
    for yr in range(2016,2026):
        sel=ix.year==yr
        part=daily[daily.index.year==yr]
        report.append(dict(year=yr,decisions=sel.sum(),xag_bars=(a.index.year==yr).sum(),xag5=z.xag1[sel].count(),
             xag240=z.xag48[sel].count(),dxy=part.dxy.count(),silver=part.silver.count(),rates=part.ten.count(),
             rate_cross_bp=100*(part.ten-part.tnx).abs().median()))
    pd.DataFrame(report).to_csv(R/'coverage.csv',index=False)
if __name__=='__main__':audit()
