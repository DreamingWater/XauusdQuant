"""Bounded symbolic search. Operators are causal, with no eval or deserialization."""
from itertools import combinations
import numpy as np
import pandas as pd
from .data import development,require,CUT

def features(bars, minutes):
    development(bars.index)
    width=pd.Timedelta(minutes=minutes)
    require(minutes in (1,5,15) and bars.index.is_unique and
            (bars.available_utc==bars.index+width).all(),'Invalid bar clock')
    mid=(bars.bid_close+bars.ask_close)/2
    good=bars.full_minutes & ~bars.ambiguous_close & ~bars.ambiguous_open
    mid=mid.where(good)
    contiguous=bars.index.to_series().diff()==width
    ret=(mid.pct_change(fill_method=None)*10000).where(contiguous)
    x=pd.DataFrame({'return_bp':ret,'volatility':ret.rolling(6).std(),
                    'spread_bp':(bars.ask_close-bars.bid_close)*10000/mid,
                    'activity':np.log1p(bars.ticks).where(good),
                    'momentum':ret.rolling(3).sum()})
    x.index=pd.DatetimeIndex(bars.available_utc)
    return x[x.index<CUT].add_prefix(f'm{minutes}_')

def asof_features(decisions, frames):
    development(decisions)
    out=[]
    for n,bars in frames.items():
        x=features(bars,n)
        # Only the most recently closed bucket, never carry Friday into Monday.
        out.append(x.reindex(decisions,method='ffill',tolerance=pd.Timedelta(minutes=n)-pd.Timedelta('1ns')))
    return pd.concat(out,axis=1)

class FormulaPool:
    """Small interpretable formula library with train-only rank scoring and dedup."""
    def __init__(self,k=4,limit=64,similarity=.95):
        require(0<k<=limit<=512 and 0<similarity<=1,'Search budget')
        self.k,self.limit,self.similarity=k,limit,similarity
        self.selected=[]

    def candidates(self,x):
        names=list(x.columns)
        for a in names:yield ('identity',a,a)
        for a,b in combinations(names,2):
            for op in ('difference','product','ratio'):yield (op,a,b)

    def compute(self,x,spec):
        op,a,b=spec
        if op=='identity':return x[a]
        if op=='difference':return x[a]-x[b]
        if op=='product':return x[a]*x[b]
        if op=='ratio':return x[a]/(1+x[b].abs())
        raise ValueError(op)

    def fit(self,x,target):
        development(x.index)
        require(x.index.equals(target.index) and x.index.is_unique and
                np.isfinite(x.to_numpy()).all() and np.isfinite(target).all(),'Factor sample')
        from itertools import islice
        ranked={}
        scores={}
        for spec in islice(self.candidates(x),self.limit):
            v=self.compute(x,spec).rank()
            if v.nunique()<2 or target.nunique()<2:continue
            ranked[spec]=v
            scores[spec]=abs(v.corr(target.rank()))
        self.selected=[]
        for s in sorted(scores,key=scores.get,reverse=True):
            if all(abs(ranked[s].corr(ranked[p]))<self.similarity for p in self.selected):
                self.selected.append(s)
            if len(self.selected)>=self.k:break
        self.scores=scores
        require(bool(self.selected),'No informative candidates')
        return self

    def transform(self,x):
        development(x.index)
        require(bool(self.selected),'Pool not fitted')
        return pd.DataFrame({f'factor_{i:03d}':self.compute(x,spec) for i,spec in enumerate(self.selected)})


