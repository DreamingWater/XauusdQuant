"""Fold-local information diagnostics and causal market-state probabilities."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from .data import development,require
from .opportunities import STEP

class States:
    def __init__(self,kind='gmm',k=3):
        require(kind in ('hmm','gmm') and 2<=k<=8,'State settings')
        self.kind,self.k=kind,k

    def fit(self,x):
        development(x.index)
        require(x.index.is_unique and len(x)>=10*self.k,'Too few state observations')
        self.columns=list(x.columns)
        self.scaler=StandardScaler()
        z=self.scaler.fit_transform(x)
        if self.kind=='gmm':
            self.model=GaussianMixture(self.k,covariance_type='diag',random_state=17,n_init=3).fit(z)
        else:
            from hmmlearn.hmm import GaussianHMM
            starts=np.r_[0,1+np.flatnonzero(x.index[1:]-x.index[:-1]!=STEP),len(x)]
            self.model=GaussianHMM(self.k,covariance_type='diag',random_state=17,n_iter=50).fit(z,np.diff(starts))
            require(np.isfinite(self.model.transmat_).all() and np.allclose(self.model.transmat_.sum(1),1),'Invalid HMM')
        self.order=np.argsort(self.model.means_[:,0])
        return self

    def transform(self,x):
        development(x.index)
        require(list(x.columns)==self.columns,'Column mismatch')
        z=self.scaler.transform(x)
        if self.kind=='gmm':
            probs=self.model.predict_proba(z)
            # Retry only if float32 normalization lost precision. Keep the same fitted mixtures.
            if z.dtype==np.float32 and not np.allclose(probs.sum(axis=1),1):
                probs=self.model.predict_proba(self.scaler.transform(x.astype(np.float64)))
        else:
            # Forward filtering only. Never smooth against later observations.
            var=self.model.covars_.diagonal(axis1=1,axis2=2).clip(min=1e-10)
            ll=-.5*(np.log(var)+(z[:,None,:]-self.model.means_)**2/var).sum(axis=2)
            probs=np.empty_like(ll)
            reset=np.r_[True,x.index[1:]-x.index[:-1]!=STEP]
            for i,l in enumerate(ll):
                prior=self.model.startprob_ if reset[i] else probs[i-1]@self.model.transmat_
                logp=l+np.log(prior.clip(min=1e-300))
                p=np.exp(logp-logp.max())
                probs[i]=p/p.sum()
        require(np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1),'Invalid probabilities')
        return pd.DataFrame(probs[:,self.order],index=x.index,columns=[f'state_{i}' for i in range(self.k)])

def diagnostics(pool,xt,yt,probs):
    direction=yt.long_bp-yt.short_bp
    ranked=xt.rank()
    ic=ranked.corrwith(direction.rank())
    by_state=yt.groupby(probs.idxmax(axis=1)).agg(['size','mean'])
    return dict(formulas=pool.selected,candidates=len(pool.scores),train_rank_ic=ic.to_dict(),
                train_state_counts=by_state['long_bp']['size'].to_dict(),
                train_mean_long=by_state['long_bp']['mean'].to_dict(),
                train_mean_short=by_state['short_bp']['mean'].to_dict())


