"""All-session research branch, separate from the original R1 breakout baseline."""
import pandas as pd
import numpy as np
from .data import START,require,development
from .factors import FormulaPool
from .regime import States,diagnostics
from .research import split
from .models import make,decide
from .sequences import predict_sequence
from .opportunities import single_position
from .execution import performance

def discover(x,ledger,folds,*,model='ridge',regime='gmm',states=3,threshold=0.,
             length=12,epochs=2,limit=128,params=None,allow_fit=False):
    if not allow_fit:raise PermissionError('Research disabled by default')
    development(x.index)
    require('m5_volatility' in x and x.columns.is_unique,'Missing state anchor')
    require(set(x.columns).isdisjoint(ledger.columns),'Label columns in predictors')
    outputs=[]; reports=[]
    previous=START
    for a,b in folds:
        require(a>=previous,'Overlapping folds')
        previous=b
        train,valid=split(x,ledger,a,b)
        if not valid.any():continue
        target=ledger[['long_bp','short_bp']]
        yt=target.loc[train]
        require(len(yt)>=30 and np.isfinite(yt.values).all(),'No usable history')
        pool=FormulaPool(k=8,limit=limit).fit(x.loc[train],yt.long_bp-yt.short_bp)
        # Only rows available before the end of this fold.
        history=x.loc[(x.index<b)&x.notna().all(axis=1)]
        factors=pool.transform(history)
        inputs=pd.concat([history[['m5_volatility','m5_spread_bp','m5_momentum']],factors],axis=1)
        state=States(regime,states).fit(inputs.loc[yt.index])
        p=state.transform(inputs)
        design=pd.concat([history,factors,p],axis=1)
        train_mask=train.loc[design.index]
        val_mask=pd.Series(valid,index=x.index).loc[design.index]
        report=diagnostics(pool,factors.loc[yt.index],yt,p.loc[yt.index])
        report.update(fold=str(a),model=model,state_method=regime,train_size=len(yt))
        reports.append(report)
        out=ledger.loc[valid].join(p)
        out['side']=0
        out['forecast_available']=False
        out['fold']=str(a)
        if val_mask.any():
            if model in ('lstm','transformer'):
                ids,pred=predict_sequence(design,target.reindex(design.index),train_mask,val_mask,
                                           model,length,epochs,allow_fit=True)
            else:
                predictor=make(model,**(params or {}))
                predictor.fit(design.loc[train_mask],yt)
                ids=design.index[val_mask]
                pred=predictor.predict(design.loc[ids])
            out.loc[ids,'side']=decide(pred,threshold)
            out.loc[ids,'forecast_available']=True
            out.loc[ids,'pred_long_bp']=pred[:,0]
            out.loc[ids,'pred_short_bp']=pred[:,1]
        outputs.append(out)
    require(bool(outputs),'Empty evaluation')
    events=single_position(pd.concat(outputs))
    return events,performance(events,events.side),reports


