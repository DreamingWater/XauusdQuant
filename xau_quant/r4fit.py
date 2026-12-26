"""Independent net-win classifiers per side, horizon and information set."""
import json,time,sys,joblib
import numpy as np,pandas as pd,lightgbm as lgb
from .r4data import R,H,development,CUT
from .r1fit import cutoff,ms
CFG=dict(objective='binary',metric='None',verbosity=-1,learning_rate=.06,num_leaves=7,min_data_in_leaf=300,lambda_l2=10,
    max_bin=47,num_threads=6,force_col_wise=True,deterministic=True,seed=17)
def getlabels(d,h):
    return d.filter(regex=f'^h{h}_').rename(columns=lambda s:s.split('_',1)[1])
def trainmask(y,a,h):
    return (y.status.values==0)&(y.exit.values<ms(a))&(y.index.as_unit('ms').asi8+(h+1)*60000<ms(a))
def trees(v,y,tr,ev,save=None):
    ds=lgb.Dataset(v[tr],label=(y.buy.values[tr]>0).astype('i4'),params=CFG,free_raw_data=True)
    out=[]
    for side in ['buy','sell']:
        if side=='sell':ds.set_label((y.sell.values[tr]>0).astype('i4'))
        obj=lgb.train(CFG,ds,num_boost_round=48,keep_training_booster=True)
        if save:
            obj.save_model(str(R/f'{save}_{side}.txt'))
        else:out.append(obj.predict(v[ev],num_threads=4))
    if not save:return np.column_stack(out)
def run(arm):
    assert arm in 'GDSM'
    d=pd.read_parquet(R/'gold.parquet')
    development(d.index)
    x=d.iloc[:,:68]
    if arm!='G':x=x.join(pd.read_parquet(R/'macro.parquet'))
    if arm in ('S','M'):x=x.join(pd.read_parquet(R/'spot.parquet'))
    assert not np.isinf(x.values).any()
    start=time.time()
    for yr in range(2019,2027):
        final=yr==2026
        end=R/(f'{arm}_archive.json' if final else f'{arm}_{yr}-12.parquet')
        if end.exists():continue
        ids=x.index.year<=yr
        sub=x.loc[ids]
        labels={h:getlabels(d.loc[ids],h) for h in H}
        v=np.ascontiguousarray(sub.to_numpy(),dtype='f4')
        if arm=='M':
            from .r4mine import add
            extended={h:add(sub,labels[h],yr,h) for h in H}
        for month in range(1,2 if final else 13):
            a=cutoff(yr,month)
            tag=f'{arm}_{yr}-{month:02}'
            dst=R/(f'{arm}_archive.json' if final else tag+'.parquet')
            if dst.exists():continue
            ev=(sub.index>=a)&(sub.index<a+pd.offsets.MonthBegin())
            pred=pd.DataFrame(index=sub.index[ev])
            info={}
            for h,y in labels.items():
                tr=trainmask(y,a,h)
                assert np.isfinite(y.loc[tr,['buy','sell']]).all().all() and ev.any()!=final
                vals=extended[h] if arm=='M' else v
                p=trees(vals,y,tr,ev,f'{arm}_{h}' if final else None)
                if not final:pred[f'b{h}'],pred[f's{h}']=p.T
                info[h]=dict(n=int(tr.sum()),latest=int(y.exit.values[tr].max()),test=int(ev.sum()),ncols=vals.shape[1])
            (R/(tag+'.json' if not final else f'{arm}_archive.json')).write_text(json.dumps(info))
            if not final:
                assert pred.shape[1]==8 and np.isfinite(pred.values).all()
                tmp=dst.with_suffix('.tmp');pred.to_parquet(tmp);tmp.replace(dst)
            print(tag,info[30],round(time.time()-start,1),flush=True)
        if arm=='M':del extended
if __name__=='__main__':
    for arm in sys.argv[1:]:run(arm)
