from common import *
import random,json
ops=['add','sub','mul','div','max','min','abs','tanh','slog']
def tree(depth):
    if not depth or random.random()<.15:return random.randrange(25)
    k=random.choice(ops)
    return (k,tree(depth-1)) if k in ops[6:] else (k,tree(depth-1),tree(depth-1))
def size(a):return 1 if isinstance(a,int) else 1+sum(map(size,a[1:]))
def part(a):
    return a if isinstance(a,int) or random.random()<.45 else part(random.choice(a[1:]))
def graft(a,b):
    if isinstance(a,int) or random.random()<.2:return b
    j=random.randrange(1,len(a))
    return a[:j]+(graft(a[j],b),)+a[j+1:]
def label(a):
    if isinstance(a,int):return f.columns[a]
    return a[0]+'('+','.join(map(label,a[1:]))+')'
def compute(a,v):
    if isinstance(a,int):return v[a]
    k=a[0];u=compute(a[1],v)
    if len(a)==2:
        if k=='abs':return u.abs()
        if k=='tanh':return u.tanh()
        return u.sign()*u.abs().log1p()
    b=compute(a[2],v)
    return dict(add=lambda:u+b,sub=lambda:u-b,mul=lambda:u*b,div=lambda:u/(1+b.abs()),max=lambda:t.maximum(u,b),min=lambda:t.minimum(u,b))[k]().clamp(-10,10)
def centered(x):
    x=x-x.mean(-1,keepdim=True)
    return nn.functional.normalize(x,dim=-1,eps=1e-5)
def mine(yr):
    random.seed(yr)
    train,disc,val,test=split(yr)
    mu=np.nanmean(base[ends[disc]],0);sd=np.nanstd(base[ends[disc]],0).clip(1e-5)
    raw=np.nan_to_num((base-mu)/sd).clip(-5,5)
    X=t.tensor(raw.T.copy(),device='cuda')
    D=X[:,ends[disc]].contiguous()
    years=ts.year[disc]
    masks=[t.tensor(np.where(years==j)[0],device='cuda') for j in sorted(set(years))]
    sign=t.tensor(np.sign(y[disc,1]),dtype=t.float32,device='cuda')
    scores={};progress=[]
    pool=set()
    for gen in range(8):
        while len(pool)<256:
            if gen==0:a=tree(3)
            else:
                parent=random.choice(elite)
                a=graft(parent,part(random.choice(elite)) if random.random()<.55 else tree(2))
            if 2<=size(a)<=15 and a not in scores:pool.add(a)
        pop=sorted(pool,key=label)
        vs=t.stack([compute(a,D) for a in pop])
        ics=t.stack([centered(vs[:,m])@centered(sign[m]) for m in masks],1).cpu().numpy()
        fit=abs(ics.mean(1))-.4*ics.std(1)-.0003*np.array(list(map(size,pop)))
        for a,u in zip(pop,fit):scores[a]=float(u)
        elite=sorted(scores,key=scores.get,reverse=True)[:48]
        progress.append([gen+1,len(scores),scores[elite[0]],label(elite[0])])
        pool=set()
    keep=[];hist=[]
    for a in sorted(scores,key=scores.get,reverse=True):
        v=centered(compute(a,D))
        if hist and (t.stack(hist)@v).abs().max().item()>.72:continue
        keep.append(a);hist.append(v)
        if len(keep)==16:break
    assert len(keep)==16
    Z=t.stack([compute(a,X) for a in keep],1).cpu().numpy()
    em=Z[ends[disc]].mean(0);es=Z[ends[disc]].std(0).clip(1e-5)
    ex=((Z-em)/es).clip(-5,5)
    def ic(mask):
        q=mask&np.isfinite(y[:,1])
        return np.corrcoef(ex[ends[q]].T,np.sign(y[q,1]))[:-1,-1]
    direction=np.sign(ic(disc))
    first=ic(val&(ts.month<=6))*direction;second=ic(val&(ts.month>6))*direction
    gate=(first>0)&(second>0)&(ic(val)*direction>0)
    df=pd.DataFrame(dict(expr=list(map(label,keep)),fitness=[scores[k] for k in keep],discovery=ic(disc),half1=first,half2=second,confirm=ic(val)*direction,keep=gate))
    df.to_csv(R/f'gp{yr}.csv',index=False)
    pd.DataFrame(progress,columns=['generation','unique','best','expression']).to_csv(R/f'evolution{yr}.csv',index=False)
    (R/f'trees{yr}.json').write_text(json.dumps(keep),encoding='utf8')
    model=Ridge(alpha=.1*disc.sum()).fit(ex[ends[disc]],np.sign(y[disc]))
    np.savez(R/f'features{yr}.npz',mu=mu,sd=sd,em=em,es=es,gate=gate,features=np.column_stack([raw,ex]),coef=model.coef_,intercept=model.intercept_)
    print(yr,len(scores),int(gate.sum()),df.expr.iloc[0])
if __name__=='__main__':
    for yr in (2020,2022,2024):
        mine(yr);guard()

