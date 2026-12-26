from common import *
H,c,quality,day=history()
lab=labels()
SEEDS=[876,1771]
MODELS=['Short','D1','D5','D20','Raw','Delta']
def scale(a,mask):
    x=a[mask].reshape(-1,a.shape[-1])
    mu=np.nanmean(x,0);sd=np.nanstd(x,0).clip(.0001)
    return np.nan_to_num((a-mu)/sd).clip(-5,5).astype('f'),mu,sd
def prepare(yr,save=False):
    tr,disc,val,pr=split(yr)
    tr&=quality.ready.values
    v=np.load(R/f'mine{yr}.npz')
    stats={};arrays=[]
    for k,data in [('local',base[ix]),('day',H),('agg',c.values),('raw',v['raw']),('delta',v['delta'])]:
        a,m,s=scale(data,tr)
        stats[k+'mean']=m;stats[k+'sd']=s
        arrays.append(t.tensor(a,device='cuda'))
    if save:np.savez(R/f'scaler{yr}.npz',**stats)
    return arrays,np.flatnonzero(tr),np.flatnonzero(pr)
def pack(data,name):
    loc,day,agg,raw,delta=data
    n=dict(Short=0,D1=1,D5=5,D20=20,Raw=20,Delta=20)[name]
    ctx=day[:,20-n:]
    aux=t.zeros((len(loc),27),device='cuda')
    k={0:0,1:5,5:10,20:15}[n]
    aux[:,:k]=agg[:,:k]
    if name in ('Raw','Delta'):aux[:,15:]=raw if name=='Raw' else delta
    return loc,ctx,aux
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.local=nn.Linear(25,32)
        self.daily=nn.Linear(10,32)
        self.pos=nn.Parameter(.02*t.randn(1,28,32))
        self.encode=nn.Sequential(*[nn.TransformerEncoderLayer(32,4,64,.12,'gelu',batch_first=True,norm_first=True) for _ in range(2)],nn.LayerNorm(32))
        self.out=nn.Sequential(nn.Linear(91,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,24))
    def forward(self,loc,ctx,aux):
        y=t.cat([self.daily(ctx),self.local(loc)],dim=1)
        z=self.encode(y+self.pos[:,-y.shape[1]:])
        a=self.out(t.cat([z[:,-1],z.mean(1),aux],1)).reshape(-1,3,8)
        med=a[:,:,2:3]
        q=t.cat([med-nn.functional.softplus(a[:,:,1:2]),med,med+nn.functional.softplus(a[:,:,3:4])],2)
        return t.cat([a[:,:,:1],q,a[:,:,4:]],2)
def infer(net,data,pr):
    net.eval()
    with t.no_grad():
        arrays=[net(*[x[k] for x in data]) for k in t.tensor(pr,device='cuda').split(1024)]
        return t.cat(arrays).cpu().numpy()
def train(yr,name,seed,arrays,tr,pr):
    t.manual_seed(seed)
    model=Model().cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.02,fused=True)
    data=pack(arrays,name)
    ids=t.tensor(tr,device='cuda')
    target=t.tensor(lab,device='cuda',dtype=t.float32)
    quant=t.tensor([.1,.5,.9],device='cuda')
    for step in range(5):
        losses=[]
        for i in ids[t.randperm(len(ids),device='cuda')].split(1024):
            opt.zero_grad(set_to_none=True)
            out=model(*[x[i] for x in data]);u=target[i]
            change=u[:,:,0]
            direc=nn.functional.binary_cross_entropy_with_logits(out[:,:,0],(change.sign()+1)*.5)
            diff=change.unsqueeze(-1)/30-out[:,:,1:4]
            pin=t.maximum(quant*diff,(quant-1)*diff).mean()
            prob=nn.functional.binary_cross_entropy_with_logits(out[:,:,4:6],(u[:,:,1:]>0).float())
            mse=nn.functional.mse_loss(out[:,:,6:8],u[:,:,1:]/30)
            loss=direc+.5*pin+.5*prob+.15*mse
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses.append(t.stack([loss,direc,pin,prob,mse]).detach())
        vals=t.stack(losses).mean(0).tolist()
        assert np.isfinite(vals).all()
        logs.append([yr,name,seed,step+1,*vals])
    pred=infer(model,data,pr)
    assert np.isfinite(pred).all()
    t.save(model.state_dict(),R/f'{yr}_{name}_{seed}.pt')
    print(yr,name,seed,len(tr),round(vals[0],5),round(time.time()-start),t.cuda.max_memory_allocated()//1048576)
    return pred
if __name__=='__main__':
    logs=[];start=time.time()
    for yr in [2020,2022,2024]:
        arrays,tr,pr=prepare(yr,True)
        for m in MODELS:
            if m in ('Short','D20'):guard()
            res=np.stack([train(yr,m,s,arrays,tr,pr) for s in SEEDS])
            np.save(R/f'pred{yr}_{m}.npy',res)
            pd.DataFrame(logs,columns=['fold','model','seed','epoch','loss','direction','pinball','profit','value']).to_csv(R/'loss.csv',index=False)
        del arrays
    guard()
