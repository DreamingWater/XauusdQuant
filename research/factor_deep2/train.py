from common import *
import copy
SEEDS=[876,1771]
NAMES=['MSbase','MSgp','MSgate','MSssl','Patch','PatchSSL']
def encoder(dim):
    return nn.TransformerEncoderLayer(dim,4,dim*2,.12,'gelu',batch_first=True,norm_first=True)
class Multi(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Linear(41*k,32) for k in (1,2,4)])
        self.pos=nn.Parameter(.02*t.randn(1,14,32))
        self.enc=nn.Sequential(encoder(32),encoder(32),nn.LayerNorm(32))
        self.recon=nn.Linear(32,41)
        self.head=nn.Linear(96,3)
    def forward(self,x,pre=False):
        z=t.cat([proj(x.reshape(len(x),8//k,41*k)) for k,proj in zip([1,2,4],self.layers)],1)
        z=self.enc(z+self.pos)
        return self.recon(z[:,:8]) if pre else self.head(z[:,[7,11,13]].flatten(1))
class Patch(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.proj=nn.Linear(2,16)
        self.pos=nn.Parameter(.02*t.randn(1,4,16))
        self.enc=nn.Sequential(encoder(16),nn.LayerNorm(16))
        self.recon=nn.Linear(16,2)
        self.pool=nn.Linear(64,4)
        self.head=nn.Linear(n*4,3)
    def forward(self,x,pre=False):
        b,l,c=x.shape
        z=self.proj(x.transpose(1,2).reshape(b*c,4,2))
        z=self.enc(z+self.pos)
        if pre:return self.recon(z).reshape(b,c,8).transpose(1,2)
        return self.head(self.pool(z.flatten(1)).reshape(b,c*4))
def inputs(yr,name):
    v=np.load(R/f'features{yr}.npz')
    x=v['features'].copy()
    ok=np.r_[np.ones(25,dtype=bool),v['gate']]
    if name.startswith('Patch'):return x[:,ok]
    if name=='MSbase':x[:,25:]=0
    if name in ['MSgate','MSssl']:x[:,~ok]=0
    return x
def network(name,c):return Patch(c) if name.startswith('Patch') else Multi()
def fit(yr,seed,name):
    tr,disc,val,pr=split(yr)
    t.manual_seed(seed)
    data=t.tensor(inputs(yr,name),device='cuda')
    x=data[ix[tr]];y0=t.tensor((np.sign(y[tr])+1)*.5,dtype=t.float32,device='cuda')
    net=network(name,x.size(-1)).cuda()
    for pre in ([True,False] if name in ['MSssl','PatchSSL'] else [False]):
        t.manual_seed(seed+int(pre))
        opt=t.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.02,fused=True)
        for ep in range(3 if pre else 6):
            losses=[]
            for j in t.randperm(len(x),device='cuda').split(1024):
                xx=x[j]
                opt.zero_grad(set_to_none=True)
                if pre:
                    mask=(t.arange(8,device='cuda')//2==t.randint(4,(len(j),1),device='cuda')).unsqueeze(-1)
                    zz=net(xx.masked_fill(mask,0),True)
                    loss=((zz-xx).square()*mask).mean()*4
                else:
                    pred=net(xx)
                    loss=nn.functional.binary_cross_entropy_with_logits(pred,y0[j])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                losses.append(loss.detach())
            v=t.stack(losses).mean().item()
            assert np.isfinite(v)
            history.append([yr,name,seed,'mask' if pre else 'direction',ep+1,v])
    net.eval()
    with t.no_grad():
        out=t.cat([net(batch) for batch in data[ix[pr]].split(1024)]).cpu().numpy()
    assert np.isfinite(out).all()
    t.save(net.state_dict(),R/f'{yr}_{name}_{seed}.pt')
    print(yr,name,seed,round(v,6),round(time.time()-start),t.cuda.max_memory_allocated()//1048576)
    return out
def run(yr):
    tr,disc,val,pr=split(yr)
    blocks=[]
    def save(name,a,seed):
        df=pd.DataFrame(a,index=ts[pr],columns=['h1','h2','h4'])
        df['fold']=yr;df['model']=name;df['seed']=seed
        blocks.append(df)
    v=np.load(R/f'features{yr}.npz')
    save('Symbol',v['features'][ends[pr],25:]@v['coef'].T+v['intercept'],0)
    for name in NAMES:
        if name in ['MSbase','Patch']:guard()
        for seed in SEEDS:
            save(name,fit(yr,seed,name),seed)
    pd.concat(blocks).rename_axis('time').to_parquet(R/f'pred{yr}.parquet')
    pd.DataFrame(history,columns=['fold','model','seed','stage','epoch','loss']).to_csv(R/'loss.csv',index=False)
if __name__=='__main__':
    start=time.time();history=[]
    for yr in (2020,2022,2024):run(yr)
    guard()
