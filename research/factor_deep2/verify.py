from train import *
rows=[]
for yr in (2020,2022,2024):
    guard()
    raw=pd.read_parquet(R/f'pred{yr}.parquet')
    tr,disc,val,pr=split(yr)
    for name in NAMES:
        data=t.tensor(inputs(yr,name),device='cuda')
        for seed in SEEDS:
            model=network(name,data.shape[-1]).cuda()
            model.load_state_dict(t.load(R/f'{yr}_{name}_{seed}.pt',map_location='cuda',weights_only=True))
            model.eval()
            saved=raw[(raw.seed==seed)&(raw.model==name)]
            assert saved.index.equals(ts[pr])
            with t.no_grad():
                pred=t.cat([model(batch) for batch in data[ix[pr]].split(1024)]).cpu().numpy()
            err=np.max(np.abs(pred-saved[['h1','h2','h4']].values))
            assert err<1e-5,err
            rows.append(dict(fold=yr,model=name,seed=seed,n=len(pred),maxdiff=err))
    print('reloaded',yr)
check=pd.DataFrame(rows)
assert len(check)==36
check.to_csv(R/'reload.csv',index=False)
print(check.n.sum(),check.maxdiff.max())
guard()
