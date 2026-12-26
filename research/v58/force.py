from pathlib import Path
s=Path(__file__).with_name('train.py').read_text(encoding='utf-8-sig')
exec(s[:s.index('for name,n,k in')])
q=pd.read_csv(R/'june.csv')
for name,n,k in [('A',12,0),('H',48,32)]:
 model=Model(n,k,name=='H').cuda()
 model.load_state_dict(t.load(R.parent/'v57'/(name+'.pt'),weights_only=True))
 with t.no_grad():record(name+'forced',model.eval()(x)[0][:,:3].argmax(1).cpu().numpy())
 q[name+'forced']=g[name+'forced'].values[-50:]
print(rows);print(pd.crosstab(q.L,q.Aforced))
q.to_csv(R/'compare.csv',index=False)
guard()
