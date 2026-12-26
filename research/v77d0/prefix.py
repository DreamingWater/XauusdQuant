from atrcheck import *
def test():
 guard();rows=[]
 for k in TF[::-1]:
  b=pd.read_parquet(R/f'{k}.parquet')
  raw=tuple(b.to_numpy(float).T)
  for flag in [False,True]:
   atrfn=exact if flag else atr_series
   o,h,l,c,v=raw;atr=atrfn(h,l,c,14);z=zigzag(h,l,atr,k_atr=2)
   assert np.all(z.confirm_idx>=z.idx)
   for year in range(2016,2026):
    inds=np.where((b.index.year==year)&(np.arange(len(b))>=29))[0]
    for j in [inds[len(inds)//3],inds[2*len(inds)//3]]:
     full=detect((b,raw,atr,z),j,Model(p=V3Params()))
     short=tuple(x[:j+1].copy() for x in raw)
     warm=atrfn(*short[1:4],14)
     zz=zigzag(short[1],short[2],warm,k_atr=2)
     cut=V3Fusion(p=V3Params()).detect(Ctx('XAUUSD',j,*short,warm[-1],.001,warm,zz.view_at(j,600)))
     assert len(full)==len(cut)
     for a,g in zip(full,cut):
      assert a.kind==g.kind and np.allclose([a.center,a.low,a.high,a.score],[g.center,g.low,g.high,g.score],rtol=0,atol=1e-9)
     rows.append([k,flag,year,j,b.index[j],len(cut)])
   print(k,flag,'OK',flush=True)
 pd.DataFrame(rows,columns='tf fixed year j time levels'.split()).to_csv(R/'prefix.csv',index=False,mode='x')
if __name__=='__main__':test()
