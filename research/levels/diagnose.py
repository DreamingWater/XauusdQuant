from evaluate import *
def diag():
    guard()
    v=pd.read_parquet(R/'trades.parquet')
    r=[]
    for k,x in v.groupby('book'):
        x=x.copy()
        x['slot']=pd.cut(x.index.hour,[4,8,12,15],labels=['05-08','09-12','13-15'])
        x['period']=np.select([x.year<=2020,x.year<=2023],['16-20','21-23'],'24-25')
        for name in ['period','slot']:
            for f,y in x.groupby(name,observed=True):
                r.append(dict(book=k,group=name,slice=f,**stats(y)))
    pd.DataFrame(r).to_csv(R/'periods.csv',index=False)
    a=[]
    for f in sorted(R.glob('chunk*.parquet')):
        z=pd.read_parquet(f)
        z=z[z.book=='S']
        z=z.copy();z['intime']=z['int']
        z['age']=np.maximum(z.index.as_unit('ms').asi8-z.sn,z.index.as_unit('ms').asi8-z.gn)
        z['order']=np.where(z.sn>z.gn,'silver_last',np.where(z.sn<z.gn,'gold_last','same'))
        z['size']=np.minimum(z.db.abs(),z.da.abs())
        a.append(z)
    z=pd.concat(a)
    ls=[]
    for name,m in [('fresh500',z.age<=500),('fresh200',z.age<=200),('silver_last',z.order=='silver_last'),('gold_last',z.order=='gold_last'),('large',z['size']>=6),('quietGold',z.move.abs()<=.25)]:
        f=z[m];f=f[~f.index.normalize().duplicated()]
        for h in [5,15,60,300]:
            x=outcomes(f,h)
            ls.append(dict(rule=name,h=h,**stats(x),years=(x.net.groupby(x.index.year).mean()>0).sum()))
    pd.DataFrame(ls).to_csv(R/'sensitivity.csv',index=False)
    guard()
if __name__=='__main__':diag()
