from freeze import *
m=pd.read_parquet(P/'v77d0/exact/M5.parquet')
assert m.index.year.min()==2016 and m.index.year.max()==2025
c=m.close;T=m.index.asi8//1000000
A=pd.concat([m.high-m.low,(m.high-c.shift()).abs(),(m.low-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
D=pd.DataFrame({'D':T,'year':m.index.year,'atr':A,'prior':(c.shift(3)-c.shift(12))/A,'impulse':(c.shift(3)-c)/A,'pull':(m.high.rolling(4).max()-c)/A,'down':(c.diff()<0).rolling(3).sum()})
D['state']=np.select([(D.prior>=1)&(D.pull>=1)&(D.impulse>0),(D.prior<=0)&(D.impulse>=1)&(D.down>=2)],['fade','drive'],default='mixed')
D['fall']=(c-c.shift(-1).iloc[::-1].rolling(6).min().iloc[::-1])/A
ok=(D.D.shift(-6)-D.D.shift(12)==18*300000)&(A>0)
D=D[ok];assert D['fall'].notna().all()
D['fast']=D['fall']>=3
z=D[D.fast].copy();z['first']=z.D.diff().fillna(1e10)>3600000
u=z[z['first']].copy()
a=pd.read_csv(O/'fixed.csv');sig=a[a.key>0].D.values
b=pd.read_csv(P/'v78d/events.csv');short=b[(b.side==-1)&b.quality].D.values
for name,v in [('hv',sig),('short',short)]:
 for label,start,end in [('prior',-30,0),('after',1,30)]:
  u[name+label]=np.searchsorted(np.sort(v),u.D+end*60000,'right')>np.searchsorted(np.sort(v),u.D+start*60000,'left')
quotes=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
assert quotes.available_utc.dt.year.between(2016,2025).all()
quotes=quotes[quotes.full_minutes&quotes.in_23h_window&~quotes.ambiguous_close&~quotes.ambiguous_open].set_index('available_utc')
mid=(quotes.ask_close+quotes.bid_close)/2
spread=quotes.ask_close-quotes.bid_close
u['eligible']=((A/mid>=.001)&(spread>0)&((spread+.0003*mid)/A<=.5)).reindex(u.index).fillna(False)
print('eligible',u[u.eligible].groupby('state').agg({'D':'size','hvprior':'sum','hvafter':'sum','shortprior':'sum','shortafter':'sum'}))
u.to_csv(O/'onsets.csv',index=False)
print(len(D),len(z),len(u),D.groupby('state').fast.agg(['size','sum','mean']))
print(u.groupby('state').agg({'D':'size','hvprior':'sum','hvafter':'sum','shortprior':'sum','shortafter':'sum'}))
print(u.groupby('year').agg({'D':'size','hvprior':'sum','hvafter':'sum','shortprior':'sum','shortafter':'sum'}))
print(u[['hvprior','hvafter','shortprior','shortafter']].sum())
guard()
