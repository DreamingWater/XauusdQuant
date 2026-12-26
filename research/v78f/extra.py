from stats_f import *
m=pd.read_parquet(P/'v77d0/exact/M5.parquet')
assert m.index.year.max()==2025
m.index=m.index.asi8//1000000
c=m.close;p=c.shift()
tr=pd.concat([m.high-m.low,(m.high-p).abs(),(m.low-p).abs()],axis=1).max(axis=1)
A=tr.rolling(14).mean()
feat=pd.DataFrame({'r15':(c-c.shift(3))/A,'r45':(c.shift(3)-c.shift(12))/A,'newLow':c<m.low.shift().rolling(12).min(),'eff':(c.shift(3)-c)/c.diff().abs().rolling(3).sum(),'lowerWick':(pd.concat([m.open,c],axis=1).min(axis=1)-m.low)/A,'closePos':(c-m.low.rolling(12).min())/(m.high.rolling(12).max()-m.low.rolling(12).min()),'volRatio':A/tr.rolling(48).mean(),'preDrop':(m.high.rolling(12).max()-c)/A})
rows=[]
for label,y in [('two',v),('grid',u),('gridHV',u[u.hv])]:
 h=y.join(feat,on='D')
 h['group']=np.select([h.clean,h.fast],['clean','late'],default='other')
 for yr,t in [('all',h),('middle',h[h.yr=='middle'])]:
  for group,l in t.groupby('group'):
   rows.append([label,yr,group,len(l),l.net.mean(),l.win.mean(),l.newLow.mean(),*l[['r15','r45','eff','lowerWick','closePos','volRatio','preDrop','cost','body']].median()])
 if label=='two':
  h.to_csv(O/'independent.csv',index=False)
  print(h[h.yr=='middle'].groupby(['year','group']).net.agg(['size','mean','sum']))
  print('middle',h[h.yr=='middle'].groupby('year').agg({'cost':'median','mae':'median','mfe':'median','net':'median','entry':'mean'}))
  print('fast',h[h.fast&h.year.between(2021,2023)][['key','year','net','minBefore','state']])
  print('median',h[h.yr=='middle'].sort_values('net').iloc[64].key)
  print(h.groupby('year').agg({'mfe':'median','mae':'median','cost':'median','body':'median','net':'median'}))
 if label=='gridHV':print(h.groupby(['yr','state']).agg({'net':['size','mean'],'fast':'mean','clean':'mean'}))
R=pd.DataFrame(rows,columns='set period group n avg win newLow r15 r45 eff lowerWick closePos volRatio preDrop cost body'.split());R.to_csv(O/'features.csv',index=False)
print(R[R.period=='all'].round(3).to_string(index=False))
print('stress',summary(d[(d.key>0)&(d['first']==True)&(d.lag==3000)]))
print('middle',summary(v[v.yr=='middle']))
print('not top2 months',v[~v.month.isin(['2025-10','2025-12'])].net.sum())
print('no2025',summary(v[v.year<2025]))
print('daily',len(v[v.fast]),v[v.fast].net.sum())
print('grid pre',u[u.hv].groupby('pre').agg({'fast':['size','mean'],'net':'mean'}))
print('missing',set(g[g.key>0].key)-set(s.key))
guard()
