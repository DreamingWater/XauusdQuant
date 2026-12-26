from blind import *
def save(a,n):a.to_csv(O/(n+'.csv'),index=False,encoding='utf-8-sig')
c=pd.read_csv(O/'sealed_context.csv');c['C']=c.index+1
c['label']=(O/'context.txt').read_text().split()
b=pd.read_csv(O/'sealed_zones.csv');b['Z']=b.index+1
b['grade']=list(map(int,(O/'zones.txt').read_text().strip()))
b=b.join(Z,on=['key','zone'],validate='many_to_one')
for a,ids,col in [(c,['key'],'label'),(b,['key','zone'],'grade')]:
 a['first']=a.groupby(ids)[col].transform('first')
 d=a[a.duplicated(ids)];assert len(d)==12
 print('agree',sum(d[col]==d['first']))
 if col=='label':print([sum(d.label.str[i]==d['first'].str[i]) for i in range(2)])
save(c,'context_key');save(b,'zone_key')
p=b.drop_duplicates(['key','zone']).pivot(index='key',columns='peak',values='grade')
print(pd.crosstab(p[True],p[False]),(p[True]-p[False]).value_counts())
g=g.join(c.drop_duplicates('key').set_index('key'))
g['anchor']=g.label.str[0];g['background']=g.label.str[1]
assert g.C.notna().all() and len(p)==30 and not p.isna().any().any()
s=g.side;E=g.entry_ref
assert np.allclose(E,np.where(s==1,g.ask,g.bid))
z['d']=g.side.loc[z.key].values*(np.where(g.side.loc[z.key].values==1,z.lo,z.hi)-E.loc[z.key].values)
z['hit']=(z.lo<=E.loc[z.key].values)&(z.hi>=E.loc[z.key].values)
assert np.allclose(z.d,z.distance) and (z.hit==z.overlap).all() and not z[z.hit].peak.any()
def nearest(a):return a[a.d>0].sort_values(['d','zone']).drop_duplicates('key').set_index('key').reindex(g.index)
assert np.allclose(nearest(z[z.peak]).d,g.space)
q=nearest(z);assert np.allclose(q.d,g.all_space)
hits=z[z.hit];h=hits.groupby('key').size().reindex(g.index,fill_value=0)
g['count_hit']=h;g['hit_tf']=hits.groupby('key').tf.agg(lambda x:' '.join(sorted(set(x))))
g['limit_zone']=hits.assign(depth=-hits.d).sort_values('depth').drop_duplicates('key').set_index('key').zone.reindex(g.index).fillna(q.zone)
cost=g.mid*.0003
g['R_check']=((q.d-cost)/(s*(E-g.invalid_ref)+cost)).where(h==0)
assert ((h>0)==g.all_blocked).all() and ((g.R_check>=2)==g.all_2).all()
g['group']=np.select([h>0,g.all_2],['inside','pass'],default='short_room')
g['utc']=pd.to_datetime(g.D,unit='ms')
g['wider_R']=g.main_gain/(g.main_loss+g.spread)
print(g.groupby('group')[['risk','space','main_ratio','spread']].median(),pd.crosstab(g.anchor,g.group),g.background.value_counts())
print(pd.crosstab(g.year,g.group),h.value_counts(),hits.groupby('tf').key.nunique())
for k in tf:
 a=z[z.peak|(z.tf!=k)]
 print(k,((~g.index.isin(a[a.hit].key))&((nearest(a).d-cost)/g.main_loss>=2)).sum())
print('wide',sum(g.wider_R>=2),sum((g.wider_R>=2)&g.all_2),g.id.nunique())
print(g[h==0][['C','side','entry_ref','invalid_ref','target_ref','label','R_check','main_ratio','wider_R']].round(3).to_string())
save(g.reset_index(),'audit');save(z,'zones_detail')
guard()
