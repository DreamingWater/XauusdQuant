from blind import *
a=pd.read_csv(O/'audit.csv')
a['edge_stop']=a.side*np.minimum(a.side*a.invalid_ref,a.side*a.edge-.1*a.width-a.spread/2)
a['edge_R']=a.main_gain/(a.side*(a.entry_ref-a.edge_stop)+a.main_cost)
a['edge_all_R']=a.edge_R*a.all_space.sub(a.main_cost)/a.main_gain
a.loc[a.all_blocked,'edge_all_R']=np.nan
for n in [1,2]:
 t=z[z.peak|(z.pivots>=n)]
 a[f'p{n}_R']=((a.key.map(t[t.distance>0].groupby('key').distance.min())-a.main_cost)/a.main_loss).where(~a.key.isin(t[t.overlap].key))
print(a.groupby('anchor').edge_R.apply(lambda x:sum(x>=2)))
print(a[a.C.isin([1,12,29,103])][['C','width','edge_stop','edge_R','edge_all_R','all_space','p1_R','p2_R']])
b=pd.read_csv(O/'zone_key.csv').drop_duplicates(['key','zone'])
print(b[b.overlap].grade.value_counts())
print(a[a.all_2].spread)
for row in a.itertuples():
 assert row.extreme_ms<=row.D and row.quote_ms<=row.D and row.D<=row.decision_ms
 for k in tf:
  T=data[k][0];assert T[T.searchsorted(row.D,'right')-1]==getattr(row,k+'_ms')
assert a.key.nunique()==92 and np.allclose(a.main_ratio,a.main_gain/a.main_loss)
a.to_csv(O/'review.csv',index=False,encoding='utf-8-sig')
guard()
