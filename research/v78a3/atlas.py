from blind import *
a=pd.read_csv(O/'audit.csv').sort_values('C')
assert (z.last_confirm<=z['asof']).all()
for n in [1,2]:
 t=z[z.peak|(z.pivots>=n)]
 print(n,t[t.overlap].key.nunique(),sum((~a.key.isin(t[t.overlap].key))&((a.key.map(t[t.distance>0].groupby('key').distance.min())-a.main_cost)/a.main_loss>=2)))
print(z[z.overlap].pivots.value_counts(),a.groupby('anchor').wider_R.apply(lambda x:sum(x>=2)))
print(a[a.group=='inside'].iloc[0][['C','key','entry_ref','invalid_ref','target_ref','limit_zone','hit_tf']])
print(a[a.all_2][['C','nearest_tf','edge','utc']])
print('pairs hits',pd.read_csv(O/'zone_key.csv').drop_duplicates(['key','zone']).overlap.sum())
for i,(_,r) in enumerate(a.iterrows()):
 if i%32==0:guard()
 im=Image.new('RGB',(1460,1350),'white')
 u=Z.loc[(r.key,r.limit_zone)];p=Z.loc[(r.key,r.nearest_zone)]
 lab(im,26,32,f'C{r.C:03d}   |   {r.utc} UTC    {r.event}   '+('多' if r.side==1 else '空')+f'    盲评 {r.label}    事件 {r.id}',25)
 lab(im,26,73,f'蓝线  入场 {r.entry_ref:.3f}     紫线  失效参考 {r.invalid_ref:.3f}     峰值近沿 {p.tf}  {p.near:.3f}     原空间比 {r.main_ratio:.2f}     全区域 '+('覆盖入场' if r.all_blocked else f'{r.R_check:.2f}'),20)
 lab(im,26,110,f'黄色标出代表障碍 {u.tf}  {u.lo:.3f} – {u.hi:.3f}  '+('局部峰值' if u.peak else '补位')+f'      覆盖数 {r.count_hit}     每格最近 72 根已收盘线，独立纵轴',18)
 for j,k in enumerate(tf):
  y=160+j*238
  lab(im,13,y+91,k,18)
  candles(im,k,r,(141,y,1296,211),72,u if k==u.tf else None,True,True)
 im.save(O/f'case{r.C:03d}.png')
guard()
