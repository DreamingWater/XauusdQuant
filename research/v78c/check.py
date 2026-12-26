from stats import *
from PIL import Image
for k,b in v.groupby('key'):
 with np.load(O/f'{k}.npz') as data:
  mid=(data['b']+data['h'])*.0005;time=data['t']
 r=a[a.key==k].iloc[0];s=r.side;A=r.M5_atr
 assert r.year<=2025 and time[-1]+r.D<pd.Timestamp('2026-01-01').value//1000000
 for h in b.itertuples():
  I=np.where((time<=60*M)&((mid>=h.lo) if s==1 else (mid<=h.hi)))[0]
  assert h.touch==(h.inside or len(I)>0)
  if not h.touch:continue
  j=0 if h.inside else I[0];end=(0 if h.inside else time[j])+30*M
  d=s*(mid[j:np.searchsorted(time,end,'right')]-h.price)
  q=np.flatnonzero(abs(d)>=.5*A-1e-10)
  assert h.reaction==('pause' if not len(q) else 'push' if d[q[0]]>0 else 'reverse')
  d=s*(mid[j:np.searchsorted(time,end,'right')]-(h.hi if s==1 else h.lo))
  assert h.cross==(d.max()>=.1*A) and h.hold==(d[-1]>=.1*A)
 with Image.open(O/f'K{k}.png') as im:im.verify()
print('pass',len(v),len(w),len(v.key.unique()))
print('miss',sorted(set(a.key)-set(v.key)),sorted(set(a.key)-set(t.key)))
print('unique',w[~w.inside].key.nunique())
print('c',pd.crosstab(f:=w[(~w.inside)&(w.grade=='C')].reaction,w.hold))
print('18',pd.read_csv(O/'expand.csv').query('ratio>=2 and scenario=="base"').groupby('year').pnl.apply(lambda x:(x>0).sum()))
im=Image.open(O/'K9521.png');im.thumbnail((630,300));im.save(O/'preview.png')
guard()
