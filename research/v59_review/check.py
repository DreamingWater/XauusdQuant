import numpy as np,pandas as pd
from pathlib import Path
R=Path('v59_review');g=pd.read_csv('v59/pred.csv');d=np.load('v59/data.npz');T=pd.DatetimeIndex(g.time)
assert (T.asi8==d['T']).all()
for s,o in enumerate(d['orders']):
 c=np.array(list(''.join(Path(f'v59/p{s}.txt').read_text().split()).replace('v','7')),int)[o.argsort()]-1
 assert (c%3==g[f'L{s}']).all() and (c//3==g[f'B{s}']).all()
a,b=d['A'],d['B']
assert np.allclose(a[:,-1,3],b[:,-1,3])
for k,w in [('L',a[:,-12:]),('B',b[:,1:])]:
 diff=w[:,-1,3]-w[:,0,0];g[k+'diff']=diff
 for col in [k+'0',k+'1',k,k+'new']:
  mask=(g[col].isin([0,2]))&(g.year==2025 if col.endswith('new') else True)
  print(col,mask.sum(),((1-g[col][mask])*diff[mask]<0).sum())
q=g[g.year==2025].copy();q['after']=np.load('v59/after.npy')[q.index]-a[q.index,-1,3]
for k in ['L','B']:
 m=q[k]>=0;print(k,sum(q.loc[m,k]==q.loc[m,k+'new']),m.sum())
 t=q[q[k+'new']!=1]; print(k,len(t),sum(t.after*(1-t[k+'new'])>0))
for name,m in [('same',q.Bnew==q.Lnew),('opposite',abs(q.Bnew-q.Lnew)==2),('flat',q.Bnew==1)]:
 t=q[m&(q.Lnew!=1)];print(name,len(t),sum(t.after*(1-t.Lnew)>0))
q['bj']=T[q.index].tz_convert('Asia/Shanghai').strftime('%m-%d %H:%M')
print(q[q.S==3][['bj','Bdiff','Ldiff','after']].round(2))
q.to_csv(R/'audit.csv',index=False)
for k in 'LB':
 print(q[(q[k+'diff']*(1-q[k])<0)&(q[k]!=-1)][['bj',k,k+'diff',k+'new']])
for n,w in [(15,b),(5,a)]:
 x=pd.read_parquet(f'bars_checked/train_2016_2025/M{n}.parquet').set_index('available_utc')
 y=np.stack([(x['bid_'+k]+x['ask_'+k]).values/2 for k in ['open','high','low','close']],axis=1)
 j=x.index.get_indexer(T)[:,None]+np.arange(1-w.shape[1],1)
 assert np.array_equal(y[j],w)
 if n==5:assert np.array_equal(y[x.index.get_indexer(T+pd.Timedelta(minutes=30)),3],np.load('v59/after.npy'))
 print(n,'ok')
from PIL import Image,ImageDraw,ImageFont
im=Image.new('RGB',(1360,1120),'#f0f4f8');p=ImageDraw.Draw(im)
def label(x,y,s,n=18,c='#143249'):
 p.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=c)
label(25,12,'XAUUSD   /   2025     同一价格轴看背景、局部和后续',30)
label(25,61,'北京时间   ·   蓝色为前7小时M15，绿色为末1小时M5，橙色为判断后30分钟M5，仅复核时展示。每行独立价格轴。')
for row,i in enumerate([800,806,928,854,953]):
 r=q.loc[i];h=104+row*201
 p.rounded_rectangle((16,h,1342,h+192),12,fill='white')
 txt=['涨','震','跌','分歧']
 label(30,h+6,f'{r.bj}    背景标签/模型 {txt[r.B]}/{txt[r.Bnew]}    局部标签/模型 {txt[r.L]}/{txt[r.Lnew]}     8h {r.Bdiff:+.2f}     1h {r.Ldiff:+.2f}     后30分 {r.after:+.2f} 美元/盎司',20)
 v=np.r_[b[i,1,0],b[i,1:-4,3],a[i,-12:,3],x.reindex(T[i]+pd.to_timedelta(np.arange(5,31,5),unit='min'))[['bid_close','ask_close']].mean(axis=1).values]
 assert np.isfinite(v).all() and abs(v[-1]-v[40]-r.after)<1e-6
 xx=np.r_[np.arange(0,421,15),np.arange(425,511,5)]*2.36+105
 yy=h+174-(v-v.min())/np.ptp(v)*121
 for j in (28,40):p.line((xx[j],h+42,xx[j],h+181),fill='#a9b9c5',width=2)
 for k,l,col in [(0,28,'#2368a8'),(28,40,'#008576'),(40,46,'#c06716')]:
  p.line(list(zip(xx[k:l+1],yy[k:l+1])),fill=col,width=4)
 label(24,h+42,'%.2f'%v.max(),16);label(24,h+161,'%.2f'%v.min(),16)
im.save(R/'review.png')


