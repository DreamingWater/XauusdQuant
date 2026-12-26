import os
for var in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[var]='1'
import numpy as np,pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parent
t=np.load(R/'truth.npz');y=t['y'];years=t['year'];dates=pd.to_datetime(t['ts'],utc=True).tz_convert('Asia/Shanghai')
assert dates[0].year==2023 and dates.is_monotonic_increasing
W=t['w'];print(dates[0],dates[-1])
# independent path check
p=np.column_stack([W[:,0,0],W[:,:,3]])
d=p[:,-1]-p[:,0];z=d/np.maximum(1e-9,np.linalg.norm(np.diff(p),axis=1));r=abs(d)/np.maximum(np.ptp(p,axis=1),1e-9)
assert np.array_equal(y,np.select([(z>=1.15)&(r>=.65),(z<=-1.15)&(r>=.65),(abs(z)<=.65)&(r<=.45)], [0,1,2],3))
def metrics(a,b):
 c=np.bincount(a*4+b,minlength=16).reshape(4,4)
 f=2*c.diagonal()/(c.sum(0)+c.sum(1))
 return [np.mean(f[:3]),*f,(a==b).mean(),(b!=3).mean(),((a+b==1)&(a<2)).sum()/(a<2).sum()]
rows=[];detail=[];clusters=[];preds={'time':dates,'proxy':y}
names=['上涨','下跌','震荡','未定']
colors=['#008a78','#cb4357','#3973bb','#8b93a4']
def draw(name,idx,labels,dd):
 im=Image.new('RGB',(1720,1680),'#f1f4f8');g=ImageDraw.Draw(im)
 def txt(x,h,s,n=21,c='#17304b'):
  g.text((x,h),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=c)
 txt(38,20,'XAUUSD    /    '+name+'  自监督聚类     ·     2023–2025',36)
 txt(40,82,'每格为最近 12 根 M5 中间价近似 K 线，纵轴独立缩放。时间为北京时间窗口结束。左侧比例为规则标签分布。',22)
 for l,q in enumerate(['最接近中心','中心附近','随机样本 1','随机样本 2','随机样本 3']):txt(357+l*270,130,q,19)
 for u in range(8):
  a=np.where(labels==u)[0];v=178+u*184
  g.rounded_rectangle((24,v,1696,v+174),13,fill='white')
  txt(40,v+12,'C%d    %d 段'%(u,len(a)),24)
  frac=np.bincount(y[idx[a]],minlength=4)/len(a)
  clusters.append([name,u,len(a),*frac])
  for l,q in enumerate(frac):
   txt(40+124*(l%2),v+59+37*(l//2),names[l]+' %.0f%%'%(100*q),19,colors[l])
  x0=40
  for l,q in enumerate(frac):
   g.rectangle((x0,v+143,x0+245*q,v+150),fill=colors[l]);x0+=245*q
  order=a[dd[a].argsort()]
  for l,b in enumerate([order[0],order[len(a)//10],*np.random.default_rng(57+u).choice(a,3,replace=False)]):
   i=idx[b];w=W[i];xx=345+270*l
   txt(xx,v+139,dates[i].strftime('%Y-%m-%d %H:%M'),17,'#5d6f82')
   q=v+125-106*(w-w.min())/max(np.ptp(w),1e-9)
   for h,(o,hi,lo,c) in enumerate(q):
    cx=xx+h*20;col=colors[int(c>o)]
    g.line((cx,hi,cx,lo),fill=col,width=2)
    g.rectangle((cx-6,min(o,c),cx+6,max(o,c)+1),fill=col)
 im.save(R/(name+'_clusters.png'))
for name in 'ABCDEFGH':
 if not (R/(name+'_emb.npz')).exists():break
 obj=np.load(R/(name+'.npz'));b=obj['pred'];preds[name]=b
 for yr in [2023,2024,2025]:
  m=years==yr;detail.append([name,yr,*metrics(y[m],b[m])])
 em=np.load(R/(name+'_emb.npz'));sc=StandardScaler().fit(em['train'])
 km=KMeans(8,n_init=10,random_state=57).fit(sc.transform(em['train']))
 dist=km.transform(sc.transform(em['test']));lab=dist.argmin(1);idx=np.arange(0,len(y),3)
 draw(name,idx,lab,dist.min(1))
 m=np.diff(t['ts'])==300000000000
 rows.append([name,float(obj['val']),*metrics(y,b),np.mean((b[1:]!=b[:-1])[m]),normalized_mutual_info_score(y[idx],lab)])
cols='macro3 up down range unknown accuracy coverage opposite'.split()
df=pd.DataFrame(rows,columns=['model','val',*cols,'switch','NMI'])
print(df.round(4).to_string(index=False))
df.to_csv(R/'metrics.csv',index=False)
pd.DataFrame(detail,columns=['model','year',*cols]).to_csv(R/'year.csv',index=False)
pd.DataFrame(clusters,columns=['model','cluster','N',*names]).to_csv(R/'clusters.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(preds).to_csv(R/'predictions.csv.gz',index=False)
