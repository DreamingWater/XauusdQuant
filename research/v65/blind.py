from events import *
from PIL import Image,ImageDraw
e=pd.read_parquet(R/'events.parquet');rng=np.random.default_rng(655)
a=rng.permutation(np.concatenate([rng.choice(g.index,3,False) for _,g in e.groupby('event')]))
x=pd.read_parquet(root/'bars_checked/train_2016_2025/M15.parquet');x=x.set_index('available_utc')
D=np.load(root/'v63/data.npz');dates=pd.to_datetime(D['dates']);cut=(dates+pd.Timedelta(hours=17)).tz_localize('America/New_York').tz_convert('UTC')
im=Image.new('RGB',(1200,864),'white');d=ImageDraw.Draw(im)
for i,k in enumerate(a):
 r=e.loc[k];j=cut.get_loc(r['asof']);h=D['D'][j-19:j+1].reshape(-1,4);h=h[np.isfinite(h[:,0])]
 u=x.loc[:r.time].tail(33);assert u.index[-1]==r.time
 xx=i%4*300;yy=i//4*144;d.rectangle([xx,yy,xx+299,yy+143],outline='#ccddee');d.text((xx+2,yy+2),str(i+1),fill='black')
 for row,p in enumerate((np.r_[h[0,0],h[:,3]],(u.bid_close.values+u.ask_close.values)/2)):
  pos=lambda b:yy+64+69*row-56*(b-p.min())/np.ptp(p)
  d.line([(xx+20+272*z/(len(p)-1),pos(b)) for z,b in enumerate(p)],['#215299','#185e45'][row],1 if not row else 2)
im.save(R/'blind.png')
np.save(R/'blind_ids.npy',e.loc[a].id.values)
