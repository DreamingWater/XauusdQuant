from metrics import *
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
@lru_cache(None)
def font(n,b=False):return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',n)
ink='#142941';blue='#2058ac';gray='#52667b';red='#c34232';jade='#00796b'
def txt(x,y,s,n=20,c=ink,b=False):pen.text((x,y),str(s),font=font(n,b),fill=c)
def start(title,sub,h=1260):
 global im,pen
 im=Image.new('RGB',(1600,h),'#edf2f8');pen=ImageDraw.Draw(im)
 txt(34,18,title,35,ink,True);txt(36,71,sub,21,gray)
def chart(x,y,w,lo,hi):
 dx=31
 def py(v):return y+216-(v-lo)*190/max(hi-lo,1e-8)
 for v in np.linspace(lo,hi,4):
  t=py(v);pen.line([x,t,x+370,t],'#dce4ee');txt(x+376,t-11,'%.2f'%v,16,gray)
 for i,(o,h,l,c) in enumerate(w):
  a=x+15+i*dx;color=red if c>=o else jade
  pen.line((a,py(h),a,py(l)),color,2)
  pen.rectangle((a-9,min(py(o),py(c)),a+9,max(py(o),py(c))+1),color)
 for i in [1,4,8,12]:txt(x+dx*(i-1)+7,y+223,i,15,gray)
names=[['折返','混合','单向'],['弱','中','强'],['前段','居中','后段']]
s=np.load(R/'stress.npz');W=s['W'];Y=s['Y'];P={k:s[k] for k in K}
def panel(r,c,i,j,title,scale=None):
 x=26+782*c;y0=115+375*r
 pen.rounded_rectangle([x,y0,x+763,y0+359],16,'white')
 txt(x+18,y0+12,title,22,blue,True);txt(x+508,y0+15,ts[j].strftime('%m-%d %H:%M UTC'),18,gray)
 w=W[i,j,1:];chart(x+18,y0+51,w,*(scale or (w.min(),w.max())))
 for t0,a0 in enumerate(['结构','力度','时点']):txt(x+544+70*t0,y0+56,a0,18,gray)
 for t0,k in enumerate(['规则','A','Aplus','B','C','C4','D']):
  u=Y[i,j] if t0==0 else P[k][i,j];ty=y0+88+33*t0
  txt(x+476,ty,k.replace('Aplus','A+'),18,ink,True)
  for m,label in enumerate(u):txt(x+544+m*70,ty,names[m][label],18,red if label!=Y[i,j,m] else ink,t0==0)
 txt(x+18,y0+313,'开 %.2f    收 %.2f    净变化 %+.2f'%(w[0,0],w[-1,3],w[-1,3]-w[0,0]),18,gray)
start('01    黄金行情识别   /   2025 年真实样本','每幅 12 根 M5，横轴为序号，右侧标红为错判。红涨绿跌，时间为窗口结束时刻。前四幅各季度中间样本，末两幅展示失败。')
for i in range(4):
 a=np.where(ts.quarter==i+1)[0];panel(i//2,i%2,0,a[len(a)//2],f'Q{i+1}    季度样本')
for j,k in enumerate(['C','D']):
 a=np.where(np.any(P[k][0]!=y,1))[0];panel(2,j,0,a[len(a)//2],k+'    错判样本')
im.save(R/'real.png')
start('02    配对实验   /   模型对哪种变化敏感','左为真实行情，右为合成扰动。每行共用纵轴，取对应标签改变的样本中按时间排序的中位例。红色文字为错判。')
for r0,i in enumerate([1,2,3]):
 a=np.where(Y[0,:,r0]!=Y[i,:,r0])[0];j=a[len(a)//2];v=W[[0,i],j,1:];lim=(v.min(),v.max())
 panel(r0,0,0,j,'原始行情',lim);panel(r0,1,i,j,['保持首尾，放大折返','形状不变，振幅翻倍','保持首尾，大波动提前'][r0],lim)
im.save(R/'paired.png')
start('03    识别能力   /   同一批 5,629 个小时窗口','左侧三项为宏 F1，右侧为冻结表征的样本外 R²，标尺不同。A+ 只修改输入，C4 只增加编码层数。',770)
df=pd.read_csv(R/'scores.csv');df=df[df.seed=='avg'].set_index('model')
tf=pd.read_csv(R/'transfer.csv').set_index('model')
for i,n in enumerate(['路径结构','绝对力度','运动时点','回撤比例','最大冲击','换向次数']):txt(190+i*231,140,n,25,ink,True)
for j,k in enumerate(K):
 y0=206+j*87;txt(40,y0+15,k.replace('Aplus','A+'),26,blue,True)
 for i,v0 in enumerate([*df.loc[k,['structure','power','timing']],*tf.loc[k]]):
  x=136+i*231
  pen.rounded_rectangle((x,y0,x+215,y0+70),9,'white')
  txt(x+69,y0+5,'%.3f'%v0,23,ink,True)
  pen.rectangle((x+9,y0+49,x+9+197*max(0,v0),y0+58),blue if i<3 else jade)
im.save(R/'scores.png')
vv=pd.read_csv(R/'visual.csv');wvis=z['visual'][te,1:]
start('04    涨、横、跌   /   与旧视觉标注核对','每行对应一种旧标注，左侧取 C 判断一致的中位例，右侧取分歧例。V5.9 为专门训练的方向模型，其余为冻结编码器线性读出。')
for i in range(3):
 for j in range(2):
  idx=np.where((vv.Lmix==i)&((vv.C!=i)==bool(j)))[0]
  if not len(idx):continue
  q=idx[len(idx)//2];w1=wvis[q];x=26+782*j;yy=115+375*i
  pen.rounded_rectangle([x,yy,x+763,yy+359],16,'white')
  txt(x+18,yy+12,'旧标注 · '+'涨横跌'[i]+'    '+str(vv.time[q])[:16]+' UTC',22,blue,True)
  chart(x+18,yy+51,w1,w1.min(),w1.max())
  for t0,k in enumerate(['Lnew']+K):
   u=int(vv[k][q]);ty=yy+55+38*t0
   txt(x+510,ty,k.replace('Aplus','A+').replace('Lnew','V5.9'),20,ink,True);txt(x+656,ty,'涨横跌'[u],20,red if u!=i else ink,True)
  txt(x+18,yy+311,'C 与旧标签'+('分歧' if j else '一致')+'    该组共 '+str(len(idx))+' 段',18,gray)
im.save(R/'direction.png')
