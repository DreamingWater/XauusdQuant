from engine import *
from PIL import Image,ImageDraw,ImageFont
guard()
im=Image.new('RGB',(1600,1010),'#f7f9fc')
d=ImageDraw.Draw(im)
def label(x,y,s,size=22,color='#18314b',anchor='lm'):
 d.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=color,anchor=anchor)
colors=['#324760','#087f75','#2d65cc','#c24b32','#9a548b','#bb7b00','#719144']
names=['一次建仓','定时分批','顺势加仓','逆势加仓','动态减仓','分批止盈','半仓不加']
label(60,52,'黄金账户净值与回撤    /    2016–2025',39)
label(60,110,'V7.7D-1 / D-2     ·     2,734 次机会     ·     初始 20 万美元     ·     历史点差 + 双边合计 3 bp     ·     模拟延迟 1 秒',23)
for i,col in enumerate(colors):
 x=60+i*214
 d.line((x,169,x+45,169),fill=col,width=6)
 label(x+54,169,names[i],23,col)
g=pd.read_csv(R/'curve.csv').query("sc=='main'")
times=pd.read_csv(R/'signals.csv').set_index('uid').decision
start=pd.Timestamp('2016-01-01').value/1e6
def xx(t):return 135+1400*(t-start)/315619200000
for y in range(2016,2026):
 x=xx(pd.Timestamp(str(y)).value/1e6)
 d.line((x,230,x,892),fill='#dce5ee')
 label(x,921,str(y),20,anchor='mm')
for j in range(6):
 for h,s in [(240+68*j,str(20-2*j)+' 万'),(657+46*j,str(10*j)+'%')]:
  d.line((135,h,1535,h),fill='#d2dde9')
  label(119,h,s,19,anchor='rm')
label(60,620,'各持仓组内相对历史峰值的最大回撤',22)
for i,col in enumerate(colors):
 q=g[g['mode']==i]
 x=[135]+list(xx(times.loc[q.block]))
 for v in [[240]+list(240+(200000-q.balance)*.0034),[657]+list(657+460*q.dd)]:
  d.line(list(zip(x,v)),fill=col,width=3)
label(60,973,'上图连接每组平仓净值，单位为美元。下图按逐 Tick 估值计算。曲线重叠时可在交互报告中单独查看。',21)
im.save(R/'equity.png')
im.resize((640,404)).save(R/'preview.png')
