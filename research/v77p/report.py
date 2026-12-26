import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))

s=read('summary');a=read('nav')
names=dict(real='真实支撑',rand='随机位置',ordinary='普通下跌',slower='慢刺穿',valid='报价合格',brake='末段减速',accel='未减速',steep='急跌',soft='非急跌',slide='五分跌深',clean='单向下跌',cheap='低相对点差',combo='三条件',fall='跌幅≥0.25')
for prefix,desc in [('long5','5日'),('long20','20日'),('L','M5'),('B','M15')]:
 for i,k in enumerate('升平降'):names[prefix+str(i)]=desc+k
for yr in ['2024','2025']:
 for k,v in zip(['all','up','pull','turn','down','exhaust'],['可用全集','5日升','长升短跌','长非跌短升','M5跌','长非跌减速']):names[k+yr]=yr+' '+v
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'





new(1670)
label(55,52,'V7.7P   /   快速下跌后的做多账户',38)
label(55,105,'2016–2025   ·   固定 1 盎司   ·   初始 10 万美元   ·   主测平仓净值   ·   各面板独立刻度')
for i,stages in enumerate([['real','rand','ordinary'],['brake','accel','combo'],['real','real','real','real']]):
 g=a[(a.delay==1000)&(a.tag.isin(stages))&(a.n.isin([15,30,60,0]) if i==2 else a.n.eq(30))]
 y=165+i*490
 label(55,y,['位置对照 · 30分','速度筛选 · 30分','真实支撑退出'][i],24)
 lo=min(1e5,g.nav.min())-1;hi=max(1e5,g.nav.max())+1
 X=lambda t:165+1360*(t-1451606400000)/315619200000
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.1f}',19,an='rm')
 for j in range(10):label(165+j*136,y+421,2016+j,19)
 for j,k in enumerate(stages):
  col=['#195db1','#bd5031','#008276','#995094'][j];label(360+j*280,y,(names[k] if i<2 else ['15分钟','30分钟','60分钟','动态'][j]),23,col)
  pts=[(165,Y(1e5))]
  for r in g[(g.tag==k)&(g.n==([15,30,60,0][j] if i==2 else 30))].itertuples():pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(r.nav))])
  d.line(pts+[(1525,pts[-1][1])],fill=col,width=3)
eq=save('equity')
sys.path.insert(0,str(P/'v77d12'))
from replay import quotes
month='2025-06'
t,bid,ask=quotes(month,list(pd.read_csv(P/'R1_QA/train_2016_2025.csv').itertuples())[113])
p=read('events').set_index('id').join(read('scores').set_index('id')[['long5','L']])
u=a.query("delay==1000 and n==30 and tag=='real'").join(p[['level','slow','long5','L','drop5']],on='id')
u=u[pd.to_datetime(u.D,unit='ms').dt.strftime('%Y-%m')==month].sort_values('D')
new(1500)
label(50,48,'真实支撑快速刺穿   /   逐笔中价与买卖报价成交模拟',34)
label(50,103,'紫线为支撑，橙线为刺穿，蓝点买入、红点平仓。左图观察前后行情，右图放大入场前五分钟至入场后一分钟。',22)
def state(k):return '缺测' if pd.isna(k) else '升平降'[int(k)]
for row,(slow,win) in enumerate([(True,True),(True,False),(False,False)]):
 v=u[(u.slow==slow)&(u.net.gt(0)==win)]
 v1=v[v.L.notna()&v.long5.notna()]
 if len(v1):v=v1
 h=v.iloc[len(v)//2]
 y=166+row*442
 label(50,y,('末段减速' if slow else '未减速')+f'   {pd.to_datetime(h.D,unit="ms"):%Y-%m-%d %H:%M:%S} UTC    五日{state(h.long5)} / M5{state(h.L)}    支撑 {h.level:.3f}    五分钟跌幅 {h.drop5:.2f} ATR    净额 {h.net:+.3f} 美元',22)
 for col,(l,r) in enumerate([(h.D-900000,h.exit+60000),(h.D-300000,h.D+60000)]):
  x=48+col*776
  j,k=t.searchsorted([l,r]);vals=(bid[j:k]+ask[j:k])/2000
  low=min(vals.min(),h.price,h.level,h.close if not col else h.price)-.03;hi=max(vals.max(),h.price,h.level,h.close if not col else h.price)+.03
  X=lambda z:x+96+618*(z-l)/(r-l)
  Y=lambda z:y+60+290*(hi-z)/(hi-low)
  for val in np.linspace(low,hi,5):
   d.line((X(l),Y(val),X(r),Y(val)),fill='#d7e3eb');label(x,Y(val),f'{val:.2f}',17)
  d.line((X(l),Y(h.level),X(r),Y(h.level)),fill='#9b55af',width=2)
  d.line((X(h.D),Y(low),X(h.D),Y(hi)),fill='#d77712',width=3)
  d.line(list(zip(X(t[j:k]),Y(vals))),fill='#214e7a',width=2)
  for z,val,c in [(h.entry,h.price,'#1964db'),(h.exit,h.close,'#be3346')]:
   if z<=r:
    xx=X(z);yy=Y(val);d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=c)
  for z in np.linspace(l,r,4):label(X(z),y+380,pd.to_datetime(z,unit='ms').strftime('%H:%M:%S'),18,an='mm')
cases=save('cases')
guard()
def tab(t,cols,title):
 v=t[cols.split()].copy().replace({**names,'same':'同刻随机'})
 if 'n' in v:v['n']=v.n.replace(0,'动态')
 v.columns=title.split()
 return '<section>'+v.to_html(index=False,float_format=lambda x:f'{x:.3f}',na_rep='—')+'</section>'
g=s[s.delay==1000].copy()
g['stress']=s[s.delay==3000].set_index(['tag','n']).avg.reindex(pd.MultiIndex.from_frame(g[['tag','n']])).values
def board(t):
 return tab(t,'tag n size gross paid avg win net dd positive years before stress fresh lo hi','组别 分钟 笔数 毛利 点差后 净额 胜率% 总净利 回撤 正年 年数 至24年 压力 及时 下界 上界')
html="""<!doctype html><meta charset=utf-8><title>V7.7P 支撑与反弹</title><style>body{max-width:1400px;margin:4% auto;padding:1%;font:17px/1.85 'Microsoft YaHei';color:#18344d}img,table{width:100%}table{font-size:14px;text-align:right;border-collapse:collapse;white-space:nowrap}th,td{padding:5px;border:1px solid #dce6ec}th{background:#124367;color:white}tr:nth-child(even){background:#eef5fa}h2{color:#087669}strong{color:#9e3818}section{overflow:auto}</style>
XAUUSD　 /　 2016–2025　 /　 固定规则及冻结模型
<h1>V7.7P　快速下跌后的反弹来自支撑位吗？</h1>__FINDINGS__
<h2>01　同风险单位下的交易结果</h2>每组从10万美元独立起步，固定1盎司，空仓才接收下一信号。所有收益和回撤为美元，回撤按平仓净值。毛利按成交时刻中价，点差后按实际买卖侧，净额再扣额外情景费用。除总净利和回撤外，收益列均为单笔均值。至24年剔除2025年。及时列事后排除额外等待超过5秒再回放。压力为3秒、5基点，主测1秒、3基点。上下界为主测均值按连续7日块重抽2000次的95%区间。"""
html+=board(g[g.tag.isin(['real','ordinary','rand','slower'])].sort_values(['tag','n']))+eq
html+='<h2>02　位置的增量作用</h2>同刻随机要求同整点真实与随机位均快速刺穿，事件时刻可能不同。另两组在同年同UTC小时内跨日匹配，至少相隔24小时，ATR比在1.5倍内，点差差≤0.15美元，前1分钟、5分钟跌幅分别相差不超过0.25、1 ATR。按标准化绝对距离择近且对照不复用。普通组要求双方前1分钟均跌至少0.25 ATR。比较信号而非账户，允许重叠。差额为真实减对照，正年为该差额为正的年份数。'+tab(read('compare'),'control n size real other delta lo hi positive drop1 drop2 spread1 spread2','对照 分钟 对数 真实净额 对照净额 差额 下界 上界 正年 真实跌幅 对照跌幅 真实点差 对照点差')
html+='<h2>03　下跌与衰竭</h2>仅用决策前数据。报价合格要求前5分钟起点报价不旧于10秒、期间无超过60秒的断档。减速指末15秒净跌速低于此前45秒，包含已反弹情形。急跌按1分钟≥0.5 ATR，五分跌深≥1 ATR，单向下跌为1分钟净跌幅占5秒采样绝对路径至少50%，低相对点差≤0.2 ATR。三条件取减速、五分跌深、低相对点差交集。'+board(g[(g.n==30)&g.tag.isin(list(names)[4:14])])+cases+'图例分别取2025年6月减速盈利、减速亏损、未减速亏损中按时间居中的样本，优先选择有模型记录者，不能据图估计概率。'
html+='<h2>04　冻结的长短周期 Transformer</h2>V6.4 mirror 三种子融合的5日和20日分类，按纽约17点已完成时刻向后匹配，最多沿用96小时，限2022–2025。V5.9 三种子对已完成M5、M15窗口推理，要求连续完整历史，局部头实际采用12根M5，背景头32根M15。2024参与模型选择，2025单列。类别取最高分，平代表震荡。联合组长指5日，短指M5。只在共同有预测且报价合格的样本中比较，每行独立回放。模型识别历史形态，未重新训练。'+board(g[(g.n==30)&g.tag.isin(list(names)[14:])])
html+='<h2>05　年度对照与完整性</h2>'+tab(read('annual').query("tag=='real' and n==30 and delay==1000"),'year size sum','年份 笔数 总净利')
html+="""
<ul><li>沿用V7.7N每个UTC 01–20整点过去12根连续M5最低点，起始距离0.2至6倍ATR14。半小时内首次进入0.10 ATR，触位后15分钟内向下穿过0.15 ATR，立即做多。触位至穿越不超过60秒为快，否则为慢。快速穿越不等于此前持续下跌。随机位置在相同整点同一整数ATR距离档抽取。普通下跌在整点后前30分钟每分钟末检查首次1分钟跌≥0.25 ATR，两端均要求5秒内报价，不排除碰巧在支撑附近。</li>
<li>历史报价按月校验，2021年3月沿用已恢复的九条报价。为保证最长窗口，所有策略统一排除月末剩余不足2小时10秒者。入场按延迟后下一卖价买入，退出按下一买价卖出，额外费用以信号中价乘往返基点。固定时限从信号起算。动态退出在买价低于买入价1 ATR时止损，浮盈到1 ATR后从峰值回落0.5 ATR退出，最多60分钟。可能遇休市跳空或延迟，不保证按阈值成交。未获实盘成交日志，不含隔夜费、拒单及冲击成本。</li>
<li>可用全集是当年大小周期都有分数的合格信号。单周期各自使用可用范围，样本年份不同。所有区间未经多重检验校正，配对可能残留市场差异。探索组不作独立样本外盈利证明。数据包内 n=0 表示动态，D为UTC毫秒，delay为毫秒，id连接事件、信号和账户表。未读取2026年行情。</li></ul>
"""
(O/'draft.html').write_text(html,encoding='utf8')
guard()
