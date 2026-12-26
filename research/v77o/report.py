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
names=dict(approach='整点趋近',push='触位追穿',touch='触位反向',recover='刺穿等收回',early='初弹等收回',pierce='刺穿持30分',bounce='初弹持30分',post1='收回持1分',post5='收回持5分',post15='收回持15分',post30='收回持30分',wait='触后15分确认')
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
label(55,52,'V7.7O   /   不同入场时机的账户结果',38)
label(55,105,'2016–2025   ·   固定 1 盎司   ·   初始 10 万美元   ·   主测平仓净值   ·   各面板独立刻度')
for i,stages in enumerate([['approach','push','recover','early'],['touch','pierce','bounce','post30'],['post1','post5','post15','wait']]):
 g=a[(a.delay==1000)&a.tag.isin(stages)]
 y=165+i*490
 label(55,y,['阶段交易','持有30分钟','确认后退出'][i],24)
 lo=min(1e5,g.nav.min())-1;hi=max(1e5,g.nav.max())+1
 X=lambda t:165+1360*(t-1451606400000)/315619200000
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.1f}',19,an='rm')
 for j in range(10):label(165+j*136,y+421,2016+j,19)
 for j,k in enumerate(stages):
  col=['#195db1','#bd5031','#008276','#995094'][j];label(360+j*280,y,names[k],23,col)
  pts=[(165,Y(1e5))]
  for r in g[g.tag==k].itertuples():pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(r.nav))])
  d.line(pts+[(1525,pts[-1][1])],fill=col,width=3)
eq=save('equity')
sys.path.insert(0,str(P/'v77d12'))
from replay import quotes
month='2022-06'
t,bid,ask=quotes(month,list(pd.read_csv(P/'R1_QA/train_2016_2025.csv').itertuples())[77])
p=read('p'+month)
u=read(month).query("delay==1000 and tag=='recover'").merge(p,on=['snap','S','state']).sort_values('snap')
new(1570)
label(50,48,'Tick 中价路径    /    刺穿时反向入场，收回或到期退出',34)
label(50,103,'紫线为关键位，灰线触位，橙线刺穿，绿线收回。圆点为实际模拟进出价。右图放大刺穿后路径。',23)
for row,(state,win) in enumerate([('fake',True),('fake',False),('fail',False)]):
 v=u[(u.state==state)&(u.net.gt(0)==win)]
 h=v.iloc[len(v)//2]
 y=166+row*465
 label(50,y,['及时收回且盈利','及时收回仍亏损','未及时收回'][row]+f'     {pd.to_datetime(h.snap,unit="ms"):%Y-%m-%d %H:%M} UTC    '+('支撑做多' if h.S==1 else '阻力做空')+f'    关键位 {h.level:.3f}    入 {h.price:.3f}    出 {h.close:.3f}    净额 {h.net:+.3f} 美元',23)
 for col,(l,r) in enumerate([(h.snap,max(h.exit,h.E)+1800000),(h.br-5000,h.exit+5000)]):
  x=48+col*776
  j,k=t.searchsorted([l,r])
  vals=(bid[j:k]+ask[j:k])/2000
  low=min(vals.min(),h.price,h.close,h.level)-.03;hi=max(vals.max(),h.price,h.close,h.level)+.03
  X=lambda z:x+96+618*(z-l)/(r-l)
  Y=lambda z:y+60+290*(hi-z)/(hi-low)
  for val in np.linspace(low,hi,5):
   d.line((X(l),Y(val),X(r),Y(val)),fill='#d7e3eb');label(x,Y(val),f'{val:.2f}',17)
  d.line((X(l),Y(h.level),X(r),Y(h.level)),fill='#9b55af',width=2)
  for z,c in [(h.touch,'#8996a5'),(h.br,'#d77712'),(h.back,'#008879')]:
   if l<=z<=r:d.line((X(z),Y(low),X(z),Y(hi)),fill=c,width=3)
  d.line(list(zip(X(t[j:k]),Y(vals))),fill='#214e7a',width=2)
  for z,val,c in [(h.entry,h.price,'#1964db'),(h.exit,h.close,'#be3346')]:
   xx=X(z);yy=Y(val);d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=c)
  for z in np.linspace(l,r,4):label(X(z),y+380,pd.to_datetime(z,unit='ms').strftime('%H:%M:%S'),18,an='mm')
cases=save('cases')
guard()
def tab(t,cols,title):
 v=t[cols.split()].copy().replace({**names,'support':'支撑','resistance':'阻力','fake':'收回','plain':'未刺穿','fail':'未收回','miss':'未触位'})
 v.columns=title.split()
 return v.to_html(index=False,float_format=lambda x:f'{x:.3f}')
paths=read('paths');f=paths[paths.state=='fake']
g=s[s.delay==1000].set_index('tag').loc[list(names)].reset_index()
g['stress']=g.tag.map(s[s.delay==3000].set_index('tag').avg)
q=read('signals').set_index('tag').loc[list(names)].reset_index()
v=read('split')
w=read('annual').query('delay==1000').pivot(index='year',columns='tag',values='sum')[list(names)].rename(columns=names)
html="""<!doctype html><meta charset=utf-8><title>V7.7O 假突破入场研究</title><style>body{max-width:1280px;margin:4% auto;padding:1%;font:17px/1.85 'Microsoft YaHei';color:#18344d}img,table{width:100%}table{font-size:14px;text-align:right;border-collapse:collapse}th,td{padding:5px;border:1px solid #dce6ec}th{background:#124367;color:white}tr:nth-child(even){background:#eef5fa}h2{color:#087669}strong{color:#9e3818}section{overflow:auto}</style>
XAUUSD　 /　 2016–2025　 /　 V7.7O　 /　 历史双边报价回放
<h1>假突破的价格运动，提前入场能捕获多少？</h1>__FINDINGS__
<h2>01　分清价格空间和可交易收益</h2>"""+f"""
从 V7.7N 一小时边界重新扫描 {len(paths):,} 个整点与方向组合，其中 {(paths.touch>0).sum():,} 个触位、{(paths.br>0).sum():,} 个刺穿、{len(f):,} 个在规定时间收回。触位、刺穿和收回时间逐项核对上一轮。下表仅限最终收回者，按各段运动方向计正，单位美元每盎司。前两项重叠，极值至收回也与刺穿至收回重叠，不可相加。收回耗时中位数 {f.seconds.median():.1f} 秒。"""
r=f[['pre','push','recover','trough','post']].describe(percentiles=[.25,.5,.75]).T
r['阶段']=['整点至刺穿','其中触位至刺穿','刺穿至收回','事后最深处至收回','收回后30分钟']
html+=tab(r,'阶段 mean 25% 50% 75%','阶段 均值 下四分位 中位数 上四分位')
html+='<h2>02　提前交易的失败代价</h2>下表以最终结果拆解，保留同时发生的信号，不用于选择订单。晚到比例指成交时退出条件已经发生。胜率和比例按0至1表示。'+tab(v[~v.tag.isin(['post1','post5','post15'])],'tag state n gross paid net win late','方式 最终状态 数量 毛利 点差后 净额 胜率 晚到比例')
html+=cases+'图中各取2022年6月相应结果按时间排序的中间一例。蓝点入场、红点退出。左图时间跨度较长，重合的线在右图放大显示。圆点是历史报价模拟，非实盘记录。'
html+='<h2>03　全部信号与可见空间</h2>每项独立计算。最有利和最不利为成交到退出间，按可平仓侧报价逐笔估值并扣成本的平均极值，不能预先选中。超时指设定延迟后又等待超过5秒。'+tab(q,'tag n late stale gross paid net mfe mae','方案 信号 晚到 超时 毛利 点差后 净额 最有利 最不利')
html+='<h3>收回时成交是否已经太迟</h3>'+tab(read('timing'),'state late n gross avg','刺穿后 成交不早于退出信号 数量 毛利 净额')
html+='<h3>可提前知道的筛选条件</h3>快指首次触位到刺穿不超过60秒。按支撑与阻力分别统计，收回率为事后结果。'+tab(read('filters'),'tag dir fast n p gross net mfe mae','策略 位置 快 数量 收回率 毛利 净额 最有利 最不利')
html+='<h3>同一事件的配对差值</h3>仅取两个触发都出现的交集。甲减乙，95%区间按整点所属连续7日块重抽2000次。提前策略在此已知后来会收回，存在选择偏差，仅用于解释运动阶段。'+tab(read('paired'),'first other n left right diff lo hi','甲 乙 对数 甲净额 乙净额 差值 下界 上界')
html+='<h2>04　账户净值和跨年稳定性</h2>各账户10万美元、固定1盎司、不加仓，持仓期间跳过新信号，同刻先阻力。每笔均值、累计净额及平仓峰谷回撤均按美元计。压力列为压力情景单笔净额。及时列事后排除超时再回放，主结果保留超时。正年指净利为正的年数。'+tab(g,'tag n avg net win dd years stress fresh lo hi','方案 笔数 单笔 累计 胜率% 回撤 正年 压力 及时 单笔下界 单笔上界')+eq+'<section>'+w.to_html(float_format=lambda x:f'{x:.1f}')+'</section>'
html+="""
<h2>05　方法与约束</h2>
<ul><li>按月核对历史报价哈希，沿用九条恢复记录。UTC 01–20整点取已完成且连续的12根合格M5高低点，以买卖高低价均值近似中价边界。整点收盘距边界0.2至6倍M5 ATR14。每个方向半小时内首次进入0.10 ATR即触位，触位后15分钟内向外越过0.15为刺穿，随后回到内侧0.05为收回。初弹为刺穿后、收回之前，从运行中最深处弹回至少0.10且仍在外侧的首个报价。</li>
<li>整点趋近朝边界交易，到触位或30分钟退出。触位追穿沿突破方向到刺穿或触后15分钟退出。其余均逆向，支撑做多、阻力做空。等收回组在收回或触后15分钟退出。触位反向、刺穿持有、初弹持有均固定30分钟。收回后分别持1、5、15、30分钟。触后15分确认要求此前已收回，到触后15分钟才入场，再持30分钟。</li>
<li>固定持有从信号起算。进出均取延迟后严格下一笔，买用卖价、卖用买价。若成交时退出条件已到，立即发退出请求，再计延迟。主测每侧等待1秒，另按信号中价扣往返3基点，压力为3秒及5基点。历史点差直接反映在交易价中。无硬止损。费用和延迟均为假设，未取得对应实盘订单。遇报价中断可能跨休市成交，未模拟隔夜费用、排队和拒单。</li>
<li>只复用V7.7N主检验的一小时位置。本轮主表保留迟到报价，不用未来流动性筛选。单独复现旧版报价质量和等待限制核对基准。真实触发与事后分类分开。全部年份均已参与探索，未做多重检验校正，不代表新样本表现。未训练模型，未读取2026年行情。</li></ul>
数据包中 paths 为所有位置，snap 为UTC毫秒，S=1为支撑，−1为阻力。按月文件为全部订单模拟，side 为实际方向。nav 为不重叠账户流水，年度表和汇总表均含两个延迟口径。
"""
(O/'draft.html').write_text(html,encoding='utf8')
guard()
