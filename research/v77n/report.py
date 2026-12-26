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
keys='hour hourPlain hourRand hourBreak hourNow four fourPlain fourRand fourBreak fourNow day dayPlain dayRand dayBreak dayNow box multi short long clean fast held combo cool union'.split()
names=dict(zip(keys,'1小时假突破 普通触位 随机假突破 未收回 收回即入 4小时假突破 4时普通 4时随机 4时未收回 4时即入 日内假突破 日内普通 日内随机 日内未收回 日内即入 震荡箱体 多周期重合 做空 做多 无再破 一分钟内收回 仍在内侧 三项同时满足 冷却两小时 三周期合并'.split()))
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
label(55,52,'V7.7N   /   假突破与对照账户',38)
label(55,105,'2016–2025   ·   固定 1 盎司   ·   初始 10 万美元   ·   主测平仓净值   ·   各面板独立刻度')
for i,stages in enumerate([['hour','hourPlain','hourRand'],['hour','four','day','box'],['hour','hourNow','combo','cool']]):
 g=a[(a.delay==1000)&a.tag.isin(stages)]
 y=165+i*490
 label(55,y,['对照','周期和位置','时机和筛选'][i],24)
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
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})





new(1440)
label(50,48,'M5 行情  /  同类假突破的盈利与亏损样本',32)
label(50,104,'左盈右亏，各取时间排序中间一笔。紫色横线为关键位。竖线依次为刺穿、收回、入场、退出，前两线可能重合。',21)
for i,key in enumerate(['short','long','box']):
 for col in [0,1]:
  f=a[(a.delay==1000)&(a.tag==key)&(a.net.gt(0)==(col==0))].sort_values('entry')
  b=f.iloc[len(f)//2];x=40+col*775;y=175+i*410
  label(x,y,f'{pd.to_datetime(b.entry,unit="ms"):%Y-%m-%d %H:%M} UTC   '+names[key]+f'   {b.net:+.2f} 美元',23)
  label(x,y+40,f'关键位 {b.level:.3f}    刺穿 {b.depth:.2f} ATR    收回用时 {b.duration:.1f} 秒',19)
  start=b.entry-4200000;span=7200000
  z=m.loc[pd.to_datetime(start,unit='ms',utc=True):pd.to_datetime(start+span,unit='ms',utc=True)]
  low=min(z.low.min(),b.level);hi=max(z.high.max(),b.level)
  X=lambda t:x+10+695*(t-start)/span
  Y=lambda val:y+80+235*(hi-val)/(hi-low)
  d.line((x,Y(b.level),x+715,Y(b.level)),fill='#9259a1',width=2)
  for t,c in [(b.breach,'#8997a1'),(b.back,'#c33687'),(b.entry,'#136acb'),(b.exit,'#df790f')]:d.line((X(t),y+65,X(t),y+325),fill=c,width=2)
  for t,w in z.iterrows():
   j=X(t.value/1e6-150000);c='#008677' if w.close>=w.open else '#bf4a32'
   d.line((j,Y(w.high),j,Y(w.low)),fill=c,width=2)
   d.rectangle((j-5,Y(max(w.open,w.close)),j+5,Y(min(w.open,w.close))+1),fill=c)
  label(x,y+352,('多' if b.side==1 else '空')+f'   入场 {b.price:.3f}    退出 {b.close:.3f}    点差与额外成本合计 {b.cost+b.fee:.3f}',19)
cases=save('cases')
def tab(t,cols,title):
 v=t[cols.split()].copy().replace(names);v.columns=title.split()
 return v.to_html(index=False,float_format=lambda x:f'{x:.3f}')
g=s[s.delay==1000].copy()
g['stress']=s[s.delay==3000].set_index('tag').net.reindex(g.tag).values
annual=read('annual').query('delay==1000').pivot(index='year',columns='tag',values='net').rename(columns=names)
p=read('process').replace(dict(fast='60秒内收回',shallow='深度≤0.5',again='二次刺穿',hold='保持内侧≥0.05',acc='触前加速',denser='报价增密',spread='点差未扩大',quick='收回速度≥0.5'))
html="""<!doctype html><meta charset=utf-8><title>V7.7N 假突破验证</title><style>body{max-width:1230px;margin:4% auto;padding:1%;font:17px/1.8 'Microsoft YaHei';color:#18344d}img,table{width:100%}table{font-size:14px;text-align:right;border-collapse:collapse}th,td{padding:5px;border:1px solid #dce6ec}th{background:#124367;color:white}tr:nth-child(even){background:#eef5fa}h2{color:#087669}strong{color:#9e3818}</style>
黄金 XAUUSD　 /　 2016–2025　 /　 固定规则，无新增训练
<h1>V7.7N　假突破能否带来独立的反转收益？</h1>__RESULT__
<h2>01　事件如何形成</h2>
每个 UTC 01–20 整点冻结已完成 M5 的最近 12 根、48 根及当日累计高低点。前两组要求窗口连续，日内组从 02 点开始。使用买卖报价高低均值近似中价高低，ATR 为最近14根 M5 真实振幅均值。起始距离 0.2–6 ATR，随机位在同侧同一整数 ATR 距离档均匀抽取。每个位置扫描随后30分钟的首个触位，进入0.10 ATR 内即计。每小时后半段不另开扫描，非全天穷举。
<p>向外穿过0.15 ATR 后回到内侧0.05 ATR，且全过程在首次触位后15分钟内完成，记为假突破。未达刺穿阈值为普通，刺穿未及时返回为未收回。统一在触位后15分钟向区间内交易，支撑做多、阻力做空。即入组在首次收回时决策，不使用之后信息。均持有30分钟，无止损、无加仓。</p>
主测等待1秒后取下一笔买卖报价，另扣决策中价的3个基点作为往返成本情景。压力为3秒和5个基点。实际手续费、滑点和延迟未知。统一决策要求触前5分钟至决策无超过120秒的报价中断且末报价不旧于5秒，另排除成交等待超过设定延迟5秒以上的记录，后者为事后质量筛查。即入不使用完整15分钟质量条件。未模拟挂单排队或持仓中断风险。
<h2>02　账户对照</h2>每组分别从10万美元开始，固定1盎司，仅空仓时接受信号。美元计价。毛利按成交时刻中价，点差后尚未扣额外费用。回撤仅按平仓计算。候选可重叠，账户笔数不可相加。"""+tab(g,'tag candidates n gross paid net avg win dd positive stress','方案 候选 笔数 毛利 点差后 净利 单笔 胜率% 回撤 正年 压力净利')+eq
v=read('ordinary')
html+='<h2>03　剥离位置与形态</h2>下表为全部合格信号的单笔均值。配对要求真实位和随机位同整点、同方向，且都形成假突破。差值为真实减随机，区间按事件周重抽2000次取95%范围。两侧触位时间可不同，随机位可能靠近真实位，配对条件也会偏向两位都被扫过的路径。'+tab(read('pairs'),'kind n real random left right delta lo hi','级别 对数 全真实 全随机 配对真实 配对随机 差值 下界 上界')
html+=f'<p>普通对照采用同年、同UTC小时、同方向、相同 ln(ATR) 三分之一宽度档、触位点差每0.1美元一档，依时间顺序就近匹配且不复用。共 {len(v)} 对，假突破 {v.F.mean():+.3f}，普通 {v.P.mean():+.3f}，平均差 {v["diff"].mean():+.3f} 美元，{(v.groupby("year")["diff"].mean()>0).sum()} 年差值为正。未匹配样本不进入这项比较，观察性差异不能证明因果。</p>'
html+='<h2>04　刺穿与收回路径</h2>仅一小时真实假突破，按每项是和否拆分，含重叠。深度单位 ATR，秒数从刺穿算至首次收回，两列均为中位数。速度用深度加0.05除以分钟数。加速指最后一分钟向关键位移动超过前四分钟均速。增密比较触位后15分钟与触前5分钟报价频率。点差比较决策与触位。下界和上界为单笔净利的周重抽区间。'+tab(p,'feature on n depth seconds gross paid net win lo hi','条件 满足 样本 深度 秒数 毛利 点差后 净利 胜率% 下界 上界')+cases
html+='<h2>05　跨期稳定性</h2>箱体要求一小时首尾位移不超过振幅30%且收盘跨越中线至少3次。重合要求一小时和四小时同侧边界相差不超过0.25 ATR。三项为一分钟内收回、无再破和决策仍在内侧至少0.05 ATR。冷却从决策起算。合并组同刻按 day、four、hour 排序。'+tab(g,'tag early middle late drop3 lo hi','方案 2016–20 2021–23 2024–25 剔除最佳三日 单笔下界 单笔上界')
html+='<h3>年度净利</h3>'+annual[[names[k] for k in ['hour','hourPlain','hourRand','hourNow','four','day','short','long','combo']]].to_html(float_format=lambda x:f'{x:.2f}')
html+='<p>历史样本已被反复研究，独立指重新扫描，不代表全新样本外或事件统计独立。周重抽未做多重检验校正。数据包中的时间戳为 UTC 毫秒，side 为 +1 多、−1 空，rand 为1代表随机位，fake、plain、failed 分别为假突破、普通、未收回。events 保留统一决策原始候选，nav 为实际模拟流水。未使用2026年行情。</p>'
(O/'draft.html').write_text(html,encoding='utf8')
