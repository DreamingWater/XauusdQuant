import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))



s=read('summary');a=read('nav');p=read('paired');q=read('paths')
names=dict(near='接近',touch='首次触及',wait5='等5分钟',wait15='等15分钟',reject='首次弹离',false='假突破收回',retest='回测再弹离',all='全部',drive='主动延续',fade='衰竭回落',rest='其余')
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
label(55,52,'V3 关键位   /   30 分钟做空账户',38)
label(55,105,'2016–2025   ·   固定 1 盎司   ·   初始 10 万美元   ·   主测平仓净值   ·   纵轴独立')
for i,(group,stages) in enumerate([('all',['near','touch','wait5','wait15']),('all',['reject','false','retest']),('wait15',['drive','fade','rest'])]):
 g=a[(a.side==-1)&(a.delay==1000)]
 g=g[(g.stage==group)&g.group.isin(stages)] if i==2 else g[(g.group==group)&g.stage.isin(stages)]
 y=165+i*490
 label(55,y,['入场时点','价格确认','等15分钟后分组'][i],24)
 lo=min(1e5,g.nav.min())-1;hi=max(1e5,g.nav.max())+1
 X=lambda t:165+1360*(t-1451606400000)/315619200000
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.1f}',19,an='rm')
 for j in range(10):label(165+j*136,y+421,2016+j,19)
 for j,k in enumerate(stages):
  col=['#195db1','#bd5031','#008276','#995094'][j];label(360+j*280,y,names[k],23,col)
  pts=[(165,Y(1e5))]
  for r in g[g['group' if i==2 else 'stage']==k].itertuples():pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(r.nav))])
  d.line(pts+[(1525,pts[-1][1])],fill=col,width=3)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})





new(1440)
label(50,48,'M5 行情  /  阻力位后的不同下跌路径',32)
label(50,104,'左盈右亏。紫线为阻力，灰线首次触及，蓝线卖出，橙线买回。各取按时间排序的中间样本。',21)
g=a[(a.side==-1)&(a.delay==1000)]
base=q.query("stage=='touch' and delay==1000").set_index('uid')
for i,(stage,key,title) in enumerate([('wait15','drive','主动延续'),('wait15','fade','上涨衰竭'),('false','all','假突破收回')]):
 for col in [0,1]:
  f=g[(g.stage==stage)&(g.group==key)&(g.net.gt(0)==(col==0))].sort_values('entry')
  if not len(f):continue
  b=f.iloc[len(f)//2];x=40+col*775;y=175+i*410
  label(x,y,f'{pd.to_datetime(b.entry,unit="ms"):%Y-%m-%d %H:%M} UTC   '+title+f'   {b.net:+.2f} 美元',23)
  label(x,y+40,f'编号 {b.uid}    前段顺向 {b.lead:+.2f} ATR    末5分钟 {b.recent:+.2f} ATR',19)
  start=b.entry-4200000;span=7200000
  z=m.loc[pd.to_datetime(start,unit='ms',utc=True):pd.to_datetime(start+span,unit='ms',utc=True)]
  low=min(z.low.min(),b.level);hi=max(z.high.max(),b.level)
  X=lambda t:x+10+695*(t-start)/span
  Y=lambda val:y+80+235*(hi-val)/(hi-low)
  d.line((x,Y(b.level),x+715,Y(b.level)),fill='#9259a1',width=2)
  for t,c in [(base.loc[b.uid,'D'],'#8997a1'),(b.entry,'#136acb'),(b.exit,'#df790f')]:d.line((X(t),y+65,X(t),y+325),fill=c,width=2)
  for t,w in z.iterrows():
   j=X(t.value/1e6-150000);c='#008677' if w.close>=w.open else '#bf4a32'
   d.line((j,Y(w.high),j,Y(w.low)),fill=c,width=2)
   d.rectangle((j-5,Y(max(w.open,w.close)),j+5,Y(min(w.open,w.close))+1),fill=c)
  label(x,y+352,f'卖出 {b.price:.3f}    买回 {b.close:.3f}    有利 {b.mfe:.2f}    不利 {b.mae:.2f}',19)
cases=save('cases')
def tab(z,cols,title):
 f=z[cols.split()].copy()
 for k in ['group','stage']:
  if k in f:f[k]=f[k].map(names)
 f.columns=title.split()
 return '<section>'+f.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}',na_rep='—')+'</section>'
short=s.query('side==-1 and delay==1000')
cols='stage n paid net avg win dd positive lo hi'
hdr='阶段 笔数 仅点差 主测 单笔 胜率% 回撤 盈利年 下界 上界'
body="""<!doctype html><meta charset=utf-8><title>V7.7M 入场时机审计</title><style>body{margin:auto;max-width:1180px;padding:30px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:40px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>V7.7M　价格从阻力位回落时，何时做空？</h1>
<p>2016–2025　/　XAUUSD　/　美元，UTC　/　持有 30 分钟</p>__RESULT__
<h2>一　扩大样本后的独立做空</h2><p>每组独立开仓。仅点差列保留历史双边报价和主测延迟。区间为每笔净损益按活跃自然周重抽 2,000 次的 95% 分位区间，未做多重检验校正。不同阶段机会数量不同，不能仅按累计金额选择。</p>"""+tab(short.query("group=='all'"),cols,hdr)+eq
body+='<h2>二　同一个阻力位，改到其他时点会怎样</h2><p>按快照侧编号配对，保留所有匹配机会，允许重叠。差额为阶段减首次触及，正数说明相对改善。已走距离为从首次触及到该时点的顺向中价位移，等待为分钟中位数。接近组只在此配对表要求未来确实触及，不能据此提前选单。延后开仓也延后退出，差额含持仓区间变化。</p>'+tab(p[p.scope=='short'],'stage n base avg delta lo hi moved wait','阶段 配对 触及均值 阶段均值 差额 下界 上界 已走距离 等待')
body+='<h2>三　主动下跌与上涨衰竭</h2><p>前段指决策前 30 到 5 分钟，后段为末 5 分钟。主动延续要求前段跌至少 0.30 ATR，后段再跌至少 0.10 ATR。衰竭回落要求前段涨至少 0.30 ATR，后段跌至少 0.10 ATR，且已从最近 15 分钟高点回落至少 0.30 ATR。仅用中价路径代理价格行为，不能确认主动卖盘或真实供需。</p>'
body+=tab(short.query("group!='all'"),'stage group n gross paid net avg early middle late drop3','阶段 形态 笔数 中价 仅点差 主测 单笔 2016–20 2021–23 2024–25 去三日')
body+='<h3>盈利与非盈利样本的入场前差异</h3><p>按候选而非账户统计，1 为盈利，0 为非盈利。前三个运动指标下跌为正，均取 ATR 倍数的中位数。回落与反抽是当前价格相对过去 15 分钟高低点的距离。末两列是入场后最大有利与不利运动，仅作诊断，不参与筛选。</p>'+tab(read('structure'),'stage win n lead pre recent recovery give mfe mae','阶段 盈利 数量 前段 前15分 末5分 回落 反抽 未来有利 未来不利')+cases
body+='<h2>四　冻结 107 笔的反事实复核</h2><p>原 L 轮独立空单采用触及后 15 分钟才可知的风险与成本条件。以下仅复盘这批旧交易，以首次触及为对照，不作为更早时刻的可执行账户。其他阶段未触发的记录不计入该行。原始交易保持原口径，未增加本轮的前 30 分钟报价质量筛选。</p>'+tab(p[p.scope=='old'],'stage n base avg delta net lo hi','阶段 数量 触及均值 阶段均值 差额 合计 差额下界 差额上界')
body+='<h2>五　支撑位做多镜像与压力测试</h2>'+tab(s.query("side==1 and delay==1000 and group=='all'"),cols,hdr)
body+='<p>压力测试采用 3 秒延迟和额外双边合计 5 基点。单独列出做空阶段，全部方向和分组结果保存在 summary.csv。</p>'+tab(s.query('side==-1 and delay==3000'),'stage group n net avg dd worst' if 'worst' in s else 'stage group n net avg dd','阶段 形态 笔数 净额 单笔 回撤')
body+='''<h2>六　可复核规则与限制</h2>
<p>沿用 11,782 个 V3Fusion 快照方向候选，快照为 UTC 08、12、15 点。支撑做多、阻力做空。距离 z 为中价减关键位后乘交易方向，除以快照的旧 ATR。本轮沿用 V3 的尺度以保持触位一致。快照一秒后起观察一小时。接近为首次 z≤0.45，触及为首次 z≤0.20。两者可同时发生。首次弹离为触位后 z≥0.30；假突破为先到 z≤−0.15 再回到 z≥0.05；回测再弹离为先回到 0.30，再到 0.10 以下或相等，最后回到 0.25 以上或相等。三个确认均须在触位后 30 分钟内完成。等待组固定在首次触位后 5 或 15 分钟决策。</p>
<p>前 30 分钟报价间隔超过 120 秒、末次报价滞后超过 5 秒的记录不用于扩大样本的入场。每种策略起始 10 万美元，每次 1 盎司，已有持仓则跳过，不加仓、不复利。主测按决策后 1 秒和决策后 30 分钟加 1 秒之后的首条实际报价开平仓，额外按决策中价收双边合计 3 基点。做空卖 Bid 买 Ask，做多相反。费用为模拟假设，未取得实盘费率。无中途止损。回撤以平仓净值计算，不含持仓内浮亏。图为 M5 双侧 OHLC 平均，事件按 Tick 判断。</p>
<p>以 2016–2020、2021–2023、2024–2025 三段主测都盈利，去掉收益最高三日仍正、压力总额正且周区间下界正作为初筛条件。没有独立盲测。逐月核对历史哈希、时间顺序和买卖关系，2021 年 3 月沿用 9 条已有修复。扩大样本来自解除旧联合过滤和扩展触位阶段，并未扩展到全天其他快照。</p>'''
(O/'draft.html').write_text(body,encoding='utf8')
z=read('delayed')
new(710)
label(48,55,'等待两个条件同时满足  /  30 分钟独立做空',35)
lines=[]
for delay,col,title in [(1000,'#167769','主测'),(3000,'#bf562e','压力')]:
 g=z[z.delay==delay].sort_values('D')
 v=g.net.cumsum()
 lines.append((g.exit,v,col,title))
X=lambda t:160+1370*(t-1609459200000)/157766400000
lo=min(v.min() for _,v,_,_ in lines)-2;hi=max(v.max() for _,v,_,_ in lines)+2
Y=lambda v:170+420*(hi-v)/(hi-lo)
for j in range(6):
 v=lo+j*(hi-lo)/5;d.line((160,Y(v),1530,Y(v)),fill='#d2dfe6');label(145,Y(v),f'{1e5+v:,.1f}',19,an='rm')
for j in range(5):label(160+274*j,640,2021+j,20)
for i,(times,vals,col,title) in enumerate(lines):
 label(150+560*i,114,title+f'   {vals.iloc[-1]:+.2f} 美元',25,col)
 pts=[(160,Y(0))]
 for t,v in zip(times,vals):pts.extend([(X(t),pts[-1][1]),(X(t),Y(v))])
 d.line(pts+[(1530,pts[-1][1])],fill=col,width=4)
extra=save('confirmed')
part="""<h2>追加检验　消除提前使用风险过滤的偏差</h2><p>原 107 笔中有 50 笔在 30 分钟内假突破收回。直接按收回时间做空合计 +6.11，但其中 35 笔当时还不知道 15 分钟过滤结果。重新从 K 轮全部符合低成本及低预测风险的做空候选出发，等触位满 15 分钟与首次假突破收回两者中较晚的时刻入场。先出现收回的 35 笔不要求再次确认。此时使用旧过滤结果，不重新计算成本门槛。该追加分析使用旧样本筛选规则，不是独立验证。</p>"""+extra+tab(z.groupby(['delay','year']).net.agg(['size','sum']).reset_index(),'delay year size sum','延迟毫秒 年份 笔数 净收益')+'<p>主测 50 笔赚 7.37 美元，2025 年贡献 18.65，排除该年亏 11.28。去掉前三笔盈利亏 24.10。压力情景亏 21.74。只可保留为待验证假设。</p>'
body=body.replace('__RESULT__','''<article>七个基础做空阶段全部亏损。假突破收回相对首次触位少亏，但完整样本仍每笔亏 0.969 美元。旧联合过滤叠加假突破在追加检验中小幅盈利，利润集中在 2025 年，未通过稳健性检验。</article>
<p>等待 15 分钟后，主动延续 55 笔，平均 −0.866；上涨衰竭 424 笔，平均 −0.973。两种形态没有形成稳定优势。盈利和非盈利组的入场前段顺向位移中位数约 −0.84 与 −0.87 ATR，回落约 0.56 与 0.60 ATR，差异小。不能用事后最大有利运动替代入场判断。</p>
<p>共同触发的 914 次假突破，平均比立即做空改善 0.294 美元，等待中位数 5.87 分钟，且中价平均先向不利方向移动 0.239 美元。这部分改善包含更高的卖出价和不同的退出时点。反之，首次弹离时向下已走 0.384 美元，后续每笔相对少赚 0.368 美元。配对时首次触及组被未来触发条件筛过，不能直接把差额当作可兑现利润。</p>
<p>主测只有首次触及的两种极小做空子组盈利，分别 8 笔和 4 笔，区间均跨零。建议冻结新增的双条件假设，暂停在这批样本上搜索阈值。若将来有未参与选样的数据，先检验该规则能否抵抗成本上升及少数大盈利日剔除。</p>''').replace('<h2>五',part+'<h2>五')
(O/'report.html').write_text(body,encoding='utf8')
