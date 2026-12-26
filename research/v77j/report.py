import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))

s=read('accounts');a=read('nav');q=read('predictions');b=read('comparison')
names=dict(all='全参与',linear='线性',trees='极随机树',both='一致为正',fixed='定时',stop='止盈止损',barrier='触及顺序',direct='首次方向',fav='最大有利',bad='最大不利',win='定时盈利',winB='止盈止损盈利')
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'



new(1640)
label(55,52,'跨年验证   /   预测净收益大于零才参与',38)
label(55,106,'线性为实线，极随机树为折线（见图例）   ·   10 万美元起步   ·   主测   ·   各图纵轴独立'.replace('线性为实线，极随机树为折线（见图例）','每次 1 盎司，平仓后账户净值'))
for i,h in enumerate([15,30,60]):
 for j,k in enumerate(['fixed','stop']):
  z=a[(a.h==h)&(a.delay==1000)&(a.target==k)&(a.model!='all')]
  x=135+780*j;y=170+485*i
  label(x-98,y,f'{h} 分钟 · '+names[k],22)
  lo=min(1e5,z.nav.min())-1;hi=max(1e5,z.nav.max())+1
  X=lambda t:x+625*(t-1577836800000)/189388800000
  Y=lambda v:y+45+330*(hi-v)/(hi-lo)
  for u in range(5):
   v=lo+(hi-lo)*u/4;d.line((x,Y(v),x+625,Y(v)),fill='#d2dfe6');label(x-6,Y(v),f'{v:,.1f}',18,an='rm')
  for u in range(6):label(x+104*u,y+406,2020+u,19)
  for u,model in enumerate(['linear','trees','both']):
   col=['#125eb2','#bd5231','#038475'][u];label(x+155+155*u,y,names[model],22,col)
   g=z[z.model==model]
   if not len(g):continue
   pts=[(x,Y(1e5))]
   for r in g.itertuples():pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(r.nav))])
   d.line(pts+[(x+625,pts[-1][1])],fill=col,width=3)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})


new(1440)
label(50,48,'M5 行情  /  线性模型预测正收益后的路径',32)
label(50,104,'左侧盈利，右侧亏损。紫色 V3 位，蓝色入场，橙色退出。各取按时间排序的中间样本。',21)
for i,h in enumerate([15,30,60]):
 for col in [0,1]:
  z0=q[(q.h==h)&(q.linearfixed>0)&((q.pnl>0)==(col==0))].sort_values('enter')
  if not len(z0):continue
  r=z0.iloc[len(z0)//2];x=40+col*775;y=175+i*410
  label(x,y,f'{pd.to_datetime(r.enter,unit="ms"):%Y-%m-%d %H:%M} UTC   {h}分钟   '+('多' if r.side==1 else '空')+f'   {r.pnl:+.2f} 美元',23)
  label(x,y+39,f'编号 {r.uid}    预测净额 {r.linearfixed*r.atr:+.3f}    最大有利 {r.mfe:.2f}    最大不利 {r.mae:.2f}',19)
  l=r.enter-3600000;span=7800000
  z=m.loc[pd.to_datetime(l,unit='ms',utc=True):pd.to_datetime(l+span,unit='ms',utc=True)]
  low=min(z.low.min(),r.level);hi=max(z.high.max(),r.level)
  X=lambda t:x+10+695*(t-l)/span
  Y=lambda v:y+80+240*(hi-v)/(hi-low)
  d.line((x,Y(r.level),x+715,Y(r.level)),fill='#9259a1',width=2)
  for t,k in [(r.enter,'#136acb'),(r.leave,'#df790f')]:d.line((X(t),y+65,X(t),y+330),fill=k,width=2)
  for t,v in z.iterrows():
   j=X(t.value/1e6-150000);k='#008677' if v.close>=v.open else '#bf4a32'
   d.line((j,Y(v.high),j,Y(v.low)),fill=k,width=2)
   d.rectangle((j-5,Y(max(v.open,v.close)),j+5,Y(min(v.open,v.close))+1),fill=k)
cases=save('cases')

def tab(z,cols,title):
 f=z[cols.split()].copy()
 for k in ['model','target']:
  if k in f:f[k]=f[k].map(names)
 f.columns=title.split()
 return '<section>'+f.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}',na_rep='—')+'</section>'
body="""<!doctype html><meta charset=utf-8><title>V7.7J 价格路径与交易价值</title><style>body{margin:auto;max-width:1180px;padding:30px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:40px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>V7.7J　价格路径与交易价值能否提前预测</h1>
<p>2016–2025　/　XAUUSD　/　2020–2025 逐年向前验证　/　金额美元</p>__FIND__
<h2>一　预测评估</h2>
<p>历史基准取当折训练样本的类别频率或目标平均值。误差改善百分比为 100 ×（1 − 模型损失 ÷ 历史基准损失）。正值才表示优于基准。胜出年统计六个验证年中损失更低的年份。年度均值等权计算，合并指标按全部跨年预测计算，二者可能受年度差异影响。</p>
<p>分类损失为所有类别概率与真实独热标签的平方差之和的均值。准确率包含未触及，方向与止盈止损 AUC 只在至少触及一侧时按条件概率衡量先涨或先止盈的排序，不等于可用未触及信息过滤交易。盈利分类按净收益大于零。</p>"""
body+=tab(b[b.target.isin(['direct','barrier','win','winB'])],'h target model hits gain years rank byyear aux','分钟 目标 模型 AUC样本 改善% 胜出年 合并AUC 年均AUC 准确率')
body+='<p>回归目标均除以决策前 ATR。比较均方误差、Spearman 排名相关和平均绝对误差。最大有利与不利按整个定时路径的可平仓报价相对入场价计算，含点差，未扣附加费，不在止盈止损处截断。定时和止盈止损两种净收益已扣费。</p>'+tab(b[b.target.isin(['fav','bad','fixed','stop'])],'h target model hits gain years rank byyear aux','分钟 目标 模型 样本 改善% 胜出年 合并相关 年均相关 平均绝对误差')
body+='<h2>二　正收益信号是否兑现</h2><p>按预测的每 ATR 收益乘当时 ATR 还原美元。保留所有候选，包含重叠。以下是正预测组，空组没有实际均值。</p>'+tab(read('calibration').query("sign=='positive'"),'h target model n prediction actual','分钟 退出 模型 数量 预测均值 实现均值')
body+='<h2>三　账户复核</h2>'+eq+'<p>各组从 10 万美元出发，1 盎司，不加仓、不复利。上一笔未退出时跳过新决策。每组独立，图中无成交组不画线。图表为平仓净值，回撤不含持仓内浮亏。全参与用相同退出规则，无模型筛选。交易只按净收益回归预测大于零，分类与空间预测只评估，不另调策略。周区间按有成交自然周整周重抽 2,000 次，未校正多重比较，稀疏组不宜外推。</p>'
for delay,label in [(1000,'主测'),(3000,'压力')]:
 body+='<h3>'+label+'</h3>'+tab(s[s.delay==delay],'h target model n net avg dd early late lo hi','分钟 退出 规则 笔数 净额 每笔 回撤额 2020–23 2024–25 每笔下界 上界')
body+='<h2>四　盈利和亏损的实际路径</h2>'+cases+'<p>仅作案例展示。M5 柱为双侧对应 OHLC 的均值，触及顺序由逐 Tick 判断。图包含退出后的走势。入场决策不读取右侧结果。</p>'
body+='<h2>五　验证与复现</h2>'+tab(read('folds').query("h==60"),'year train test','验证年 训练样本 验证样本')
body+="""<ul><li>沿用 V3Fusion 在 UTC 08、12、15 点快照形成的 2,734 个首次触位。触位 15 分钟后决策，保留 V7.7H 的报价连续性及已完成柱检查。2016–2019 为起始训练集，之后逐年扩展。每个验证年仅使用该年元旦前已结束的历史记录。年内同一模型不更新。历史已多轮研究，不能视为全新盲测。</li>
<li>输入仅有支撑阻力方向、周期共振数、UTC 小时与星期、相对 ATR、预估成本与 ATR 比、距关键位的方向距离、近期位移及末根位移、效率、实体比例、回吐、前期来势与收回及强度标记。标准化仅拟合训练数据。逻辑回归 C=0.05，岭回归 α=100，极随机树 48 棵、最大深度 5、最小叶 40、种子 77。未使用 Transformer 或任何未来字段作输入。</li>
<li>首次方向以入场时中价为起点，先涨跌 0.15 ATR，未到为第三类。交易方向固定支撑做多、阻力做空。止盈 +1 ATR、止损 −0.5 ATR，按实际可平仓侧先触发者决定，触发后延迟成交，最迟到期退出。未触及时同样保留，触及止盈不保证扣费盈利。ATR 为快照可用 14 根 M15 的平均真实波幅。</li>
<li>固定 15、30、60 分钟从决策时刻计算。主测双边额外合计 3 基点，延迟 1 秒，压力组 5 基点、3 秒。按决策中价折算费用，买 Ask 卖 Bid，严格晚于请求加延迟的首条报价成交。未验证实际经纪商的佣金、滑点、拒单或深度。压力测试沿用主测预测。报价中断期间不可观察的极值不补造。</li>
<li>120 个月单月读取，哈希、报价顺序、买卖关系及既有 9 条修复报价沿用前轮核验。与 V7.7I 对账定时损益及路径极值。V7.7I 评分只在后两年可用，本轮不以不同年份的绝对盈亏判定架构优劣。</li></ul>"""
(O/'draft.html').write_text(body,encoding='utf8')
body=body.replace('__FIND__',"""<article><b>模型能估计波动空间，但没有找到稳定的方向优势。</b> 每个周期 1,869 个跨年验证候选。极随机树对最大不利空间的均方误差较历史均值减少约 15%，首次方向 AUC 却在 0.494–0.495。全部主测和压力组合均未盈利，零成交不算获利。</article>
<p>15 分钟定时退出时，岭回归预测为正的 33 笔平均预计赚 1.95 美元，实际亏 1.93 美元。三个周期的树模型没有给出正期望，故两模型一致也无成交。收益排序、盈利概率和交易净值是三种不同检验。止盈止损三分类损失下降，可能来自对未触及概率的估计，不能直接解释为能判别先止盈。</p>
<h2>补充对照　价格形态增加了多少信息</h2><p>看完主结果后补做同一极随机树对照，只给相对 ATR、预计成本占 ATR 比、小时和星期。下表为全特征相对此简化模型的均方误差降幅。新增特征包括方向与形态，作用不能进一步归因到单一指标。空间增益不到 1%，六项净收益预测误差反而都变大。目标与特征共用 ATR 分母，部分可预测性可能来自归一化关系。</p>"""+tab(read('control'),'h target gain better','分钟 目标 增量改善% 胜出年')+'<p>建议保留空间预测作风险研究基准。暂停把这些输入交给更复杂的方向模型。后续若有新的信息源，先在相同年份与简化模型配对，核对预测为正的交易能否实际覆盖成本，再决定是否扩展训练。</p>')
(O/'report.html').write_text(body,encoding='utf8')
