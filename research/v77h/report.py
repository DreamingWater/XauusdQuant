import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
s=read('summary');a=read('accounts');q=read('features').set_index('uid');y=read('annual')
names=dict(base='全触位',old61='原61笔',bounce='收回反弹',turn='逆向来势后反弹',burst='逆向来势后强反弹',force='强反弹',multi='强反弹＋多周期',cov='模型可用',old='快照同向',align='入场同向',struct='结构确认',force24='同期强反弹',fusion='强反弹＋同向',joint='三项联合')
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'

new(1250)
label(55,52,'关键位反弹  /  主测净值',38)
label(55,105,'10 万美元本金    ·    每次 1 盎司    ·    平仓后净值    ·    两图时间和纵轴不同')
sets=[]
for tags in [['bounce','turn','burst','multi'],['force24','align','fusion','joint']]:
 sets.append([(names[k],g.exit,g.nav) for k in tags for g in [a[(a.tag==k)&(a.sc=='main')]]])
for i,lines in enumerate(sets):
 h=190+i*520
 label(50,h,['十年价格行为','模型覆盖期'][i],23)
 lo=min(1e5,min(v.min() for _,_,v in lines))-1;hi=max(1e5,max(v.max() for _,_,v in lines))+1
 def X(t):return 170+1370*(t-(1704067200000 if i else 1451606400000))/(63158400000 if i else 315619200000)
 def Y(v):return h+50+355*(hi-v)/(hi-lo)
 for j in range(6):
  val=lo+(hi-lo)*j/5
  d.line((170,Y(val),1540,Y(val)),fill='#dbe3ea')
  label(150,Y(val),f'{val:,.1f}',20,an='rm')
 for yr in range(2024 if i else 2016,2026):label(X(pd.Timestamp(str(yr)).value/1e6),h+440,yr,21,an='mm')
 for j,(name,t,v) in enumerate(lines):
  color=['#087968','#255cb5','#b24c30','#9c6b09'][j]
  label(355+j*305,h,name,23,color)
  pts=[(170,Y(1e5))]
  for x,z in zip(t,v):pts.extend([(X(x),pts[-1][1]),(X(x),Y(z))])
  d.line(pts+[(1540,pts[-1][1])],fill=color,width=4)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})

new(1440)
label(50,48,'相似的强反弹  /  左侧延续，右侧回吐',32)
label(50,104,'灰线首次触位，紫线 V3 关键位，蓝线开仓，橙线退出。后续路径仅用于复核。',21)
g=q.loc[a.query("tag=='burst' and sc=='main'").uid]
pairs=[]
for uid,b in g[g.label=='sustain'].iterrows():
 h=g[(g.year==b.year)&(g.side==b.side)&(g.label=='fail')]
 if len(h):
  dist=(h.move-b.move).abs()+(h.body-b.body).abs()+(h.pull-b.pull).abs()+abs(np.log(h.atr/b.atr))
  pairs.append([dist.min(),uid,dist.idxmin(),b.year])
pairs=pd.DataFrame(pairs,columns='dist left right year'.split()).sort_values('dist').drop_duplicates('year').head(3)
pairs.to_csv(O/'examples.csv',index=False)
for i,row in enumerate(pairs.itertuples()):
 for col,uid in enumerate([row.left,row.right]):
  b=q.loc[uid]
  x=40+col*775;h=175+i*410
  label(x,h,f'{pd.to_datetime(b.entry,unit="ms"):%Y-%m-%d %H:%M} UTC   '+('多' if b.side==1 else '空')+f'    每盎司 {b.net/b.oz:+.2f} 美元',23)
  label(x,h+40,f'编号 {uid}    位移 {b.move:.2f} ATR    实体比 {b.body:.2f}    回吐 {b.pull:.2f} ATR',19)
  l=b.touch-2700000;span=7500000
  z=m.loc[pd.to_datetime(l,unit='ms',utc=True):pd.to_datetime(l+span,unit='ms',utc=True)]
  low=min(z.low.min(),b.level);high=max(z.high.max(),b.level)
  xx=lambda t:x+10+695*(t-l)/span
  yy=lambda v:h+80+235*(high-v)/(high-low)
  d.line((x,yy(b.level),x+715,yy(b.level)),fill='#9259a1',width=2)
  for t,c in [(b.touch,'#8997a1'),(b.entry,'#136acb'),(b.exit,'#df790f')]:d.line((xx(t),h+65,xx(t),h+325),fill=c,width=2)
  for t,k in z.iterrows():
   j=xx(t.value/1e6-150000);c='#008677' if k.close>=k.open else '#bf4a32'
   d.line((j,yy(k.high),j,yy(k.low)),fill=c,width=2)
   d.rectangle((j-5,yy(max(k.open,k.close)),j+5,yy(min(k.open,k.close))+1),fill=c)
  label(x,h+352,f'约30分钟 {b.r30:+.2f} ATR    约60分钟 {b.r60:+.2f} ATR',20)
cases=save('cases')
score=read('auc');score.score=score.score.replace(dict(move='位移',body='实体占比',eff='效率',retain='低回吐',localScore='M5同向',bgScore='M15同向',structureScore='结构分数',combo='三项均值'))
def table(g,col,lab):
 f=g[col.split()].copy()
 if 'tag' in f:f.tag=f.tag.map(names)
 if 'sc' in f:f.sc=f.sc.replace(dict(main='主测',spread='仅点差',stress='压力'))
 f.columns=lab.split()
 return '<section>'+f.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}',na_rep='—')+'</section>'
main=s[s.sc=='main']
body="""<!doctype html><meta charset=utf-8><title>V7.7H 反弹与延续</title><style>body{margin:auto;max-width:1180px;padding:30px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:44px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 9px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>V7.7H　关键位反弹能否延续？</h1><p>2016–2025　·　XAUUSD　·　固定 1 盎司　·　金额为美元</p>
<article>未找到跨期稳定覆盖成本的入场条件。强反弹改善了一部分中价收益，但在逆向来势之后，持续比例从 24.46% 变为 24.14%，回吐比例反而略升。全部条件联合后只有 3 笔，集中于模型验证年 2024。2025 年零信号不能视为验证通过。</article>
<h2>一　反弹和反转的判别</h2>
<p>支撑做多、阻力做空，方向统一向内为正。触位后 15 分钟决策。定义延续为从主测入场成交价起，约 30 分钟后至少顺向 0.25 ATR，约 60 分钟后至少 0.5 ATR。回吐指后者不大于零，其余归中间状态。按决策前最后已完成 M5 收盘向后数 6、12 根，所以实际约 25–30、55–60 分钟。仅观察路径，即便中途止损也继续观察。它衡量一小时内的持续性，不能判定更长期反转。标签不参与入场，缺测只从比例分母排除。</p>"""
body+=table(main,'tag candidates n labels sustain fail win avg net dd floating','方案 候选 成交 标签数 延续% 回吐% 胜率% 每笔 净收益 最大回撤额 最大浮亏')+eq
body+='<h2>二　运动力度与成本</h2><p>逆向来势后强反弹的 261 笔交易中，按相同时刻中价计算赚 42.08，实际点差就要 101.80，另计 142.56 模拟费用，主测亏 202.28。十年只有 2025 年盈利。主测每笔按活跃自然周重抽 2,000 次，95% 分位区间约为 −1.33 到 −0.17。少量交易的区间不稳定，未作多重比较校正。</p>'
body+=table(main,'tag gross spread fee positive years lo hi n25 late','方案 中价损益 点差 附加费 盈利年 活跃年 每笔下界 上界 2025笔数 2025净额')
body+='<h2>三　冻结 Transformer 的增量</h2><p>V5.9 三路各使用种子 58、59、60 的冻结权重平均概率，两层四头编码器。M5 局部看最后 12 根变化、M15 背景看 32 根，结构模型联合两路。按决策时刻截断两路输入，只使用已完成柱。模型训练数据早于 2024 年，2024 年参与选权重，2025 年也已被多轮研究使用。仅在这两年比较，不能当作独立最终测试。</p><p>同期强反弹 74 笔，延续率 27.03%。叠加入场同向后仅 9 笔，4 笔延续，但单笔由亏 0.643 变为亏 1.469。再要求多周期后只剩 3 笔，三种情景都盈利，无法据此确认可靠性。</p><p>以下使用逆向来势后反弹的全部可标注候选，允许重叠。AUC 表示正例得分超过负例的排序能力，0.5 约为随机。结构分数为延续和反转两类概率之和，未区分方向，等权均值加入 M5、M15 同向概率。十年位移识别延续的 AUC 为 0.520。2024、2025 的 M15 分数表现方向相反。结构分数两个年度均高于 0.5，但样本各不足百笔，排序不能证明净盈利。</p>'+table(score,'period score n sustain profit','期间 变量 样本 延续AUC 盈利AUC')
body+='<h2>四　入场相似、后续不同的行情</h2>'+cases+'<p>从逆向来势后强反弹成交中，按同年同方向，比较位移、实体占比、回吐以及 ATR 对数的绝对差之和，每年保留最近的一对，展示距离最小的三个年份。依据结果选图，只说明相似性。图中 M5 为买卖两侧 OHLC 均值，交易成交沿用逐 Tick 报价。</p>'
body+='<h2>五　规则和复核</h2><p>V7.7E 冻结的 2,734 条 V3Fusion 触位，原 UTC 08、12、15 点快照。相比 V7.7G 的稳定箱体边缘 61 笔，本轮扩大至所有原始 V3 触位。原 61 笔三个情景的 183 条成交时间、每盎司损益已逐笔核对。仅比较入场，不增加仓位、不调整退出。各账户初始 10 万美元，已有持仓跳过新决策，曲线为平仓余额，回撤含逐 Tick 峰谷。候选和分组可重复，不能相加。</p><ul><li>全触位要求原观察期报价最大间隔不超过 120 秒、末次报价滞后不超过 5 秒且末三根 M5 可用。收回反弹要求最后收盘回到关键位内至少 0.1 ATR，最后两根完整 M5 净位移为正。逆向来势要求触位前最近完整 30 分钟向外移动至少 0.3 ATR。</li><li>强反弹要求收回、两根合计向内位移至少 0.3 ATR、末根向内、净移动与两段绝对移动比至少 65%、方向实体合计占振幅合计至少 30%、极值回吐不超过 0.25 ATR。多周期要求 M5、M15、H1、H4 中至少三个在原位置附近有枢轴。ATR 沿用快照时已完成 M15 的 14 根真实波幅均值。</li><li>快照同向和入场同向均要求 M5 同向、M15 不反对，时点分别为旧快照和本次决策。结构确认要求局部同向且结构最高类别为延续或反转。联合为强反弹、入场同向及多周期。模型可用与同期强反弹限定在模型期。各项是研究假设，未调参。</li><li>复用 D-1 引擎在 E 轮留存的逐 Tick 成交与风险结果，按原盎司数线性归一，未重读全部原始 Tick。做多 Ask 入 Bid 出，做空相反。入场价外 1 ATR 止损，决策后 60 分钟退出。仅点差和主测延迟 1 秒，主测额外双边合计 3 基点，压力组延迟 3 秒且合计 5 基点，非真实经纪商费用核验。</li></ul>'
body+='<h2>六　成本情景与年度明细</h2>'+table(s,'tag sc n net avg dd worst' if 'worst' in s else 'tag sc n net avg dd','分组 情景 笔数 净额 每笔 最大回撤额')
body+='<details><summary>展开逐年主测</summary>'+table(y[y.sc=='main'],'tag year n net','分组 年份 成交 净额')+'</details><p>建议暂不加仓。保留结构分数作为下一次冻结检验的候选，先要求跨年份方向一致、成本后收益为正，且剔除极少数大盈利后仍可重复。不要用 3 笔交易选出正式策略。</p>'
(O/'report.html').write_text(body,encoding='utf8')
