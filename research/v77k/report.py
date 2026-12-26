import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))

s=read('summary');a=read('nav');q=read('matched');c=read('contrasts');f=read('structure')
names=dict(v3='原方向',inverse='反向',buy='恒多',sell='恒空',low='低成本',recent='同期全部',lowR='同期低成本',risk='低风险',joint='低成本且低风险',scored='评分全集',high='高分',cheap='低成本',expensive='其余',all='全部')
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
label(55,52,'黄金方向与过滤条件  /  平仓净值',38)
label(55,105,'每次 1 盎司   ·   10 万美元起步   ·   主测   ·   各图纵轴和日期不同')
for i,(h,tags) in enumerate([(60,['v3','inverse','buy','sell']),(30,['recent','lowR','risk','joint']),(60,['recent','lowR','risk','joint'])]):
 g=a[(a.h==h)&(a.delay==1000)&a.tag.isin(tags)]
 y=165+i*490;year=2021 if i else 2016
 label(55,y,f'{h} 分钟',26)
 lo=min(1e5,g.nav.min())-1;hi=max(1e5,g.nav.max())+1
 origin=pd.Timestamp(str(year)).value/1e6
 X=lambda t:165+1360*(t-origin)/(1767225600000-origin)
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.0f}',19,an='rm')
 for j in range(year,2026):label(X(pd.Timestamp(str(j)).value/1e6),y+421,j,19)
 for j,k in enumerate(tags):
  col=['#195db1','#bd5031','#008276','#995094'][j];label(340+j*295,y,names[k],23,col)
  pts=[(165,Y(1e5))]
  for r in g[g.tag==k].itertuples():pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(r.nav))])
  d.line(pts+[(1525,pts[-1][1])],fill=col,width=3)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})



v=pd.read_csv(P/'v77/out.csv',low_memory=False)
new(1440)
label(50,48,'同一快照的 V3 关键位与随机价位  /  M5',32)
label(50,104,'紫色为 V3，橙色为随机。横线表示价位，竖线表示各自入场。左侧 V3 占优，右侧随机占优。',21)
for i,h in enumerate([15,30,60]):
 for col in [0,1]:
  z0=q[(q.h==h)&(abs(q.difference)>.01)&((q.difference>0)==(col==0))].sort_values('entry')
  r=z0.iloc[len(z0)//2];x=40+col*775;y=175+i*410
  p=v.loc[r.uid];lev=p.price-r.side*r.distanceR*r.scale
  label(x,y,f'{pd.to_datetime(r.entry,unit="ms"):%Y-%m-%d %H:%M} UTC   {h}分钟   '+('多' if r.side==1 else '空'),23)
  label(x,y+39,f'编号 {r.uid}    V3 {r.net:+.2f} 美元    随机 {r.netR:+.2f} 美元',19)
  l=min(r.entry,r.entryR)-2700000;span=max(r.exit,r.exitR)-l+600000
  z=m.loc[pd.to_datetime(l,unit='ms',utc=True):pd.to_datetime(l+span,unit='ms',utc=True)]
  low=min(z.low.min(),p.level,lev);hi=max(z.high.max(),p.level,lev)
  X=lambda t:x+10+695*(t-l)/span
  Y=lambda v:y+80+240*(hi-v)/(hi-low)
  for t,val,k in [(r.entry,p.level,'#7644af'),(r.entryR,lev,'#df790f')]:
   d.line((x,Y(val),x+715,Y(val)),fill=k,width=2)
   d.line((X(t),y+65,X(t),y+330),fill=k,width=2)
  for t,w in z.iterrows():
   j=X(t.value/1e6-150000);k='#008677' if w.close>=w.open else '#bf4a32'
   d.line((j,Y(w.high),j,Y(w.low)),fill=k,width=2)
   d.rectangle((j-5,Y(max(w.open,w.close)),j+5,Y(min(w.open,w.close))+1),fill=k)
cases=save('cases')
def tab(g,cols,title):
 z=g[cols.split()].copy()
 if 'tag' in z:z.tag=z.tag.map(names)
 if 'group' in z:z.group=z.group.replace(dict(universe='全快照',matched='共同触发',direction='全部方向',longSide='支撑做多',shortSide='阻力做空'))
 if 'metric' in z:z.metric=z.metric.replace(dict(gross='中价',net='净额'))
 if 'feature' in z:z.feature=z.feature.replace(dict(score='结构总分',signed='带方向分数',continuation='延续概率',reversal='反转概率'))
 return '<section>'+z.set_axis(title.split(),axis=1).to_html(index=False,border=0,float_format=lambda v:f'{v:,.4f}',na_rep='—')+'</section>'
body="""<!doctype html><meta charset=utf-8><title>V7.7K 信息来源审计</title><style>body{margin:auto;max-width:1180px;padding:30px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:40px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>V7.7K　黄金方向优势与盈利信息来源审计</h1><p>2016–2025　/　UTC　/　固定 1 盎司　/　损益单位为美元</p>__FIND__
<h2>一　同一时刻，反过来做会怎样</h2><p>左侧为支撑多、阻力空，右侧为反向。两边在同一报价上模拟开平仓，价差和附加费用相同。方向差额等于两倍有向中价变动，不能把反向的损失当成原方向利润。下表为全部合格机会，可重叠。差额区间按自然周整周重抽 2,000 次，取 95% 分位数，不校正多重比较。</p>"""
body+=tab(c[~c.group.isin(['matched','universe'])],'h group n left right diff lo hi','分钟 分组 数量 原向均值 反向均值 差额 下界 上界')
body+='<h2>二　同一市场背景，换成随机位置</h2><p>11,782 个历史 V3 快照侧，每个用固定随机种子在原距离所属半个 ATR 档内均匀取 5 个位置，截在 0.3 至 6 ATR，时间和方向保持不变。对全部快照按未触及或报价不合格记零，随机结果取五次均值。共同触发要求决策小时一致，点差相差至多 0.10 美元，相对波动差不超过 10%，每个 V3 对应的合格随机样本先平均再等权。相对波动用同一快照 ATR 除以决策中价，不能控制触位后所有微观差异。近邻价位可能同时成交，这里检验精确选点的增益，不能代表任意市场时刻。</p>'
body+=tab(c[c.group.isin(['matched','universe'])],'h group metric n left right diff lo hi','分钟 分组 口径 数量 V3 随机 差额 下界 上界')+cases+'<p>各取两种结果差额绝对值超过 0.01 美元、按时间排序的中位案例。横轴包括退出后行情，K线为 M5 双侧对应 OHLC 的均值。随机配对属于事后归因，不能当作入场条件。</p>'
body+='<h2>三　低成本环境</h2><p>用决策时可见的点差加双边 3 基点，除以已完成 M15 的 14 根 ATR。比值不超过 0.25 为低成本。实际交易点差为入场和退出两侧半点差之和。以下为逐机会均值，方向正确率指中价运动有利的比例，空间用 ATR 计。</p>'+tab(read('cost').query('year==0'),'h tag n gross spread fee net hit fav bad','分钟 分组 样本 中价 点差 附加费 净额 正向比例 有利 不利')
body+='<h2>四　账户与风险过滤</h2>'+eq+'<p>每组初始 10 万美元。每次 1 盎司，按时间先后接受信号，已有仓位则跳过，不加仓，不设止损，定时退出。回撤仅按已平仓余额计算，不能代替持仓浮亏。同期组为 2021–2025，复用 J 轮极随机树对最大不利运动的逐年样本外预测。每个周期分别取此前验证年份风险预测的下四分位数作为上限。不利列是实际最大不利运动除以 ATR。恒多、恒空与反向未复用原向不利空间。评分组只覆盖 2024、2025。总额受频率影响，需同时看单笔均值。</p>'
for delay,title in [(1000,'主测'),(3000,'压力')]:
 body+='<h3>'+title+'</h3>'+tab(s[s.delay==delay],'h tag n net avg gross cost dd bad positive years lo hi','分钟 规则 笔数 净额 每笔 中价 成本 回撤 不利 盈年 年数 每笔下界 上界')
body+='<h2>五　Transformer 能否增加方向信息</h2><p>复用 I 轮决策前已收盘输入的冻结分数。对同年、同一决策小时和相同方向的候选，按绝对对数相对波动差除以 0.20 加绝对成本占比差除以 0.10 计距离，距离不超过 1，先选最近且不重复。相对波动为快照 ATR 与中价之比。总分为延续与反转概率之和，带方向分数沿用过去一小时位移是否同向加符号。2024 参与过模型验证。秩相关使用当年全部合格评分样本。配对净差为高分减低分，风险差为同一方向的实际不利空间差。随机符号置换 5,000 次的双侧 p 值只作探索，配对不能完全控制星期、波动和时间相关性，不能证明因果或完全独立的模型贡献。</p>'+tab(f,'h year feature n pairs rho diff p bad','分钟 年份 分数 数量 配对 秩相关 净差 p值 风险差')
body+='<h2>六　边界和复现</h2><p>沿用 V3Fusion 原 UTC 08、12、15 点快照，一小时内中价进入距关键位 0.2 ATR 以内或越界，等待 15 分钟，观察区间最大报价间隔不超过 120 秒且末次报价滞后不超过 5 秒。方向与账户组另用 H 轮已完成柱质量检查。主测开平各延迟 1 秒，附加费按决策中价双边共 3 基点。压力组为 3 秒和 5 基点，沿用主测过滤条件。取严格晚于计划时刻加延迟的首条报价。历史点差来自 Tick，手续费及延迟未获真实订单验证。未模拟深度、成交拒绝或保证金强平。</p><p>逐月按清单核对哈希、报价顺序和买卖关系，沿用 2021 年 3 月已有 9 条修复记录。原交易定时损益与 I 轮复核，未训练新模型。不同样本期不能直接比较收益。数据已经历多轮探索，未动用最终测试行情。</p>'
(O/'draft.html').write_text(body,encoding='utf8')
a['usd']=a.bad*a.atr
a['spreadOnly']=a.gross-a.half
z=a[(a.delay==1000)&a.tag.isin(['recent','lowR','risk','joint'])].groupby(['h','tag'])[['usd','bad','gross','half','fee','result']].mean().reset_index()
z.to_csv(O/'risk_units.csv',index=False)
w=a.query("delay==1000 and tag=='joint'")
part='<h2>追加核查　相对风险和美元风险</h2><p>低成本和低风险的定义都有 ATR 分母。观察到归一化风险下降后补查美元值。下表各项均为每盎司均值。联合组的三个周期美元逆向运动均大于同期全部，成本的绝对金额也更高。因此不能把较低的 ATR 倍数解读为更低的资金风险。</p>'+tab(z,'h tag usd bad gross half fee result','分钟 分组 美元不利 ATR不利 中价 点差 费用 净额')
for key,title in [('year','年份'),('side','方向（1多）')]:
 v=w.groupby(['h',key]).agg(n=('uid','size'),gross=('gross','sum'),spr=('spreadOnly','sum'),net=('result','sum')).reset_index()
 part+=tab(v,'h '+key+' n gross spr net','分钟 '+title+' 笔数 中价合计 仅点差合计 主测合计')
body=body.replace('__FIND__','''<article><b>没有定位到稳定覆盖成本的方向优势。</b> 66 个独立账户配置全期均亏。原方向对反向、V3 对邻近随机位置，各周期的净差区间都跨零。结合低相对成本和低预测风险的 30、60 分钟组出现中价收益，但不足以支付主测费用，且对年份敏感。</article>
<p>30 分钟联合组 210 次，中价平均 +0.923，点差 0.425，附加费 0.741，最终 −0.243 美元。60 分钟组 201 次，平均 −0.253。两组只有 2021、2025 年净盈利。60 分钟组去掉 2025 年后，仅点差也从约 +97.52 降至 −20.59 美元。30 分钟空单全期仅亏 2.33 美元，这是事后拆分，不能据此选择只做空。</p>
<p>结构总分 2024 年匹配 131 对、2025 年 129 对，30 分钟高分相对低分分别为 −0.553 和 +0.142 美元。反转概率在 2024 年 60 分钟出现负差，2025 年没有稳定复现。现有数据不支持据此做正向或反向交易。</p>
<p><b>研究决策：</b> 暂停用结构分数和精确触价决定方向。保留风险模型作相对空间描述，下一次检验应优先固定美元风险和成本口径，再核对实际经纪商费用。不能用尚未核验的低收费假设宣布盈利。</p>''').replace('<h2>五',part+'<h2>五')
(O/'report.html').write_text(body,encoding='utf8')
