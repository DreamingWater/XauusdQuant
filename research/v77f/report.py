from pathlib import Path
import pandas as pd,numpy as np,sys,base64
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
a=read('trades');s=read('summary');y=read('annual');f=read('first')
q=a.query("sc=='main' and rule==1").copy()
q['joint']=(q.wick>=1/3)&(q.z>=.05)&q.valid&(q.space>=3)
colors=['#125981','#af4d28','#107f69','#934d94','#c29114']
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'
new(1270)
label(55,52,'黄金箱体首次入场   /   独立账户净值',38)
label(55,105,'2016–2025    ·    10 万美元本金    ·    每次 1 盎司    ·    中轨止盈    ·    主测成本    ·    两图纵轴不同')
for i,n in enumerate([1,2,4,8,12]):label(140+i*290,163,str(n)+' 小时',25,colors[i])
curves=[]
for panel,g in enumerate([q,q[q.joint]]):
 h=245+520*panel
 label(52,h-23,['全部首次触边','重复影线 + 收回 + 空间充足'][panel],24)
 nav=1e5+g.groupby('hours').net.cumsum()
 lo=min(nav.min(),1e5)-1;hi=max(1e5,nav.max())+1
 def X(t):return 170+1370*(t-1451606400000)/315619200000
 def Y(v):return h+30+365*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5
  d.line((170,Y(v),1540,Y(v)),fill='#dbe3ea')
  label(150,Y(v),f'{v:,.1f}',20,an='rm')
 for yr in range(2016,2026):label(X(pd.Timestamp(str(yr)).value/1e6),h+430,yr,20,an='mm')
 for n,part in g.groupby('hours'):
  pts=[(170,Y(1e5))]
  for r in part.itertuples():
   pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(nav[r.Index]))])
   curves.append([panel,n,r.D,r.exit,r.net,nav[r.Index]])
  d.line(pts+[(1540,pts[-1][1])],fill=colors[[1,2,4,8,12].index(n)],width=3)
pd.DataFrame(curves,columns='joint hours D exit net nav'.split()).to_csv(O/'curves.csv',index=False)
equity=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
new(1690)
label(45,48,'M5 行情复核   /   首次触边后回到箱内',34)
label(45,100,'蓝色为入场，橙色为退出。紫色为事前箱体上下沿，灰色为中轨。每行左盈右亏，按时间取中间样本。',21)
for i,(name,g) in enumerate([('1 小时',q[q.hours==1]),('2 小时',q[q.hours==2]),('4 小时',q[q.hours==4]),('8 小时',q[q.hours==8])]):
 for col,win in enumerate([True,False]):
  x=42+col*775;h=162+375*i
  v=g[(g.ext<0)&(g.z>=.05)&(g.net.gt(0)==win)].sort_values('entry')
  if v.empty:label(x,h,'无对应样本');continue
  r=v.iloc[len(v)//2]
  l=r.D-r.hours*3600000-300000;span=r.D-l+3900000
  z=m.loc[pd.to_datetime(l+1,unit='ms',utc=True):pd.to_datetime(l+span,unit='ms',utc=True)]
  low=min(z.low.min(),r.L,r.close);high=max(z.high.max(),r.H,r.close)
  xx=lambda t:x+10+695*(t-l)/span
  yy=lambda p:h+70+205*(high-p)/(high-low)
  label(x,h,name+'  '+('多' if r.side==1 else '空')+f'   {r.net:+.2f} 美元',24,colors[i])
  label(x,h+35,f'{pd.to_datetime(r.entry,unit="ms"):%Y-%m-%d %H:%M} UTC    箱体 {r.L:.2f} — {r.H:.2f}    空间 {r.space:.1f} 倍',18)
  for p,c in [(r.L,'#9259a1'),(r.H,'#9259a1'),((r.L+r.H)/2,'#b2bac1')]:d.line((x,yy(p),x+715,yy(p)),fill=c,width=2)
  for t,c in [(r.entry,'#136acb'),(r.exit,'#df790f')]:d.line((xx(t),h+60,xx(t),h+285),fill=c,width=2)
  for t,b in z.iterrows():
   j=xx(t.value/1e6-150000);c='#008677' if b.close>=b.open else '#bf4a32'
   d.line((j,yy(b.high),j,yy(b.low)),fill=c,width=1)
   w=max(1,690*90000/span)
   d.rectangle((j-w,yy(max(b.open,b.close)),j+w,yy(min(b.open,b.close))+1),fill=c)
  label(x,h+310,f'开仓 {r.price:.3f}    平仓 {r.close:.3f}    '+['到期','止损','中轨'][int(r.reason)],19)
cases=save('cases')
rules=['限时','中轨','对侧','固定5美元','中轨加失效退出']
groups=dict(base='全部',back='收回',fake='假突破',broken='收在外侧',strong='严格区间',wick='影线收回',space='空间≥3倍',joint='联合',tight='收回且不足1倍',medium='收回且1至3倍',wide='收回且至少3倍')
def tab(t,cols,names):
 t=t[cols.split()].copy()
 if 'rule' in t:t.rule=t.rule.map(dict(enumerate(rules)))
 if 'tag' in t:t.tag=t.tag.map(groups)
 if 'sc' in t:t.sc=t.sc.replace(dict(main='主测',spread='仅点差',stress='压力'))
 t.columns=names.split()
 return '<section>'+t.to_html(index=False,border=0,na_rep='—',float_format=lambda v:f'{v:,.3f}')+'</section>'
def matrix(t,col='avg',idx='tag'):
 z=t.pivot(index=idx,columns='hours',values=col).reindex(columns=[1,2,4,8,12]).reset_index()
 z.columns=[idx,'h1','h2','h4','h8','h12']
 return tab(z,' '.join(z.columns),dict(tag='分组',year='年份',rule='退出')[idx]+' 1小时 2小时 4小时 8小时 12小时')
b=s.query("sc=='main' and rule==1")
main=b[b.tag.isin(['base','joint'])]
body="""<!doctype html><html lang="zh"><meta charset=utf-8><title>黄金箱体专项研究 V7.7F</title><style>body{margin:auto;max-width:1180px;padding:32px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:46px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}summary{cursor:pointer;color:#15579c}</style><body>
<h1>V7.7F　震荡箱体与边界交易</h1><p>XAUUSD　/　2016–2025　/　独立账户　/　金额均为美元</p>__FIND__
<h2>01　观察多久才有用</h2>"""+equity
body+=tab(main,'hours tag n net avg win dd floating positive years','小时 条件 成交 净收益 每笔 胜率% 回撤额 浮亏峰值 盈利年 活跃年')
body+='<p>全部组在符合箱体条件后的首次触边收盘交易。联合组额外要求严格区间、影线收回、空间至少三倍。各窗口和分组独立，曲线是平仓后账户余额，回撤和最大浮亏按持仓中每条报价核算。只比较绝对回撤容易偏向交易少的方案，应同时查看单笔损益。</p>'
body+=tab(main,'hours tag gross spread fees early middle late lo hi','小时 条件 中价损益 点差 费用 2016–20 2021–23 2024–25 下界 上界')
body+='<p>固定成交路径加回点差和费用得到中价损益。上下界为按活跃自然周重抽 1,500 次的每笔收益 95% 分位区间，未校正多重比较。三段均为已研究过的历史，不能充当全新样本。</p><h2>02　区间、假突破与空间</h2><p>主测中轨退出，下表按每笔净收益比较。箱体有效性用边界重复和漂移检验，假突破只指当根 M5 柱刺穿后收回，不要求事后反转成功。空间取决策中价到中线的向内距离，除以当前点差加双边 3 个基点的估计成本。分组有重叠。</p>'+matrix(b)
body+='<details><summary>各组交易次数</summary>'+matrix(b,'n')+'</details><details><summary>各组中轨触发率（%）</summary>'+matrix(b,'target')+'</details>'
body+='<h2>03　同一入场的五种退出</h2>'
for tag in ['base','joint']:
 body+='<h3>'+groups[tag]+' · 每笔净收益</h3>'+matrix(s[(s.sc=='main')&(s.tag==tag)],idx='rule')
body+='<p>限时组仅使用共同止损和到期退出。中轨、对侧和固定 5 美元三组另设目标。失效退出组在中轨规则上增加持仓决策满五分钟以后首次可平仓价越出本侧箱体即退出。固定 5 美元指每盎司从开仓价起的有利位移。所有价格目标按可平仓报价触发，再等待延迟成交。</p>'
body+='<h2>04　相同可估值机会的成本检验</h2><p>以下仅保留三种情景都有成交结果的相同编号，作为配对敏感性检验。主测与仅点差相差附加费，压力组还改变执行时间。此交集事前未知，不能当作实时过滤规则。</p>'+tab(read('common'),'hours tag sc n midAvg avg net','小时 条件 情景 笔数 每笔中价 每笔净额 净收益')
body+='<h2>05　逐年收益与案例</h2>'
for tag in ['base','joint']:
 body+='<h3>'+groups[tag]+' · 中轨退出</h3>'+matrix(y[(y.sc=='main')&(y.rule==1)&(y.tag==tag)],'net','year')
body+=cases+'<p>图为穿越边界后收回组。每个窗口从盈利和非盈利样本各取时间排序中间的一笔。柱体为买卖两侧相应 OHLC 的平均值，柱内穿越顺序以 Tick 成交账为准。图中包含退出后走势，未用于决策。</p>'
body+=f"""<h2>06　复现实验</h2>
<p>羊毛战法说明第 3 节提出用历史上下影线确定边界，低买高卖。这里只检验箱体打法，不包含趋势单、连续补仓或复利。5 美元为待检验的解释，以下阈值由本研究设定。V7.7E 来自三个快照和 V3 关键位，十年 61 笔主测亏 375.16 美元，仓量可变。本轮每五分钟扫描，独立重建箱体，不复用旧模型或 V3 触位，不能通过比较两轮绝对金额判断改进。</p>
<ol><li>仅用项目完整 M5 柱，UTC 00:00 至 20:00 收盘决策，预留日内退出时间。前 12、24、48、96、144 根连续柱构成 1、2、4、8、12 小时区间，当前触边柱不参与画箱。前期最高最低价确定宽度，前期开收净位移不超过宽度 30%，收盘穿中线至少三次，两端各至少一次距边界 15% 宽度以内的同侧影线。严格组要求各两次且漂移不超过 20%，相邻柱也可计数。</li>
<li>当前柱到边界距离不超过宽度 10% 或穿越，只接触一侧，下沿做多、上沿做空。收盘相对边界向内位置限定在 −25% 至不足 50%。收回要求至少回到内部 5%，假突破还要刺穿。影线收回要求收回且同侧影线占该柱振幅至少三分之一。严格度和空间过滤仅用决策时信息。</li>
<li>共 {len(read('signals')):,} 条窗口候选。每窗口首次候选后冷却观察长度加 5 分钟，不因未成交或过滤提前解除。留下 {len(f):,} 个不重叠观察片段，主测可回放 {len(q):,} 个。不同窗口仍可能共享同一行情，长时间横盘也可能跨冷却期再入样。各分组从首次候选筛选，未用第二次触边替代。</li>
<li>每笔 1 盎司，无加仓，固定开仓价外 35% 箱宽止损，故金额风险随宽度变化。决策后 60 分钟到期。D-1 引擎逐 Tick 盯市，20 倍模拟杠杆，初始 10 万。买入 Ask、卖出 Bid，取严格晚于请求加延迟的报价，止损优先。主测延迟 1 秒且每边附加决策中价的 1.5 基点，仅点差组取消附加费，压力延迟 3 秒且每边 2.5 基点。成本均为情景，非本人账户真实费率。</li>
<li>决策前报价超过 5 秒、入场报价超过决策后 15 秒、到期报价缺失或晚于到期 60 秒的样本不估值。最后一项只能事后核查，存在可用性偏差。保留冷却，缺报价不补造价格。未模拟订单深度和部分成交。每月历史文件按清单核验，2021 年 3 月沿用已恢复的 9 条报价。</li></ol>
<h2>07　逐组明细</h2><details><summary>展开全部情景和退出组合</summary>"""+tab(s,'hours sc rule tag n avg net dd floating worst','小时 情景 退出 分组 成交 每笔 净额 回撤 浮亏 最差')+'</details></body></html>'
(O/'draft.html').write_text(body,encoding='utf8')
