from pathlib import Path
import pandas as pd,numpy as np,sys,base64
from PIL import Image,ImageDraw,ImageFont
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'factor_deep3'))
from guard import guard
guard()
names=['支撑位下跌衰竭','阻力位上涨衰竭','突破回踩确认','稳定震荡边界反转']
colors=['#1565af','#bd502f','#008571','#8e53a0']
def read(k):return pd.read_csv(O/(k+'.csv'))
a=read('accounts');s=read('summary');u=read('universe');y=read('annual');p=read('pairs')
q=a.query("sc=='main' and group=='all'")
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'
new(910)
label(55,55,'首次入场  /  独立账户净值（美元）',38)
label(55,112,'每账户 100,000 美元起步    ·    固定半仓    ·    主测成本    ·    阶梯线显示平仓后的账户余额')
lo=np.floor(q.nav.min()/1000)*1000;hi=np.ceil(max(100001,q.nav.max())/1000)*1000
def X(t):return 145+1390*(t-1451606400000)/315619200000
def Y(v):return 222+570*(hi-v)/(hi-lo)
for j in range(7):
 v=lo+j*(hi-lo)/6;h=Y(v)
 d.line((145,h,1535,h),fill='#dbe3ea')
 label(130,h,f'{v:,.0f}',20,an='rm')
for yr in range(2016,2026):
 x=X(pd.Timestamp(str(yr)).value/1e6)
 label(x,835,yr,21,an='mm')
for k,g in q.groupby('kind'):
 label(60+380*k,171,names[k],25,colors[k])
 points=[(145,Y(100000))]
 for r in g.itertuples():points.extend([(X(r.exit),points[-1][1]),(X(r.exit),Y(r.nav))])
 d.line(points+[(1535,points[-1][1])],fill=colors[k],width=4)
equity=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()<=2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
new(1660)
label(45,45,'M5 行情复核  /  每类展示一笔盈利与一笔亏损',34)
label(45,100,'灰线为首次触及，蓝线为实际开仓，橙线为退出，紫色横线为关键位。图中包含平仓后走势。',22)
for k,g in q.groupby('kind'):
 for col,win in enumerate([True,False]):
  x=42+col*775;h=162+370*k
  f=g[g.net.gt(0)==win].sort_values('entry')
  if f.empty:label(x,h,'该组没有对应案例');continue
  r=f.iloc[len(f)//2]
  l=r.touch-3600000
  z=m.loc[pd.to_datetime(l,unit='ms',utc=True):pd.to_datetime(l+9000000,unit='ms',utc=True)]
  bottom=min(z.low.min(),r.level);top=max(z.high.max(),r.level)
  xx=lambda t:x+10+695*(t-l)/9000000
  yy=lambda v:h+70+206*(top-v)/(top-bottom)
  label(x,h,names[k]+'  '+('多' if r.trade==1 else '空')+f'   {r.net:+.2f} 美元',24,colors[k])
  label(x,h+35,f'{pd.to_datetime(r.entry,unit="ms"):%Y-%m-%d %H:%M} UTC    关键位 {r.level:.2f}    编号 {r.uid}',18)
  d.line((x,yy(r.level),x+715,yy(r.level)),fill='#9259a1',width=2)
  for t,c in [(r.touch,'#9098a1'),(r.entry,'#136acb'),(r.exit,'#df790f')]:d.line((xx(t),h+60,xx(t),h+285),fill=c,width=2)
  for t,b in z.iterrows():
   j=xx(t.value/1e6-150000);c='#008677' if b.close>=b.open else '#bf4a32'
   d.line((j,yy(b.high),j,yy(b.low)),fill=c,width=2)
   d.rectangle((j-6,yy(max(b.open,b.close)),j+6,yy(min(b.open,b.close))+1),fill=c)
  label(x,h+310,f'开仓 {r.entryPrice:.3f}    平仓 {r.exitPrice:.3f}    {r.oz:.0f} 盎司    '+('止损' if r.reason==4 else '到期'),19)
cases=save('cases')
def tab(f,cols,title):
 z=f[cols.split()].copy()
 if 'kind' in z:z.kind=z.kind.map(dict(enumerate(names)))
 if 'group' in z:z.group=z.group.replace(dict(all='原规则',multi='多周期',covered='模型覆盖',model='模型过滤',joint='联合'))
 if 'sc' in z:z.sc=z.sc.replace(dict(main='主测',stress='压力',spread='仅点差'))
 z.columns=title.split()
 return '<section>'+z.to_html(index=False,border=0,na_rep='—',float_format=lambda v:f'{v:,.2f}')+'</section>'
main=s.query("sc=='main' and group=='all'")
assert main.n.sum()==len(q)
body="""<!doctype html><meta charset=utf-8><title>黄金首次入场研究</title><style>body{margin:auto;max-width:1160px;padding:32px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:46px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>黄金首次入场研究　V7.7E</h1><p>2016–2025　/　XAUUSD　/　四个独立账户　/　全篇金额为美元</p>__FIND__
<h2>01　净值和持仓风险</h2>"""+equity
body+=tab(main,'kind signals n end net mean win dd floating','类型 信号 成交 期末净值 损益 单笔 胜率% 最大回撤额 最大浮亏')
body+='<p>回撤额用历史峰值到后续低点的最大金额，包含持仓内逐 Tick 波动。最大浮亏包含预留退出费用。四类机会可能重叠，不能直接合计。无交易现金基准为 10 万美元，忽略利息。</p>'
body+=tab(main,'kind weeks lo hi positive years worst best','类型 活跃周数 均值下界 均值上界 盈利年 有交易年 最差单笔 最好单笔')
body+='<p>按入场自然周有放回抽样 2,000 次，展示单笔净损益均值的 95% 区间。不能消除重复使用历史数据、跨周相关和多组筛选的偏差。少量活跃周只作描述。</p><h2>02　价格行为的定义</h2>'
body+=f"""沿用 V7.7C 既有 2,734 个 V3Fusion 首次触及候选。以原项目触及阈值 0.2 倍旧 ATR 定时，冻结快照时的 M5、M15、H1、H4 关键位。触及后观察 15 分钟。用支撑方向为正、阻力方向取反的中价到关键位距离，除以快照已完成 M15 的 14 根平均真实波幅，记作 z。观察末次报价滞后超过 5 秒或中间报价间隔超过 120 秒时不入场，共排除 {len(u.query("sc=='main' and direction==1 and not ok"))} 个候选。 
<ul><li>支撑位下跌衰竭做多，阻力位上涨衰竭做空。最低 z 不高于 0.10，末值至少 0.15，从最低点恢复至少 0.35，最后五分钟净恢复为正。这里用价格收回代理衰竭，无法观测真实委托耗尽。</li>
<li>突破回踩沿突破方向。先到 −0.35 或以下，再回到 −0.10 或以上，末值回到 −0.25 或以下。允许中途多次穿越。</li>
<li>稳定震荡边界向内交易。快照前连续两个小时各自净位移不超过本小时振幅 30%，两小时净位移不超过总振幅 25%，M5 收盘跨中线至少三次。关键位距相应边界不超过箱宽 25%，末值至少 0.10、从低点恢复至少 0.20。触及前可能已离开箱体，未假定箱体始终有效。</li></ul>
复用 D-1 引擎半仓模式，满额按 100 美元除以每盎司止损距离及费用并受 40 万名义限制，半仓向下取整、至少 1 盎司。固定不复利，20 倍模拟杠杆。开仓成交价外 1 ATR 触发止损，决策后 60 分钟退出，不加仓。计划约 50 美元并非最大可能亏损。逐笔买卖报价成交，同账户有仓时跳过后续决策，原始候选全部存档。未模拟深度、拒单和部分成交。
<h2>03　成本与价格优势</h2>"""
body+=tab(s.query("group=='all'"),'kind sc n gross spread fee net mean','类型 情景 成交 中价损益 点差 附加费 净损益 单笔')
body+='<p>中价损益为固定实际模拟成交路径后加回两边半点差及费用。仅点差和主测均延迟 1 秒，主测额外双边共 3 个基点，压力组延迟 3 秒、双边共 5 个基点。数量随情景重新计算。额外费用属于假设，无同期 MT5 实盘成交核验。</p>'
comp=p.groupby('kind').agg(n=('uid','size'),unique=('control','nunique'),sig=('signal','mean'),base=('baseline','mean'),delta=('diff','mean')).reset_index()
body+=tab(comp,'kind n unique sig base delta','类型 匹配数 对照去重数 触发均值 未触发均值 差额')
body+='<p>同年同 UTC 触及小时、同方向、ATR 最接近的未触发关键位作对照，允许复用、包含重叠机会。对照可来自同年晚些时候，只作事后归因，不用于决策。它回答形态是否优于其他触位，不能代表所有普通行情。</p><h2>04　Transformer 与多周期过滤</h2><p>多周期要求四个周期至少三个在旧快照容差内有枢轴。冻结 V5.9 双层四头 Transformer 三种随机种子平均，使用快照时 M5 和 M15 两路分类，未重新训练。模型覆盖组是可比基准。前三类要求两路都未给出相反方向，箱体要求两路均判震荡。联合组再加多周期。模型只在 2024–2025 有快照输出，2024 参与验证。2025 也已反复研究，不作最终盲测。</p>'
body+=tab(s.query("sc=='main'").sort_values(['kind','group']),'kind group signals n mean net dd win','类型 分组 信号 成交 单笔 损益 最大回撤额 胜率%')
body+='<h2>05　分年核查</h2>'
body+=tab(y.query("sc=='main' and group=='all'").pivot(index='year',columns='kind',values='net').reindex(range(2016,2026)).reset_index().rename(columns={i:str(i) for i in range(4)}),'year 0 1 2 3','年份 支撑 阻力 回踩 箱体')
body+='<p>下表单列两年内模型可用及筛选结果，无交易组合省略。</p>'+tab(y.query("sc=='main' and group in ['covered','model','joint']").sort_values(['year','kind']),'year kind group n net','年份 类型 分组 成交 损益')
body+='<h2>06　行情案例</h2>'+cases+'<p>从各类盈利及非盈利成交分别按时间取中间案例，非随机，不用于估计胜率。图示买卖两侧 M5 对应 OHLC 的均值，不能还原柱内逐 Tick 顺序。入场决策只取蓝线之前的报价。</p><h2>07　复核边界</h2><p>120 个月开发集按原清单校验哈希，沿用 2021 年 3 月既有 9 条恢复报价。核对方向、成交时序、双边现金流、账户余额和保证金。复用上游关键位及识别结果，没有独立重建所有上游标签。结论限于这组触位样本、确认时长和退出条件。</p>'
(O/'draft.html').write_text(body,encoding='utf8')
