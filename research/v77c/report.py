from pathlib import Path
import pandas as pd,numpy as np,sys,hashlib
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
assert pd.Timestamp.now(tz='UTC')<pd.Timestamp('2026-12-19 22:00Z')
def read(k):return pd.read_csv(R/(k+'.csv'))
def months(k):return pd.concat([read(f'{k}-{y}-{m:02}') for y in range(2021,2026) for m in range(1,13)])
d=read('audit')
x=months('exit')
p=months('path').set_index(['uid','h'])
c=read('candidate')
pd.testing.assert_frame_equal(c,d[c.columns])
assert hashlib.sha256((R/'candidate.csv').read_bytes()).hexdigest()=='0e4102a45e7c5776e6d94028fff3344568b7d95655b9fb2cf6b00f345620141b'
s=read('exitStats')
t=read('exitYears')
q=read('quality')
fr=read('frequency')
b=d.query('h==60 and side==1')
rules=dict(T15='15 分钟',T30='30 分钟',T60='60 分钟',stop='仅止损',target='仅止盈',pair='标准组合',tight='紧组合',be='保本',trail='跟踪')
def tab(f,cols,labels):
 z=f[cols.split()].copy()
 for k in ['rule','model','group']:
  if k in z:z[k]=z[k].replace({**rules,'all':'全部','lr':'逻辑回归','gb':'LightGBM','lrBuySell':'逻辑回归','gbBuySell':'LightGBM','short':'短周期','long':'长周期','joint':'长短联合','both':'双震荡'})
 if 'side' in z:z.side=z.side.map({1:'多',-1:'空'})
 z.columns=labels.split()
 return '<div class="wrap">'+z.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}',na_rep='—')+'</div>'
def svg(v):
 a=min(0,v.min());b=max(0,v.max());y=lambda n:160-130*(n-a)/max(.01,b-a)
 pts=' '.join(f'{55+i*5.5:.1f},{y(n):.2f}' for i,n in enumerate(v) if np.isfinite(n))
 return f'<svg viewBox="0 0 730 193"><path stroke="#85959d" d="M50 {y(0)} H720"/><polyline points="{pts}" fill="none" stroke="#02786f" stroke-width="2"/><text y="25">{b:.2f}</text><text y="165">{a:.2f}</text><text x="55" y="188">0.5 分</text><text x="654" y="188">60 分</text></svg>'
html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.7C 黄金关键位入场与退出研究</title>
<style>body{font:16px/1.75 system-ui;color:#173043;max-width:1120px;margin:auto;padding:3vw;background:#f5f7f7}h1{font-size:clamp(28px,4vw,44px);line-height:1.3}h2{margin-top:50px;border-top:1px solid #b3c4c9;padding-top:16px}a,b{color:#006f64}header{background:#142f42;color:white;padding:4%;border-radius:14px}header a{color:#87efdc}.wrap{overflow:auto;margin:16px 0}table{width:100%;font:14px/1.6 system-ui;font-variant-numeric:tabular-nums;white-space:nowrap;border-collapse:collapse}th,td{padding:7px 11px;text-align:right}tr:nth-child(even),article{background:white}th{background:#dbe8ea}article{padding:16px;margin-top:18px}svg{max-width:760px;display:block;width:100%;margin:auto}summary{cursor:pointer;color:#006f64}small{color:#526a75}header small{color:#b8d5d9}</style>
<header><small>XAUUSD　 /　 V7.7C　 /　 2016–2025</small><h1>关键位触及后，哪一笔值得参与？</h1>
<p>当前证据不足以启用这套入场规则。主测买点的中价优势只有 0.31 基点，历史点差平均消耗 1.81 基点。再扣 3 基点情景费用，平均每笔为 −4.50 基点。九种退出规则在这批买点上逐年均亏损。</p><a href="market.html">打开 4,746 条逐笔路径与退出对比 →</a></header>
<p>全篇按每笔价格变动的基点统计，1 基点为 0.01%。胜率用小数表示。历史双边报价可复核，费用及延迟是压力情景。没有实盘订单日志证明这些情景就是账户成本。结果不包含杠杆、仓位复利或真实账户回撤。</p>
<h2>01　从行情到可成交信号</h2>
<p>沿用 V7.7 的 V3Fusion 支撑阻力。UTC 08、12、15 时读取已完成的 M5、M15、H1、H4 和已确认枢轴，选相应方向评分最高的关键位，距离须大于 0.3 且不超过 6 倍 M15 ATR(14)。仅保留旧库符合历史质量条件的快照，包括连续 8 小时 M15 和可用的长周期背景。观测日是 V7.6 状态库出现的 UTC 日期，不能代表全部开市日。</p>
<p>快照后 1 秒起的首小时，沿交易方向计算中价与关键位的距离，首次达到 0.2 ATR 或更低时计为触及，含直接穿透。十年 2,734 次，2021–2025 年前推验证 1,582 次。每次分别在触及、等待 60 秒、等待 300 秒决策，三个版本互为对照。等待本身不要求确认成功。默认在决策加 1 秒后首条报价做多买 Ask、卖 Bid，做空反向，按入场中价归一化。60 分钟从决策时刻算起。</p>
<p>旧 M5 收盘法要求整段报价完整且首次进入时位于 ±0.2 ATR 内。其做多 396 笔均值 −5.41，做空 497 笔 −4.74。同一批 396 个买点改用 Tick 触及后 60 秒入场为 −7.15。这个交集依赖事后确认，只作描述。旧法按 5 分钟报价网格取价，与新法的下一条 Tick 有差异。</p>"""
html+=tab(s.query("model=='all' and rule=='T60'"),'side h n days avg median win lo hi winsor worst best','方向 等待秒 笔数 活跃日 均值 中位数 胜率 下界 上界 缩尾均值 最差 最好')
html+='<h2>02　逐年与重叠检查</h2><p>主测等待 60 秒，固定持有 60 分钟。下表保留全部信号。最后一列另算按入场时间顺序只允许一个在途仓位的结果。每个方向和模型独立分析，未限制每天次数。</p>'
html+=tab(fr.query("h==60 and model=='all'"),'year observedDays n buys sells zero multi max daily overlaps net sequentialNet','年份 观测日 笔数 买点 空点 无信号日 多信号日 单日最多 日均 重叠笔数 均值 串行均值')
html+=tab(t.query("h==60 and model=='all' and rule=='T60'"),'year side n avg win','年份 方向 笔数 均值 胜率')
html+='<p>1,176 个观测日有 216 天没有信号，485 天有多笔。跨方向串行检查排除 111 笔后，仍无一年转正。所有信号在明细中保留。逻辑回归选中 100 笔，LightGBM 选中 131 笔，分别有 1,083 和 1,048 个观测日未出手。</p>'
html+='<h2>03　高分买点为何失败</h2><p>按方向和等待时间分别训练。2016–2020 起步，逐年扩展，验证年之前的标签须已结束。共 30 次拟合。只输入快照、触及前 5/30/120/300 秒活动与方向、触及及等待期间可见的点差、路径和位置等信息。训练排除长于 120 秒的报价缺口及超过 5 秒的陈旧报价，预测只用当时可知的陈旧度。目标为固定持有净收益大于零。固定概率门槛 0.55，未利用退出结果调整。</p>'
html+=tab(q.query('year==0 and h==60'),'side model auc brier selected selectedP selectedWin net skippedNet gain loss','方向 模型 AUC Brier 入选数 预测胜率 实际胜率 入选均值 未选均值 平均盈利 平均亏损')
html+='<p>买点排序接近随机。以 LightGBM 为例，97 个高分买点实际胜率 41.2%，平均赢 15.49，平均亏 21.10。按这组盈亏幅度，盈亏平衡需要约 57.7% 胜率。高分并没有提供相应优势。这个平衡点仅解释历史结果。</p><h3>冻结的旧模型，仅比较 2025 年</h3>'
html+=tab(read('legacy25').query('h==60'),'side rule n meanBp median win','方向 过滤条件 笔数 均值 中位数 胜率')
html+='<p>短周期 V5.9 训练至 2023、验证 2024，取局部方向与背景均震荡或局部顺向且背景不逆向。长周期 V6.4 训练至 2020、验证 2021，要求 5 日与 20 日不逆向。按快照向前匹配，303 次触及中 27 次无长周期记录，存在记录最旧达 66 小时。2025 年已在历史研究中反复使用，不能视为全新盲测。</p>'
html+='<h2>04　关键位与价格行为</h2><p>以下均为主测买点。触及前 30 秒的方向位移按 ATR 标准化，快速靠近指不高于 −0.2，缓慢靠近为 −0.2 到 0，其余为正。共振指四周期中距离关键位不超过 0.8 ATR 的已确认枢轴所覆盖的周期数。</p>'
for k,lab in [('speed','靠近速度'),('votes','共振数'),('reclaim','穿透收回'),('retest','回踩')]:
 z=read('check_'+k).query("h==60 and side==1 and group=='all'").copy()
 z[k]=z[k].replace({'fast':'快速','slow':'缓慢','other':'其余'})
 html+=tab(z,k+' n days avg median win',lab+' 笔数 活跃日 均值 中位数 胜率')
html+='<p>穿透收回要求曾跌至 −0.2 ATR 以下（含边界）再收复关键位。回踩要求先反弹至 0.5 ATR 再回到 ±0.2 内。回踩组仅 11 笔，不能据此推出正期望。共振最强的两档样本较多，平均仍亏损。</p>'
z=read('matched').groupby('controlMethod').agg(n=('uid','size'),diff=('diff','mean'),offset=('offset','median')).reset_index()
html+='<h3>同期其他关键位</h3>'+tab(z,'controlMethod n diff offset','参照 双方触及笔数 V3减参照均值 入场时差中位数(分)')
html+='<p>同方向同快照，仅比较双方都触及的立即入场。样本取决于之后是否触及，且入场时间有差异。Random 打乱全期距离，包含跨年信息，只用于描述。相对优势不足以说明能在真实交易中盈利。</p>'
html+='<h2>05　成本与方向压力</h2>'+tab(read('scenario').query("h==60 and group=='all'"),'side delay fillMs mid spreadBp net0 net1 net3 wide reverse3','方向 延迟毫秒 均等待毫秒 中价 点差成本 另扣0 另扣1 另扣3 点差1.5倍另扣3 同刻反向另扣3')
html+='<p>零延迟按决策后下一条报价成交。点差成本包括入场和离场各半个价差。主测买点 1 秒情景的均值从中价 +0.31 降至 −4.50，即使只扣历史点差仍亏损。把交易方向全部调转也没有覆盖成本。双边报价只证明当时价格可见，无法验证订单深度、拒单及真实滑点。</p>'
html+='<h2>06　冻结入场后的退出诊断</h2><p>止损 1 ATR、止盈 1.5 ATR。标准组合同时使用二者，紧组合为 0.5 与 1 ATR。保本与跟踪在浮盈达到 1 ATR 后生效，前者回到入场价触发，后者从峰值回落 0.75 ATR 触发。按可平仓价逐 Tick 触发，加 1 秒取下一报价，最晚走原 60 分钟退出。保本触发仍可能产生费用和滑点损失。</p>'
html+=tab(s.query("h==60 and model=='all'"),'side rule n avg delta win lo hi positiveYears worst dd','方向 退出 笔数 均值 较60分 胜率 下界 上界 盈利年数 最差 累积回撤')
html+='<p>回撤为按入场先后等额累加每笔基点收益的峰谷差，未逐 Tick 盯市。缩尾均值将低于 1% 和高于 99% 分位的收益压到边界。区间按有信号的自然周整组有放回抽样 10,000 次，取 2.5% 和 97.5% 分位，未校正多重比较或跨周相关性。</p><p>162 个组合中仅 3 个均值为正，都来自同一批等待 5 分钟的 16 个逻辑回归空点。最高均值 +1.43，区间 −18.09 至 +26.17，仅一个年度为正。所有组合区间下界均小于零。不能用这些结果倒推入场条件。</p>'
html+='<details><summary>展开全部 162 个组合</summary>'+tab(s,'model side h rule n avg lo hi worst best positiveYears','选择器 方向 等待秒 退出 笔数 均值 下界 上界 最差 最好 盈利年数')+'</details>'
html+='<h3>同一买点究竟改善了多少？</h3><p>每笔与固定 60 分钟退出作差，再按自然周配对抽样。所有替代退出规则的差值区间都跨零。即使去掉最差 5 笔，九种规则的均值仍为负。紧组合将最差 5% 的平均损失从 80.05 降到 21.28 基点，但未带来正期望。跟踪退出胜率升至 54.2%，每赢一笔平均赚 10.55，每亏一笔平均损失 21.96，按此幅度约需 67.5% 胜率才能持平。</p>'
html+=tab(read('paired_verified').query('side==1'),'rule delta loDelta hiDelta gain loss es5 dropWorst5 dropBest5 betterYears','退出 差值 差值下界 差值上界 平均盈利 平均亏损 最差5%均值 去最差5笔 去最好5笔 优于基准年数')
html+='<h2>07　逐年失败案例</h2><p>按每年主测买点中固定 60 分钟净亏损最大者选择。图为决策后每 30 秒的可平仓浮盈（ATR），未扣额外费用。下方列出同一入场不同退出规则的净基点。极端案例用来解释风险，不代表典型表现。</p>'
for r in b.loc[b.groupby('year').result.idxmin()].itertuples():
 z=x[(x.uid==r.uid)&(x.h==60)].set_index('rule')
 when=pd.to_datetime(r.decision,unit='ms',utc=True).strftime('%Y-%m-%d %H:%M:%S')
 html+=f'<article><b>{when} UTC　编号 {r.uid}</b><br>关键位 {r.level:.2f}　买入 {z.loc["T60","entrypx"]:.3f}　ATR {r.atr:.3f}　逻辑回归 {r.lr:.1%}　LightGBM {r.gb:.1%}'+svg(p.loc[(r.uid,60)].to_numpy())+'<p>'+'　'.join(f'{label} {z.loc[key,"net"]:.2f}' for key,label in rules.items())+'</p></article>'
html+='<h2>08　复核与边界</h2><p>十年 120 个月文件逐一核对 SHA-256，沿用 2021 年 3 月的 9 条修复报价。初版触及扫描根据两小时后是否有报价排除了 4 条，补回后立即入场逐一对齐。前推样本中有 10 次第一条观察报价已经触及，未证明从区外穿入。主测多头去掉起始已触及与直接穿透后余 720 笔，平均 −4.21 基点。1 秒延迟下共 24 条决策等待报价超过 5 秒，保留在结果中。复核使用独立的逐 Tick 顺序判断，与向量化实现共享同一行情源。</p>'
v=months('verify')
assert not v.duplicated(['uid','h']).any() and v.checked.eq(9).all() and len(v)==4746 and set(zip(v.uid,v.h))==set(zip(c.uid,c.h))
assert len(x)==42714 and not x.duplicated(['uid','h','rule']).any()
html+='<p>独立复算通过 4,746 条决策及 42,714 条退出记录。历史样本和参数经过多轮研究，存在选择偏差。结论仅适用于这里的报价、三个快照时间及 V3 关键位规则。2026 年行情未用于研究。</p><p><b>决策建议</b>　保留关键位作为观察信息，暂不启用自动入场。现有模型对胜率估计偏高，最优的退出均值也缺少足够的独立样本。继续围绕这批信号调止损无法证明入场有效。</p><p><a href="viewer.html">轻量版路径</a>　<a href="market.html">M5 与 M15 行情回放</a>　<a href="exitStats.csv">全部退出汇总</a>　<a href="exitYears.csv">按年明细</a>　<a href="quality.csv">模型评分</a>　<a href="frequency.csv">信号频率</a></p></html>'
with (R/'report.html').open('x',encoding='utf8') as f:f.write(html)
print('verified',v.checked.sum(),len(html))

