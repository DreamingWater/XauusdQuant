from engine import *
import json
guard()
names=['一次建仓','定时分批','顺势加仓','逆势加仓','动态减仓','分批止盈','半仓不加']
def read(name):return pd.read_csv(R/(name+'.csv'))
def tbl(d,cols,labels):
 z=d[cols.split()].copy()
 for col in z:
  if col in ['mode','ref']:z[col]=z[col].map(dict(enumerate(names)))
  elif col=='sc':z[col]=z[col].replace({'main':'主测','stress':'压力','spread':'仅点差'})
  elif col in ['win','dd','ddBefore','better']:z[col]=z[col].map(lambda x:f'{x:.2%}')
  elif col=='failed':z[col]=z[col].fillna('完成').str[:16]
  elif col=='reason':z[col]=z[col].map({1:'开仓',2:'加仓',3:'部分退出',4:'止损',5:'到期'})
  elif col=='ms':z[col]=pd.to_datetime(z[col],unit='ms',utc=True).dt.strftime('%m-%d %H:%M:%S')
  elif col in ['fill','avgPrice']:z[col]=z[col].map(lambda x:f'{x:,.3f}')
 z.columns=labels.split()
 return '<div class="wide">'+z.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:,.2f}')+'</div>'
stats=read('summary');main=stats.query("sc=='main'")
annual=read('annual');p=read('paired');m=read('marginal');c=read('curve');u=read('trades');w=read('worst');de=read('decomposition');cap=read('capital')
def charts():
 out={}
 for sc in SC:
  q=c[c.sc.eq(sc)].copy()
  q.dd*=100
  assert not q.duplicated(['block','mode']).any()
  arr=q[q['mode']==0][['block','day']].set_index('block')
  day=read('signals').set_index('uid').loc[arr.index,'decision'].to_numpy()/86400000
  vals=np.stack([q[q['mode']==i].set_index('block').loc[arr.index,['balance','minNav','maxNav','floating','dd','margin']].to_numpy() for i in range(7)],axis=1).round(4)
  out[sc]=[[round(float(t),7),*v.tolist()] for t,v in zip(day,vals)]
 return json.dumps(out,separators=(',',':'),allow_nan=False)
def intro():
 return """<h2>二　实验如何保证可比</h2>
 <p>从 V7.7C 冻结面板中，选定关键区首次触及后等待 60 秒的全部 2,734 条机会，不读取任何未来标签来筛选入场。保留旧项目 V3 三个 UTC 快照的入场时刻和多空方向，止损和加减仓尺度改用快照时已完成的 14 根 M15 真实波幅均值。它没有把新版五周期地图重新生成的信号混进来。2016–2020 和 2021–2025 分开报告，两段均为已研究历史。</p>
 <p>一次机会独立预算 100 美元，所有批次共用首次成交价外 1 ATR 止损。不同入场记录可以同时持仓，双向独立子账、按总名义价值计算保证金，不做对冲抵扣。每次机会最多 40 万美元发单名义金额，模拟 20 倍杠杆，后续总盎司不超过初始全额方案的 1.5 倍。未使用的预算留作现金，固定金额不复利。对第一笔发单以决策中价限制数量，最小 1 盎司，向下取整。账户和保证金均以美元记录。</p>
 <article><b>一次建仓与半仓对照</b>　一次投入全部计划风险，或按全额盎司数取一半并不再加仓。<br>
 <b>定时分批</b>　按风险 50%、25%、25%，决策后第 5 和第 10 分钟首次可见报价时申请后两笔。<br>
 <b>顺势或逆势加仓</b>　同样分配预算，按可平仓价相对首次成交的有利或不利变动达到 0.35、0.70 ATR 顺序申请。逆势最多加两次，不倍增风险。<br>
 <b>动态减仓</b>　全额起步，从最有利位置回撤 0.5 ATR 减半一次。初始峰值至少为零，未盈利也可能触发。<br>
 <b>分批止盈</b>　达到 +0.5 和 +1.0 ATR 时各卖出或回补初始数量的三分之一，余量保留至止损或到期。</article>
 <p>真实买卖报价逐 Tick 处理。主测做多买 Ask、卖 Bid，做空相反。模拟延迟 1 秒，取严格晚于请求加延迟的第一条报价；点差之外每边按决策中价 1.5 个基点计入费用。仅点差组取消附加费，压力组用 3 秒、每边 2.5 个基点。1 基点为 0.01%。每个情景按其费用重新计算下单量。止损优先取消待成交的加减仓；时间退出在决策后 60 分钟加延迟。模拟不含成交量约束、拒单、部分成交和真实账户强平规则。</p>
 <p><b>账户定义</b>　余额包含已实现损益及已付费用。净值按可平仓报价逐 Tick 计入未实现价差盈亏，并预扣剩余平仓费用。最大浮亏是所有未平仓子仓合计最差时刻，包含预留费用，另列纯价差浮亏。最大回撤按从最高净值到后续最低净值计算，金额与百分比极值可能来自不同区间。账户可用资金按净值减名义保证金计算，若出现负值，将该资金方案视为无法完整实施，不把后续虚拟成交记作有效收益。</p>"""

head="""<p>2016–2025　·　2,734 次同源机会　·　六种方案与半仓对照　·　美元</p>
<article>六种方案主测均亏损。顺势加仓期末净值最高，但不加仓的半仓对照还多保留了 15,957 美元。动态减仓压低最大浮亏，却几乎没有降低累计回撤。逆势加仓的胜率高于一次建仓，账户损失却更大。</article>"""
body=tbl(main,'mode end net dd cashDD floating per win pf','方案 期末净值 净损益 最大回撤 回撤金额 最大浮亏 每机会 胜率 盈亏总额比')
body+='<p>统一初始资金 20 万美元。原定 10 万美元试验部分组合出现保证金不足，见第五节。盈亏总额比为盈利总和除以亏损绝对值总和。浮亏、回撤用正数表示损失幅度。没有交易的现金基准期末仍为 20 万美元，未计利息。</p>'+intro()
body+='<h2>三　加仓这一动作贡献了多少</h2><p>前三项以同样的半仓起步，后两项与一次建仓比较。只统计实际发生调整的机会，每次机会最多统计一次。未触发的逐笔差额已核对为零。触发是在持仓后才知道，不能据此事前挑选交易。</p>'
body+=tbl(m.query("sc=='main' and group=='acted'"),'mode ref n improved before after mean delta','方案 同起点对照 触发次数 改善次数 对照均值 调整后均值 平均差 累计差')
body+='<p>顺势触发组若维持半仓，平均赚 3.48 美元，加仓后变成亏 6.15 美元。逆势加仓在 2,403 次触发中仅 613 次改善。分批止盈保住部分浮盈，累计改善 2,254 美元，但区间估计跨零。此前表现较好的价格路径，也不等于下一笔追加仓位有优势。</p>'
body+=tbl(p.query("sc=='main' and era=='all' and (ref==0 or mode<=3)"),'mode ref delta lo hi better','方案 对照 每机会增量 下界 上界 改善比例')
body+='<p>按自然周对相同机会配对重采样 5,000 次，给出全样本平均差的 95% 分位区间。未触发也纳入。周间相关性和反复研究同一历史的偏差仍然存在，区间仅衡量差额，不能用于承诺收益。</p><h2>四　为什么浮亏下降，净值仍在下滑</h2>'
body+=tbl(main,'mode meanPlan ozHours rawFloat floating floatDate over worst stop','方案 平均计划风险 盎司小时 纯价差浮亏 最大浮亏 浮亏日期 亏超100次数 最差单笔 止损次数')
body+='<p>每笔 100 美元约束的是发单时计划风险。触发后仍要等待报价，止损可能穿价，加仓成交也可能偏离申请价。一次建仓有 830 笔实际亏损超过 100 美元。动态减仓把这一数字降到 56，但提前兑现损失、缩小后续反弹仓位，累计仍亏 94,896 美元。最大浮亏只记录同一时刻持仓损失，不包含此前已实现的亏损。</p>'
body+=tbl(de.query("sc=='main' and subset=='all'"),'mode midGross spread fee net es5','方案 中价损益 点差支出 附加费用 净损益 最差5%均值')
body+='<p>在原成交时刻与数量下，把每笔成交还原为当时买卖中价。中价损益减两侧半点差和附加费等于净损益。分批止盈的中价损益仅 +1,190 美元，点差就达 36,766 美元。此分解固定原成交路径，和重新计算数量的仅点差情景不同。附加费是模拟假设，未经实际 MT5 成交记录核实。</p><h2>五　原资金约束与压力检验</h2><p>原定 10 万美元试验在压力情景出现资金不足后中止。为保持全部机会可比，按预案统一改用 20 万美元重放，固定数量规则。从相同订单逐 Tick 还原 10 万账户，首次可用资金为负即标记失败，余额仅计失败持仓组之前的完整组。以下时间为 UTC，完成只表示保证金可用。</p>'
body+=tbl(cap.query("sc=='main' or failed==failed"),'sc mode validN endBefore ddBefore failed','情景 方案 完整机会数 截止余额 截止回撤 首次不足')
body+='<p>下表按 20 万美元完整重放。放宽资金约束不会改善同样数量的美元损益。三个情景内各方案共享相同预算，跨情景的下单量、成交时间及触发可能改变。</p>'+tbl(stats,'sc mode net dd floating margin minFree','情景 方案 净损益 回撤 最大浮亏 峰值保证金 最低可用资金')
body+='<h2>六　跨期、方向和缺口检验</h2>'
def wide(df,idx,val,labels):
 z=df.pivot(index=idx,columns='mode',values=val).reset_index()
 z.columns=['key']+['v'+str(i) for i in range(7)]
 if isinstance(labels,dict):z['key']=z.key.map(labels)
 return tbl(z,' '.join(z.columns),('年份' if idx=='year' else '分组')+' '+' '.join(names))
body+=wide(annual.query("sc=='main'"),'year','net',None)
body+='<p>上表为每年独立贡献的净损益。下表为各分组每次机会平均净损益。清洁组排除原面板 gap 超过 120 秒或 stale 超过 5 秒的 12 次机会，只作敏感性检查。主测全部保留。</p>'
body+=wide(de.query("sc=='main'"),'subset','avg',dict(all='全部',long='做多',short='做空',early='2016–20',late='2021–25',clean='清洁组'))
body+='<h3>沿用 V7.7C 冻结筛选的 134 次机会</h3><p>另取原 gb / joint 选择记录，在 10 万美元、相同每笔预算、主测成本下单独核算。没有重训或调阈值。与全样本有重叠，不作为独立验证，回撤百分比也不宜跨本金直接比较。</p>'+tbl(read('filtered'),'mode n net dd floating margin','方案 次数 净损益 回撤 最大浮亏 峰值保证金')
body+='<h2>七　逆势加仓最大浮亏现场</h2>'
q=w.query("sc=='main' and mode==3").copy()
body+=f"<p>{pd.to_datetime(q.floatTime.iloc[0],unit='ms',utc=True)}，账户浮亏达到 {q.floating.iloc[0]:.2f} 美元。以下按时间展示同一持仓组的所有成交。方向 1 为多，−1 为空。数量为正表示开仓或加仓，负数表示平仓。现金变化已经扣除本次费用。</p>"
body+=tbl(q.sort_values('ms'),'uid side ms reason qty fill remaining fee cash','编号 方向 UTC 动作 盎司 成交价 剩余 费用 现金变化')
body+=f"""<h2>八　核验与决策</h2><p>120 个月份的报价文件按清单核对 SHA-256，检查时间顺序及买卖报价。2021 年 3 月沿用项目已有的 9 条修复记录。只对持仓相关时段逐 Tick 估值，无信号月份不补造交易。共 {len(u):,} 条机会结果、{len(read('orders')):,} 笔模拟成交、{len(c):,} 条持仓组记录。按成交现金流和持仓均价两种方式复算，核对余仓归零、余额连续、逐 Tick 浮亏、保证金、净值峰谷与回撤。独立复算共用同一批成交，并未独立重建上游信号或验证经纪商执行能力。</p>
<article><b>建议暂停这批信号上的加仓优化。</b> 保留动态减仓作为控制短时浮亏的对照。下一步如果继续研究，先固定小仓位，对同时间、相近波动的普通行情与关键位信号做配对，分别核算中价优势和可成交净收益。只有入场本身在不同年份稳定覆盖点差，再单独检查追加仓位能否贡献正收益。当前证据不足以支持实盘。</article>"""
html=(R/'template.html').read_text(encoding='utf-8-sig').replace('__HEAD__',head).replace('__REPORT__',body).replace('__DATA__',charts()).replace('__NAMES__',json.dumps(names,ensure_ascii=False))
(R/'report.html').write_text(html,encoding='utf8')
