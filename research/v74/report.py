from charts import *
import zipfile
s=read('scores');y=read('annual');c=read('comparison');risk=read('risk');h=read('horizon');freq=read('counts')
def tb(t,cols,labels,n=2):
 a=t[cols.split()].copy();a.columns=labels.split()
 return a.to_html(index=False,border=0,float_format=lambda x:f'{x:.{n}f}',na_rep='—')
o=css+'''<h1>V7.4 ｜ 黄金突破后还剩多少利润？</h1>
<p>2016–2025　·　2021–2025 逐年验证　·　<a href="gallery.html">1,364 张行情路径图</a>　·　收益以入场中价万分之一（bp）计，比例以小数表示。</p>
<h2>结论　现有证据不支持部署双向突破策略</h2>
<p>保留 V7.2 的高预警条件后，所有非空全库方案平均净收益都小于零。两小时退出中，均值最高的组合为 5 美元突破、低双扫风险且延续分较高，347 笔每笔毛利 3.32，平均成本 4.81，净亏 1.49。盈亏平衡要求总成本降至 3.32 bp，或在相同费用下再获得至少 1.49 bp 毛利。五年只有三年为正。该组合是看完本轮结果后的排序第一，不宜当作独立验证过的最优参数。</p>
<p>243 个非空分组中 49 个净均值为正，校正下界为正的六组均只有 1 或 3 笔，包含重复子集。没有一组覆盖至少 30 个日期且校正净下界为正。E7 的 3 美元加速组值得记录，但去掉最佳五笔后转负。暂不继续在这些年份调阈值。</p>
<h2>一　规则与时间边界</h2>
<p>从原信号加一秒后严格下一报价的中价开始，前 30 分钟内上破做多、下破做空。首次中价越界即取消另一侧。同日不同信号独立，无每日上限。D3、D5 为上下各 3、5 美元，A05、A1 为信号时 14 根已结束 M15 的平均真实波幅的 0.5、1 倍。默认原信号后 120 分钟平仓。双扫标签继续追踪价格，绝不在另一侧重复开仓。</p>
<p>all 为无预警限制，high 复用 V7.2 原始时点预测至两小时的分数 ≥0.60。原标签为五分钟采样的 20 bp 偏离，与本轮逐笔突破标签不同。规则和阈值是研究设定，未作正式预注册。</p>
<ul><li>touch 首次突破后立即提交。</li><li>hold 触发两分钟后还在突破侧至少一个边界距离，期间未回到起点。</li><li>compress 信号时 M5 布林带宽在近 288 根中处于最低四分之一，并通过 hold。仅用带宽分位定义压缩。</li><li>accel 触发后第二分钟顺向增量大于第一分钟且为正，两分钟时距起点至少 1.25 倍边界，期间未回到起点。</li><li>safe 触发时预测双扫分低于 0.20。strong 在此基础上要求延续分至少 0.50。两者均在触发时提交。</li><li>joint 同时符合 strong 与 accel，等两分钟提交。表中省略无交易条件。</li></ul>
<p>延续表示到期前曾到达原方向两倍边界，双扫表示到期前曾到达反侧边界，两者可以同时成立。按边界逐年训练两个 LightGBM，每个 50 棵树、7 叶、最小叶样本 75。输入为信号时 V7.2 特征和触发时已知的方向、耗时、带宽分位、报价数、穿越幅度、逆向偏离、点差和最近报价变化等。模型没有使用触发后两分钟或到期结果。每年只用该年开始前至少 7,262 秒的历史信号训练，未另校准概率。</p>
<h2>二　和前四轮如何比较</h2>
<p>V7.0 原方向立即进入，持有到两小时。V7.1 等权模型动态退出。V7.2 原方向等待 15 分钟进入。V7.3 原方向立即入场，首次触及 ±5 美元退出。V7.4 本表为高预警 D5。All 全库，Pos 固定预测正收益有效子集，E6/E7 为两种下破事件，P6/P7 为其与 Pos 交集。策略按突破方向交易，故原下破事件仍可能做多。</p>
<h3>统一原始信号分母，未交易计零</h3>'''
o+=tb(c,'group rule N n base avg delayed first per','组 规则 总信号 参与 V7.0 V7.1 V7.2 V7.3 V7.4')
o+='<h3>只看 V7.4 参与的同一批记录</h3><p>这一对照用于归因。旧策略在入场时还不知道未来会不会突破，不能按此表事后筛选。减少交易让全库每信号亏损变小，但不等于每笔盈利。</p>'
o+=tb(c,'group rule n matched70 matched71 matched72 matched73 net','组 规则 笔数 V7.0 V7.1 V7.2 V7.3 V7.4')
o+='<h2>三　双扫与延续可以识别到什么程度？</h2><p>回起点为触发后至少一次回到参考中价。低风险为双扫分低于 0.20，其余为对照。A05 没有低于该阈值的记录。D5 的双扫排序能力最好，低风险组仍亏损。低双扫不等于单边延续。</p>'
o+=tb(risk[risk.year==0],'band n sweep back extend sweepAUC extendAUC lowRate highRate lowNet highNet','边界 触发数 双扫率 回起点 延续率 双扫AUC 延续AUC 低组双扫 对照双扫 低组净 对照净',3)
o+='<h2>四　确认的代价与随机方向对照</h2><p>首次列为对同一批样本假设在首次触发时进入的净收益。对 hold、compress、accel、joint 来说，这是知道后续结果才能构造的诊断值，禁止用作可交易收益。D5 高预警加速组从 +5.20 降至 −4.25，相差约 9.45 bp。随机列为同一成交时间等概率选多空的精确期望，反向列在同一时间做反向。</p>'
o+=tb(s[(s.group=='All')&(s.gate=='high')],'band rule n sweep gross cost instant mean random reverse years','边界 规则 笔数 双扫 毛利 成本 首次 实际净 随机 反向 正年')
o+='<h2>五　入场频率与退出时间</h2><p>按有原始验证信号的 1,166 个 UTC 日期计算，非全部日历日或全部开市日。D5 高预警首次触发日均 1.81 笔，单日最高 14 笔。各方案互为对照，不叠加下单。</p>'
o+=tb(freq[(freq.band=='D5')&(freq.gate=='high')],'rule active peak perSignalDate','规则 参与日数 日最高 每信号日',3)
o+='<p>补测退出时间按原信号计时。每列保持相同入场样本，替换退出时刻的买卖报价。未触发分组不列。</p>'
o+=tb(h.pivot(index=['band','rule','n'],columns='end',values='mean').reset_index().rename(columns=str),'band rule n 45 60 90 120','边界 规则 笔数 45分 60分 90分 120分')
o+='<h2>六　逐笔复盘</h2>'+legend+' 下列取对应集合按编号的首例，展示机制。'
t=v[(v.band=='D5')&v.focus]
for title,b in [('二次加速',t[t.accel]),('双向扫荡',t[t.sweep]),('单侧延续',t[t.extend&~t.sweep]),('波动压缩确认',v[(v.band=='D5')&v.compress&v.high])]:
 o+='<h3>'+title+'</h3>'+pair(next(b.itertuples()))
o+='<h2>七　完整策略与年度检验</h2><p>方向命中为实际入场到退出的顺向中价收益为正，胜率为扣费后为正。加费为再扣 3 bp，去五为移除最大的五笔，去日移除净收益最高日。区间按 60 个月循环抽三月块 20,000 次，双侧 95% 按最多 336 项校正，极小样本及尾分位不稳定。各年度是参与交易的均值。完整年度数据见 annual.csv，空白为无交易或样本不足。每段首笔仅作压力测试，未用于筛选。</p>'
for key in ['All','Pos','E6','E7','P6','P7']:
 t=s[s.group==key];o+='<h3>'+key+'</h3>'+tb(t,'band rule gate n days accuracy win mean stress trim day segment years lo hi','边界 规则 预警 笔数 日数 命中 胜率 净值 加费 去五 去日 段首 正年 下界 上界')
 o+=tb(y[(y.group==key)&(y.gate=='high')],'band rule y21 y22 y23 y24 y25','边界 规则 2021 2022 2023 2024 2025')
o+='''<h2>八　复核与限制</h2><p>保留 12,395 条，沿用前轮 22 条异常和 1 条网格不全标记。12,372 条可用，5,043 条早期历史，7,329 条滚动验证。29,127 条跨边界触发记录，其中 18,713 条验证记录。events.csv 只列触发，原始全集见 signals.csv。路径完整性为事后质量筛选，2021–2025 已反复研究，未使用 2026。</p>
<p>逐月核对 120 个月 SHA256 及报价顺序。2021 年 3 月沿用 9 条修复报价。中价触发后延迟一秒取严格下一报价，确认组再等两分钟。多买 ask 卖 bid，空相反，往返另扣 3 bp。未计深度冲击。已核验与 V7.3 重合的触发方向、价格、双扫标签以及 V7.2 预警分数。独立重算 2016-01、2022-06、2025-12 共 1,284 次模拟成交。信号可重叠，不代表独立持仓或账户收益。</p>
<p>复现顺序为 ticks、fit、stats、check、benchmark、charts、report。需要原项目历史输入、V7.2 特征及 V7.3 结果。包中保留脚本、预测、回放表和图表，不含完整原始 Tick 库或训练权重。下一步优先核实可实际取得的历史成本，不能以删除费用让策略转正。若需继续验证加速，应在第一次触发时预测加速并严格隔离后续两分钟。</p>'''
assert o.count('<svg')==8 and (R/'gallery.html').read_text(encoding='utf8').count('<svg')==1364
(R/'report.html').write_text(o,encoding='utf8')
with zipfile.ZipFile(R/'V74.zip','w',zipfile.ZIP_DEFLATED) as f:
 for f0 in R.iterdir():
  if f0.suffix in ['.csv','.py','.html','.npz']:f.write(f0,f0.name)
with zipfile.ZipFile(R/'V74.zip') as f:assert f.testzip() is None
print('verified',(R/'V74.zip').stat().st_size)
