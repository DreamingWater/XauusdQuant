from charts import *
import zipfile
s=read('scores');a=read('annual');b=read('breakEven');m=read('metrics');c=read('cost');l=read('lag');f=read('comparison')
def tb(t,cols,labels,n=3):
 h=t[cols.split()].copy();h.columns=labels.split()
 return h.to_html(index=False,border=0,float_format=lambda x:f'{x:.{n}f}',na_rep='—')
o=css+'''<h1>V7.5 ｜ 突破前 Tick 能否预判二次加速？</h1>
<p>2016–2025　·　2021–2025 逐年向前验证　·　收益单位 bp，1 bp 为入场中价万分之一　·　<a href="gallery.html">633 笔逐秒行情图</a></p>
<h2>结论　短时加速有一定可预测性，尚无稳定交易优势</h2>
<p>3 美元突破后 30 秒的预测排序最好，AUC 0.671。筛选样本加速发生率为 11.5%，高于全体的 6.35%，但高预警加筛选后持有到期平均 −5.20 bp。最好的全库高预警 Tick 方案是 5 美元突破、预测 120 秒加速，633 笔扣历史点差后只剩 0.052 bp，沿用额外 3 bp 费用后 −2.95，五年均亏。按预测窗口直接退出为 −6.02。124 个非空分组两种退出都没有校正下界为正的结果。以上仅为历史研究，未核实个人账户执行费用。</p>
<h2>一　MT5 费用核查边界</h2>
<p>以本地训练数据收据标注的 Dukascopy 历史双边报价为测算基础。检查本地终端目录、日志日期、项目数据清单和常用下载位置，发现 MetaQuotes-Demo 缓存和数据集索引，但没有取得能与该实盘账户、品种、订单和研究期匹配的完整成交与请求记录。下载目录成交报表检查日期时只发现 2026 年，排除整份，不使用该年度成交和行情。未登录、启动交易终端或下单。没有证据把历史报价视作个人 MT5 成交。</p>
<p>手续费须由真实成交佣金及费用按成交量、合约大小与账户币种换算；点差需同账户同一时刻双边报价；成交偏差需请求时同侧报价与成交价配对；端到端延迟需请求发送与成交回报时间及统一时钟。挂单等待不能当作网络延迟。参考 <a href="https://www.mql5.com/en/docs/constants/tradingconstants/dealproperties">MT5 成交字段</a> 和 <a href="https://www.mql5.com/en/docs/constants/tradingconstants/orderproperties">订单字段</a>。本报告将四项账户实测均标记为未知，额外费用 0、1、3 bp 为情景。</p>
<h3>突破样本的报价成本</h3><p>A05、A1 分别为 0.5、1 倍 ATR，D3、D5 为 3、5 美元。入场、出场列为完整买卖价差（美元/盎司），往返用两端各半点差换算 bp。年份 0 为五年合计。偏移为突破报价至入场同侧报价的不利方向变化，正数不利，已计入成交，禁止再次扣减。</p>'''
o+=tb(c,'band year n entry median p95 exit spread slip adverse','边界 年份 笔数 入场均值 中位 P95 出场均值 往返bp 偏移bp 偏移P95')
o+='<h3>延迟敏感性</h3><p>入场及信号后两小时退出均取设定延迟后严格下一报价。0 毫秒也需等下一 Tick。中位与 P95 为触发至模拟入场的时间（毫秒），包括等待报价的时间。与网络或经纪商的实际执行速度不同。扣点差后列为可承担的额外往返费用上限，负值表示没有正余量。</p>'
o+=tb(l,'band lag median p95 slip cap net','边界 设定毫秒 中位毫秒 P95毫秒 偏移bp 扣点差后 再扣3')
o+='<h3>复查 V7.4 及 V7.5 费用余量</h3><p>第一组为上轮 347 笔 D5 强延续。第二组为本轮 633 笔 D5 两分钟预测。去五列只扣点差。V7.4 的 +1.512 bp 即使不另收费，去掉最佳五笔也只有 −0.686 bp。无法靠把手续费设为零证明稳定盈利。</p>'
o+=tb(b[(b.year==0)|(b.lag==1000)],'name lag year n cap fee1 net trim slip ms','版本 延迟 年份 笔数 扣点差后 再扣1 再扣3 去五 偏移 等待毫秒')
o+='''<h2>二　加速标签、特征与验证</h2>
<p>沿用 V7.4 首次单边突破，等待上限 30 分钟。以触发为零点，各窗口分为等长两半。第二半的顺向净位移必须为正且大于第一半，窗口末距原参考价至少 1.25 倍突破距离，途中始终未回到参考价。120 秒标签逐条与 V7.4 核对一致。这一定义要求短时间走完固定相对距离，跨窗口事件率不可直接比较。它也不保证入场后盈利。</p>
<p>基线用突破耗时、目标距离、方向、压缩度、报价数、穿越幅度、前期不利运动、点差、最近报价冲击。增强模型另取触发前 5、30、60、300 秒直至触发 Tick 的报价密度、顺向位移、效率、波动、符号不平衡、临界区停留和反复试探、点差、跳变及间隔。无窗口内变化时变化量置零。未使用触发之后的数据作为输入。</p>
<p>每个边界与窗口独立训练 LightGBM 分类器，42 棵树，深度不超过 4，6 叶，叶最少 60 条。每折仅训练验证年开始前至少 7,262 秒的历史信号。筛选阈值为该折训练集模型分数的第 80 百分位，不使用验证年排名。样本外入选比例可偏离 20%。训练分数未另校准，不能直接当作真实概率。AP 为平均精确率，分数列用于与筛后发生率比较。</p>'''
o+=tb(m,'band sec n rate base auc baseAP ap selected precision recall forecast','边界 秒 笔数 发生率 基线AUC 增强AUC 基线AP 增强AP 筛后数 筛后发生率 召回 分数均值')
o+='<h2>三　对照前五轮</h2><p>同一批 high 加 Tick 筛选记录，V7.0 原方向持有两小时，V7.1 动态退出，V7.2 等 15 分钟入场，V7.3 原方向首次 ±5 美元出场。V7.4 对照为同一批延后两分钟入场及该边界所有高预警信号首次入场。V7.5 按预测筛选后在突破时提交，沿用 V7.4 的首次成交，分别持有到原信号后两小时或预测窗口结束。旧版本无法提前知道筛选结果，配对表用于归因，不能拿事后名单重做旧交易。各列均额外扣 3 bp。</p>'
o+=tb(f,'band sec n v70 v71 v72 v73 v74late v74all v74instant horizon','边界 秒 笔数 V7.0 V7.1 V7.2 V7.3 V7.4等两分 V7.4未筛 V7.5到期 V7.5短退',2)
o+='<h2>四　预测对了，是否赚钱？</h2>'+legend+' 以下按编号分别取实际加速与否、到期盈亏四种交叉情况的第一例。<section>'
for _,t in g.groupby(['y120',g.net>0]):o+=plot(next(t.itertuples()))
o+='</section><h2>五　扣费与稳健性</h2><p>all 全体，high 为 V7.2 预警 ≥0.60，E6、E7 与 Pos 都在 high 基础上取交集，strong 再要求 V7.4 双扫分低于 0.20、延续分至少 0.50。simple 基线、tick 增强，均以本模型门槛选入。所有信号保留，不限每日次数。去五、段首只作压力检验。区间按 60 个月循环三月块抽样两万次、双侧 95% 对最多 256 项校正，极尾分位不稳定，未覆盖历轮选型偏差。短退完整区间在 scores.csv。</p>'
for key in ['high','all','strong','E6','E7','Pos']:
 t=s[s.gate==key];o+='<h3>'+key+'</h3>'+tb(t,'band sec model n days precision gross spread cap net short trim segment years lo hi','边界 秒 模型 笔数 天数 加速率 毛利 点差 扣点差后 净值 短退 去五 段首 正年 下界 上界',2)
 if key in ['high','strong']:o+=tb(a[(a.gate==key)&(a.model=='tick')],'band sec n y21 y22 y23 y24 y25'.replace(' n ', ' '),'边界 秒 2021 2022 2023 2024 2025',2)
o+='''<h2>六　范围与复核</h2><p>完整清单 12,395 条。继承 23 条质量异常标记，12,372 条用于回放。四档累计 29,127 条触发，验证期 7,329 条原信号对应 18,713 条触发，存在重叠，不能累加为账户收益。原始历史按月核对 120 个文件 SHA256 和报价时序，2021 年 3 月沿用 9 条恢复报价。全部回放的基准价格收益与 V7.4 一致，独立抽取三个月复核 3,519 条非边界加速标签。逐秒图仅供观察，标签和模拟成交采用原始 Tick。未计真实深度、部分成交及账户限制。未使用 2026 年行情。</p>
<p>复现依次运行 ticks、fit、stats、audit、charts、report，依赖原项目训练行情与 V7.2、V7.4 数据。包中提供脚本、特征、预测与结果，未复制账户报表、原始行情或模型权重。下一步先核对真实账户费用，在相同信号上检查报价源偏差。未取得记录前不宜调低费用假设或据此实盘。</p>'''
assert o.count('<svg')==4 and (R/'gallery.html').read_text(encoding='utf8').count('<svg')==633
(R/'report.html').write_text(o,encoding='utf8')
with zipfile.ZipFile(R/'V75.zip','w',zipfile.ZIP_DEFLATED) as file:
 for k in R.iterdir():
  if k.suffix in ['.csv','.html','.npz','.parquet','.py']:file.write(k,k.name)
with zipfile.ZipFile(R/'V75.zip') as file:assert file.testzip() is None
print('verified',(R/'V75.zip').stat().st_size)
