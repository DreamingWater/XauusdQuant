from charts import *
import zipfile
read=lambda k:pd.read_csv(R/(k+'.csv'))
s=read('scores');y=read('years');c=read('cost');f=read('metrics').merge(read('vol'),on=['delay','end']);w=read('threshold');r=read('differences')
def tb(t,cols,names,n=3):
 l=t[cols.split()].copy();l.columns=names.split()
 return l.to_html(index=False,border=0,float_format=lambda v:f'{v:.{n}f}',na_rep='—')
o=css+'''<h1>V7.2 ｜ 黄金大波动预警与突破入场</h1>
<p>2016–2025 历史数据　·　2021–2025 滚动验证　·　<a href="gallery.html">469 对行情图册</a>　·　收益为入场中价万分之一（bp），概率按 0 至 1 列示。</p>
<h2>结论　能预警较大波动，方向优势仍不足以覆盖成本</h2>
<p>原信号预测未来两小时出现至少 20 bp 偏离，AUC 0.751，超过仅用过去一小时波动率的 0.690。在模型预警的同一批信号上，直接判断期末上涨的 AUC 0.483，专门用历史大行情训练后为 0.475。若等 15 分钟，专项方向 AUC 为 0.501。没有可靠证据说明两阶段筛选能稳定提高方向和收益。</p>
<p>重点 E6 等待 10 分钟均值改善 2.43 bp，配对校正区间约 −6.01 至 +12.63，去最佳五笔变为 −6.01。重点 E7 等待 15 分钟降至 +9.88。维持两小时为研究参照，不上线新规则。先检查配对反例中同向与逆向的早期运动，再考虑是否增加模型。</p>
<h2>一　同一批信号比较三轮</h2>
<p>All 为全部验证样本，Break 为 E5–E8，E6 为下跌或横盘背景下破做空，E7 为上涨背景下破做空。Pos 是固定的 V6.9 预测正收益子集，P6、P7 为与对应事件的交集。V7.0 立即入场并持有两小时，V7.1 按等权组合提前退出，V7.2 此表仅改变入场时间，方向不变，统一在原信号后两小时到期。改善比例为相对 V7.0 逐信号收益上升的比例。</p>'''
o+=tb(c.sort_values(['group','delay']),'group delay n base avg gross cost net accuracy win better','分组 等待分 笔数 V7.0 V7.1 中价毛利 成本 V7.2净 方向命中 净胜率 改善比例')
o+='''<p>全部信号等待 15 分钟后，毛利只有 0.064 bp，点差与额外成本共 4.824 bp。重点样本方向命中虽升到 53.5%，但入场价变化让净均值降到 0.844。方向猜对和扣费后盈利需要分别看。</p>
<h2>二　预警有多早，命中和覆盖如何取舍？</h2>
<p>大行情指从对应入场中价起，未来每 5 分钟报价中至少一次绝对偏离 ≥20 bp。忽略棒内回撤，口径不是 Tick 极值。方向为到期中价严格上涨，持平并入非上涨类。各行的终点均相对原始信号，等待 15 分钟、终点 30 分钟表示预测接下来 15 分钟。对照为近 12 根 M5 收益标准差。预警用 LightGBM 分数 ≥0.60，分数未专门校准。</p>'''
o+=tb(f[f.group=='All'],'delay end rate auc vol alerts precision recall direct gatedDirect gatedSpecial','等待 终点 大行情率 预警AUC 对照AUC 预警数 命中 召回 全部方向AUC 预警内直接 预警内专项')
o+='<p>下表扫描预警阈值，按专项分数超过 0.5 做多，否则做空，不附加方向强度要求。立即预测未来 15 分钟仅 19 次达到 0.60，覆盖真实大行情约 1%，极小样本命中率不可外推。</p>'
o+=tb(w[(w.delay==0)|((w.delay==15)&w.end.isin([30,120]))],'delay end cut n precision recall accuracy mean','等待 终点 阈值 预警数 命中 召回 方向准确 净均值')
o+='''<h2>三　前三根 M5 与相似行情</h2><p>在 3,400 条突破信号中，将第 15 分钟按原方向入场后净收益 ≥20 与 ≤−20 的样本按同年、同事件、同背景状态、同 UTC 时段、不同日期配对。用信号时的区间宽度、背景分、波动、点差及突破距离标准化，均方根距离 ≤0.75，按距离从小到大贪心匹配，每个信号最多一次。E5、E6、E7、E8 各 209、121、87、52 对。匹配标准化使用全期，仅用于事后诊断，不参与训练。</p>
<p>bar1–3 是沿事件方向的买价实体 bp，first15 为三根实体和，breakDist 为沿事件方向离突破边界的距离，reentry 为回到边界内，give 为浮盈回撤，er 为有符号运动效率，m_expand 为波动带扩张倍数，flow 为对齐方向的报价变动不平衡，aligned 为专项看涨分数减半后乘方向。排序率为盈利侧高于亏损侧的比例，打平各计一半。</p>'''
for e in [0,7,6]:
 o+=('<h3>全部配对</h3>' if not e else f'<h3>E{e}</h3>')+tb(r[r.E==e],'feature n pos neg diff rank years','特征 对数 盈利侧 亏损侧 差值 排序率 差值正年份')
o+='<p>第一根排序率 53.3%，第二根 49.5%，第三根 51.4%。盈利侧突破距离平均更大 1.41 bp，但配对排序仅 53.7%。这些是极端样本描述，不能直接视为入场准确率。以下各取距离最近的一对。</p>'+legend
for e in [7,6]:o+=pair(next(p[p.event==e].itertuples()))
o+='''<h2>四　策略、费用与稳健性</h2><p>orig 沿用事件方向，direct 全量直接判断。alertDirect 与 two 均要求预警分 ≥0.60 且方向分距 0.50 至少 0.05，分别用直接模型和大行情专项模型。confirm 进一步要求 two 与原方向一致。各策略逐信号独立，不设每日上限。净均值按参与笔数，单信号收益把跳过计零，增量用单信号收益减原基准。少交易能减少亏损暴露，不能据此认定能赚钱。</p>
<p>按 60 个月循环抽三月块 20,000 次，双侧 95% 区间按最多 140 项比较校正，净下界按参与笔计算。区间不包含反复研究和重训不确定性。唯一正净下界来自 P7 立即 confirm，仅两天三笔，抽样无法代表未见行情，剔除最佳五笔也无从检验。未发现有足够样本且通过成本、去最佳五笔、四年正收益与净下界检验的规则。</p>'''
for name in ['All','Break','E6','E7','Pos','P6','P7']:
 t=s[s.group==name]
 o+='<h3>'+name+'</h3>'+tb(t,'delay rule n days accuracy win mean stress trim years lo per delta lower upper','等待 规则 笔数 日数 方向 胜率 净均 加费3 去前五 正年 净下界 单信号 增量 下界 上界',2)
 o+=tb(y[(y.group==name)&y.rule.isin(['orig','two','confirm'])],'delay rule y21 y22 y23 y24 y25','等待 规则 2021 2022 2023 2024 2025',2)
o+='''<h2>五　数据边界与复核</h2>
<p>全部 12,395 条保留。沿用 V7.1 的 22 条路径或端点异常、1 条网格缺失标记。5,043 条早期可用历史，7,329 条年度验证，原 188 条中 185 条可比。不补价，完整路径筛选依赖事后数据可用性，结果只适用于通过检查的样本。历史研究已多次使用这些年份，2026 未使用。</p>
<p>每年从 2016 起扩展训练，只纳入距验证年开始超过 7,262 秒的历史信号。4 个等待节点各比较未来 15、30、60 分钟和统一两小时终点。三种 LightGBM 分别预测触及大幅偏离、全样本方向、只用过去实际大行情训练的方向。每组固定 48 棵树、7 叶、叶最小 90，未做参数搜索。推断只用当时特征及预测预警，不按未来实际波动筛选。方向单独评分，若样本只有一类则 AUC 留空。</p>
<p>特征沿用入场结构、时段、价格位置、已完成背景与 M5 历史，等待后加入前三根已完成 K 线、模拟原仓浮动路径、布林带及最近五分钟 Tick 统计。成交按决策加一秒后的下一报价，最长额外等待 60 秒，买 ask 卖 bid，往返另扣 3 bp，未计深度冲击。信号会重叠，单信号收益不是账户收益。未计算可部署组合或训练新 Transformer。</p>
<p>复现依次运行 fit.py、stats.py、pairs.py、audit.py、charts.py、report.py。依赖原项目 v69、v71、历史网格及训练 K 线。包中含特征、预测、逐年统计、配对清单与图册，不含原始报价库及模型权重。all.csv 保留前轮字段，pred.csv 以 id、delay、end 关联，years.csv 按单信号含空仓零收益统计。</p>'''
(R/'report.html').write_text(o,encoding='utf8')
assert o.count('<svg')==4 and (R/'gallery.html').read_text(encoding='utf8').count('<svg')==938
with zipfile.ZipFile(R/'V72.zip','w',zipfile.ZIP_DEFLATED) as f:
 for v in R.iterdir():
  if v.suffix in ['.py','.html','.csv','.parquet']:f.write(v,v.name)
with zipfile.ZipFile(R/'V72.zip') as f:assert f.testzip() is None
print('OK',(R/'V72.zip').stat().st_size)
