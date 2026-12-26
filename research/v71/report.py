from charts import *
import zipfile
read=lambda k:pd.read_csv(R/(k+'.csv'))
s=read('scores');mtr=read('metrics');annual=read('annual');times=read('times')
def tbl(f,cols,labels,digits=2):
 t=f[cols.split()].copy();t.columns=labels.split()
 return t.to_html(index=False,border=0,float_format=lambda a:f'{a:.{digits}f}',na_rep='—')
b=d[d.status=='test']
o=css+'''<h1>黄金 V7.1 ｜ 提前退出能保住多少利润？</h1>
<p>2016–2025　·　2021–2025 逐年滚动验证　·　净收益按入场中价万分之一（bp）计　·　<a href="gallery.html">逐笔行情图册</a></p>
<h2>一　维持两小时比较基准，暂不采用动态退出</h2>
<p>7,329 笔中提前退出 643 笔。最差一成均值从 −71.38 收窄到 −66.39，但每笔仍亏 4.65，五年逐年都亏。185 条重点信号中，26 次提前退出只有 8 次改善，改善合计 319.80，损失合计 522.95。没有一项新规则的校正配对增量下界大于零。尾部缩小值得记录，尚不能认定有稳定收益。</p>
<p>All 为全部滚动验证信号，E7 为上涨背景局部下破做空，E6 为下跌或横盘背景下破做空。Pos 为 V6.9 预测正收益可回放子集，P7、P6 为其交集。base 为 V7.0 原两小时，Avg 为四模型等权。所有数值逐信号计算，不限同日次数，重叠信号不代表独立资金收益。</p>'''
main=s[s.rule.isin(['base','Avg'])]
o+=tbl(main,'group rule n early mean delta lo hi win pf tail','组别 规则 笔数 早退 均值 增量 增量下界 增量上界 胜率比例 盈利因子 最差一成')
o+=tbl(main,'group rule med trim day stress old years netlo nethi','组别 规则 中位 去前五 去最佳日 加费3 早三年 正年份 净下界 净上界')
o+=tbl(annual[annual.rule.isin(['base','Avg'])],'group rule y21 y22 y23 y24 y25','组别 规则 2021 2022 2023 2024 2025')
o+='''<h2>二　风险评分同时找到了大的上行和下行</h2>
<p>每个时间节点各自按风险分五等份后汇总。第一组风险最低。比较即平与到期的差距，正值代表继续持有更好。同一信号有八次观察，含退出后反事实节点。分组用于事后解释。</p>'''
z['bin']=z.groupby('minute').failAvg.transform(lambda x:pd.qcut(x,5,labels=False))+1
v=z.groupby('bin').value.agg(['size',lambda x:(x<=-20).mean(),lambda x:(x>=20).mean(),'mean','std']).reset_index()
v.columns=list('abcdef');o+=tbl(v,'a b c d e f','组 记录 再亏≥20比例 再赚≥20比例 续持均值 标准差',3)
o+='''<p>最高风险组收益标准差约为最低组的 2.7 倍。两侧大波动概率一起升高，直接按失败概率平仓也容易放弃大幅盈利。风险仅指到期相对即平恶化至少 20 bp，不含中途触及后恢复的情况。</p>
<h2>三　哪些任务学到了信息？</h2>
<p>win 预测两小时最终净收益为正，fail 预测上述恶化。AUC 约 0.5 表示排序接近随机。Brier 评分、续持均方根误差和平均绝对误差越小越好。Hist 用各节点训练历史均值，Simple 仅用时间和当前浮盈。Linear 为逻辑或岭回归，Light、XGB、Cat 为三种提升树。Tick 在 Light 上增加九个逐笔因子。</p>'''
o+=tbl(mtr[mtr.group=='All'],'model win fail brier rmse mae bias','模型 盈利AUC 风险AUC Brier 续持RMSE MAE 预测减实际',4)
o+=tbl(mtr[mtr.model=='Avg'],'group win fail brier rmse mae bias','组别 盈利AUC 风险AUC Brier 续持RMSE MAE 偏差',3)
o+='<p>盈利排序与简单对照相近。续持收益均方根误差未超过历史均值的表现。下表后续 15、30、60 分钟为相对即平改善的 AUC，由 Light 单独预测。覆盖指 10%–90% 分位区间的实际覆盖率，目标 0.80。超过到期的标签留空。</p>'
for k in ['All','E7','E6']:
 o+='<h3>'+k+'</h3>'+tbl(times[times.group==k],'minute win simpleWin fail simpleFail m15 m30 m60 coverage actual pred','分钟 盈利 简单盈利 风险 简单风险 后15 后30 后60 覆盖 实际续持 预测续持',3)
o+='''<h2>四　退出方式横向对比</h2><p>每种价值模型首次预计到期比即平低超过 2 bp 时退出。Risk 单用恶化概率 ≥40%，Joint 同时要求组合续持低于 −2、风险 ≥35%、预测中位数为负。clock、structure 是 V7.0 的三十分钟检查与结构破坏规则。阈值为本轮研究设定，未做最优参数搜索。改善和错失按每笔与原到期差值的正负分别累计。</p>'''
for k in ['All','Pos','P7','P6','E7','E6']:
 o+='<h3>'+k+'</h3>'+tbl(s[s.group==k],'rule early mean delta lo hi better saved missed trim years','规则 早退 均值 增量 下界 上界 改善笔数 改善合计 错失合计 去前五 正年份')
o+='''<h2>五　E6 的三次提前退出和 E7 对照</h2><p>重点 E6 三笔均提前退出过早。两笔在初期回撤处退出，随后大幅恢复，另一笔错过后续盈利。重点 E7 没有触发提前退出，收益完全来自 V7.0 原持有方式。下列 E7 对照取最接近其中位收益的一笔。</p>'''+legend+'<section>'
for r in g[(g.event==6)&(g.AvgMin<120)].itertuples():o+=plot(r)
e=g[g.event==7];o+=plot(next(e.loc[[(e.base-e.base.median()).abs().idxmin()]].itertuples()))+'</section>'
o+='<h2>六　路径类型诊断</h2><p>每五分钟观察。到期盈利先归 C（曾亏至少20），再归 A（15分钟时盈利至少5），其余 B。非盈利先归 D（曾赚至少10），再归 E（到期亏至少20），剩余 F。仅是路径近似，F 包含小亏。类型使用未来结果，禁止作为输入。</p>'
for k,t in [('全部',b),('重点',g)]:
 f=t.groupby('type').agg(n=('id','size'),base=('base','mean'),avg=('Avg','mean'),early=('AvgMin',lambda x:(x<120).sum())).reset_index()
 o+='<h3>'+k+'</h3>'+tbl(f,'type n base avg early','类型 笔数 到期 动态 早退')
o+='''<h2>七　复核说明与边界</h2>
<p>保留 12,395 条，沿用 V7.0 的 22 条异常标记。#9441 在第25分钟无可用网格价，因统一要求25个网格点齐全而排除，虽不影响原到期，却影响部分短期标签。5,043 条仅作早期历史，7,329 条滚动评估。重点原188笔到期 +3.13，#5392、#11408、#11409 存在超过120秒缺口，配对185笔。只使用2016至2025资料。</p>
<p>以信号后的第5、10、15、20、30、45、60、90分钟已收 M5、M15 入场特征、已结束的小时背景、波动带宽、斜率、位置、价格运动效率及回撤等做判断。逐笔对照只看前五分钟内严格早于节点的报价，含方向失衡、跳变、点差、到达间隔和短冲击。未引入旧 Transformer 权重，旧版本选型看过部分验证年份，无法据此保证逐年隔离。未训练新 Transformer。</p>
<p>使用既有报价网格，信号和决策后1秒取下一报价，延迟不超过再60秒，多按 ask 买 bid 卖，空反向。每笔扣3 bp；压力另扣3。续持价值为到期减当下可成交收益。模型当前浮盈用收盘中价及半点差估算，不用决策后成交价作输入。早退后不重复入场。时间网格模拟未计深度和市场冲击。</p>
<p>训练始于2016，每个验证年只使用该年开始前已到期并留足报价延迟的记录，训练标准化独立。固定超参数，无额外概率校准或内层调参。按月循环三月块抽样两万次，双侧95%按六组十种新规则做60重校正。区间不覆盖历轮筛选和模型重训不确定性，稀少触发的区间尤其不稳定。没有通过增量下界要求的策略。2021至2025反复研究过，不是全新独立测试。</p>
<h2>八　后续判断</h2><p>保留两小时作为研究参照。优先验证在相同波动、相同浮盈、相同时长条件下能否区分向好与向坏的大幅运动。若无法超过简单对照，暂停扩展退出模型。暂不把 E7 的正均值视作可交易结论。</p>
<p>复现顺序为 data、micro、fit、extra、stats、charts、check、report。依赖原项目历史输入与原 Python 环境。包内含节点预测及特征，未复制原始 Tick 库或模型权重。</p>'''
(R/'report.html').write_text(o,encoding='utf8')
assert o.count('<svg')==4
with zipfile.ZipFile(R/'V71.zip','w',zipfile.ZIP_DEFLATED) as f:
 for p in R.iterdir():
  if p.suffix in ['.py','.csv','.npz','.parquet','.html']:f.write(p,p.name)
with zipfile.ZipFile(R/'V71.zip') as f:assert f.testzip() is None
print(len(o),(R/'V71.zip').stat().st_size)
