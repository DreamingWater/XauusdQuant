from charts import *
import zipfile
s=read('scores');a=read('path');y=read('annual');f=read('shapes');b=read('comparison')
def tab(t,cols,names,n=3):
 h=t[cols.split()].copy();h.columns=names.split()
 return h.to_html(index=False,border=0,float_format=lambda w:f'{w:.{n}f}',na_rep='—')
o=css+'''<h1>V7.3 ｜ 黄金先碰哪一边？</h1><p>2016–2025　·　逐年验证 2021–2025　·　<a href="gallery.html">打开 370 张路径图</a>　·　收益按入场中价万分之一（bp）计，概率与比例以小数表示。</p>
<h2>研究结论</h2><p>V7.2 预警仍能区分价格能走多远。立即入场，±5 美元高预警组 83.8% 至少触及一侧，低预警组 45.9%。高预警组方向命中仅 48.5%。十个全库时间及距离组合的首次方向 AUC 在 0.481–0.504。加入强度筛选后十组净均值都为负。保留预警供研究，不采用首次触及交易规则。</p>
<p>314 个非空分组策略中 25 个均值为正，校正后净下界为正的 3 个只涉及 1、4、3 笔。没有一组同时满足至少 30 个日期、四年正、加费、去最佳五笔、去最佳日、分段首笔与净下界均正。部分策略信号相同，计数不代表独立发现。重点 P7 看似表现最好的一些结果仍依赖少数大盈利。</p>
<h2>一　从终点改到首次触及</h2>
<p>D3、D5、D10 为入场中价上下各 3、5、10 美元。A1、A15 为信号时已结束的 14 根 M15 平均真实波幅的 1、1.5 倍。等待 0 或 15 分钟后重新锚定成交时中价，均在原信号两小时到期。预警仍用原 V7.2 相应节点的 20 bp、五分钟采样、共同到期预测分数，未重训预警。新模型同时预测先上、先下、未触及，另估计已触及样本的等待时间。</p>
<p>先上、先下、双扫均按全体计，双扫指到期前两侧均触及，先后次序由 Tick 确定。时间中位、时长平均绝对误差、方向 AUC 与命中仅在已触及样本计算，方向分为先上概率除以触及概率。未触及也按到期平仓进入收益。触及 AUC 衡量新模型能否区分触及与否。</p>'''
o+=tab(a[(a.group=='All')&(a['sub']=='all')],'delay band n hit up down both median mae auc dirAUC acc aligned','等待 边界 笔数 触及 先上 先下 双扫 中位分 误差分 触及AUC 方向AUC 模型命中 事件命中')
o+='<h2>二　同一首次触及规则下重评 V7.2</h2><p>high 为原预警分 ≥0.60，low 为其余。旧方向取 V7.2 专项模型看涨分超过 0.5，新方向取先上、先下中概率较高者。两者强制选边。漂移是触发到模拟平仓中价的绝对变化，包含到期未触及的零变动。</p>'
o+=tab(b,'delay band subset n hit old model event oldNet newNet drift','等待 边界 组 笔数 触及 旧命中 新命中 原方向命中 旧净 新净 漂移bp')
o+='<h2>三　与前三轮逐笔对齐</h2><p>以下固定同一批信号，V7.0 立即入场持有两小时，V7.1 立即入场加组合退出，V7.2 沿原信号方向等待指定分钟到原到期，V7.3 只将其改为 ±5 美元首次触及退出。All 全库，Break 为 E5–E8，Pos 为原预测正收益子集，P6、P7 为其中的 E6、E7。</p>'
o+=tab(s[(s.band=='D5')&(s.rule=='orig')],'group delay n v70 v71 v72 mean trim years','分组 等待 笔数 V7.0 V7.1 V7.2 V7.3净 去前五 正年')
o+='<p>重点 185 笔从 +2.70 变成 −3.22。重点 E7 等 15 分钟按 A1 模型方向得到 +3.83，但去前五笔 −0.32，每段首笔 −0.48，低于 V7.0 的 +11.97。限制价格空间会同时改变亏损和盈利分布，命中率不能单独代表收益。</p>'
o+='<h2>四　突破、回试与失败</h2><p>只用信号后至第 15 分钟前的 Tick。以上破前 8 小时高点或下破前低为边界，突破方向为正，容差为 0.2 ATR。held 全程在突破侧容差外。reclaim 曾靠近或穿过边界、末值回到突破侧容差外。failed 末值落在区间内超过容差，属于假突破候选。test 末值仍靠近边界。E5、E8 向上，E6、E7 向下。反转列只对 failed 改做反向，其余照原方向。下表不筛预警，完整五档见 shapes.csv。</p>'
o+=tab(f[f.band=='D5'],'event shape n hit aligned acc orig struct model both','事件 结构 笔数 触及 顺向命中 模型命中 顺向净 反转规则净 模型净 双扫')
o+='<p>3,400 条突破中保持 1,291 条、回试后站回 991 条、失败 619 条、附近 499 条。失败组直接反做从 −4.69 降至 −5.10。高预警且形态明确的 1,784 条按结构交易，五档均无正收益年份。没有支持机械反做的证据。</p>'
o+='<h2>五　逐 Tick 路径示例</h2>'+legend+' 以下按信号编号取符合条件的首例，仅用于说明执行。<section>'
t=v[(v.band=='D5')&(v.delay==15)&v.focus]
for h in [t[t['shape']=='failed'],t[t['shape']=='reclaim'],t[t.both],t[t['first']==0]]:
 if len(h):o+=plot(next(h.sort_values('id').itertuples()))
o+='''</section><h2>六　策略与年度结果</h2><p>orig 沿用事件方向。model 强制按首次方向模型选边。alert 限高预警。select 还要求两侧分差至少 0.10 且较高一侧超过未触及概率。structure 仅取高预警且 held、reclaim、failed 的突破，失败反向，其他顺向。所有规则均允许同日和重叠信号。毛利为实际进出中价差，净值再扣买卖价差及往返 3 bp，压力列再减 3。单信号列对跳过记零。收益不可直接累加为账户回报。小样本区间不可信。</p>'''
for key in ['All','Break','E6','E7','Pos','P6','P7']:
 h=s[s.group==key];o+='<h3>'+key+'</h3>'
 o+=tab(h,'delay band rule n days acc win gross mean per stress trim lo hi years','等待 边界 策略 笔数 日数 命中 胜率 毛利 净值 单信号 压力 去前五 下界 上界 正年',2)
 o+=tab(y[(y.group==key)&y.rule.isin(['select','structure'])],'delay band rule y21 y22 y23 y24 y25','等待 边界 策略 2021 2022 2023 2024 2025',2)
o+='''<h2>七　验证边界与复现</h2><p>12,395 条全部列于 signals.csv。继承 V7.1 报价完整性要求，22 条路径或端点异常、1 条中途网格不全不参与建模。5,043 条早期历史，7,329 条逐年验证。保留重点 188 条中可比的 185 条。完整性筛选属事后数据质量约束。只读 2016–2025 历史行情，未使用 2026。120 个月哈希逐月核对，2021 年 3 月沿用原 9 条恢复报价。</p>
<p>入场为决策加一秒后严格下一报价。第一次中价触边后再延迟一秒取严格下一报价，最晚在原信号加两小时一秒后首报价退出。多按 ask 买 bid 卖，空反向。触发基于中价，非挂单保证成交。不计流动性深度或额外跳价。检查未见同毫秒双侧冲突，触发至成交最长 32.232 秒。独立重算 2016-01、2022-06、2025-12 共 2,320 条，验证集全量核对入场与到期未触及报价。</p>
<p>每年仅训练当年开始前已留足 7,262 秒的历史信号。每个时间与距离独立训练 LightGBM 三分类和触及时长回归，45 棵树，7 叶，最小叶样本 90。输入为 V7.2 对应节点特征、目标距离与边界运动，未将未来触及结果用于筛选。预警来自原样本外分数。三月循环块重采样 20,000 次，双侧 95% 按 350 个候选校正。极端分位的模拟精度有限，不涵盖历轮选择偏差。scores.csv 的 dl、dh 为相对全组 V7.0 的每信号增量区间，年度表为参与交易的每笔均值，空白为无交易。</p>
<p>复现顺序为 ticks、fit、stats、audit、charts、report。需原项目训练数据及 V7.2 特征、预测文件。tick.csv 为全部有效路径标签，oos.csv 为滚动验证概率和收益，paths.npz 为重点信号绘图数据，未复制原始 Tick 或保存模型权重。下一步若继续研究，先验证更具体的独立方向信息能否超过简单原方向，避免在同一组少量赢家上继续调距离。</p>'''
assert o.count('<svg')==4 and (R/'gallery.html').read_text(encoding='utf8').count('<svg')==370
(R/'report.html').write_text(o,encoding='utf8')
with zipfile.ZipFile(R/'V73.zip','w',zipfile.ZIP_DEFLATED) as archive:
 for k in R.iterdir():
  if k.suffix in ['.py','.html','.csv','.npz']:archive.write(k,k.name)
with zipfile.ZipFile(R/'V73.zip') as archive:assert archive.testzip() is None
print('verified',(R/'V73.zip').stat().st_size)
