from charts import *
import zipfile
s=read('select');f=read('future');e=read('events');t=read('touch');a=read('signals');w=read('weights');l=read('lift');z=read('days')
def tab(x,cols,names,digits=3):
 y=x[cols.split()].copy();y.columns=names.split()
 return y.to_html(index=False,border=0,float_format=lambda v:f'{v:.{digits}f}',na_rep='—')
o=css+'''<h1>V7.6A / B　放弃低分行情之后</h1>
<p>黄金现货研究　·　2016–2025　·　冻结旧模型　·　比例用 0–1，收益用入场价万分之一（bp）</p>
<p><a href="blind.html">200 例短周期盲标</a>　／　<a href="long.html">96 例长周期识别</a>　／　<a href="gallery.html">51 例高分震荡和 389 次边缘机会</a></p>
<h2>结论　放弃低分能改善部分当前识别，未证明能选出持续震荡</h2>
<p>全局挑最高分时，短周期前 20% 已经没有震荡预测。分开筛选后，M15 的视觉震荡精度有改善迹象，M5 不稳定。2025 年两个模型同时报震荡且都过类内高分线的 51 个时点，下一小时震荡 16 次，低于未加高分线时的 35.0%。两小时提高到 43.1%，周块区间仍跨零。不能用这些分数替代交易收益概率。</p>
<p>原事件 E6、E7 的顺向移动集中在确认前。全部 32 个事件与持仓期组合，对普通时点的净收益增量区间均含零。局部震荡约六成出现在非横盘的长期背景中，旧 E3/E4 确实会排除这些候选。把候选扩展到这些背景后，简单边界回归仍未覆盖成本。建议保留人工复盘工具，暂不接入实盘或用 2026 选阈值。</p>
<h2>A1　模型复核及样本限制</h2>
<p>不训练、不调整权重。V5.9 两层编码器，L 取 12 根 M5，B 取 32 根 M15，S 是规则辅助的五类结构，不能充当独立视觉真值。训练至 2023，2024 验证，2025 视觉评估。九份权重 CPU 重放，三个种子及平均分类与原文件逐条一致。每个时点原先由同一 AI 在同一上下文两次盲判，非独立交易员。200 个时点中 L 仅 109 个、B 仅 133 个两次一致。主表保留分歧，分别用两遍标签核对。</p>
<p>V6.3 的 0/2/4/6 表示日级外层配置，0 仍有两层日级编码、无小时内编码。S 为独立头，F 为融合头。2025 年 48 个时点各 4 个窗口。V6.4 有 base、gap、aug、mirror、deep 等版本，2022–25 年 96 个视觉时点，20 日背景在最近 5 日之前结束，两段不重叠。mirrorF 是前轮看过结果的四层融合对照，不能当作新独立验证。</p>
<p>27 份长期权重在 CPU 复算，和原 GPU 缓存最大绝对概率差 0.003991，单种子多输出共 14 个类别变化，原因未完全定位。采用旧缓存三种子均值复现原视觉记录，预测类别逐项相符。weights.csv 给出各权重误差。2016–2025 全期只用于规则和事件，不把旧模型训练期当作样本外。</p>
<h2>A2　全局拒绝与类内拒绝</h2>
<p>59L0、59B0 是第一遍，末尾 1 为第二遍，无后缀只计一致样本。保留比例是事后按最高输出分排序的描述，不用当天最高分模拟交易。震荡精度是报震荡时符合视觉的比例，召回分母为原组所有视觉震荡。无预测处留空。完整 100/50/20/10/5/1% 见 select.csv。</p>'''
cols='model win keep n score acc ranges precision recall';names='版本 周期 保留% 样本 平均分 准确率 报震荡数 震荡精度 召回'
o+=tab(s[s.model.str.startswith('59')&s.keep.isin([100,50,20])],cols,names)
o+='<h3>长周期对照</h3>'+tab(s[~s.model.str.startswith('59')&s.keep.isin([100,20])],cols,names)
o+='<h3>提前固定各类门槛，再看 2025 视觉结果</h3><p>按 2024 年该模型预测为同一类的分数分位设置门槛。0 涨、1 震荡、2 跌。0.8 为 80 分位，非 80% 正确率。两遍皆中要求两次标签均匹配，分歧率显示视觉不确定性。M5 震荡高分 13 例中只有 3 例两遍都对，M15 为 9/19。高分不代表真值可靠。</p>'
o+=tab(read('fixed'),'model state quantile cutoff n score first second joint disagree','模型 类别 分位 门槛 数量 分数 第一遍 第二遍 两遍皆中 分歧率')
o+='<h2>B1　后续独立窗口</h2><p>工作日 UTC 02–15 时每 15 分钟抽取，要求此前 8 小时连续及有效长期背景，共 69,936 个时点。仅用新出现的 M5 定义未来标签。窗口末收相对起始收盘的净位移除以窗口最高最低差，大于 0.30 为涨，小于 −0.30 为跌，其余称震荡。这是低净位移代理，包含部分 V 形反转。未来各时长彼此嵌套，相邻观察有重叠。无缺棒填充，各期剔除相应缺口。</p><p>2025 年 L/B 对应 M5/M15，数字为预测类别；both 同报震荡，strict 两者还都过类内 80 分位。下表比较原组与高分子组。区间为 10,000 次按周重采样的差值 95% 区间，探索性、未跨组校正。stable 行比较当前小时震荡与下节的稳定候选，非模型分数。</p>'
o+=tab(l,'key horizon n retained allRate topRate lo hi','组 分钟 原数 入选 原匹配率 筛后匹配率 差下界 差上界')
o+='<h3>长期背景与后续走势</h3><p>V6.4 用 2022 年定类内门槛，2023–25 观察。未来从最近 5 日结束之后算起，以新增交易日有效小时线按相同 0.30 原则分类，要求末小时及平均每天至少 20 小时有效。基准为无条件发生率。模型 20 日窗口描述的是较早背景。5 日高分震荡对未来 5 日有 11/21 命中，窗口互相重叠，不能视为 21 个独立案例。所有版本详见 days.csv。</p>'
o+=tab(z[z.model=='mirrorF'],'window future state n high prior rate selected','观察日 未来日 类别 原数 高分数 基准 原匹配 高分匹配')
o+='<h2>B2　稳定震荡与可成交边缘</h2><p>两个连续、互不重叠的过去一小时均为低净位移，两小时总位移不超过区间宽度 25%，M5 收盘至少三次跨过两小时中轴。共 5,029 次，其中 3,160 次长期背景有方向。edge 位于上下各 20% 区域。守区间允许外扩原宽 10%，同时成立要求守住且未来低净位移。碰中轴指 M5 最高最低曾到达或越过，不考虑顺序，起点靠近中轴也算。下表历史、早期 2016–20、后期 2021–25。完整状态转移见 future.csv。</p>'
o+=tab(f[f['sample'].isin(['history','early','late'])&f.group.isin(['any','range','stable','edge'])],'sample group horizon n days up flat down stay joint center','样本 组 分钟 数量 日数 涨 震 跌 守区间 同时成立 碰中轴')
o+='<h3>定义敏感性</h3><p>2025 年，分别按阈值改变低位移上限和区间外扩比例，两个指标独立计算。high 为双高分 51 例，没有固定胜出的门槛。</p>'+tab(read('sensitivity'),'group threshold n flat stay','组 阈值 数量 震荡率 守区间率')
o+='<h3>逐笔报价核实 389 次区间边缘</h3><p>上下沿分别做空和做多，以信号加 1 秒后下一报价入场，目标为固定中轴，停止条件为另一方向外扩对应比例。多用 bid、空用 ask 判断触及，触发加 1 秒取下一报价，最迟按原到期退出。手数与账户不模拟，扣历史点差后再扣 3 bp 情景费。先后次数按触发，实际退出含延迟。只检验简单边缘回归，未引入人工挑选或完整羊毛战法。逐笔结果优先于 edges.csv 的五分钟网格诊断。</p>'
o+=tab(read('edgeStats'),'pad horizon ever target stop timeout spreadOnly net years','外扩 分钟 曾碰中轴 先到中轴 先破外沿 到期 仅扣点差 再扣3 正年')
o+='<h3>双高分案例</h3>'+legend+' 按时间分别选未来一小时震荡与非震荡的前两例。'+gallery(pd.concat([g[g.y60==1].head(2),g[g.y60!=1].head(2)]))
o+='<h2>A3　八类事件的增量</h2><p>E1/E2 顺趋势回调、反弹，E3/E4 横盘上沿空、下沿多，E5/E6 顺背景或横盘上破、下破，E7/E8 逆背景下破、上破。原库 12,395 条全部保留，未限每日笔数。每笔在同季度、同 UTC 分钟、同慢背景的无事件记录中，按过去 8 小时相对区间宽度选最接近者，宽度比限定 2/3 至 1.5。允许重复使用对照，按事件方向模拟。匹配仅用于事后比较，未控制所有混杂因素。</p><p>前 60 与前 15 是按事后事件方向计算的历史中价变化，不能提前交易。后移为未来同向中价变化。交易用信号加 1 秒后报价网格，含点差和额外 3 bp，净增量为事件减普通。按自然季度重采样三万次，对 32 项作双侧校正。年数为正增量年份，非盈利年数。无一组区间排除零。E7 的两小时相对增量为正，绝对均值仍为负。对照未能证明确认前的移动可被预判。</p>'
o+=tab(e,'E horizon total n unique pre60 pre15 post correct net control delta lo hi years','事件 分钟 总数 配对 独立对照 前60 前15 后移 顺向率 事件净 普通净 增量 下界 上界 年数',2)
o+='<h2>与 V7.0 至 V7.5 的关系</h2><p>V7.0 重点样本两小时 +2.70 bp；V7.1 动态退出 +1.61；V7.2 等 15 分钟 +0.84；V7.3 原方向立即交易、±5 美元触及退出 −3.22。V7.4 的 347 笔强延续均值 −1.49，V7.5 的 633 笔加速筛选 −2.95，后两组样本不同。这些是前轮报告数值，不能跨样本排序。当前检查没有证明此前 188 笔预测正收益子集代表全部事件，也没有证明增加状态置信度可以挽救这些策略。</p><h2>复现</h2><p>原目录依次运行 short、long、visual、states、events、extra、days、touch、sensitivity、charts、blind、longcharts、report。依赖既有项目权重、历史文件及训练环境，不运行训练循环。压缩包不复制模型与完整行情。候选时段之外不外推，2026 行情未用。历史验证年份已被多次查看，结果属于探索性研究。</p>'
assert len(a)==a.id.nunique()==12395 and len(d)==69936 and d.year.max()==2025 and len(t)==4668
assert len(w)==27 and w.changed.sum()==14 and ((e.lo<=0)&(e.hi>=0)).all()
for name,n in [('blind',400),('long',96),('gallery',440)]:
 text=(R/(name+'.html')).read_text(encoding='utf8')
 assert text.count('<svg')==n and 'nan,' not in text
(R/'report.html').write_text(o,encoding='utf8')
with zipfile.ZipFile(R/'V76.zip','w',zipfile.ZIP_DEFLATED) as out:
 for k in R.iterdir():
  if k.suffix in ['.py','.html','.csv','.npz']:out.write(k,k.name)
with zipfile.ZipFile(R/'V76.zip') as out:assert out.testzip() is None
print('OK',(R/'V76.zip').stat().st_size)
