from maps import *
guard()
def load(k,path=R/'exact'):
 return pd.concat([pd.read_csv(path/f'{k}-{t}.csv') for t in TF],ignore_index=True)
def read(k):return pd.read_csv(R/(k+'.csv'))
def tbl(df,keys,title):
 z=df[keys.split()].copy()
 for n in z.columns:
  if n in ['bars','snapshots','zones','unique','weight','tests','flips']:z[n]=z[n].map(lambda x:f'{int(x):,}')
  elif n in ['bounce','touchRate','broken','pending','fake','rawBounce','nearRate','otherRate','peaks','absent','three','inside','median','p95','overHalf','base','rate','treated','baseline','random','fixed','best','early','late','original','continuous','support','resistance']:z[n]=z[n].map(lambda x:f'{x:.2%}')
  elif n in ['delta','diff','lo','hi','low','high','before','after']:z[n]=z[n].map(lambda x:f'{100*x:+.2f}')
 z.columns=title.split()
 return '<div class="wrap">'+z.to_html(index=False,border=0,float_format=lambda x:f'{x:+.3f}')+'</div>'
m=load('metrics');D=load('diff');cov=load('coverage')
assert cov.zones.sum()==5757184 and cov.tests.sum()==10000 and load('coverage',R).tests.sum()==10000
def rates(section,field='bounce',data=m):
 return data[data.section==section].pivot(index='tf',columns='group',values=field).reindex(TF)
d=D.query("period=='late' and side==0 and comparator=='random'").copy()
d['original']=rates('late',data=load('metrics',R)).near.values;d['early']=rates('early').near.values
d['continuous']=rates('cont').near.values;d['support']=rates('side')['1'].values;d['resistance']=rates('side')['-1'].values
w=read('width');v=w.query("factor=='votes' and late").copy()
v['before']=load('matched').query("control=='votes' and year==0").delta.values
s=read('strong')
scores=[]
for k in TF:
 g=s[(s.tf==k)&(s.year>=2021)&(s.control=='random')]
 scores.append([k,np.average(g.delta,weights=g.weight),sum(g.delta>0),np.average(g.moveDelta,weights=g.weight)])
q=pd.DataFrame(scores,columns=['tf','delta','years','move'])
html="""<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>黄金支撑阻力体系 · V7.7D-0</title><style>
body{max-width:1120px;margin:auto;padding:3vw;background:#f4f7f6;color:#173043;font:16px/1.8 system-ui}header{background:#102c3d;color:white;padding:4%;border-radius:16px}a,b{color:#007169}header a{color:#9df0d3}h1{line-height:1.3;font-size:clamp(26px,4vw,44px)}h2{margin-top:40px;border-top:1px solid #abbcc3;padding-top:16px}.wrap{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font:14px/1.6 system-ui;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:8px}th{background:#dae8ea}tr:nth-child(even){background:white}svg{width:100%;max-width:820px;display:block;margin:auto;background:white}small{color:#9cc7ce}summary{cursor:pointer}</style>
<header><small>XAUUSD　/　2016–2025　/　V7.7D-0</small><h1>支撑阻力能定位，但能否预测反弹？</h1>
<p>五周期独立检测已经建好。2021–2025 年，最近关键区与相近距离随机区的反弹率差都不到 1 个百分点。H1 多周期重叠的表面优势主要随区宽匹配而减小。现有证据不支持直接把关键位、评分或共振数当作买卖信号。</p>
<a href="map.html">打开五周期行情地图 →</a></header>
<p>页面内置每月一个例子，另列 2025 年 8 月 22、25、26、27 日。选择同目录的 levels.dat 可在本地任意跳转。建议先关闭“揭示后续行情”，观察短期支撑上方是否有阻力、长期位置是否过期，再打开后续对照。时间均为 UTC。</p>
<h2>一　五套独立的历史关键区</h2>
<p>此前主要在每天三个 UTC 快照上生成 M15 关键位，其他周期用于检查枢轴重叠。本版每个周期每根有效 K 线收盘后独立运行 <a href="https://github.com/rosemarycox5334-debug/Detect_support_and_resistance_levels/tree/25637df96d658bbabedf5a1805a74dc49a1db03a">原仓库 V3Fusion</a>，保留所有候选、最近三档和每侧最高分。5,757,184 行为跨快照记录，同一水平可出现多次。前 29 根不输出。候选不够时不会从后续行情补值。</p>"""
html+=tbl(cov,'tf bars snapshots zones peaks three absent inside flips','周期 有效K线 检测快照 候选记录 峰值占比 每侧有三档 无候选侧 最近区含现价 转换候选')
html+="""
<p>短周期采用 M5 与 M15，中期采用 H1，较长周期采用 H4 与 D1。各自默认定位回看 250 根，历史评分最多 750 根，枢轴最多 500 根。原生窗口按根数计算，M5 的 250 根约 20 小时 50 分，D1 则约一个交易年。短周期不意味着只看最近几根。</p>
<p>采用清洗过的买卖价 OHLC 分项均值，最高最低为近似中价极值，Tick 次数代理活跃度。M5、M15 使用各自完整且开收无歧义的数据；H1、H4、D1 从 M5 按纽约 17 点收盘对齐。要求末根存在且覆盖至少 95%。H4 在 21、01、05、09、13、17 点结算，首段因休市为 3 小时。短日及缺失时段可能被排除。图中陈旧标志阈值依次是 10、30、120、480 分钟和 4 天。</p>
<p>同侧相邻快照的区域中心互为最近且不超过当前 0.35 ATR 时连续编号，长断档后重新开始。新区域与前一快照异侧区域接近、收盘已越过旧区且无同侧延续时记为转换候选。价格已经在最近区内的情况约三分之一，所以触及检验另选区外候选。</p>
<h2>二　源码审查与历史重绘检查</h2>
<p>对本地副本逐个核对 Git blob。原始 ATR 函数从第 15 根起把 15 项真实波幅之和除以 14。独立卷积验证偏差正好是多取的一根除以 14。保留原版，主地图只修正这一处计算。下表位置变化按同刻同侧最近中心的差除以修正版 ATR，排除一边缺失。</p>"""
atr=read('atr_check').rename(columns={'period':'tf'}).merge(load('version'),on='tf')
html+=tbl(atr,'tf median p95 medianChange p90Change overHalf','周期 ATR偏高中位数 偏高95分位 位置变化中位数 变化90分位 超0.5ATR比例')
html+='<p>五周期、十个年份、每年两个截点、两个版本共 200 次复算。将数据截断后重算 ATR、ZigZag 和候选区，与完整序列在同一时点仅取已确认枢轴的结果一致。抽查未发现后续数据改写历史输出。新快照中的区位可随行情移动或消失，不能把今天的水平画回过去当作当时已知。</p><p>V3 通过价格分布、收盘密度和枢轴生成候选，不足时可能用次高点补位。最终排序主要看历史可判事件数的对数与距上次触及的时间。历史守住统计对同根双触发优先判守住，不能直接当作概率。本研究独立用收盘先后验证，未启用任何模型训练或校准。</p>'
html+='<h2>三　触及和失效检验</h2><p>每个快照分别选择支撑和阻力。候选近边距离为 0.1 至 6 ATR，等待之后 6 根有效 K 线首次触及近边，跳空越过也记触及。冻结原区和当时 ATR。从触及当根到后续第 5 根，先收回近边外 0.5 ATR 记反弹，先收穿远边 0.1 ATR 记突破，否则未决。突破后再看 3 根，回到近边外记假突破。样本尾部不足 14 根一律排除。判据不对称，不能将 50% 当作盈亏平衡线。</p><p>下表为 2021–2025 年最近区，合并支撑与阻力。触及率按快照统计，结果按方法、方向与实际触及 K 线去重，保留触及前最后一份符合条件的快照。假突破率分母仅含已突破的案例。方向移动从触及收盘到第 5 根后收盘，支撑向上、阻力向下为正，单位 ATR。</p>'
html+=tbl(m.query("section=='late' and group=='near'"),'tf touchRate unique bounce broken pending fake moveATR','周期 触及率 去重触及 反弹 突破 未决 假突破率 方向移动')
html+='<h3>随机位置对照</h3><p>固定原区宽、方向和快照，在近边距离所在的 0.5 ATR 分箱内随机移动近边，最低为 0.1 ATR。固定种子，随机区可与原区重合。另设置近边恰为 1 ATR 的普通位置。不要求各方法同时触及。按月分块同步重采样 5,000 次，区间为反弹率差的 95% 描述区间。差值单位为百分点。</p>'
html+=tbl(d,'tf nearRate otherRate delta lo hi','周期 最近区 随机区 差值 下界 上界')
html+='<p>M5 最近区略低于随机区。其余四个周期的区间都包含零。该检验关注已触及后的价格行为，未计算成交成本或利润。</p>'
comp=rates('late').reset_index()
html+=tbl(comp,'tf near best fixed random'.replace('near ','nearRate '),'周期 最近区 最高分区 固定1ATR 随机区') if False else tbl(comp.rename(columns={'near':'nearRate'}),'tf nearRate best fixed random','周期 最近区 最高分区 固定1ATR 随机区')
html+='<p>最高分区在 M5、M15 看似略强。下面按年、支撑或阻力、距离和区宽再匹配最高分区与随机区，差异接近零。优势年只表示反弹率较高。</p>'+tbl(q,'tf delta years move','周期 最高分减随机(百分点) 优势年数 方向移动差ATR')
html+='<h3>分方向、分时段与断档敏感性</h3><p>前五年只作历史参照。连续子集要求未来 14 个有效间隔都不超过前述陈旧阈值。跨年分析按快照年份归属，另有完全同年统计。连续子集会排除大量跨休市记录。</p>'+tbl(d,'tf early nearRate support resistance continuous original','周期 2016至2020 2021至2025 支撑反弹 阻力回落 连续子集 仓库原版')
html+='<h2>四　多个周期重叠为何不一定更强</h2><p>只用其他四个周期均有足够历史且未过期的快照。与至少两个其他周期的同侧区域重叠为高共振，和零或一个周期重叠为低共振。先按年份、方向、距离分层，再加入区宽。距离每 0.25 ATR 一档，3 ATR 以上合并；宽度每 0.1 ATR 一档，1 ATR 以上合并。按每层较小组人数加权，匹配权重不是总交易笔数。下方为高减低反弹率，单位百分点。</p>'
html+='<svg viewBox="0 0 790 300"><text x="15" y="21" fill="#637793">■ 仅匹配距离、年份、方向</text><text x="330" y="21" fill="#007868">■ 再匹配区宽</text><path d="M15 126H778" stroke="#91a3b3"/>'
for i,r in enumerate(v.itertuples()):
 for n,(x,col) in enumerate([(r.before,'#637793'),(r.diff,'#007868')]):
  l=39+i*155+n*52
  html+=f'<rect x="{l}" width="42" y="{126-max(0,x*1000)}" height="{abs(x)*1000}" fill="{col}"/><text x="{l+21}" text-anchor="middle" y="{126-x*1000+(-6 if x>0 else 16)}">{100*x:+.2f}</text>'
 html+=f'<text x="{85+i*155}" y="283" text-anchor="middle">{r.tf}</text>'
html+='</svg>'+tbl(v,'tf weight before base rate diff low high','周期 匹配权重 未配宽度 低共振 高共振 校正差 下界 上界')
html+='<p>H1 高共振区原先平均宽约 0.45 ATR，指两组宽度之差。宽区域更容易重叠，也更难被收盘穿越远边。调整后差值从 +6.96 降至 +1.44 个百分点。随机区域也从 +4.24 降至 −0.12。2016–2020 年 H1 调整后约 +0.93。此处为事后诊断，区间按月重采样，固定分层权重。D1 匹配量少，尤其需要谨慎。</p>'.replace('高共振区原先平均宽约 0.45 ATR，指两组宽度之差','高共振区原先比低共振区平均宽约 0.45 ATR')
for name,title in [('peak','原始峰值与补位'),('converted','转换候选与其他位置')]:
 html+='<details><summary>'+title+'，同样匹配区宽与距离</summary>'+tbl(w[(w.factor==name)&w.late],'tf weight base rate diff low high','周期 匹配权重 参照组 目标组 差值 下界 上界')+'</details>'
html+='<h2>五　结论与可复核材料</h2><p>保留五周期的位置、距离、区宽和变化轨迹作为看图与结构研究工具。不能据此把触及等同于反转，也没有证据支持用同一套共振阈值直接开仓。后续如研究价格路径，应先与相同距离和宽度的普通区域比较。不要把区内未决、突破后收回与首次反弹混作一类。</p><p>2016–2025 年已多次研究，不能视作全新盲测。分块区间未校正多重检验。日线为 2,287 根合格聚合记录，不等同于完整交易日清单。跨休市跳空、报价不连续和 OHLC 内部路径都影响判断。本轮无 Tick 成交回测，不代表可实现收益。没有读取 2026 年行情。</p><p>两版合计 20,000 条独立循环抽查通过，另含 200 次截断复算。<a href="map.html">打开历史图</a>　<a href="all_metrics.csv">分年与分组表</a>　<a href="width.csv">宽度匹配</a>　<a href="guide.md">使用与复核说明</a></p></html>'
pd.concat([m.assign(version='atr14'),load('metrics',R).assign(version='repository')]).to_csv(R/'all_metrics.csv',index=False,encoding='utf-8-sig')
(R/'report.html').write_text(html,encoding='utf8')
print('OK',len(html),html.count('<table'))
