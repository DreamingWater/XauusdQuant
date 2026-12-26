from evaluate import *
import re
guard()
def csv(k):return pd.read_csv(R/(k+'.csv'))
r=csv('results').set_index('book')
segments=csv('segments')
p=r.loc[PRIMARY].copy()
assert not p.pass_gate.any()
def pivot(field):
    return segments.query('field==@field').pivot(index='book',columns='value',values='net').loc[PRIMARY]
annual=pivot('year');annual.to_csv(R/'annual.csv')
state=pivot('state')
state.columns=['下跌','震荡','上涨','转折候选','未知']
state.to_csv(R/'regime.csv',encoding='utf-8-sig')
decay=csv('decay').pivot(index='book',columns='seconds',values='net').loc[PRIMARY]
decay.columns='10秒 30秒 1分 5分 15分 30分 1时 2时 4时'.split()
corr=csv('lag_profile').query("year=='all'").pivot(index='key',columns='period',values='corr')
assert (decay<0).all().all() and (p.no_extra<0).all()
def table(a,n=2):
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,float):return f'{x:,.{n}f}'
        return str(x)
    return '|分组|'+'|'.join(map(str,a.columns))+'|\n|---|'+'---:|'*a.shape[1]+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(fmt,row))+'|' for i,row in zip(a.index,a.astype(object).values.tolist()))
def tab(a,cols,names,n=2):
    z=a[cols.split()].copy()
    z.columns=names.split()
    return table(z,n)
names=['黄金报价不平衡','白银','白银 + Tick','欧元','欧元 + Tick','日元','日元 + Tick']
title=[k+' '+n for k,n in zip(PRIMARY,names)]
p['pct']=p.coverage*100
s=csv('slots').set_index('key').loc[PRIMARY]
d=pd.read_parquet(R/'outcomes.parquet')
ab=[]
for k in PAIRS:
    base=d[d.book==k]
    ok=base[base.valid]
    keep=ok[ok.confirmed]
    ab.append(dict(k=k,A=r.at[k,'control'],B=r.at[k,'pair'],C=r.at[k+'T','control'],D=r.at[k+'T','pair'],
        eligible=len(ok),reject=len(ok)-len(keep),filtered=len(keep),lost=len(base)-len(ok),
        agree=keep.net.mean(),disagree=ok[~ok.confirmed].net.mean()))
ab=pd.DataFrame(ab).set_index('k')
ab.to_csv(R/'abcd.csv')
def figure():
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="1190" height="565" viewBox="0 0 1190 565"><rect width="1190" height="565" fill="#f7fafc"/><g font-family="Microsoft YaHei, sans-serif" fill="#143047">']
    def t(x,y,v,n=15,color='#143047',anchor='start'):
        items.append(f'<text x="{x}" y="{y}" font-size="{n}" text-anchor="{anchor}" fill="{color}">{v}</text>')
    t(28,44,'黄金日内研究    /    2 小时主检验',25)
    t(28,78,'各年每笔净收益（bp）',17)
    t(887,78,'十年均值与校正区间',17)
    for j,y in enumerate(annual.columns):t(233+j*63,116,y,14,anchor='middle')
    for j in [-8,-6,-4,-2,0]:
        xx=1120+j*28
        items.append(f'<path d="M{xx} 126v329" stroke="#a1acb4" stroke-width="{1 if j else 2}"/>')
        t(xx,116,j,14,anchor='middle')
    for j,k in enumerate(PRIMARY):
        y=151+47*j
        t(24,y+5,title[j])
        for i,v in enumerate(annual.loc[k]):
            xx=233+63*i
            color='#9d3432' if v<-7 else '#d66b52' if v<-5 else '#f0b7a4' if v<-3 else '#f5ded1' if v<0 else '#80c9ba'
            items.append(f'<rect x="{xx-30}" y="{y-21}" width="60" height="42" rx="3" fill="{color}"/>')
            t(xx,y+5,f'{v:.1f}',14,'white' if v<-5 else '#162a39','middle')
        v=p.loc[k]
        items.append(f'<path d="M{1120+v.low*28} {y}H{1120+v.high*28}" stroke="#225779" stroke-width="3"/><circle cx="{1120+v.net*28}" cy="{y}" r="6" fill="#16374f"/>')
    t(28,503,'红色表示亏损，绿色表示盈利。每行独立，不合并收益。报价不平衡组与三种跨市场信号及其联合组均未通过验收。',15)
    t(28,535,'2016—2025    /    历史双边报价 + 往返 3 bp 假设    /    40 个自然季度重采样 20,000 次，按七项主检验校正',14,'#52697a')
    (R/'overview.svg').write_text(''.join(items)+'</g></svg>',encoding='utf8')
figure()
text=f"""# XAUUSD 专项研究｜报价微观结构与跨市场价格传导

**2016—2025 年没有发现达到预设标准的稳定盈利规律。** 黄金报价、三条外部信号与三条联合规则共七个主组，2 小时净均值都低于零，即使只扣历史点差仍全部亏损。七组乘九个期限的 63 个均值也全部低于零。结论限于本次信号、时间戳、成本与样本，不否定所有微观结构规律。

[预设口径](protocol.md) · [实验总表](results.csv) · [A/B/C/D 对照](abcd.csv) · [各时点传导](lag_profile.csv) · [成交记录](outcomes.parquet) · [数据检查](verification.md)

![各年净收益与区间](overview.svg)

## 1　先看盘中信息是不是领先

数据来自原项目开发区黄金 Bid/Ask、[白银 M5](https://huggingface.co/datasets/bunqi/OANDA_XAGUSD_Silver/tree/a4228cf84dc277d0d0fa2cb3926036f26a597643/5)、[EURUSD M5](https://huggingface.co/datasets/bunqi/OANDA_EURUSD_EURUSD/tree/dfe276cc646748bc959aea1eece17f5eaafc69dc/5) 和 [USDJPY M5](https://huggingface.co/datasets/bunqi/OANDA_USDJPY_USDJPY/tree/d2082fac650f3cf5e05c2d9224f26dee0be3bf65/5)。外汇新增 240 个月度分片。没有宏观事件、新闻、利率或模型输入。日元使用 USDJPY 变动的相反数，使正号表示日元走强。欧元与日元不能替代美元指数。没有使用期货、订单簿或未经验证的美元指数分钟序列。

外部报价只到五分钟。若决策在 10:00:01，取结束于 09:55 的外部 15 分钟变化，留一根 M5 作为延迟。下表使用全部有数据的历史时点计算 Pearson 相关。同期黄金用同一 15 分钟收盘变动，等待列用其后五分钟，未来列用决策后第一笔中间价至对应时间的变动。样本有重叠，仅用于描述。

{tab(corr,'same15 wait5 60 300 900 1800 3600 7200','同期15分 等待5分 未来1分 未来5分 未来15分 未来30分 未来1时 未来2时',4)}

同期相关强，等到外部数据保守可用时，三种市场对未来两小时的线性相关绝对值均小于 0.014。既不能据此认定秒级传导不存在，也不能把同期上涨当成能提前成交的信号。以下事件检验进一步检查异常行情是否例外。

## 2　报价和跨市场事件如何定义

- 黄金 T 取决策前 60 秒中间价上调次数减下调次数，再除以两者之和，相同价格不计。至少 10 次非零变化，末笔不超过 5 秒，窗口内相邻报价间隔不超过 10 秒。绝对值达到 0.20 时沿符号交易。报价更新不等于主动买卖量。
- X 沿用上次白银事件，外部 15 分钟绝对变化超过此前 480 个刻钟样本的 95 分位，黄金最近 15 分钟绝对变动小于外部冲击的三分之一。E、J 另用历史黄金与对应外汇绝对收益中位数之比换算冲击尺度。至少 360 个已完成历史观测，当前观测不参与阈值。X、E 同向，J 反向于 USDJPY。
- XT、ET、JT 在原事件时间检查 Tick 方向是否一致，仍要求有效报价，确认只看符号，不要求 0.20。只取每天首个外部事件，未确认也不补做其他机会。独立 T 用强度门槛，因此不能直接拿 T 的均值代表联合组对照。
- 工作日 UTC 02:00 至 15:00 每刻钟收盘后一秒判断。黄金 Tick 严格早于决策，执行严格晚于指令，最多等 60 秒。多单 Ask 进 Bid 出，空单反向。未能在退出指令前完成入场的秒级样本排除。基准额外扣往返 3 bp，1 bp 为入场中间价万分之一。固定名义逐笔相加，未使用杠杆或复利。没有实际佣金和滑点账单，不能将假设当作经纪商实收费用。

## 3　七个独立及联合主检验

{tab(p.set_axis(title),'n gross spread no_extra net win pf years','平仓 毛bp 点差 仅扣点差 净bp 胜率% PF 盈利年')}

七组共 9,820 条已平记录，覆盖 7,184 个不同决策时刻和 2,539 个日期。联合组是外部组子集，不能把记录数当成独立样本总量。主组两小时没有未决。控制组、诊断组与其他退出期限仍有缺口。

{tab(p,'early late delay double reverse low high','前五年 后五年 延迟30秒 附加费翻倍 同点反向 下界 上界')}

前五年和后五年各组都亏损。延后下单 30 秒保持原到期时间不变，仍无法盈利。即使改成反向也没有稳定优势。表中区间为净均值的校正区间。JT 的区间包含零，不能把负的样本均值当作确定的总体效果。

## 4　联合信号有没有增量

A 是与外部事件配对的无事件时刻，B 是相应的外部事件。D 为外部事件再用黄金 Tick 同向确认，C 为与 D 匹配的无该外部事件但有同向报价确认的时点。控制单沿用对应事件方向。A/B 与 C/D 各自在同一对内比较，不用两套不同样本的均值直接计算交互作用。

{tab(ab,'A B C D eligible filtered reject lost','A普通 B外部 C仅确认 D联合 有效Tick 通过 未通过 质量不足')}

同年同季、同一 UTC 刻钟、不同日期，按前一小时相对波幅、刚结束 15 分钟绝对变动及点差的对数距离匹配。波幅比例在 1/2 至 2 之间，变动加 1 bp、点差加 0.1 bp 后比例在 1/3 至 3 之间。按事件时间顺序，每组对照日期只使用一次。可能匹配到同季度较晚日期，只用于归因，不参与开仓。T 的对照为有效但未达强度门槛的报价。非事件指当前没有该信号，不保证没有其他市场变化。

{tab(p,'n_pair pct pair control delta dl dh','配对 覆盖% 事件 对照 净差 下界 上界')}

白银联合相对 C 每笔改善约 0.91 bp，日元改善约 0.66 bp，欧元恶化约 1.60 bp。所有配对区间均跨零。白银 B 有一条控制单到期无有效报价，主记录保留，该对不计增量。

### 固定保留笔数后再比较

下表在同季度、同 UTC 小时和同方向内，以全部外部事件净值均值乘以联合组保留数求期望。保留样本本身在池中，只有一个候选的层没有区分力。此项检验少交易是否足以解释差异，不作为可提前知道的收益。

{tab(p.loc[['XT','ET','JT']],'n distinct net equal inc il ih','保留 同层至少两笔 实际 等频外部 增益 下界 上界')}

三组增量均未得到可靠支持。未通过方向确认但报价质量合格的白银、欧元、日元组每笔分别为 −4.04、−3.98、−3.40 bp，均好于直接比较时的确认组。日元分层后为正增益，说明时段和方向分布会改变结论。

## 5　跨年份和市场状态稳定性

{table(annual)}

{table(state)}

市场分类沿用第八轮纯金价规则。20 日位移相对日波动乘 √20 小于 0.65 归震荡，位移较大但 5 日反向归转折候选，其他按方向分类。仅取决策时或之前 12 小时内已知观察，664 条主记录没有可用状态，单列未知。28 个已知状态组合仅两个为正，均与日元转折候选有关。

- J 在转折候选的 183 笔平均 +0.42 bp，前五年 +5.00，后五年 −2.48。
- JT 在该状态的 72 笔平均 +3.50 bp，前五年 +10.38，后五年 −0.16。仅四年为正，累计 +252.00 bp，去最佳年份降至 −36.89 bp；相对其配对 C 约 −0.53 bp。没有重复优势。未知状态的正值不作为信号。
- 详见[每年、每小时、方向及状态统计](segments.csv)和[状态稳健性](states_detail.csv)。

## 6　缩短期限、改变筛选条件能否改善

下表为各期限已闭合交易平均净 bp。短期限要求进场早于平仓指令，分母可能不同，详见[期限明细](decay.csv)和[异常记录](exceptions.csv)。

{table(decay)}

以下只作诊断。Multi 要求 10、60、300 秒同向且十秒至少三次变化，Fast 要求近一分钟更新速率超过之前四分钟的两倍，Eff 要求同向位移达到总路径的 30%，Recover 要求一分钟峰值点差至少是末值两倍。Asym 按买卖两侧方向变化计数之差除以更新数，绝对值门槛 0.10。lag 三组额外等待五分钟。

{tab(r.loc[['Multi','Fast','Eff','Recover','Asym','lagX','lagE','lagJ']],'n unknown net no_extra delay years','平仓 未决 净bp 仅点差 延后 盈利年')}

Fast 仅扣点差后约剩 0.24 bp，远低于假设的额外成本。Recover 一小时均值约 +0.47 bp，但仅 53 笔闭合，另有一笔未决，仅三年盈利，剔除最高五笔后合计约 −350.50 bp。该局部结果没有通过独立验证。

另从 UTC 02:00 起每隔 135 分钟检查一次，避免两小时持仓在同组内重叠。各组仍亏损，说明每天只取首次信号并非亏损的唯一原因。

{tab(s,'n excluded gross spread net years','笔数 排除 毛bp 点差bp 净bp 盈利年')}

## 7　结论与后续决策

1. 报价方向有时对应微弱的正向价格漂移，但无法覆盖双边报价成本。先检验可成交价上的收益，再考虑复杂特征。
2. 白银与黄金同时变化明显。现有 M5 数据无法区分秒级先后，不能据此做抢先交易。若继续，最有信息价值的是在小段开发数据上核对同步双边 Tick、接收时间和实际成交滑点。若仍无法覆盖成本，就停止该方向。
3. 本轮没有候选进入模型训练或最终测试。十年数据已用于多轮探索，分段与重采样都不能取代独立样本。报价不保证成交，未验证订单深度、排队、拒单或真实账户收费。各组会重叠，累计 bp 不能直接当成账户回报。

[逐年表](annual.csv) · [状态表](regime.csv) · [固定时钟](slots.csv) · [处理脚本](ticks.py) · [事件构造](design.py) · [收益核算](evaluate.py) · [复核脚本](verify.py)
"""
(R/'verification.md').write_text("""# 数据与结果复核记录

- 黄金 2016-01 至 2025-12 共 120 个月，原始 578,307,839 条，另计已有补片 9 条。同毫秒报价一致，计算时去掉重复 86,743,303 条，保留 491,564,545 条。未修改源文件。[月度记录](months.csv)
- 外汇 240 个月度分片，EURUSD 744,644 根，USDJPY 745,022 根，另有原项目白银 694,552 根 M5。[外汇清单](fx_manifest.csv)
- 131,608 个候选时点，115,274 个通过报价质量筛选。七主组 9,820 条，覆盖 7,184 个不同时点、2,539 个日期。不同组有交集。七主组两小时均无未决，白银配对对照有一条未决。无未决仅描述入选事件，不能证明连续十年每秒都没有缺口。
- 独立对比原网格的报价、时间或缺失标识，共 1,052,864 项。另用 pandas 对 2016-02、2019-07、2022-09、2025-11 共 120 个窗口重算报价不平衡。四次截断数据复核末尾 50 个时点的外部信号。均通过。
- 核对含诊断组共 24,420 条记录的时序、配对、九期限成本恒等式和年度汇总，检查首次触发和联合组从属关系。原白银 1,933 次事件时间与净收益复现。检查范围见 verify.py。
- 文件摘要见 hashes.csv。只核对计算所用数据及输出，未做磁盘修复或全盘扫描。""",encoding='utf8')
import xml.etree.ElementTree as ET
ET.parse(R/'overview.svg')
for link in re.findall(r'\]\(([^)]+)\)',text):
    assert link.startswith('https://') or (R/link).is_file(),link
(R/'REPORT.md').write_text(text,encoding='utf8')
pd.DataFrame([dict(file=f.name,sha256=sha(f)) for f in sorted(R.iterdir()) if f.is_file() and f.name!='hashes.csv']).to_csv(R/'hashes.csv',index=False)
guard()
print(len(text),'OK')

