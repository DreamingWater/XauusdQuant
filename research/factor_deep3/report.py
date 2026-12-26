from guard import *
import numpy as np,pandas as pd,re
guard()
def read(k):return pd.read_csv(R/(k+'.csv'))
def table(df,cols='',names='',n=3):
    a=df[cols.split()].copy() if cols else df.copy()
    if names:a.columns=names.split()
    def fmt(v):
        if pd.isna(v):return '—'
        return f'{v:,.{n}f}' if isinstance(v,float) else str(v)
    return '|组别|'+'|'.join(map(str,a.columns))+'|\n|---|'+'---:|'*len(a.columns)+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(fmt,row))+'|' for i,row in a.iterrows())
q=read('trading')
a=read('scores')
pairs=read('pairs').query('h==2')
pairs.index=pairs.a+' − '+pairs.b
d=a[a.h==2].set_index('model')
annual=read('annual').pivot(index='model',columns='year',values='acc').loc[d.index]
wins=(annual.loc['Delta']>annual.loc[['Tplus','MSssl']].max()).sum()
def pivot(data,key):return data.pivot(index='model',columns='h',values=key).rename(columns={1:'1小时',2:'2小时',4:'4小时',0:'自动'})
h=pivot(a,'acc').loc[d.index]
h['两小时不重叠']=read('isolated').set_index('model').acc
value=q[q['mode']=='value']
direct=q[q['mode']=='direction']
m=value[value.h==0].set_index('model')
main=m.loc['Delta']
py=read('pnl_year')
py=py[(py['mode']=='value')&(py.model=='Delta')&(py.h==0)].set_index('year')
fac=read('increment')
r=fac.groupby(['fold','kind'])[['maxcorr','direct','adjusted','ret']].mean()
r.index=[str(a)+' '+b for a,b in r.index]
bench=read('dist_benchmark')
b2=bench[bench.h==2].set_index('model')
bb=bench[bench.model.isin(['History','Delta'])].copy()
bb.index=bb.model+' '+bb.h.astype(str)+'h'
cuts=read('cuts').query("model=='Delta'")
raw=q[q['mode']=='uncal'].set_index('model')
reload=read('reload')
seed=read('seeds').pivot(index='model',columns='seed',values='acc')
def figure():
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="580" viewBox="0 0 1150 580"><rect width="1150" height="580" fill="#f6f9fc"/><g fill="#23394e" font-family="Microsoft YaHei, sans-serif">']
    def txt(x,y,s,n=15,color='#23394e'):
        items.append(f'<text x="{x}" y="{y}" font-size="{n}" fill="{color}">{s}</text>')
    txt(32,43,'XAUUSD    /    三轮模型的两小时前推验证',27)
    txt(32,80,'2020—2025 年相同时点     ·     左侧按涨跌各占一半计分，右侧按每日首次方向信号成交',16)
    txt(32,128,'模型');txt(225,128,'平衡准确率偏离 50%（百分点）');txt(708,128,'平均每笔净收益（bp）')
    for x in [380,985]:items.append(f'<path d="M{x} 150 V510" stroke="#90a6b9" stroke-dasharray="4 4"/>')
    order=['Tplus','MSssl','Short','D1','D5','D20','Raw','Delta']
    t=direct[direct.h==2].set_index('model')
    for i,k in enumerate(order):
        y=180+i*44
        color='#0e6f69' if k=='Delta' else ('#bd6124' if i<2 else '#436790')
        txt(32,y,k,17,color)
        for x,v,scale,tx in [(380,d.at[k,'bal']-50,135/max(.5,(d.loc[order,'bal']-50).abs().max()),538),(985,t.at[k,'net'],265/max(1,t.net.abs().max()),1020)]:
            end=x+v*scale
            items.append(f'<rect x="{min(x,end)}" y="{y-16}" width="{abs(end-x)}" height="20" rx="3" fill="{color}"/>')
            txt(tx,y,f'{v:+.3f}',15,color)
    txt(32,546,'橙色为前两轮主模型，绿色为本轮去冗余模型。交易已扣点差和额外 3 bp，图中未使用净价值过滤。',15)
    (R/'comparison.svg').write_text(''.join(items)+'</g></svg>',encoding='utf8')
figure()
headline='**因子冗余有所降低，但未得到稳定的方向或盈利改善。** 主模型 Delta 两小时命中率 50.09%，前两轮主模型分别为 50.67% 和 50.23%。排序 AUC 升至 0.5125。校准后自动交易只在 2024–25 年触发，共 328 笔，全部四小时，平均净亏 5.98 bp。2026 年继续封存。'
factor_note='三折 36 个入选记录的最大基础相关均值从 0.710 降至 0.384，但与方向残差的平均相关由 0.00483 降至 0.00400，回报残差相关由 0.01533 降至 0.00548。去掉重复信息同时可能损失可预测成分，不能把相关下降直接当成新优势。'
direction_note='Delta 两小时 AUC 高于前两轮主模型，但预测上涨比例仅 31.2%，实际上涨约 51.7%。上涨命中率 31.9%，下跌命中率 69.5%。逐折 AUC 为 0.5187、0.5060、0.5105，按分数排序和按零分界做决策是两项不同任务。与 MSssl 的准确率差 −0.139 个百分点，与 Tplus 差 −0.575，均未通过。D5 在本轮的两小时方向准确率最高，继续增加至 20 日没有稳定增益。'
distribution_note='Delta 两小时分位损失从无条件的 7.845 降至 7.755，但 D1 更低，为 7.635。Delta 实际覆盖 75.61%，真实涨幅超出上界约 14.04%，高于名义 10%。盈利概率和净价值误差均差于校准年简单基准。分布学习对部分区间指标有用，对扣费后收益的估计仍不足。'
closing='优先处理方向分数偏移和净收益校准失稳，先用五日观察的轻量版本检验分年多空偏差及选择最大值后的实际校准误差。评估应同时报告不交易、固定时点和费用压力，不应在现有年份上反复寻找刚好盈利的阈值。暂不启用最终测试。'
text=f"""# XAUUSD 第三轮深度研究｜独立因子信息、历史长度与交易价值

{headline}

[事前约定](protocol.md) · [共同样本方向评估](scores.csv) · [交易表](trading.csv) · [收益分布](dist_benchmark.csv) · [逐因子检验](increment.csv)

![三轮横向比较](comparison.svg)

## 1　这次改变了什么

沿用前两轮的 2016–2025 开发行情，未读取 2026 行情。每次观察末端为 UTC 刻钟后一秒。基础窗口包含连续 8 个 15 分钟时点，25 个已知输入来自黄金报价、跨市场延迟收益、点差、更新强度和日历等。另由训练区 M15 聚合 2,580 个纽约交易时段（前日 18 时到当日 17 时），只取每分钟均有报价且无同毫秒冲突的 M15，按理论结束时刻严格向前取最近 1、5、20 个有合格行情的时段，周末和无覆盖日不补造。日级标记包括开收变化、高低幅度、路径波动、相对位置、报价更新与点差等十项。另加入每个跨度的区间回报、宽度、当前位置、波动与点差摘要。当天只用已知价格，不读取未结束时段的最高最低点。

112,751 个候选窗口中 112,018 个有足够历史。所有新模型在同样日期训练，排除早期预热样本，所有校准和评估时点均有历史。三折扩展划分如下。下一折允许纳入当时已结束的历史，每个验证时点仅计一次。

|增量搜索期|确认年|网络训练|有效训练数|门槛和价值校准|前推验证|
|---|---|---|---:|---|---|
|2016–17|2018|2016–18|33,015|2019|2020–21|
|2016–19|2020|2016–20|53,622|2021|2022–23|
|2016–21|2022|2016–22|77,087|2023|2024–25|

Tplus 为首轮扩展 Transformer，MSssl 为第二轮多尺度自监督主模型，Symbol 与 PatchSSL 为第二轮辅助对照。前两轮采用已存预测，复现原两小时交易结果。Short 为本轮短窗口控制，D1 / D5 / D20 分别加入 1、5、20 日序列及不超过该跨度的摘要。Raw 在 D20 上加入通过筛查的原始表达式，Delta 加入相同表达式的残差，为预设主模型。跨轮改变了任务与网络，输入的边际贡献应主要看本轮内部对照。

## 2　去冗余是否成功

每折由 25 个局部与 15 个历史摘要产生 2,340 个候选，包含两两乘积及双向幅度交互。A | B 表示 A 乘 tanh(|B|)。三折使用同一候选库。仅按 2016 年合格样本标准化搜索输入。基础投影包括常数项、40 项输入与其 tanh 绝对值变换。对每个发现年份（从 2017 年开始）只用此前样本拟合岭投影，在下一年同时获得候选和目标残差。目标为两小时方向及截尾至 ±80 bp 的回报。两项残差相关按 65% 和 35% 混合，取年均绝对值减 0.45 倍年际标准差。首折只有一个评分年，无法惩罚年际波动。

取前 96 名，用整个发现期重拟合投影。要求确认年两项目标残差相关都保持发现方向。三折分别有 58、31、25 条通过，按发现期残差两两绝对相关低于 0.60 贪心取 12 条。筛选不涉及校准和评估年。网络阶段对输入按各折训练集重新标准化并截断至 ±5。

{table(r,names='最大基础相关均值 方向相关 方向残差相关 回报残差相关',n=5)}

最大基础相关是评估期每个因子与 80 项非常数投影输入之间绝对相关最大值的平均。其余列均按发现方向调整符号。相关降低与可预测性需要分别检验。残差只针对这组函数，不能保证完全独立。

{factor_note}

## 3　方向判断

{table(h,n=3)}

按全时点毛收益符号，零收益沿用前两轮记为未命中。固定 UTC 04、07、10、13 时整后一秒抽样的两小时窗口互不重叠。Long 始终报涨，没有区分能力。AUC 计算排除平盘。所有百分数均以 100 为满分。

{table(d,'n acc bal auc up down long_pct','两小时时点 命中% 平衡% AUC 涨命中% 跌命中% 预测涨%',4)}

{table(annual,n=2)}

{table(pairs,'gain low high wins','命中差百分点 下界 上界 优胜年数',4)}

按共同时间做配对差，24 个自然季度整块重采样 20,000 次。前两项各用双侧 97.5% 区间，其余为探索性 95%。方向验收要求两项下界均正和至少四年同时超过两个基线。本轮同时超过的年份有 {wins} 年。全时点标签重叠，不能按独立交易解释，季度样本数也有限。

{direction_note}

两个固定随机种子的独立两小时命中率如下。主结果先等权平均两个种子的网络输出，没有挑选优胜种子。

{table(seed)}

## 4　联合收益分布学习

网络用 32 维时间标记、两个 4 头 Transformer 编码层和联合预测头，三个期限各输出方向、毛收益 10/50/90 分位、做多和做空盈利概率及两个成本后净价值。以中位数加减正距离避免分位交叉。损失为方向交叉熵 + 0.5 分位损失 + 0.5 盈利交叉熵 + 0.15 净价值均方误差，收益除以 30 训练。AdamW，学习率 0.0008，权重衰减 0.02，批量 1,024，五轮，梯度裁剪 1。收益标签均用真实双边报价。方向和净价值是不同输出。

History 是各校准年的无条件经验分布，评估期不更新。分位损失、概率 Brier 和净价值 RMSE 越低越好。名义 80% 区间须同时看覆盖与宽度。净价值和盈利概率指标将多空等权，使用校准前的网络输出。前两轮无同定义的完整分布输出，不伪造跨轮分数。

{table(bb,'pinball coverage width low high mae profit_brier value_rmse','分位损失 覆盖% 宽度bp 下尾% 上尾% 中位绝差bp 盈利Brier 价值RMSE',4)}

{table(b2,'pinball coverage width direction_brier profit_brier value_rmse','两小时分位损失 覆盖% 宽度bp 方向Brier 盈利Brier 价值RMSE',4)}

{distribution_note}

## 5　固定方向规则，直接比较前两轮

每折用校准年绝对方向得分的 90 分位，之后每日只取首次超过者，按分数符号下单。每个期限独立测试，不能将各组相加。UTC 决策后严格下一笔报价进入，1、2、4 小时到期再取下一笔，最长等待 60 秒，全部已闭合交易同一 UTC 日结束。未决排除且不补单，其盈亏未知。多头 Ask 买 Bid 卖，空头相反。以进场中间价为分母，固定名义，1 bp=0.01%。额外成本 3 bp 为假设，不是账户实测费率。没有以观察期替代持仓期。前两轮 1、4 小时由存档预测按同一规则补测。

{table(pivot(direct,'net'))}

{table(direct[direct.h==2].set_index('model'),'n miss gross only net win pf years','两小时闭合 未决 毛bp 仅点差 净bp 胜率% PF 盈利年')}

**五日观察、四小时持仓**是方向组最接近盈亏平衡的探索结果。共 1,124 笔，毛收益 +3.917 bp，仅扣点差 +1.865 bp，计额外费用后 −1.135 bp，季度区间 [−3.595,+1.230]。同刻固定做多 −4.937 bp。2020 和 2021 年均值 +3.45、+1.55，随后四年依次 −3.37、−2.93、−1.82、−3.41。表现不稳定，不能按本轮最优行替代主模型。各项未决与压力测试详见交易表。Delta 四小时方向组有三笔未决，自动价值组无未决。

## 6　能否正确判断值得交易

先在各折校准年按期限及多空分别拟合实际净收益对预测净收益的直线，斜率限制在 [0,1]，截距使校准均值相等。每个期限取两侧较高者，必须同时大于零及校准年最佳侧的 90 分位数。固定期限独立测试。主策略取一天中首次有合格选择的时点，在合格的多空与期限中选最高净值，绝不向后挑当天最高点。没有通过则全天空仓。下表显示每笔净 bp，— 表示没有成交。

{table(pivot(value,'net'))}

{table(m,'n miss expected gross net win years one two four','自动闭合 未决 预测净bp 毛bp 实际净bp 胜率% 正收益年 1时 2时 4时')}

{table(py,'n expected net sum_bp','主策略笔数 预测净bp 实际净bp 合计bp')}

2020–23 对应的两折，各侧校准斜率均缩至零且均值为负。2024–25 一小时始终不合格，两小时出现 442 个合格时点覆盖 36 日，四小时出现 5,198 个时点覆盖 328 日。独立重算六个选项的优先级后，确认每日首次可选时点全部落在四小时。两小时单独执行只有 36 笔，全为做空；2024 年 5 笔平均 +19.02 bp、2025 年 31 笔平均 −3.26 bp，整体 −0.16 bp，不能视作稳定结果。见[选择审计](choice_check.csv)。

主策略预估 +1.277 bp、实际 −5.977 bp，偏差约 7.25 bp。86.3% 做空，同刻固定做多 −1.11 bp。仅扣点差 −2.977 bp，延后 30 秒 −6.095 bp，额外费用翻倍 −8.977 bp。季度区间 [−12.18,−0.54]，仅八个季度活跃，区间受有限观测影响。选择多个含误差的预测中最大者可能放大乐观偏差。未做校准、只要求原始预测为正时，Delta 闭合 1,532 笔，另 2 笔未决，实际每笔 −3.72 bp，减少交易没有改善每笔结果。

预设盈利门槛为至少 300 笔、无未决、至少五个盈利年、PF≥1.2、季度区间下界正、延迟和费用翻倍仍正。没有通过的组合。分年和合计 bp 均为固定名义统计，不代表账户复利。

## 7　复核与下一步

使用 RTX 4060 Laptop GPU，PyTorch 2.11.0+cu128。36 份权重重载，含校准年共复算 {int(reload.n.sum()):,} 行，最大绝对差 {reload.error.max():.3g}。独立重建因子数值和自动策略，验证输入哈希、日期边界、日级可用时间、分位顺序、双边开平价、当日退出和每日唯一性。没有重读十年全部原始 Tick，不据此声称原始行情完全无缺口。既有开发样本经过多轮探索，其他比较不作独立最终检验。

{closing}

[训练](train.py) · [搜索](mine.py) · [分布与校准](forecast.py) · [交易](trade.py) · [独立选择复查](selection.py) · [权重复算](verify.py) · [候选首折](search2020.csv) · [第二折](search2022.csv) · [第三折](search2024.csv) · [逐笔](trades.parquet) · [逐年](pnl_year.csv) · [区间与配对](pairs.csv) · [校准系数](cuts.csv) · [预测存档](forecast.parquet)
"""
import xml.etree.ElementTree as ET
ET.parse(R/'comparison.svg')
assert not q.passed.any()
for link in re.findall(r'\]\(([^)]+)\)',text):assert (R/link).is_file(),link
(R/'REPORT.md').write_text(text,encoding='utf8')
pd.DataFrame([dict(file=f.name,sha256=sha(f)) for f in sorted(R.iterdir()) if f.is_file() and f.name!='hashes.csv']).to_csv(R/'hashes.csv',index=False)
guard()
print('verified',len(text),wins)

