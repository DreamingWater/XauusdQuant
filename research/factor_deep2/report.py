from guard import *
import pandas as pd,numpy as np,re
guard()
def read(name):return pd.read_csv(R/(name+'.csv'))
order=['Long','Tbase','Tplus','Symbol','MSbase','MSgp','MSgate','MSssl','Patch','PatchSSL']
def pivot(name,idx,col,value):return read(name).pivot(index=idx,columns=col,values=value)
direc=read('direction').query("h==2").set_index('model').loc[order]
main=direc.loc['MSssl'];old=direc.loc['Tplus']
ann=pivot('direction_year','model','year','acc').loc[order]
pnl=pivot('annual','model','year','net').loc[order[1:]]
q=read('summary').set_index('model').loc[order[1:]]
b=q.loc['MSssl'];prev=q.loc['Tplus']
seed=pivot('seed','model','seed','acc')
ctr=read('contrast')
ctr.index=ctr.test+' − '+ctr.control
isolated=read('nonoverlap').set_index('model').loc[order]
horiz=pivot('direction','model','h','acc').loc[order]
horiz['nonoverlap']=isolated.acc
gp=read('forward')
gp['absolute']=gp.discovery.abs()
gp['same']=gp.same.astype(float)
g=gp.groupby(['fold','keep']).agg(n=('same','size'),initial=('absolute','mean'),confirm=('confirm','mean'),forward=('forward','mean'),same=('same','mean'))
g.index=[str(i)+(' 保留' if keep else '剔除') for i,keep in g.index]
swap=pivot('swap','clock','side','net')
conf=read('confidence').query("model=='MSssl'").set_index('band')
reload=read('reload')
def table(df,cols='',names='',n=3):
    a=df[cols.split()].copy() if cols else df.copy()
    if names:a.columns=names.split()
    def fmt(v):
        if pd.isna(v):return '—'
        return f'{v:,.{n}f}' if isinstance(v,float) else str(v)
    return '|组别|'+'|'.join(map(str,a.columns))+'|\n|---|'+'---:|'*len(a.columns)+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(fmt,row))+'|' for i,row in a.iterrows())
def visual():
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="615" viewBox="0 0 1100 615"><rect width="1100" height="615" fill="#f4f7fb"/><g font-family="Microsoft YaHei, sans-serif" fill="#14324a">']
    def label(x,y,s,size=15,c='#14324a'):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}">{s}</text>')
    label(32,45,'XAUUSD    /    两小时方向与交易收益',26)
    label(32,78,'2020–2025  前推验证     ·     橙色为上一轮主模型，深蓝为本轮预设主模型。',16)
    label(36,125,'模型');label(203,125,'平衡准确率较 50% 的差值（百分点）');label(691,125,'每笔平均净收益（bp）')
    for x in [380,955]:lines.append(f'<path d="M{x} 145 V535" stroke="#8ca5b6" stroke-dasharray="3 4"/>')
    for i,k in enumerate(order[1:]):
        y=170+41*i
        c={'Tplus':'#c56422','MSssl':'#164f82'}.get(k,'#53888c')
        label(36,y,k,16,c)
        for x,val,sc in [(380,direc.at[k,'bal']-50,120/max(1,(direc.bal-50).abs().max())),(955,q.at[k,'net'],230/max(1,q.net.abs().max()))]:
            end=x+val*sc
            lines.append(f'<rect x="{min(end,x):.2f}" y="{y-15}" width="{abs(end-x):.2f}" height="18" rx="2" fill="{c}"/>')
            label(530 if x==380 else 989,y,f'{val:+.3f}',15,c)
    label(32,570,'平衡准确率给上涨和下跌相同权重。净收益使用实际买卖报价，并假设往返额外费用为 3 bp。',15)
    label(32,594,'各组执行时点不同。图中差异不代表统计显著，配对区间见正文。',14)
    (R/'comparison.svg').write_text(''.join(lines)+'</g></svg>',encoding='utf8')
visual()
joint=(ann.loc['MSssl']>ann.loc[['Long','Tplus']].max()).sum()
ok=(ctr.iloc[:2].low>0).all() and joint>=4
verdict='**本轮没有证据表明方向预测出现稳定改善。** 预设多尺度自监督模型落后于上一轮主模型。符号回归的方向结果在本轮最好，但增量区间跨过零。新模型中每笔净收益最高的 PatchSSL 仍亏损，且落后于上一轮 Tplus。保留权重用于复核，不开启 2026 年测试。'
direction_note='MSssl 对下跌的识别率从 Tplus 的 37.60% 提高至 45.93%，同时上涨命中率从 62.91% 降至 54.28%。两类平均也略降。恒多利用了这段样本涨多跌少的特点，不具备识别下跌的能力。Symbol 相对 Tplus 命中率高 0.394 个百分点，探索性区间 [−0.453, +1.254]。它在固定时钟的 5,952 个不重叠时点也有 51.34% 命中率，但不能据此判定已经有效。'
ssl_note='多尺度加入全部遗传因子后下降 0.191 个百分点，跨期筛查挽回 0.019 个百分点。掩码预训练对多尺度和 PatchTST 命中率分别改变 −0.180、−0.089 个百分点，区间均跨零。PatchSSL 每笔比 Patch 少亏 1.06 bp，因交易时间也变动，不能把这解释为方向提升。短序列仅四个双步块，重建局部数值所需的信息未必能预示未来两小时。'
trade_note='在 MSssl 的 1,370 个时点改用旧方向，净值从 −4.16 改善到 −3.80 bp。在 Tplus 的 1,365 个时点改用新方向，净值从 −3.57 降至 −4.73 bp。新方向在两个时点集合上都更弱。MSssl 对同刻固定做多的差额 +0.915 bp，区间跨零。它仅在 2020 年为正，2021 至 2023 年毛收益也连续为负；2024 年毛收益转正但仍未覆盖全部费用。'
closing='本轮不建议为同一组输入继续扩大网络或做大规模阈值调优。若继续，优先让搜索以训练内扣除基础特征后的增量为目标，再与简单的近期涨跌基线进行同刻比较。该建议来自事后分析，需要另行预设与验证。保留本轮完整失败结果，避免以探索性赢家替代主模型。'
text=f"""# XAUUSD 第二轮深度学习研究｜遗传因子、分块与多尺度建模

{verdict}

主模型 MSssl 与上一轮 Tplus 的全时点两小时命中率分别为 {main.acc:.3f}% 和 {old.acc:.3f}%，差 {main.acc-old.acc:+.3f} 个百分点。逐年同时超过 Tplus 与固定做多的有 {joint}/6 年。方向门槛{'通过' if ok else '未通过'}，盈利门槛{'通过' if b.passed else '未通过'}。每笔平均净收益变化 {b.net-prev.net:+.3f} bp。全时点指标和每日交易指标使用不同分母。

![两轮模型对比](comparison.svg)

## 1　比较口径

[预设方案](protocol.md)在本轮训练前写入。沿用上一轮开发集和交易规则，逐点读取保存的上一轮预测，并核对上一轮两组交易汇总。没有再挑一次基线。2016–2025 全部属于历史开发数据，2026 行情未读取。校准年与前一折评估期有交集，但每次预测只依赖此前数据，评估时点各出现一次。各年份曾供项目其他轮次研究，不视作独立最终测试。

|评估年|遗传发现期|因子确认年|神经网络训练期|门槛校准年|
|---|---|---|---|---|
|2020–21|2016–17|2018|2016–18|2019|
|2022–23|2016–19|2020|2016–20|2021|
|2024–25|2016–21|2022|2016–22|2023|

输入来自既有开发集 131,608 个报价时点。连续八个同日 15 分钟观察构成 112,751 个序列，含黄金、延迟可见的白银和外汇收益、报价更新、点差、日历时间及缺失等 25 项。三个训练折分别 33,743、54,350、77,815 个三期限标签齐全的序列。决定是否下单不使用未来是否能成交。标准化和缺失填补只拟合遗传发现期，按训练段内截取的样本确定掩码预训练窗口。未引入宏观事件、新闻或外部预训练权重。

|名字|用途|
|---|---|
|Long|每个时点预测上涨，交易模拟中同刻做多另算|
|Tbase / Tplus|上轮基础 / 自动挖掘 Transformer，预测毛收益，单种子|
|Symbol|16 条表达式输出的岭回归组合，发现期拟合三个方向符号|
|MSbase / MSgp|多尺度分类器，基础 / 加入 16 条遗传表达式|
|MSgate / MSssl|加入跨期筛查 / 再加入掩码自监督，本轮主模型为后者|
|Patch / PatchSSL|相同筛查输入，通道独立分块编码，无 / 有掩码自监督|

## 2　首先判断是否更会分多空

两小时使用 {int(main.n):,} 个共同可核算时点。方向按两小时中间价变化，零变动 {int(main.zeros)} 个，沿用上轮计为未命中。平衡准确率对涨跌各给一半权重，AUC 排除零变动。最后一列为预测分数和实际收益的 Pearson 相关。恒多的分数无方差。

{table(direc,'acc bal auc positive up down ic','命中% 平衡% AUC 预测涨% 上涨命中% 下跌命中% 相关',4)}

{direction_note}

### 同时间配对的命中率差，单位为百分点

{table(ctr,'delta low high wins','差额 下界 上界 优胜年数',4)}

每次整季有放回抽取 24 个自然季度，重复 20,000 次，保留季度内重叠。前两项是预设比较，各用 97.5% 双侧区间，其余为探索性 95% 区间。季度数量有限，没有覆盖多轮历史搜索和跨季度相关的全部不确定性。模型同时优于上一轮和恒多至少四年、且前两项下界均正，才通过方向门槛。

{table(ann,n=2)}

### 期限与随机种子

{table(horiz,names='1小时 2小时 4小时 2小时不重叠',n=3)}

不重叠检查固定 UTC 04、07、10、13 时整后 1 秒，共 {int(isolated.n.iloc[0]):,} 个时点，间距超过两小时。其他全时点准确率包含重叠标签，不能逐条当成独立证据。

{table(seed,n=3)}

每折两个固定种子，表中为各自两小时命中率。先平均方向原始分数，再作主判断，未选表现更好的种子。上一轮与本轮同时改变目标、因子、网络和种子数，差异无法全部归因于架构。

## 3　符号回归与跨期失效识别

每折随机生成初始树，8 代各 256 条新表达式。每代选 48 条精英，子树交叉、替换和突变，限制 2–15 个节点。算子含加减乘、保护除法 a/(1+|b|)、最大最小、绝对值、tanh 与带符号 log1p。以各发现年两小时方向相关系数均值绝对值减去 0.4 倍年际标准差和每节点 0.0003 惩罚排名。贪心剔除与已选项绝对相关大于 0.72 的表达式。每折取 16 条作符号回归基函数。基于发现期统计量标准化，输入和因子截断到 ±5。归档的树和系数可直接复现。

确认年全期和两个半年方向校正后相关均为正则保留。此处测的是年度静态筛查，不能实时识别某天失效。下表发现列为相关绝对值，其余用发现期方向统一正负。末列为评估期仍同向的比例。因子与涨跌符号相关，不与上一轮的连续收益相关系数直接混比。

{table(g,names='数量 发现 确认 前推 同向率',n=5)}

18 条保留记录中 16 条同向，30 条剔除记录中 24 条同向。保留与剔除组前推平均分别为 0.01023 和 0.00909。2024–25 保留组落后，不能认为跨期筛查稳定有效。48 条是折内记录，存在共用数据与相关表达式。完整树见[因子归档](forward.csv)，逐年见[因子年表](factor_year.csv)。

### 遗传搜索是否只是重新表示近期涨跌

追加诊断只在发现期拟合线性投影，在后续两年用固定系数分离每个表达式中由基础特征解释的成分。仍按原发现方向计算剩余部分和实际涨跌的相关。全体 48 条记录前推均值 0.009516，扣掉最近一根 15 分钟黄金涨跌的线性成分后约 0.000024，扣掉全部 25 项后约 0.000256。全基础投影平均解释约 64.7% 的因子方差。三折扣除全部基础成分后的平均相关分别为 +0.00363、−0.00241、−0.00045。

这说明大量复杂表达式与既有价格变化信息重合。结果是事后诊断，不能证明所有个别表达式都无效，亦不能将残差相关变化直接解释成收益。见[逐因子残差](residual.csv)和[线性投影代码](residual.py)。

## 4　模型结构与自监督检验

多尺度网络并行使用长度 1、2、4 的非重叠分块，形成 8+4+2 个标记，经两层宽 32、4 头编码器，拼接各尺度末标记。输入固定 41 维，未采用因子置零。PatchTST 采用通道独立的轻量改版，长度 2、步长 2，每通道四块，共享单层宽 16、4 头编码器，各通道汇总后用线性头联合分类。两者均只使用最近两小时，不能外推至长历史版本。

自监督每次随机遮盖四个连续双步块中的一个，所有通道同时置零，只在掩码部分计算重建平方误差，训练三轮。随后微调六轮，同时预测 1、2、4 小时方向，二元交叉熵，平盘软标签 0.5。对照组直接训练六轮。AdamW，学习率 0.0008，权重衰减 0.02，批量 1,024，梯度裁剪 1，dropout 0.12。两组共享同种子初始化和监督训练抽样次序；预训练组多三轮计算。未进行网格调参。

{ssl_note}

## 5　交易成本和时点归因

每个模型用校准年绝对分数 90 分位作为阈值。UTC 每日取首次超过门槛者，按符号交易，决策后严格下一报价成交，信号后两小时出场。最多等 60 秒，未决独立记录。买入用 Ask，卖出用 Bid。分母为入场中间价，按固定名义，往返另扣 3 bp。1 bp 为 0.01%。这是假设费用，不保证队列、成交深度、拒单与滑点。未把多个模型收益相加。

{table(q,'n missing gross only net win pf years long_pct','闭合 未决 毛bp 仅点差 净bp 胜率% PF 盈利年 做多%',3)}

{table(q,'lo hi delay double long gain dl dh','净下界 净上界 延后30秒 加倍费用 同刻做多 方向增量 增量下界 增量上界',3)}

区间为季度重采样的 95% 区间。盈利要求至少 300 笔、无未决、六年中至少五年正、PF≥1.2、净收益下界正、延后和额外费用翻倍均正。

{table(pnl,n=2)}

### 固定入场时点换方向

行是产生入场时刻的模型，列是该时刻强制采用的方向，单位为每笔净 bp。不同模型在同一时刻可能并未各自触发，这里仅做事后归因。

{table(swap.loc[['Tplus','MSssl','PatchSSL'],['Tplus','MSssl','PatchSSL','Long']])}

{trade_note}

### 主模型分数强度

按绝对分数除以该折门槛分组，包含所有重叠时点，仅观察排序能力。分数不是校准胜率，不应视为交易组合收益。

{table(conf,'n acc mean','时点 命中% 净bp')}

## 6　可复核性与判断

GPU 为 RTX 4060 Laptop，PyTorch 2.11.0+cu128。完成 36 份监督权重，其中 12 份经过预训练。逐一重载并重算含校准的 {int(reload.n.sum()):,} 行模型预测，最大绝对差 {reload.maxdiff.max():.3g}。用 NumPy 从表达式树独立重算，标准化后与 GPU 最大差约 0.00000144。已检查数据指纹、分区边界、模型共同时间索引、校准阈值、每天首次入场、时间戳和双边收益。不能据此保证全部原始行情不存在缺失。

{closing}

[训练代码](train.py) · [遗传搜索](mine.py) · [评估](evaluate.py) · [同刻归因](attribution.py) · [权重复核](verify.py) · [独立重算](factor_check.py) · [训练损失](loss.csv) · [方向结果](direction.csv) · [模型配对](contrast.csv) · [逐笔交易](trades.csv) · [交易总表](summary.csv)
"""
import xml.etree.ElementTree as ET
ET.parse(R/'comparison.svg')
for link in re.findall(r'\]\(([^)]+)\)',text):assert (R/link).is_file(),link
(R/'REPORT.md').write_text(text,encoding='utf8')
pd.DataFrame([dict(file=f.name,sha256=sha(f)) for f in sorted(R.iterdir()) if f.is_file() and f.name!='hashes.csv']).to_csv(R/'hashes.csv',index=False)
guard()
print('verified',len(text))

