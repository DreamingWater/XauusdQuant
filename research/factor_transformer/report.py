from guard import *
import pandas as pd
guard()
def read(k):return pd.read_csv(R/(k+'.csv'))
def tab(a):
    return '|组别|'+'|'.join(map(str,a.columns))+'|\n|---|'+'---:|'*len(a.columns)+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(f'{x:.4f}' for x in row)+'|' for i,row in a.iterrows())
s=read('summary').set_index('model')
a=read('annual').pivot(index='model',columns='year',values='net')
c=read('ic')
z=read('factor_forward')
assert len(z)==60 and not s.passed.any()
text=f"""# XAUUSD 自动因子挖掘与 Transformer 第一版

**结论**　主模型 Tplus 六年共 1,365 笔，无未决，毛收益 +1.50 bp，历史点差约 2.07 bp，只扣点差 −0.57 bp，再扣假设往返费用 3 bp 后 −3.57 bp，季度抽样 95% 区间 [−5.13, −1.99]。六年均亏损。不能进入最终测试。

## 1 设计

使用已核验的 micro_study/opportunities.parquet，连续八个 15 分钟时点同日构成一个窗口，共 112,751 个。UTC 02–15 时每刻钟结束后一秒为决策时钟。2016 年起扩展训练，分别截止 2018、2020、2022 年，2019、2021、2023 各作一次阈值校准，再分别评估 2020–21、2022–23、2024–25。此前项目反复探索过这些年份，因此这是按时间前推的开发验证。未读 2026 行情。

25 维输入涵盖黄金收益、滞后可用的欧元/日元/白银变化、报价更新强度与不平衡、价差、时间和缺失量。缺失用本折训练均值替代，标准化后截断至 ±5。每折生成 25 个绝对值、300 个两两乘积和 600 个幅度交互。A|B 表示 A 乘以 tanh(|B|)。按各训练年与截尾两小时毛收益的 Pearson 相关均值绝对值减 0.45 倍年际标准差排序，前 150 中剔除与已选项相关绝对值超过 0.75 的候选，保留 20 项。不是全球最优搜索，相关性分数不代表显著性。

Transformer 为 2 层、4 头、宽度 32、前馈 64、学习位置编码、末步池化，dropout 0.15。窗口完全位于决策时刻及以前。以 1、2、4 小时中间价毛收益除以 30 联合计算 Smooth L1 损失。AdamW，学习率 0.001，批次 512，固定 6 轮，种子 876。RTX 4060 Laptop GPU，PyTorch 2.11.0+cu128。训练样本分别 33,743、54,350、77,815。每折新建模型。Ridge 使用截尾 ±80 bp 的同期限目标。训练窗口重叠，不能视作独立交易。

## 2 比较与归因

base、plus 为单时点基础与扩展 Ridge，seq 为八步扩展 Ridge，Tbase 与 Tplus 为八步基础与扩展 Transformer。每折以校准年绝对两小时预测值的 90 分位数确定门槛，逐日只取首次超过门槛者，按符号定方向。Tplus 三折门槛为 3.05、5.60、4.33 bp。没有要求预测值大于总成本。首个严格后续报价成交，信号后两小时退出，最多等待 60 秒。多头 Ask 买 Bid 卖，空头相反，固定名义。1 bp 为 0.01%。未决排除且不补单。仅 base 有一笔未决。费用假设与真实滑点待核。

以下依次为笔数、毛收益、只扣点差、净收益、胜率百分比、盈亏因子、做多占比、同刻固定做多净值、方向相对增量。

{tab(s[['n','gross','only','net','win','pf','long_pct','long','gain']])}

Tplus 相对 Tbase 平均改善约 0.86 bp，但两者入场时点和笔数不同。Tplus 同时点固定做多为 −2.94 bp，方向选择增量 −0.63 bp，区间 [−1.74, +0.48]，未显示方向优势。主模型延后 30 秒 −3.54 bp，额外费用翻倍 −6.57 bp。区间按 24 个自然季度有放回抽样 20,000 次，未校正历史多轮研究。没有证据证明已获得稳定择时能力。

{tab(a)}

## 3 因子是否可重复

按训练期相关符号统一方向后，20 个入选表达式在随后评估期的平均相关及符号保持比例为

{tab(z.groupby('fold')[['aligned','same']].mean())}

三次均入选的有 hour_sin*last 和 abs_move*eff，分别反映时段与点差、波幅与报价路径效率的交互。20 项平均方向一致率从 65% 降至 45%，末折平均相关约 0.00042。因子间仍相关，不能把 60 次入选视为独立检验。

两小时所有可核算窗口的 Pearson、Spearman、符号命中率百分比、预测和真实标准差如下。命中率中实际零变化计为未命中。

{tab(c[c.h==2].set_index('model')[['ic','rank','acc','scale','real']])}

## 4 复核和决策

六份 GPU 权重逐一重载并用同一设备、批次重建校准及评估预测，最大绝对误差为零。CPU 抽查存在约 0.0028 bp 的数值差异，不应假定跨设备逐位相同。核对输入哈希、时序分区、阈值、成交时间和成本恒等式。主模型无未决。没有做多随机种子稳定性验证。当前证据支持先研究因子的跨期衰减与扣费后收益分布，暂停扩张模型参数和门槛微调。

[设计](protocol.md) · [训练](train.py) · [回测](evaluate.py) · [权重复核](verify.py) · [损失](loss.csv) · [前推因子明细](factor_forward.csv) · [全期限预测统计](ic.csv) · [逐笔](trades.csv) · [汇总](summary.csv)
"""
(R/'REPORT.md').write_text(text,encoding='utf8')
guard()
print('OK')
