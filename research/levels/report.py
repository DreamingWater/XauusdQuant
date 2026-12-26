from evaluate import *
import re
guard()
def read(k):return pd.read_csv(R/(k+'.csv'))
q=read('summary').set_index('book')
v=read('verification')
audit=read('months')
seg=read('segments')
def pivot(k):return seg[seg.field==k].pivot(index='book',columns='key',values='net').loc[groups]
annual=pivot('year')
state=pivot('state')
period=read('periods')
def sub(k):return period[period.group==k].pivot(index='book',columns='slice',values='net').loc[groups]
h=read('horizons').pivot(index='book',columns='h',values='net').loc[groups]
h.columns='5秒 15秒 1分 5分 15分 1时 2时 4时'.split()
fil=read('filters')
fil.index=fil.base+'→'+fil.child+fil.kept.map({'yes':'通过','no':'未过'})
intr=read('intraday').set_index('book')
sens=read('sensitivity')
cov=audit.groupby(audit.month.str[:4]).sum(numeric_only=True)
cov['pct']=100*cov.sync/cov.history
def table(a,cols='',names=''):
    x=a[cols.split()].copy() if cols else a.copy()
    if names:x.columns=names.split()
    def fmt(v):
        if pd.isna(v):return '—'
        return f'{v:,.2f}' if isinstance(v,float) else str(v)
    return '|组别|'+'|'.join(map(str,x.columns))+'|\n|---|'+'---:|'*x.shape[1]+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(fmt,row))+'|' for i,row in zip(x.index,x.astype(object).values.tolist()))
def graph():
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="535"><rect width="100%" height="100%" fill="#f5f8fc"/><g font-family="Microsoft YaHei, sans-serif" fill="#123650">']
    def txt(x,y,t,s=15,c='#123650'):items.append(f'<text x="{x}" y="{y}" font-size="{s}" fill="{c}">{t}</text>')
    txt(32,43,'XAUUSD  /  每笔平均净收益（bp）',25)
    txt(32,74,'2016—2025   ·   双边报价成交，往返额外 3 bp   ·   前六组持有 2 小时，白银两组持有 60 秒')
    for i,k in enumerate(annual.columns):txt(236+79*i,114,k)
    txt(1040,114,'全期')
    for j,(k,desc) in enumerate(zip(groups,['突破失败','四小时边界长影','实体突破','压缩后扩张','突破四小时边界','半幅回撤','白银冲击','白银与箱体位置'])):
        y=126+j*44
        txt(30,y+25,k+'   '+desc,16)
        for i,val in enumerate([*annual.loc[k],q.at[k,'net']]):
            x=216+79*i
            color='#087b68' if val>0 else '#ae3936'
            items.append(f'<rect x="{x}" y="{y}" width="76" height="40" rx="3" fill="{color}" opacity="{min(.92,.12+abs(val)/14)}"/>')
            txt(x+12,y+25,f'{val:.2f}',14,'white' if abs(val)>6 else '#142f40')
    txt(32,512,'绿色为盈利，红色为亏损。全期按交易笔数加权，组间不可叠加。')
    (R/'years.svg').write_text(''.join(items)+'</g></svg>',encoding='utf8')
graph()
decision='**八组均未通过验收。** 16,296 条主组记录中，16,133 条按预设时限闭合。只扣历史点差也全为负。八组乘八期限的 64 个净均值均为负。唯一相对对照有统计改善的白银信号，绝对收益仍明显不足。'
discussion='K 的毛收益最高，约 1.20 bp，但平均点差约 1.96 bp，尚未计入额外费用就亏损 0.76 bp。它仅两年盈利。其余七组没有一个完整年份为正。分为 2016–2020、2021–2023 和 2024–2025 后，各组在三个阶段都亏损。分为涨、跌、震荡后 24 个均值也都低于零。此次亏损无法仅由 2021–2023 年的行情解释。'
filters_note='固定首个失败突破时，长影线与四小时边界组反而比未通过组低 0.25 bp。实体突破加压缩扩张亦少约 0.45 bp。在已经压缩扩张的首次信号中，再要求四小时突破改善约 0.36 bp。白银加黄金箱体位置仅改善约 0.02 bp。位置筛选未能扭转盈亏。'
cross_note='S 的 2,422 个配对中，事件均值 −4.921 bp，对照 −5.107 bp，差额 +0.186 bp，校正区间约 [+0.044, +0.332]。其中约 +0.177 bp 来自毛收益差。该相对改善并不等于可获取的绝对利润。把当前报价年龄收紧至 500/200 毫秒时，一分钟毛收益分别只有 +0.083/+0.001 bp，样本也随之改变。无法据此推断因果传导或可实施的低延迟套利。'
closing='本轮没有可交给模型或最终测试的策略。压缩突破未稳定优于普通突破，影线过滤亦未改善首个信号。最长四小时内全表最接近盈亏平衡的是 P 四小时，仍为 −3.40 bp。若继续研究，先取得人工在入场前记录的关键位、放弃原因和成交时间，盲评与规则差异，避免用盈利后的图形倒推机会。没有新增事前信息时，不建议继续调这批门槛。2026 年保持封存。'
ext=read('extended').set_index('book').loc[groups]
assert ext.still.sum()==0 and ext.late.sum()==80 and ext.canceled.sum()==83
assert (q.hi<0).all() and (q.only<0).all() and (h<0).all().all() and (state<0).all().all()
text=f"""# 黄金盘中关键位置与同步双边报价研究

{decision}

![分年净收益](years.svg)

## 1　设计和可成交性

[预设规则与验收条件](protocol.md)在收益计算前写入。研究只使用 2016–2025 年开发区。无宏观事件、新闻、模型、自动寻优或 2026 年行情。羊毛战法提供了前期影线箱体和 15 分钟趋势实体中点两个思路。箱体长度、振幅阈值和确认规则是本次量化假设，不能等同于视频作者的人工决策。报价扫过极值只能代理潜在扫单，无法观察止损单或真实成交量。

- F 为一小时边界刺穿收回，W 同时要求四小时边界和长拒绝影线。B 为实体突破，C 增加压缩和振幅扩张，K 再加四小时关键位。P 为 M15 趋势实体的首次 M5 半幅回踩确认。均取 Bid K 线，信号完成后才能入场。
- S 为白银双边在十秒内同向变化至少 3 bp 而黄金绝对变化小于 1 bp。L 要求做多时黄金位于前一小时箱体下四分之一，做空时在上四分之一。仅交易黄金。跨市场严格使用决策前的报价。滚动箱体只含已完成 M5，四小时状态按净位移除以振幅区分。S/L 的状态截至最近已收盘 M5，其他组截至触发 K 线之前。
- 每组每日只取 UTC 05:00–15:59 首次触发，按固定名义独立统计。信号后 1 秒再取严格下一条报价，做多按 Ask 买、Bid 卖，做空反之。到期时钟从信号起算，取严格下一报价，单次容许等待 10 秒。未决不计作零收益，不事后换信号。没有使用盘中最高最低价模拟成交，也未加入止盈止损。期限是为识别机制而固定，不是优化后的持仓建议。
- 每笔 bp 以入场中间价为分母。毛收益按中间价差，点差为进出场半点差之和，净收益再扣假设的 3 bp 往返费用。1 bp 为 0.01%。报价可用不保证实盘成交，尚未验证排队、深度、账户手续费和真实滑点。

## 2　主期限和成本分解

{table(q,'n missing gross spread only net win pf years','闭合 未决 毛收益 点差 仅点差 净收益 胜率% 盈亏因子 盈利年')}

{discussion}

## 3　分年、分状态和方向

{table(annual)}

{table(sub('period'))}

{table(state,'down range up','下跌 震荡 上涨')}

{table(pivot('sign'),names='做空 做多')}

{table(sub('slot'))}

上表时段均为 UTC。分组只作为诊断，详见[分层笔数与收益](segments.csv)和[时段明细](periods.csv)。已反复研究的年份属于开发样本，跨年检验无法替代独立测试。

## 4　直接检验关键位置筛选

下表固定父组当天的首次信号，比较同一筛选条件通过和未通过的样本。子组独立运行时仍可在当天较晚时间首次触发，因此笔数不同。两组所处行情可能不同，差异不能直接归因于筛选本身。

{table(fil,'n missing gross spread net pf','笔数 未决 毛收益 点差 净收益 盈亏因子')}

{filters_note}

## 5　对照、成本压力和重复入场

每笔对照沿用事件方向，回看一周前同一 UTC 时间，同样延迟与持有时长，仅作事后归因。它没有匹配波动率和点差，不能作为因果证据。每次整季重采样，保留季度内相关性。40 季抽取 20,000 次，16 项比较按 Bonferroni 校正。区间是均值的不确定性，非单笔范围。验收要求绝对和相对区间下界均为正，并满足预设其他门槛。

{table(q,'lo hi matched paired dl dh early late','净下界 净上界 可配对 配对差 差下界 差上界 前五年 后五年')}

{table(q,'double delay delay_n reverse dropyear drop5','额外6bp 延迟3秒 延迟笔数 反向 去最佳年合计 去最大五笔合计')}

日内允许重复触发，等待上笔计划到期再加 10 秒后方可新开，同组不重叠。以下是辅助实验。

{table(intr,'n missing gross spread net pf','闭合 未决 毛收益 点差 净收益 盈亏因子')}

### 超时交易会不会改变结论

主表把超过 10 秒的情况单列。另以入场超时取消、已入场则在当日下一笔报价强制退出作敏感性检查。83 笔未入场，80 笔延期退出，均找到实际后续报价。F 在 2019-07-04、P 在 2019-05-27 各有一笔延后约 118 和 250 分钟，只能确认报价中断，不能据此认定是缺失或正常休市。延迟平仓存在无法按计划控制持仓时间的风险。[明细](late.csv)与[追加检查代码](late.py)。

{table(ext,'canceled late wait filled still net','未入场 延期退出 最长等候秒 闭合 未平 净收益')}

## 6　期限和同步敏感性

{table(h)}

各期限使用可闭合样本，入场须早于退出指令。[期限明细](horizons.csv)列有各自分母。另限制当前两侧报价年龄、比较最后更新顺序、将白银冲击门槛提高至 6 bp 或将黄金变动限制在 0.25 bp。每种条件每天第一次触发，下表均为净 bp。

{table(sens.pivot(index='rule',columns='h',values='net'),names='5秒 15秒 1分 5分')}

{cross_note}

## 7　数据、覆盖率和复核

黄金使用原项目开发区 {audit.gold.sum():,} 条含补片记录，白银来自 [Dukascopy 月度镜像](https://huggingface.co/datasets/Henrik404/dukascopy-ticks/tree/5b39dfc0a8f0eb7196bf092807aba9a15912d54a/data/XAGUSD)，共 {audit.silver.sum():,} 条。各 120 个月。黄金逐月对照原 SHA-256，2021 年 3 月按原方案另计 9 条补片。两侧检查价格、时间顺序、月份边界、重复毫秒一致性。行情时间同为 UTC 毫秒，不代表真实接收时延已同步。

{table(cov,'grid history sync pct events days','十秒时点 历史合格 四处新鲜 占合格% 冲击数 有效日期')}

{audit.history.sum():,} 个历史合格时点中，{audit.sync.sum():,} 个通过同步条件（{100*audit.sync.sum()/audit.history.sum():.2f}%）。冲击数包含日内重复。缺少新报价可能来自市场静默或采集缺口，不补造价格，不能把可用时段推广到所有时段。月度指纹、覆盖和事件数见[月表](months.csv)。

核对了全部主组首次信号、报价时间边界、净收益恒等式、跨市场报价新鲜度与分组汇总。另抽取五个月，用独立 pandas 索引核查 {v.trades.sum():,} 个主组事件、{v.quotes.sum():,} 处报价或缺失状态，含 {v.cross.sum():,} 个双市场事件，复查位置或方向条件。详见[复核表](verification.csv)和[未决或对照缺失](exceptions.csv)。

## 8　研究决策

{closing}

[总表](summary.csv) · [逐笔记录](trades.parquet) · [位置对照](filters.csv) · [同步压力测试](sensitivity.csv) · [下载](fetch.py) · [事件](study.py) · [核算](evaluate.py) · [诊断](diagnose.py) · [抽检](verify.py)
"""
import xml.etree.ElementTree as ET
ET.parse(R/'years.svg')
for link in re.findall(r'\]\(([^)]+)\)',text):
    assert link.startswith('https://') or (R/link).is_file(),link
(R/'REPORT.md').write_text(text,encoding='utf8')
pd.DataFrame([dict(file=f.name,sha256=sha(f)) for f in sorted(R.iterdir()) if f.is_file() and f.name!='hashes.csv']).to_csv(R/'hashes.csv',index=False)
guard()
print(len(text))

