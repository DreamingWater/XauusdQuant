"""Report only, uses existing R6 evaluations and R5 historical comparison."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .r6signals import R,ROOT,NAMES,digest
from .r1risk import bootstrap

def csv(name):
    return pd.read_csv(R/(name+'.csv'),index_col=0)
b=csv('base_results')
d=csv('decade_results')
m=csv('ml_results')
e=csv('economics')
names='伦敦突破 扫高低反转 趋势回踩 压缩突破 极值反转 欧美接力 前日高低反转 黄金羊毛'.split()
keys=NAMES+['A','B']
raw=pd.read_parquet(R/'execution.parquet')
raw=raw[raw.index.year>=2021]
sub=pd.read_parquet(R/'filtered.parquet')
raw[raw.status>1].to_csv(R/'exceptions.csv')
assert not b.passed.any() and not m.passed.any()
out=[]
for k in keys:
    g=raw[(raw.book==k)&(raw.status==0)]
    def quarterly(z):
        return z.bp.groupby(z.index.strftime('%Y')+'Q'+z.index.quarter.astype(str)).agg(['mean','size','sum'])
    base=quarterly(g)
    for policy in ['positive','half','quarter','adaptive']:
        key=k+'_'+policy
        h=sub[(sub.book==key)&(sub.status==0)]
        q=quarterly(h).reindex(base.index,fill_value=0)
        assert len(h)==m.loc[key,'closed'] and len(g)==b.loc[k,'closed']
        expected=base['mean']*q['size']
        gain=q['sum']-expected
        assert len(base)==20
        # 20 quarters, resample paired quarters with replacement, normalize by fills
        ids=np.random.default_rng(61).integers(0,20,(4000,20))
        counts=q['size'].values[ids].sum(1)
        ci=np.percentile(gain.values[ids].sum(1)[counts>0]/counts[counts>0],[2.5,97.5]) if len(h) else (np.nan,np.nan)
        out.append(dict(book=key,closed=len(h),net=h.bp.sum(),mean=h.bp.mean(),expected=expected.sum(),
                        delta=gain.sum()/len(h) if len(h) else np.nan,lo=ci[0],hi=ci[1],better=int((gain>0).sum())))
a=pd.DataFrame(out).set_index('book')
a.to_csv(R/'matched.csv')
print(a.loc[[k+'_quarter' for k in keys]].round(2))
def policy(p):
    return m.loc[[k+'_'+p for k in keys]].set_axis(keys)
q=policy('quarter')
half=policy('half')
pos=policy('positive')
delta=a.loc[[k+'_quarter' for k in keys]].set_axis(keys)
wide=pd.concat([t.loc[keys].add_prefix(label+'_') for t,label in zip([b,half,q,pos,policy('adaptive'),delta],['raw','half','quarter','positive','adaptive','matched'])],axis=1)
wide.to_csv(R/'comparison.csv')
def years(tag):
    return pd.read_csv(R/(tag+'_annual.csv')).pivot(index='book',columns='year',values='net_bp')
old=csv('../r5_run/five_rounds')
old.columns=old.columns.astype(int)
annual=pd.concat([old,years('base'),years('ml')])
annual.to_csv(R/'six_rounds.csv')
print(b.loc[NAMES,['unknown','mean_bp','pf','positive_years','no_fee']].round(2))
print(d.loc[NAMES,['mean_bp','positive_years']])
print(pd.read_csv(R/'calendar/events.csv').event.value_counts())
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
fig,ax=plt.subplots(1,2,figsize=(12,5.2),layout='constrained')
y=np.arange(8)
for offs,t,label,c in [(-.18,b,'原规则','#334e68'),(.18,q,'历史上四分位阈值','#d97706')]:
    ax[0].barh(y+offs,t.loc[NAMES,'mean_bp'],.33,label=label,color=c)
ax[0].legend(loc='lower left',bbox_to_anchor=(0,1),ncol=2,frameon=False)
z=delta.loc[NAMES]
ax[1].errorbar(z.delta,y,xerr=[z.delta-z.lo,z.hi-z.delta],fmt='o',color='#00776b',capsize=4)
ax[1].set_title('筛选增益与季度重采样 95% 区间',pad=16)
for panel,label in zip(ax,['每笔净收益（bp）','相对同季度等笔数随机保留（bp / 笔）']):
    panel.set_yticks(y,[k+' '+v for k,v in zip(NAMES,names)])
    panel.invert_yaxis()
    panel.axvline(0,color='#222',lw=1)
    panel.grid(axis='x',alpha=.22)
    panel.spines[['top','right','left']].set_visible(False)
    panel.set_xlabel(label)
fig.savefig(R/'filter.png',dpi=155)
plt.close(fig)

prior='\n'.join([l for l in (ROOT/'r5_run/REPORT.md').read_text(encoding='utf-8-sig').splitlines() if l.startswith('|第')][:10])
def table(df,cols,labels,rows=NAMES):
    def cell(t):
        if pd.isna(t):return '—'
        return f'{t:,.0f}' if isinstance(t,(int,np.integer)) else f'{t:,.2f}'
    return '|组别|'+labels+'|\n|---|'+'---:|'*len(cols)+'\n'+'\n'.join('|'+k+'|'+'|'.join(cell(df.at[k,c]) for c in cols)+'|' for k in rows)
protocol=(R/'protocol.md').read_text(encoding='utf-8-sig').splitlines()
detail=pd.concat([b,e],axis=1)
detail['spread_only']=detail.mean_bp+3
assert np.allclose(detail.gross_bp-detail.spread_bp,detail.spread_only)
stats=['closed','unknown','net_bp','mean_bp','win_pct','pf','drawdown_bp','positive_years']
hdr='平仓|未决|净 bp|每笔 bp|胜率 %|PF|最大回撤 bp|盈利年'
screen=pd.DataFrame(dict(half=half.mean_bp,n=q.closed,u=q.unknown,net=q.net_bp,avg=q.mean_bp,
                          pos=pos.closed,positive=pos.net_bp,delta=delta.delta,lo=delta.lo,hi=delta.hi))
text=f"""# XAUUSD 第六轮研究报告

**八种规则均未显示稳定盈利能力。建议继续封存 2026 年，不将任何一组投入实盘。** 2016—2025 年是开发期，横向比较使用 2021—2025 年。先独立回放，再训练只负责取舍的模型。十九组规则及对照、四十组机器学习方案通过数均为零。以下所有结论限定于本次量化定义与历史报价。

最有解释力的结果是交易成本分解。八组中，趋势回踩 S3 的中间价收益最高，每笔约 +0.71 bp，但仅买卖价差就消耗约 1.80 bp。羊毛战法 S8 在中间价上已是负数。两者都不能靠简单调低附加费解决。

[事前方案](protocol.md) · [六轮年度明细](six_rounds.csv) · [机器学习对照](comparison.csv) · [逐笔核查](verify.log)

## 1　八组独立回测

{ '　'.join(k+' '+v for k,v in zip(NAMES,names)) }

{table(b,stats,hdr)}

1 bp 为入场中间价的万分之一。净 bp 是固定单位敞口下逐笔相加，不能当成本金收益率。PF 为盈利总额除以亏损绝对额，最大回撤按已平仓累计净值计算，不含持仓期间浮亏。各组共享部分行情，独立运行不代表统计上独立，不叠加成组合。未决不计盈亏，未成交与未决分别统计。

### 逐年结果与不确定性

{table(annual,list(range(2021,2026)),'2021|2022|2023|2024|2025')}

{table(b,['low','high','no_fee','double_fee','drop_top5','gap_closed','no_gap'],'95%下界|95%上界|仅点差|附加费翻倍|去最高五笔|中途断流已平仓数|排除断流净 bp')}

稳定门槛要求已平仓至少 300 笔、五年中至少四年为正、PF 至少 1.2、95% 下界为正、双倍附加费后仍盈利且无未决。区间取 60 个月的月度净 bp，循环抽取连续三个月区块，重复 4,000 次。S6 只有 266 笔且只有一年为正，总亏损最小与低频有关。上述区间没有校正多轮研究与多策略选择，不能视为未来保证。

### 十年原始规则复查

{table(d,stats,hdr)}

十年结果包含后五年，没有额外提供一份独立测试。除 S6 外七组没有盈利年份。详见[逐年分解](decade_annual.csv)和[月度结果](decade_monthly.csv)。

## 2　方向、点差和退出

以下均为后五年平均每笔 bp。中间价按实际进出时刻重算，点差列是开平仓两端半点差之和。中间价只是归因工具，不能假定可以按这个价格成交。

{table(detail,['gross_bp','spread_bp','spread_only','mean_bp','minutes'],'中间价收益|点差消耗|仅扣点差后|再扣 3 bp 后|平均持仓分钟')}

S2 扫高低反转在中间价层面已经负收益，频繁开仓进一步累积成本。S1、S3 至 S7 虽有正的样本均值，全部低于真实点差。下表保持相同的原始候选信号，增加 2 ATR 止盈和 1.5 ATR 止损，最晚按原期限退出。提前退出不立刻补单。每组仍亏损。

{table(b,stats,hdr,[k+'_atr' for k in NAMES[:-1]])}

## 3　黄金羊毛战法

依据用户给出的《黄金羊毛战法_算法研究说明》v1.1，将 M15 顺势半分位回调记为 A，将 M5 区间上下沿反转记为 B。原材料没有完全定义人工看盘、止损和所有入场细节。以下仅检验一套可复现的代理规则，不能由此推断某位交易者的实际业绩。5 美元指每盎司报价变化，不等同于某经纪商的 5 个最小跳动。

{protocol[3]}

{table(b,stats,hdr,['S8','A','B','S8_full','S8_news'])}

- S8 发出 5,397 个订单，其中 1,672 个到期、6 个失效、2 个等待中断流、3 个退出未决，3,714 笔完成。止盈 661 笔，止损 933 笔，到时退出 2,120 笔。到时退出合计 −7,868.13 bp。多单 1,833 笔平均 −5.25 bp，空单 1,881 笔平均 −4.67 bp。
- A、B 单独运行时各有自己的交易机会。S8 共用单仓时钟，A 实际平仓 2,356 笔，B 平仓 1,358 笔，不能将两个独立账户简单相加。A 独立中间价为 −0.47 bp，B 为 +0.13 bp，均不能覆盖点差。
- S8_full 把实体中点换成最高最低的中点。S8_news 取消公告避让。两种改动均未扭转结果。故没有证据支持围绕中点选择继续大量调参。
- [公告表](calendar/events.csv)采用 [BLS 非农历史发布记录](https://www.bls.gov/bls/news-release/empsit.htm) 的 119 个日期和 [美联储会议日历](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm)及[历年资料](https://www.federalreserve.gov/monetarypolicy/fomchistorical2016.htm)整理的 79 个常规决议日期，分别假定纽约 08:30 和 14:00。仅用日期避让，没有使用公告数值。历史发布日不等于当时可知的每版日程，紧急会议、其他数据和所有临时调整未覆盖。无公告版本用于检查这一依赖。

## 4　机器学习是否真正改善交易

每组单独使用 ExtraTrees 回归已成交净 bp，含 A、B 共十套。沿用第五轮的历史价格、波动、报价、白银、美元指数、美债等滞后特征，增加方向、挂单距离、箱宽和顺方向动量等 14 项。每次拟合 64 棵树，最大深度 5，叶节点最小样本量按训练规模的 4% 限于 12 至 80。模型只决定放行或跳过，不能翻向、重选时刻或改变退出。成交回归不直接估计限价成交概率。

2016—2018 起步，2019—2020 积累逐季前推预测，2021—2025 每季扩展训练。训练只使用实际退出和最大等待持仓窗口均早于切点的已完成样本。前 24 个月已成熟的滚动预测产生分位阈值，因此新季度实际保留比例可能偏离 50% 和 25%。自适应方案比较全放行、预测为正、前半、前四分之一，要求至少 30 笔、6 个活跃月、前后两个 12 月各自盈利，再最大化累计净 bp 减去月度标准差乘 √24，得分不为正则空仓。

{table(screen,['half','n','u','net','avg','pos','positive'],'前半每笔|前四分之一笔数|未决|净 bp|每笔 bp|正预测笔数|正预测净 bp',keys)}

十组自适应过滤器在全部评价季度都选择空仓。正预测组中 S1 和 S3 各只有两笔，无法判断可重复性。前半和前四分之一版本均未盈利。减小总亏损可能只是因为少做了交易。

![机器学习筛选前后及匹配对照](filter.png)

### 与相同季度、相同成交笔数比较

每季度按原策略已闭合交易均值乘以模型保留的闭合数，得到同笔数随机抽取的期望收益。每笔增益为实际净额减该期望后除以保留总笔数。按季度成对有放回重采样 4,000 次，使用 20 个季度计算区间。此项是事后归因，未匹配方向和波动，也不能提前知道限价是否成交。仅列历史上四分位筛选。

{table(delta,['expected','net','delta','lo','hi','better'],'随机期望 bp|实际 bp|每笔增益|95%下界|95%上界|胜出季度数',keys)}

S1 的每笔相对增益最大，但区间跨零，绝对结果仍为每笔 −3.54 bp。S8 保留 935 笔，实际净额比随机期望低约 187.51 bp。所有主组增益区间均覆盖零。没有可靠证据显示模型能稳定挑选出更好的交易。

## 5　与前五轮对照

沿用[第五轮存档](../r5_run/REPORT.md)的历史结果，没有重新拟合旧模型。统一列出 2021—2025 年，策略时钟、频率、持有期与未决数不同。表内第六轮选取每笔净收益最高的原始组和用户指定的羊毛战法，完整八组见第一节。

|方法|平仓 / 未决|净 bp|每笔 bp|胜率 %|PF|回撤 bp|盈利年|
|---|---:|---:|---:|---:|---:|---:|---:|
{prior}
|第六轮 S3 趋势回踩|4,999 / 11|−20,431.64|−4.09|{b.at['S3','win_pct']:.2f}%|0.55|{b.at['S3','drawdown_bp']:.2f}|0|
|第六轮 S8 羊毛|3,714 / 5|−18,394.15|−4.95|37.67%|0.48|18,414.49|0|
|第六轮各组自适应|0 / 0|0|—|—|—|0|0|

- 第一轮直接预测和第二轮分状态方案曾出现部分盈利年份。第六轮增加明确入场场景后，样本量明显增加，多数规则的单位亏损也更大。
- 第二轮统一严格筛选累计为正，第三轮保留该入场并学习退出后最大回撤降至 177.10 bp，但仍只有 83 笔与三个盈利年。第四轮日线组四小时结果对 2025 年依赖很大，去掉该年合计约 −229.64 bp。这三项正收益对照均不满足本轮验收标准。
- 第五轮去重事件 60 分钟强制交易平仓 13,452 笔，净额 {old.loc['event60_all'].sum():,.2f} bp，平均 {old.loc['event60_all'].sum()/13452:.2f} bp。第六轮 S3 相比这一均值略好，S8 接近该水平。时点不同，不能把均值差异归因于特定模型。
- 第三至第五轮主方案及本轮自适应方案均空仓。空仓说明交易证据未达到门槛，无法由此估计成交后的胜率或风险。六轮反复使用相同开发期，事后表现最好的组也不能充当最终验证。

## 6　策略定义、执行与质量检查

{protocol[2].replace('。S','。'+chr(10)+chr(10)+'S')}

亚洲区间要求至少 68 根有效 M5，伦敦上午至少 46 根，纽约开盘区间要求三根。S7 以纽约 18 时为分界，前一时段至少 250 根有效 M5，不能保证每分钟齐全。ATR 使用此前 14 根真实波幅均值。M15 趋势要求 EMA20 与 EMA50 排列和快线过去三根变化方向一致。用伦敦、纽约本地时间处理夏令时。量化参数是本轮假设，不能涵盖同名策略的其他实现。

{protocol[1]}

- 采用开发期 M5、M15 及前轮共同合格时点，排除有标记的开收盘歧义等异常。多单以 Ask 买入、Bid 卖出，空单相反。限价需对手报价可成交，止盈止损触发后取严格下一时间戳。没有模拟订单排队、深度、保证金或账户强平。
- 同一组锁定完整窗口加一分钟，即使提前退出或未成交也不重新利用。超时未决后隔离至计划窗口所在 UTC 日末。定时退出依赖真实端点，盘中可能存在断流，路径交易遇超过 120 秒的断流按未决隔离。常规交易时段限制未覆盖所有提前休市。八主组共 {int(b.loc[NAMES,'unknown'].sum())} 条未决记录，跨组可能重复，不能宣称行情零缺口。
- 复查 120 个月报价文件哈希、信号在四个历史截断点的尾部结果、订单间隔与公告窗口。含各对照共 157,253 条原始订单记录，143,438 条平仓记录按双边报价重新计算。65 项测试通过。核验 280 次季度拟合及 10 套归档模型、筛选时点、35,820 条筛选订单记录和月度加总。记录可跨方案重复。归档切点 2026 年元旦为排他上界，验证行数为零。未读取 2026 年行情。
- 具体复现顺序为项目虚拟环境依次运行 xau_quant.r6signals、r6execute、r6metrics、r6ml、r6verify、r6analysis，均用 python -m xau_quant.模块名。依赖当前开发期报价、修复增量、已校验 K 线、第四轮时点与标签、第五轮特征及本轮日历快照。重跑会刷新结果，应保留当前快照。

## 7　研究决策

暂停这八套参数下的进一步调优。若继续研究，优先补齐提前休市与当时可见的日程记录，再用真实执行环境的点差、佣金和滑点核对成本。对于羊毛战法，最有价值的新证据是带时间戳的全部候选、放弃理由、止损和实际成交记录，包括亏损交易。先核对规则是否复现真实决策，再决定是否值得重新建模。继续封存最终测试期。

[规则汇总](base_results.csv) · [分支与出场](base_segments.csv) · [成本](economics.csv) · [原始执行记录](execution.parquet) · [后五年规则未决](exceptions.csv) · [模型结果](ml_results.csv) · [逐季拟合](folds.csv) · [优化记录](optimization.csv) · [预测](forecasts.parquet) · [匹配比较](matched.csv) · [测试](tests.log) · [文件校验](hashes.csv)
"""
(R/'REPORT.md').write_text(text,encoding='utf8')
import re
for p in re.findall(r'\]\(([^)]+)\)',text):
    if not p.startswith('https') and p!='hashes.csv':assert (R/p).is_file(),p
files=[p for p in R.rglob('*') if p.is_file() and p.name!='hashes.csv']+list((ROOT/'xau_quant').glob('r6*.py'))+[ROOT/'xau_tests/test_r6.py',ROOT/'r5_run/five_rounds.csv',ROOT/'r5_run/REPORT.md']
pd.DataFrame([dict(path=p.relative_to(ROOT).as_posix(),sha256=digest(p)) for p in sorted(files)]).to_csv(R/'hashes.csv',index=False)
print('report complete',len(files))

