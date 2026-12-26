from .mech_events import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re
def read(k):return pd.read_csv(R/f'{k}.csv')
res=read('results')
m=res.query('h==2').set_index('key').loc[K]
assert len(res)==31 and (res.net<0).all() and not m.passed.any()
diagnosis=read('diagnosis').set_index('name')
seg=read('segments').query('h==2')
def matrix(field):
    return seg[seg.field==field].pivot(index='key',columns='value',values='net').loc[K]
year=matrix('year');state=matrix('state')
state.columns=['下跌','震荡','上涨','转折候选','未知']
year.to_csv(R/'annual.csv');state.to_csv(R/'state.csv',encoding='utf-8-sig')
horizon=res.pivot(index='key',columns='h',values='net').loc[K]
path=read('paths').query('h==2').set_index('key').loc[K]
names=['冲击延续','冲击回吐','点差恢复反转','压缩突破','扫边收回','白银领先','伦敦突破','纽约突破']
labels=[k+' '+name for k,name in zip(K,names)]
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
fig,axes=plt.subplots(1,2,figsize=(14,5.8),gridspec_kw={'width_ratios':[2.1,1]},layout='constrained')
ax,side=axes
ax.imshow(year.values,cmap='RdBu',vmin=-14,vmax=14,aspect='auto')
ax.set_yticks(range(8),labels);ax.set_xticks(range(10),year.columns)
for j in range(8):
    for i in range(10):
        v=year.iloc[j,i]
        ax.text(i,j,f'{v:.1f}',ha='center',va='center',color='white' if abs(v)>7 else '#162b42')
ax.set_title('各年每笔净收益（bp）  ·  2 小时',pad=16)
for k,c,j in [('net','#b7412c',-.12),('delta','#116776',.12)]:
    lo,hi=('low','high') if k=='net' else ('dl','dh')
    side.errorbar(m[k],np.arange(8)+j,xerr=[m[k]-m[lo],m[hi]-m[k]],fmt='o',color=c,capsize=3,label='净收益' if k=='net' else '相对对照差额')
side.axvline(0,color='#283747',lw=1);side.set_ylim(7.5,-.5);side.set_yticks(range(8),K)
side.set_title('十年均值与多重比较调整区间（bp）',pad=16)
side.legend(loc='lower center',bbox_to_anchor=(.5,-.16),ncol=2,frameon=False)
side.grid(axis='x',alpha=.2)
fig.savefig(R/'annual.png',dpi=160);plt.close(fig)
def table(df):
    def cell(v):
        if pd.isna(v):return '—'
        if isinstance(v,float):return f'{v:,.2f}'
        return str(v)
    return '|假设|'+'|'.join(map(str,df.columns))+'|\n|---|'+'---:|'*len(df.columns)+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(cell,row))+'|' for i,row in zip(df.index,df.astype(object).values.tolist()))
def tab(df,cols,title):
    t=df[cols.split()].copy()
    t.columns=title.split()
    return table(t)
m['pct']=m.coverage*100
short=m.set_axis(labels)
d=pd.read_parquet(R/'execution.parquet')
q=d[(d.key=='Q')&(d.hours==4)]
l=d[(d.key=='L')&(d.hours==8)]
post=pd.DataFrame({'L8':l.net.groupby(l.index.year).mean(),'Q4反向':q.opposite.groupby(q.index.year).mean()}).T
proto=(R/'protocol.md').read_text(encoding='utf-8-sig').splitlines()
report=f"""# 黄金日内盈利机制研究｜2016—2025

**没有一条预设规则通过验收。** 八个主假设在 2 小时到期时全部净亏，八组仅扣历史点差也全亏。八个假设与不同期限构成的 31 个可执行组合，按原方向、价差和额外 3 bp 计费，十年平均每笔也全部为负。这个结论只覆盖所列事件定义、时钟和退出方式，不能外推为黄金市场没有可交易的规律。

最有价值的区分是价格移动幅度和方向。纽约区间突破后两小时的绝对变化一度比对照多 3.09 bp，但跟随突破交易每笔亏 5.61 bp。额外匹配触发线本身的波幅后，绝对变化差额降至 1.41 bp。暂时不应将这个现象当作开仓信号。

[事前定义](protocol.md) · [所有组合](results.csv) · [年度](annual.csv) · [状态](state.csv) · [逐笔明细](execution.parquet) · [独立核查](audit.log)

## 一、主检验

下表每笔以入场中间价的万分之一为 1 bp，毛收益为有方向的中间价变化，点差为开平两端各一半的真实买卖价差。净收益再扣 3 bp 往返附加费。PF 是正收益合计除以负收益绝对额。未决不填价，不计盈亏。所有交易名义金额一致，不加杠杆，不做复利，策略之间共享机会，不能把交易数相加当成独立样本。

{tab(short,'n unknown gross spread net wins pf years','平仓 未决 毛收益 点差 净收益 胜率% PF 盈利年数')}

- 主检验 15,698 条事件记录，涉及 2,576 个 UTC 日期和 12,493 个不同决策时点。15,695 笔平仓，3 条退出未决涉及两个时点。I 和 F 使用相同冲击、相反方向，交易成本会令两侧同时亏损。
- 白银领先 X 的净均值最接近零。其 0.47 bp 毛收益只能抵消约四分之一点差，且白银信号按延后一个五分钟周期处理，无法检验更快的传导。
- Q 只用收盘点差代理流动性。点差恢复并未带来可交易的反转。S 的中间价优势约 0.23 bp。C 的压缩突破也没有抵消点差。
- 在 L、N 中，次级时段与夏令时按当地时间处理。纽约 08:00 是研究定义的区间起点，不代表全球黄金的统一开市。

## 二、这些事件是否比相近的普通时刻更有价值

同年同季、相同 UTC 刻钟、其他日期、同一方向及期限，要求该时刻没有触发同一规则。按前一小时相对高低幅度的对数距离取最近可用样本，比值限制在 2/3 至 1.5。每个机制按时间顺序匹配，对照日期不复用。对照可位于事件之后，完全不参与交易决策。表内配对净额仅比较双方都有真实成交的样本。负对照下的正差额不等于交易盈利。

{tab(m,'matched pct event control delta dl dh low high','配对 覆盖% 配对事件 对照 净差 差额下界 差额上界 全样本净下界 全样本净上界')}

14,603 个完整配对。全部相对差额区间均跨零，实际净收益区间上界都低于零。主区间把月度盈亏与交易数一起按连续三个月循环抽样，重复 20,000 次后取单位交易均值。按八条主假设分别对净收益与差额做 Bonferroni 调整，端点为 0.3125% 与 99.6875% 分位。对照差归入事件月。另按自然季度整体重采样，保留跨月配对，见[季度稳健性核查](diagnosis.csv)。区间未对前八轮探索或全部后续诊断校正。

![年度与对照区间](annual.png)

## 三、分年度与市场状态

{table(year)}

80 个策略年度里，41 个中间价方向均值为正，11 个覆盖点差，仅 F 在 2022 年扣完附加费后微利，每笔 +0.24 bp，232 笔，PF 约 1.02。这个计数是描述统计，各年和机制并不独立。

{table(state)}

用原第八轮的纯金价状态。20 工作日涨跌相对单日波动乘 √20 的尺度小于 0.65 归为震荡，位移较大但 5 日反向为转折候选，其余看正负。只取决策前或当时已开放、距离不超过 12 小时的状态。1,096 条平仓记录为未知，不能把缺失当成可交易状态。四类已知状态共 32 个单元格，净均值全为负。最小组也有 35 笔，但样本小仍不宜下强结论。详细笔数、方向和各小时见[分组明细](segments.csv)。

## 四、执行成本、持有时间与价格路径

{tab(m,'early late no_extra net double delay long reverse','前五年 后五年 仅点差 基础 附加费翻倍 入场延后30秒 同点恒多 同点反向')}

两段各五年，八条规则都亏损。延后入场 30 秒仍按原定时刻退出，影响约为每笔 −0.13 至 +0.15 bp。基础 3 bp 是每侧 1.5 bp 的情景值，未取得具体账户佣金、滑点和成交深度。主结果即使免除这项费用也没有一组盈利。

{table(horizon.set_axis(['1小时','2小时','4小时','8小时'],axis=1))}

8 小时仅取 UTC 11:00 及以前的事件，不把日内单延到次日；N 的触发窗口不可能满足，故没有该组合。其他组在 8 小时也可能少掉晚间信号，不宜直接把均值差都归于退出时机。1、2、4、8 小时未决记录各 2、3、37、9 条，可能重复。已平端点有效也不能保证盘中报价连续。

{tab(path,'full m15 m30 m60 m120 mfe mae','路径完整数 15分 30分 60分 120分 最有利中位 最不利中位')}

只对每个五分钟观察点都有真实报价的 15,661 条主路径统计。从第 5 分钟起按实际对手价扣费模拟退出，最有利和最不利列是每条路径最高、最低可见净额的中位数，允许全程为负。它们不是逐笔极值，也无法事先知道何时最高。纽约区间组最有利中位 +12.23 bp，同时最不利中位 −23.94 bp。不能假定盈利一定先出现，也不能直接把最高点当成止盈策略收益。

## 五、专门追查三条可能被误读的线索

**1．冲击与纽约突破能否预示较大行情。** 主配对中，I 未来两小时绝对中间价变化为 23.03 bp，对照 20.95 bp。N 为 32.06 对 28.97 bp。两者各有九年高于对照，四个已知状态差额也都为正。这里量的是起终点绝对变动，不是方向收益或盘中振幅。

追加要求触发当根 M15 高低幅度也在同一比例范围，并以两维对数距离选样。I 的 1,522 对差额变成 −1.10 bp，十年只有三年为正。N 的 1,554 对差额降至 +1.41 bp，七年为正。样本也变了，不能把变化完全归于某个变量。若要保留线索，只适合继续核实纽约时段的风险变化。[加严匹配](robust.csv) · [初始分年分状态配对](paired_segments.csv)

**2．伦敦突破持有 8 小时。** 中间价毛收益 +3.31 bp，真实点差 1.94 bp，留给佣金和滑点的往返预算约 1.37 bp。在 3 bp 假设下每笔 −1.63 bp，仅四年盈利，1 条未决。配对差额 +4.30 bp，调整后区间约 −2.78 至 +11.66 bp。相对表现较好但绝对净额为负。

**3．点差恢复后沿原冲击方向持有 4 小时。** 这是看到结果后从反向对照中注意到的组合，不能作为预设发现。407 笔合计 +351.69 bp，每笔 +0.86 bp，只有五年为正。去掉 2021 年后合计 −420.83 bp，季度重采样每笔区间约 −6.22 至 +8.40 bp。额外费用翻倍便转负。不能据此更换交易方向。

{table(post)}

## 六、复现、限制和决策

{proto[1]}

{proto[2].replace('。','。'+chr(10)+chr(10))}

{proto[4]}

ATR 为前 14 根真实波幅均值。白银源为第四轮已校验的 XAGUSD 五分钟序列，使用决策前五分钟已结束的一根及此前三根的收盘价计算 15 分钟变动。点差事件只看报价快照，没有盘口深度。对照没有同时精确匹配新闻、当日此前事件、波动结构或本地时间夏令时，不能从历史匹配推出因果关系。

本次没有拟合模型、自动寻优或读取 2026 年行情。120 个月开发文件逐月复核哈希，重新比对 1,052,064 个五分钟报价时点或空缺，另取 233,792 个延迟入场时点。检查四次历史截断、同日首次触发、对照匹配、交易时间与方向、成交公式、反向恒等式、31 组汇总和 57,117 条含期限重复的事件记录。74 项项目测试通过。全部研究仅使用本地开发数据。

**研究决策**　暂不进入策略训练，不把单年或事后反向结果升格为候选。保留匹配对照和成本核算流程。若再投入研究，优先用实际账户成交记录核实伦敦突破的成本预算，并将纽约时段波动现象与具体公告时点分离。没有新证据前不建议调整本轮阈值或解封留出期。

[路径](paths.csv) · [异常记录](exceptions.csv) · [原始事件](events.parquet) · [报价日志](quotes.log) · [测试日志](tests.log) · [校验清单](hashes.csv)

在项目虚拟环境依次用 python -m xau_quant.模块名运行 mech_quotes、mech_events、mech_eval、mech_verify、mech_robust、mech_report。保留原有开发区报价、校验 K 线、第四轮白银、第七轮报价网格和第八轮状态特征。
"""
(R/'REPORT.md').write_text(report,encoding='utf8')
for link in re.findall(r'\]\(([^)]+)\)',report):
    if link!='hashes.csv':assert (R/link).is_file(),link
files=[f for f in R.iterdir() if f.name!='hashes.csv']+list((ROOT/'xau_quant').glob('mech_*.py'))+[ROOT/'xau_tests/test_mechanism.py']
pd.DataFrame([dict(file=f.relative_to(ROOT).as_posix(),sha256=digest(f)) for f in sorted(files)]).to_csv(R/'hashes.csv',index=False)
print('report links verified;',len(files),'files hashed')

