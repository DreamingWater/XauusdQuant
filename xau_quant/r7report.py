from .r7study import *
from .r7inputs import OLD,digest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re
def readcsv(name):return pd.read_csv(R/(name+'.csv'),index_col=0)
l=readcsv('late');e=readcsv('early');full=readcsv('full')
a=readcsv('annual')
p=readcsv('pairs');s=readcsv('screens')
r=readcsv('retry').query('start==2021')
k=l[l.net_bp>0].copy()
assert len(k)==6 and not l.accepted.any() and not (e.net_bp>0).any()
k['early']=e.net_bp;k['full']=full.net_bp;k['retry_net']=r.net_bp
k.to_csv(R/'candidates.csv')
prev=pd.read_csv(OLD/'six_rounds.csv',index_col=0)
pd.concat([prev,a.iloc[:,5:].add_prefix('').rename(index=lambda i:'R7_'+i)]).to_csv(R/'seven_rounds.csv')
grid=pd.DataFrame({h:[l.at[f+'_'+h,'mean_bp'] for f in F] for h in H},index=F)
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
plt.rcParams['axes.unicode_minus']=False
ax=axes[0]
im=ax.imshow(grid,cmap='RdBu',vmin=-14,vmax=14,aspect='auto')
ax.set_xticks(range(7),H);ax.set_yticks(range(8),F)
for j in range(8):
    for i in range(7):
        v=grid.iloc[j,i]
        ax.text(i,j,f'{v:.1f}',ha='center',va='center',color='white' if abs(v)>8 else '#122034')
ax.set_title('2021–2025  /  Net bp per closed trade')
ax=axes[1]
for key in ['L_5d','T5_5d','U_5d']:
    ax.plot(a.columns,a.loc[key].cumsum(),marker='o',label=key)
ax.axhline(0,color='#444',lw=.9);ax.axvline(4.5,color='#888',ls='--')
ax.legend();ax.set_title('2016–2025  /  Cumulative net bp at year-end')
ax.tick_params(axis='x',rotation=45);ax.grid(alpha=.2)
fig.savefig(R/'horizons.png',dpi=150);plt.close(fig)
def table(df):
    def fmt(v):
        if pd.isna(v):return '—'
        if isinstance(v,(int,np.integer)):return str(v)
        return f'{v:,.2f}'
    return '|组别|'+'|'.join(df.columns)+'|\n|---|'+'---:|'*df.shape[1]+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(fmt,row))+'|' for i,row in zip(df.index,df.values.tolist()))
def show(df,keys,cols,header):
    sub=df.loc[keys,cols.split()].copy()
    sub.columns=header.split()
    return table(sub.astype(object))
old='\n'.join([v for v in (OLD/'REPORT.md').read_text(encoding='utf8').splitlines() if v.startswith('|第')][:13])
texts=(R/'protocol.md').read_text(encoding='utf-8-sig').splitlines()
m=l.loc[['L_5d','T5_5d','U_5d','S8_four','A_five','B_five']]
newrows='\n'.join(f"|第七轮 {i}|{int(v.closed)} / {int(v.unknown)}|{v.net_bp:,.2f}|{v.mean_bp:.2f}|{v.win_pct:.2f}%|{v.pf:.2f}|{v.drawdown_bp:,.2f}|{int(v.positive)}|" for i,v in m.iterrows())
report=f"""# XAUUSD 第七轮｜延长持仓能否覆盖成本，人工筛选能否改善入场

**开发期有盈利组合，但没有可确认的稳定优势。** 后五年的 56 个方向与期限组合中，6 个净额为正，全部集中在 3、5 工作日。前五年没有一个盈利。全十年累计为正的只有恒多 3 日、恒多 5 日和上行才做多 5 日，分别为 +1,745.18、+3,161.61 和 +84.99 bp。它们都未通过预设门槛。2026 年行情继续封存。

[预设方案](protocol.md) · [七轮年度对照](seven_rounds.csv) · [候选及成本分解](candidates.csv) · [人工筛选逐笔记录](screen_log.csv) · [80 张盲评卡](blind.html)

## 1　怎样读本轮数据

2016—2020 用于初筛，2021—2025 用于同前六轮比较。此次研究规则和年度前推选择，无新增深度模型训练。整个十年已反复用于开发，后五年不是独立最终测试。每一列是独立策略，不可加总成组合。下表单位是每笔净 bp，1 bp 等于入场中间价的万分之一。累计值为固定名义金额下逐笔相加，不代表账户复利收益。

{table(grid)}

L 为每天有机会就做多的基准。T5、T20 跟随过去 5、20 个工作日方向。C 要求两者一致。X 为突破此前 20 个同钟价格极值。R 在异常单日波动后反向。P 在 20 日方向中逆向回撤一天后顺势。U 仅在 20 日上涨时做多。h 为小时，d 为周一至周五计数的工作日。每个组合固定 UTC 07:05:01 决策，不代表其他交易时段。

![持仓周期与五日组合十年变化](horizons.png)

## 2　六个正收益组合是否值得继续

{show(k,k.index,'closed unknown early net_bp full mean_bp pf positive drawdown_bp','平仓 未决 前五年 后五年 十年 每笔 PF 盈利年 最大回撤')}

{show(a,k.index,'2021 2022 2023 2024 2025','2021 2022 2023 2024 2025')}

{show(k,k.index,'low high no_best no_top5 long_only lift','95%下界 95%上界 去最佳年 去最佳五笔 同时点恒多 方向增益')}

- **恒多五日**后五年约 +3,239 bp，其中 2025 一年约 +4,146 bp。剔除该年即 −907 bp，2021、2022 连亏。净额区间跨零，回撤超过后五年累计净额。恒多只是定期重新建仓的基准，没有预测方向。
- **五日趋势**后五年为正，前五年约 −7,413 bp。相同入场时刻一律做多反而多得 1,249 bp。三日突破同样落后于同钟恒多约 937 bp。U 本身只做多，方向增益按构造为零，其择时应与完整恒多组比较。五日 U 总收益和每笔收益都低于五日 L。
- 所有正收益组合的 95% 下界均小于零。月净额循环三个月区块重采样 4,000 次，按决策月归属，未做多重试验校正。交易间相关、行情制度变化和反复研究都使不确定性更大。PF 是总盈利与总亏损绝对值之比，回撤只看已平仓净值。

## 3　成本能否覆盖

以下前四列为每笔 bp，另扣每次往返 3 bp。其后为五年累计 bp，最右为使累计净额恰好归零的每自然日隔夜费率。未取得经纪商历史掉期表，按两个方向均付费估算，不模拟三倍计费日、隔夜收入及历史费率变化。

{show(k,k.index,'gross spread carry mean_bp zero_carry net_bp high_carry double break_even','中间价 点差 隔夜 净额 日费0 日费2 日费5 附加费翻倍 打平日费')}

五日恒多平均每笔毛收益 31.60 bp，扣点差约 1.85、附加费 3 和七个自然日共 14 后剩 12.75 bp。若每日隔夜成本升至 5 bp，六组全部亏损。上述日费只是敏感性情景，不能以其中任一档当作真实报价。

## 4　休市、延迟平仓和星期敏感性

主结果依照前轮超时规则，退出 60 秒内无报价的交易标为未决，不假定零损益。12 小时恒多有 30 笔未决，五日恒多有 2 笔。为检查未决影响，另行回放每五分钟重新发出一次退出指令、最长四天的方案，仍取下一真实报价，并重新计算额外日期费用、占仓和后续信号。入场仍只等一分钟。此项是看到主结果后添加的诊断。

{show(r,k.index,'delayed unknown net_bp high_carry low','延迟数 未决 重试净额 日费5 95%下界')}

重试后常规组合没有未决，新增 C 三日微利 +231.49 bp，但区间仍跨零。再将五日组限定为每周一个固定工作日入场，延续同一重试办法。下表为后五年累计净 bp。

{table(pd.DataFrame([[r.at[f+'_5d_'+str(i),'net_bp'] for i in range(5)] for f in ['L','T5','U']],index=['L','T5','U'],columns=list('一二三四五')))}

恒多各星期为正，趋势方向在周三至周五为负。五组入场共用大量相同持仓日，不能看作五次独立验证。延迟重试的跨日结果仍未覆盖盘中浮亏、保证金和强平。详见[重试结果](retry.csv)与[主回测未决](exceptions.csv)。

## 5　羊毛战法中的人工判断

原文 v1.1 明确了 M15 顺势选同向实体、等半分位回调，M5 观察上下影线界定震荡边界，以及回避重大数据。原作者没有提供逐笔放弃记录、完整止损或实际成交日志。本轮检验可能的决策依据，不能还原作者的真实胜率。

A 沿用 M15 趋势中实体至少 0.8 ATR、占全幅 55% 的参考线，实体中点挂单最多 45 分钟。B 在趋势不明确时使用前 24 根 M5 箱体、边界影线和收回确认。基线固定每盎司 5 美元止盈止损，最多持有约 60 分钟。沿用第六轮的非农和常规议息避让及其历史日历局限。见[原执行定义](../r6_run/protocol.md)。

{texts[3]}

A 的 direction、close_edge、impulse、fresh 分别代表小时方向、收盘位置、实体力度、近期无重复候选。B 的 touches、flat、wick、room 分别代表反复试探、低漂移、长影线和剩余空间。cheap 为低点差。four 为至少四项，five 为五项全中。触碰数按 K 线计，相邻两根可能属于同一次试探。fresh 要求此前四个 M15 时点都可查。以下保留率以原平仓数为分母，盈亏平衡胜率假定平均盈利和平均亏损幅度维持不变。

{show(s.assign(retained=s.retained*100),s.index,'n retained kept rejected win_pct break_pct','保留笔数 保留率% 保留每笔 放弃每笔 胜率% 打平胜率%')}

- 趋势回调中加强实体力度有小幅改善。五项全中每笔仍亏 4.32 bp。小时同向已经覆盖约 93% 的成交，单独使用几乎没有区分能力。五选四还弱于放弃组。
- 箱体里留足空间和低点差组优于各自放弃组，重复触边、长影线和低漂移没有显示优势。五项全中只有 35 笔，前五年没有完成交易，后五年胜率仍差约 6 个百分点才打平。条件越多也没有保证每笔结果越好。
- 联合账户 S8 五选四后 1,718 笔，每笔 {l.at['S8_four','mean_bp']:.2f} bp，基线 3,714 笔每笔 −4.95 bp。A、B 独立账户与联合账户机会不同。拒绝某单仍锁定原机会窗口，不补做中间信号。

### 保留同一入场，延长退出

下表只比较双方都能确认平仓的订单。四小时版本同时取消原止盈止损，因此不能把差额完全归因于持仓延长。未配对包括挂单未成交、失效和未决。区间按配对月度差额重采样后除以原配对笔数。

{show(p,p.index,'closed unpaired old new delta low high','配对 未配对 原每笔 四小时每笔 改善 下界 上界')}

A 五选四改善约 2.42 bp，仍平均亏 2.99 bp。B 五选四继续恶化。所有配对改善区间均包含零。没有证据支持简单取消止损并等待更久。

### 人工判断的可复查样本

[打开本地盲评卡](blind.html) 即可查看从 2021—2025 年每年、每条路径各随机抽取的 8 个候选，共 80 个。页面只显示决策前 M15 与 M5 图、方向、报价和点差，允许记录接受或放弃并导出 CSV。包含后来未成交的候选，避免只挑已知成交案例。答案单独保存在 review_key.csv，按 card 连接。尚无真实人工标签，本报告没有把程序筛选冒充人工判断。盲评样本按年和路径等额抽取，不能直接推算总体胜率。

## 6　七轮对照与取舍

沿用[第六轮存档](../r6_run/REPORT.md)的前六轮结果。以下第七轮盈利行是事后诊断，年度实际前推规则请看最后一行。不同策略的频率、持仓、成本和资金占用不一致，不能按累计额给模型排名。

|方法|平仓 / 未决|净 bp|每笔 bp|胜率 %|PF|最大回撤 bp|盈利年|
|---|---:|---:|---:|---:|---:|---:|---:|
{old}
{newrows}
|第七轮 严格与宽松前推各自|0 / 0|0|—|—|—|0|0|

第一轮直接预测与第二轮状态模型未能稳定覆盖成本，二、三轮的部分正收益对照少于百笔。第四轮日线信息在四小时出现局部正收益。第五轮事件去重和第六轮短线筛选的严格方案没有放行交易。第七轮确认延长持仓能在部分年份降低成本占收益的比例，但收益高度依赖黄金多头行情。不能将事后挑出的五日恒多表现当作可提前选中的策略收益。

{texts[2]}

初期没有盈利组合，后续每次年初重新评估也没有非恒多候选达到宽松条件。两条年度前推规则五年都持币，没有可估计的成交胜率。[逐年选择](selection.csv)与 train2021.csv 至 train2025.csv 保留当时可用统计。零交易不是盈利证据。

## 7　技术口径与验收

{texts[1]}

- 20 日窗口至少 18 个可用同钟价，直接依赖的滞后价格缺失时不发对应信号。周末和缺失报价不填价。单日异常按前 20 个单日涨跌幅的样本标准差衡量。五日到期比下一次同钟决策早五分钟。工作日不自动剔除节假日，不根据未来可成交性筛掉决策。
- 按真实 Ask 买入、Bid 卖出，空头反向。仅定时退出使用端点，不能由此确认中间行情连续。羊毛原退出使用第六轮经核验的逐笔障碍结果。不同情景记录重复使用报价，不能将总行数当独立样本量。
- 核对 120 个开发月哈希及 1,052,064 个候选网格时点的首个可执行报价或空缺，沿用开发期 2021 年 3 月修复增量。核对四个历史截断点、羊毛 A/B/S8 同前轮的笔数和损益、保留与拒绝分区、相同入场配对、定时成交公式、持仓间隔和年度加总。主文件 209,154 行，重试文件 80,818 行。68 项测试通过，23 条警告来自已有 KMeans 在 Windows MKL 环境的潜在内存问题。[测试](tests.log) · [核验](audit.log)
- 复现依次运行项目虚拟环境中的 python -m xau_quant.r7quotes、r7inputs、r7study、r7audit、r7blind、r7report，后五项同样使用 xau_quant 包前缀。原始行情只从开发目录读取，依赖已审核 K 线、第六轮执行文件和公告快照。归档复跑应另存副本。
- [2016—2020](early.csv) · [2021—2025](late.csv) · [十年](full.csv) · [逐年](annual.csv) · [逐月](monthly.csv) · [订单](orders.parquet) · [人工条件汇总](screens.csv) · [配对](pairs.csv) · [校验清单](hashes.csv)

**建议**　保留五日恒多作为未来策略需要超越的基准，暂不部署。优先核实真实历史隔夜成本、休市规则和人工放弃理由。当前资料无法证实人工判断的增量价值，继续增加技术指标并不能补足这类证据。维持最终留出期封存。
"""
(R/'REPORT.md').write_text(report,encoding='utf8')
for f in re.findall(r'\]\(([^)]+)\)',report):
    if f!='hashes.csv':assert (R/f).is_file(),f
assert len(old.splitlines())==13
files=[f for f in R.iterdir() if f.is_file() and f.name!='hashes.csv']+list((ROOT/'xau_quant').glob('r7*.py'))+[ROOT/'xau_tests/test_r7.py',OLD/'hashes.csv',OLD/'six_rounds.csv']
pd.DataFrame([dict(file=f.relative_to(ROOT).as_posix(),sha256=digest(f)) for f in sorted(files)]).to_csv(R/'hashes.csv',index=False)
print('verified links; hashed',len(files))

