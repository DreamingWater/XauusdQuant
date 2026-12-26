from .r8eval import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import re
def read(name):return pd.read_csv(R/(name+'.csv'),index_col=0)
def table(df):
    def f(v):
        if pd.isna(v):return '—'
        if isinstance(v,(int,np.integer)):return str(v)
        return f'{v:,.2f}' if isinstance(v,float) else str(v)
    return '|组别|'+'|'.join(map(str,df.columns))+'|\n|---|'+'---:|'*len(df.columns)+'\n'+'\n'.join('|'+str(i)+'|'+'|'.join(map(f,row))+'|' for i,row in zip(df.index,df.astype(object).values.tolist()))
def show(df,keys,cols,title):
    v=df.loc[keys,cols.split()].copy()
    v.columns=title.split()
    return table(v)
def groups(names,hs):
    return [key+'_'+str(h) for h in hs for key in names.split()]
l=read('results').join(read('mark'))
y=read('annual');m=read('monthly')
a=pd.read_csv(R/'ablation.csv')
a=a[(a.h==8)&(a.hour==2)]
u=a[a.period==2016].set_index('book').join(a[a.period==2021].set_index('book'),rsuffix='_late')
diag=read('diagnostics');diag.hit*=100
state=pd.read_csv(R/'regime.csv').query('hours==8').set_index('state').rename(index={-1:'下跌',0:'震荡',1:'上涨',2:'转折候选'})
prior=ROOT/'r7_run'
assert not l.passed.any()
prev=pd.read_csv(prior/'seven_rounds.csv',index_col=0)
pd.concat([prev,y.rename(index=lambda s:'R8_'+s)]).to_csv(R/'eight_rounds.csv')
past='\n'.join([v for v in (prior/'REPORT.md').read_text(encoding='utf8').splitlines() if v.startswith('|第')])
assert len(past.splitlines())==20
best=['Rule_8','Rule_8a','Gold_24','Gold_72','Full_72']
add='\n'.join(f"|第八轮 {k}|{v.closed:.0f} / {v.unknown:.0f}|{v.net_bp:,.2f}|{v.mean_bp:.2f}|{v.win_pct:.2f}%|{v.pf:.2f}|{v.drawdown_bp:,.2f}|{v.positive:.0f}|" for k,v in l.loc[best].iterrows())
fig,ax=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
for k,c in zip(['Rule_8a','Rule_8','NoBuffer_8'],['#02766b','#2a5f93','#c35232']):
    ax[0].plot(pd.to_datetime(m.index),m[k].cumsum(),label=k,color=c)
for k,c in zip(['Long_72','Gold_72','Full_72'],['#2a5f93','#02766b','#c35232']):
    ax[1].plot(pd.to_datetime(m.index),m[k].cumsum(),label=k,color=c)
for ar,ttl in zip(ax,['8h   /   Intraday','72h   /   Comparison only']):
    ar.set_title(ttl);ar.set_ylabel('Cumulative net bp');ar.legend();ar.grid(alpha=.18);ar.axhline(0,lw=.6,color='#333')
fig.savefig(R/'paths.png',dpi=155);plt.close(fig)
report=f"""# 第八轮 XAUUSD｜长期观察，日内交易

**没有方案同时通过收益、回撤和稳定性检验。** 本轮重点是日内平仓。完整模型在四个日内期限均空仓。宏观与价格共同确认的 8 小时规则在后五年取得 +189.86 bp，仍有 2 笔未决。只取 UTC 02 时的诊断组取得 +346.11 bp，但在前五年亏损 1,157.09 bp。跨日表现较好的 72 小时黄金单市场模型有 50 笔平仓、1 笔未决，净额仍落后于固定做多。

[事前方案](protocol.md) · [全部 64 组结果](results.csv) · [八轮年度对照](eight_rounds.csv) · [逐季训练](folds.csv) · [分状态分析](regime.csv) · [逐笔结果](trades.parquet)

## 1　四个周期的分工

|名称|本轮取值|如何使用|
|---|---|---|
|观察周期|5、10、20、60 日|截至决策时的长期背景。金价按相同 UTC 钟点的工作日比，宏观按各自观测日比|
|信号周期|15 分钟和 1 小时|读取已完成的 M15 及最近四根聚合的信息。每天 UTC 02、11 时收盘后 1 秒才决策，北京时间 10、19 时。不是每 15 分钟开仓|
|预测周期|1、2、4、8 小时各自建模|预测对应退出规则下的中间价变动、绝对变动和双边点差，按实际可成交退出构造训练目标|
|持仓周期|主组当日到期，最晚 UTC 20:50 发出重试|有真实成交才计时。另设 24、72、119 小时对照。五个自然日为上限，不用第七轮可能跨七个自然日的五工作日规则|

2016—2020 初始训练，2021—2025 逐季向前扩展。每个季度只训练已退出且计划到期加一分钟早于切点的样本。每个期限独立运行，同一时钟即使跳过交易也保留冷却期。固定名义逐笔相加，1 bp 为入场中间价的万分之一，累计 bp 不等于本金复利收益。不同账户不叠加。

## 2　日内主结果

Long 是每个合格时点固定做多。Rule 要求 20 日趋势明确、5 日不逆向、美元与 10 年实际收益率过去 20 期变化都与金价趋势反向、M15 与 1 小时变化均顺势。Full 是完整模型。NoBuffer 仅去掉波动安全余量，仍须覆盖预计成本。8a 为看到提前休市问题后单列的 UTC 02 时子样本，不是独立测试。

{show(l,groups('Long Rule Full NoBuffer',[1,2,4,8])+['Long_8a','Rule_8a'],'closed unknown net_bp mean_bp pf positive drawdown_bp mark_dd','平仓 未决 净bp 每笔 PF 盈利年 平仓回撤 M5回撤')}

PF 是总盈利除以亏损绝对值。M5 回撤使用有报价的五分钟时点按对手价模拟平仓，跨日按自然日近似计费，不能代表最坏逐笔回撤。未决订单、无报价区间及保证金强平风险未进入回撤。空仓没有可估计的交易风险。

![月度累计收益](paths.png)

### 为什么完整模型没做日内交易

ExtraTrees 每次拟合 80 棵树，最大深度 5，叶节点至少 12 个样本或历史笔数的 3%，每次分裂抽 65% 特征。训练目标是三项连续数值。预测方向由预计变动正负决定。净空间等于预测变动绝对值减预计点差、额外 3 bp 和对应资金成本，再减预测绝对波动的 15%。只有正值才放行。

{show(diag,diag.index,'count mean_spread max_edge max_buffered corr hit forced','机会 平均点差 最大扣费后空间 再扣风险余量后最大值 预测相关 方向吻合% 强制交易净bp')}

1、2 小时连预计交易成本都未覆盖。4、8 小时去掉风险余量后分别平仓 88、70 笔，均亏损。强制按方向交易的 8 小时命中约 52%，净额仍为负。方向准确率不能代替收益检验。Gold 仅用黄金，Dollar 在黄金上增加美元与名义利率等，Full 再加实际利率及名义实际利差，Lag 将宏观再推迟一天。LongGate 只放行 Full 多单。几组带风险余量的模型均未放行日内订单。

## 3　长期状态是否能预测短线

用 20 个工作日同钟涨跌幅除以过去 20 个工作日单日涨跌幅标准差乘 √20 所得尺度。绝对值小于 0.65 算震荡，超过或达到该阈值且 5 日方向相反算转折候选，否则按符号分涨跌。它们是当时可用的分类，转折并未得到未来行情确认。下表为随后 8 小时的已平订单均值。

{show(state,state.index,'n unknown change movement buy sell rmse','样本 未决 中间价变化 绝对变化 做多净bp 做空净bp 预测均方根误差')}

四种状态下一律做多或一律做空的平均净额均为负。上涨状态后续波动较大，但其平均方向变化约 1.81 bp，和下跌状态的 1.88 bp 非常接近。当前状态划分对波动幅度的区分比方向更明显。

### 8 小时规则拆分

以下只在 UTC 02 时观察。Trend 只看趋势，Price 再加短周期确认，USD 和 Real 分别在 Price 上单独增加美元或实际收益率确认，Rule 要求全部满足。

{show(u,u.index,'n net mean n_late net_late mean_late buy_late sell_late','前五年笔数 前五年净额 前五年每笔 后五年笔数 后五年净额 后五年每笔 多单净额 空单净额')}

后五年单加实际收益率得到 +332.24 bp，再加美元仅增加约 13.87 bp。前五年加入实际利率后仍为负。加入条件也改变了交易次数，因此不能把差额直接认定为因果贡献。UTC 11 时的完整规则后五年另亏 156.25 bp。02 时组去掉最佳五笔后为 −38.98 bp，95% 区间跨零。

## 4　跨日对照与成本边界

{show(l,groups('Long Gold Dollar Full Lag Rule',[24,72,119]),'closed unknown net_bp positive pf drawdown_bp carry flat2 flat5','平仓 未决 净bp 盈利年 PF 平仓回撤 每笔资金成本 日费2净额 日费5净额')}

- **可核对的成本**来自项目历史双边报价。多单 Ask 进 Bid 出，空单反向，首个严格晚于指令的报价，最多等 60 秒。往返另扣 3 bp 是沿用的假设，佣金与滑点未获账户账单确认。结果表 no_extra、double 列分别按 0、6 bp 重算，保持原选单不变。
- **日结规则**参照 [OANDA 公开融资说明](https://www.oanda.com/uk-en/trading/financing-costs/) 的纽约 17 时日结。所有已平日内记录都未跨该边界。本项目没有指定交易账户及逐日多空掉期清单，不能确认其历史实际扣款。未决不等于按时出场。
- **跨日估算**按入场可知的美国三月期国债年率，多头加 2 个百分点，空头取负年率再加 2 个百分点，按自然日数除以 365 折算。2 个百分点是研究假设，三月美债只作美元资金成本代理。未还原经纪商加价、金租利率、三倍日及节假日。日费 2/5 表示双向每天扣 2/5 bp。三个恒多期限在日费 5 情景均为负。
- UTC 11 时跨日组不计划在周末或跨年退出。无报价每五分钟重试，最迟起点后 119 小时 55 分钟发令。24 小时恒多有两笔延迟，最长约 83 小时，不能将该组理解成精确 24 小时。所有确认成交持仓均小于 120 小时。8 小时恒多有 29 条未决，72 和 119 小时分别有 4 和 2 条。主时钟未决参见[异常记录](exceptions.csv)，缺少的退出价格不填补，不能证明这些仓位可按上限真实退出。

## 5　能否超越固定做多并降低回撤

{show(l,best,'net_bp gain dd_saved mark_dd same lift matched low high','净额 超全时恒多 平仓回撤减少 M5回撤 同点恒多 方向增益 等频恒多期望 净额下界 净额上界')}

全时基准与策略同期限同一机会集。相同入场做多只改变方向。等频期望按每季度和 UTC 时点分层，按保留的闭合数乘原层恒多均值。它是事后归因，不能事前确定成交数。净额区间用 60 个月按三个月循环区块抽样 4,000 次，未调整多重尝试。完整区间见 [results.csv](results.csv) 中 lift_low、lift_high、match_low、match_high。

- Rule_8a 对比同点恒多提高 534.41 bp，但方向差额区间约为 −357 至 +1,574 bp。与全时恒多比较的减亏含有大量少交易的影响。
- Gold_24 比全时恒多多赚 251.64 bp，平仓回撤下降约 1,297 bp，但仅 30 笔，净额下界为负，去掉最佳五笔后也转亏。
- Gold_72 取得 +2,220.75 bp，平仓回撤较全时恒多少 1,794.23 bp，净收益仍比恒多少 588.31 bp。50 笔里 49 笔做多，同点恒多已经取得 +1,981.61 bp，方向差额由一笔空单产生。其净额区间下界虽为正，仍有未决且样本远低于门槛。Full_72 加入宏观后反而亏损。
- 主门槛要求至少 300 笔、至少 4 个盈利年、PF 至少 1.2、净额区间下界为正、额外费用翻倍仍正、零未决、跑赢相同期限恒多并降低平仓回撤。没有通过者。

### 代表方案逐年净额

{table(y.loc[best+['Long_72','Long_119']])}

## 6　与前七轮比较

历史行沿用[第七轮存档](../r7_run/REPORT.md)。均为 2021—2025，但时点、期限、持仓频率和隔夜假设不同。第七轮五工作日仅引用原有统计，本轮没有重跑超出五个自然日的持仓。

|方案|平仓 / 未决|净 bp|每笔|胜率 %|PF|平仓回撤|盈利年|
|---|---:|---:|---:|---:|---:|---:|---:|
{past}
{add}

第一、二轮的直接预测与分状态方法没有通过稳定要求。二、三轮严格入场与学习退出、第四轮日线组四小时曾小样本盈利。第五轮去重及第六轮规则筛选表明减少无效交易很重要，但严格筛选容易空仓。第七轮的周级收益高度依赖上涨行情。本轮把观察和持仓拆开后，日内宏观确认出现局部正收益，前五年却无法复现。跨日收益仍主要来自做多敞口。上述开发期已被反复研究，不能当成独立验证。

## 7　数据来源与复核

- 从[美国财政部按年 XML 接口](https://home.treasury.gov/treasury-daily-interest-rate-xml-feed)下载 2016—2025 年实际收益率。2,499 个观测日，与存档名义利率、三月期国债日期核对。5、10 年实际收益率作为实际利率代理，10 年名义减实际作通胀预期代理。2,515 个美元指数观测日沿用第四轮 [DX-Y.NYB 收盘价](https://finance.yahoo.com/quote/DX-Y.NYB/history/)。[合并日期表](daily.csv)
- 按纽约次日 06:00 开放，向后匹配，超过七天失效。按观测日计算 5/10/20/60 期变化。额外延后一天的 Lag 单独拟合。历史文件不是完整实时修订版本，延迟不能消除所有供应商修订偏差。Full 输入 51 列，训练不使用真实退出时间、未来点差或当期实现波动作为特征。
- 已复算 120 个月文件哈希和 21,316 条分期限机会的开平端点、重试空档、持仓时间与同组间隔。核对 560 次季度拟合边界、7 个末季模型重载、门槛、月度和年度加总。71 项自动化测试通过。未加载 2026 年行情，未支付数据费用。[报价检查](replay.log) · [模型核验](verify.log) · [测试](tests.log)
- 复现顺序为项目虚拟环境运行 python -m xau_quant.r8study、r8eval、r8replay、r8verify、r8extra、r8report，均使用相同包前缀。依赖开发区报价、第七轮报价网格、第四轮日线与财政部名义利率快照、本轮年度 XML。[模型输入](features.parquet) · [预测](predictions.parquet) · [分项实验](ablation.csv) · [模型诊断](diagnostics.csv) · [月度](monthly.csv) · [文件校验](hashes.csv)

**研究决策**　保持日内为主，暂不部署，不因某一组事后盈利而延长持仓。下一步若继续，最有价值的新增证据是有准确发布时间的盘中美元、利率变化和账户成交费用。用此前固定的入场、退出及成本口径验证，保留最终测试期。
"""
(R/'REPORT.md').write_text(report,encoding='utf8')
for path in re.findall(r'\]\(([^)]+)\)',report):
    if not path.startswith('https') and path!='hashes.csv':assert (R/path).is_file(),path
files=[f for f in R.iterdir() if f.name!='hashes.csv']+list((ROOT/'xau_quant').glob('r8*.py'))+[ROOT/'xau_tests/test_r8.py',prior/'seven_rounds.csv',prior/'REPORT.md']
pd.DataFrame([dict(file=f.relative_to(ROOT).as_posix(),sha256=digest(f)) for f in sorted(files)]).to_csv(R/'hashes.csv',index=False)
print('verified links and hashed',len(files))

