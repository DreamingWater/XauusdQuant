from events import *
from base64 import b64encode
import zipfile
from PIL import Image
def pic(k):return '<img src="data:image/png;base64,'+b64encode((R/(k+'.png')).read_bytes()).decode()+'">'
def table(d,fields,heads):
 v=d[fields.split()].copy();v.columns=heads.split();return v.to_html(index=False,float_format=lambda a:'%.3f'%a,na_rep='—')
s=pd.read_csv(R/'scores.csv');f=pd.read_parquet(R/'outcomes.parquet');e=pd.read_parquet(R/'events.parquet')
h="""<!doctype html><meta charset=utf-8><title>V6.5 黄金行情事件与结果标签</title><style>body{font:17px/1.85 Microsoft YaHei,sans-serif;color:#193550;max-width:1150px;margin:3% auto;padding:2%}h1,h2{line-height:1.45}h2{color:#14559d;margin-top:2em}article{background:#eff5fb;padding:20px 28px}img,table{width:100%;margin:15px 0}table{font-size:14px;border-collapse:collapse;text-align:center}th,td{padding:5px;border:1px solid #dde5ef}th{background:#19334e;color:white;text-align:center}tr:nth-child(even){background:#eff5fb}pre{white-space:pre-wrap;font:inherit}@media print{tr,img{break-inside:avoid}}</style>
XAUUSD　 /　 V6.5　 /　 2016–2025　 /　 纯事件回放
<h1>八类黄金事件触发后，价格运动能否覆盖交易成本？</h1>
<article><b>结论　32 个组合均未达到验收条件。</b> 新库共 4,578 次触发，18,312 个期限标签。9 个组合毛收益为正，计入真实点差只剩 1 个微正。加往返 3 bp 后全部为负，前后五年分别也全负。最好的组合只有一年净盈利，全部组合最多三年。结论仅限这些触发和退出条件，不能外推为黄金市场不存在其他规律。<p>建议暂缓训练交易模型。若继续，优先验证 E1 的回调结束条件能否带来超出同方向、同背景做多的增量。不要用本批数据反复调参后宣称独立验证。2026 年行情未读取。</p></article>"""+pic('matrix')
h+="""
<h2>一　最接近盈亏平衡的事件</h2>
E1 两小时共有 809 次上涨回调做多。平均中间价顺向变化 +1.977 bp，点差成本约 1.951 bp，只剩 +0.026 bp。仅扣点差时十年中五年盈利。额外成本 3 bp 后剩 −2.974 bp，只有 2018 年为正。前五年 −2.709，后五年 −3.155。校正后均值区间约 [−5.83, −0.15]。这组是事后挑出的最高分，不能当作推荐策略。
<p>在可配对样本中，E1 平均 −3.357 bp，对照 −3.569 bp，差 +0.212 bp，校正区间 [−4.19, 4.39]。E7 两小时的配对增量最大，为 +2.925 bp，区间 [−3.85, 10.48]，配对事件本身仍亏 5.408 bp。32 组有 12 组配对差额为正，均没有正的校正下界。额外事后检查将所有方向反向，按相同点差和 3 bp，最佳均值也只有 −0.308 bp。</p>
<h2>二　各期限表现</h2>
按事件行汇总，同一触发的四个期限共享行情，不可当作四笔独立交易。bp 表示入场中间价的万分之一。胜率、覆盖率、利润因子均为比例。利润因子为正收益和除以亏损绝对值和。"""
u=f.groupby('h').agg(n=('net','count'),gross=('gross','mean'),spread=('spread','mean'),net=('net','mean'),win=('profitable','mean'),mfe=('mfe','mean'),mae=('mae','mean')).reset_index()
u['solo']=f[f.exclusive].groupby('h').net.mean().values
h+=table(u,'h n gross spread net win mfe mae solo','分钟 有效 毛收益 点差 净收益 胜率 MFE MAE 互斥净收益')
h+=table(s,'event h n gross spreadOnly net med win profitFactor posYears','事件 分钟 笔数 毛收益 仅点差 净收益 中位数 胜率 利润因子 正年数')+pic('annual')
h+="""
<h2>三　成本、时段与对照</h2>
使用相同日内信号，价格为历史报价模拟，未接入真实账户。入场时多单买 Ask、空单卖 Bid，平仓反向。以入场中间价统一归一化。实际历史点差已包含在现金收益内。另计 3 bp 是继承的敏感性假设，未经个人经纪商账单核实。未模拟排队、市场冲击、强平或动态仓位。固定时限取指令到期，延时情形仅把入场再延后 30 秒。
<p>从 69,936 个有效盘中时点中，每类每天只保留第一次。2,814 个全局互斥信号按时间先到先用，下一次至少相隔 242 分钟，涵盖四小时与报价等待。全局互斥只控制持仓重叠，背景仍有重叠。每类单独测算和全局互斥均无正均值组合。对照 4,297 个，完整配对 17,169 个期限。对照允许使用季度内其他日期作研究比较，未输入下单逻辑。没有匹配相同新闻、点差和所有潜在因素，差额不能解释为因果关系。</p>"""
h+=table(s,'event h early late stress delay exclusive pairs pairedEvent control diff','事件 分钟 前五年 后五年 加6bp 延迟30秒 互斥 配对数 事件均值 对照均值 增量')
h+='<h3>校正区间与路径风险</h3>三个月循环区块按事件发起月份重采样，事件和匹配差额各自按 32 组校正。路径值按当时可直接平仓价格扣额外成本计算，MFE 和 MAE 为区间内最大与最小净收益，不能视为能实际捕捉到的收益。触及顺序不代表一定按阈值成交。'
h+=table(s,'event h lo hi pairLo pairHi paths mfe mae TP SL none','事件 分钟 均值下界 上界 增量下界 上界 路径数 MFE MAE 先+20 先−20 未触及')
h+="""
<h2>四　数据、事件与标签边界</h2>
沿用 V6.3 已修复的时槽。以纽约 17 时已收盘交易日做背景，最近 20 个有行情的交易日跨度≤34 天、有效 H1 ≥400、最后一小时存在、背景时龄≤90 小时。使用双边对应 OHLC 均值近似中间价。效率按连续有效段计算，断点后从首个有效小时开盘重启计步，分子分母使用同组步幅，记录为 eff，不用它筛选。V6.3、V6.4 的原文件和旧成绩未改动。
<p>盘中只使用当时已收盘 M15。32 根历史线与当前线必须连续有效，事件比较的是局部 8 小时箱体，背景使用慢周期。最早实际触发时点为 UTC 06 时段，晚于候选起点，原因是连续性限制。E3、E4 另要求收回箱内。E7、E8 代表逆大趋势的局部破位候选，不能据此认定长期反转。未验证完整人工战法。</p>
<pre>"""+(R/'protocol.txt').read_text(encoding='utf-8-sig')+"""</pre>
<p>120 个月按序读取，核验 SHA-256 清单，2021 年 3 月合入项目既有 9 条恢复报价。逐笔复核主事件与对照的进出时间和报价，检查延迟入场时间。8 个主事件期限和 13 个对照期限未在时限内找到平仓报价，未虚构退出价。实际账户仍会面对持仓未平风险。35 个主事件期限存在超过 120 秒的内部无报价时段，只保留可观察到的到期收益，不推断路径。剩余 18,269 个期限按报价序列计算极值及触及顺序。同毫秒内双向阈值冲突记 tie，本批无此项。历史报价不保证逐笔无遗漏。</p>
<p>事件文件在生成结果前锁定，另抽 241 次重算箱体。视觉抽查每类 3 例，先看截至信号的图再展开单例结果。背景与目视方向一致 19/24。抽查前已知整体成绩，非完全独立验证。蓝线为此前 20 日，绿线为盘中 33 根收盘线，两图刻度不同。</p>"""+pic('blind')
h+='<h2>五　真实样例</h2>每类各取一个盈利、一个亏损例。曲线为 M5 中间价代理，实际收益按 Tick 计算。按结果选图仅用于解释，不能由图估计胜率。'+''.join(pic('events'+str(i)) for i in range(4))
h+="""
<h2>六　文件使用说明</h2>events.csv 仅含信号与事后配对索引，asof 和 time 均为 UTC，side 为 +1 做多、−1 做空。control 是事后对照日期，建模时必须剔除，exclusive 表示全局互斥选样。outcomes.csv 按 id 与 h 关联，时间 entry、exit 为 Unix 毫秒，signal 为 UTC，gross、spread、net、mfe、mae、diff 均为 bp，hitSeconds 从实际入场起算。signedMove 是按交易方向的中间价变动符号。结果字段严禁进入当前特征。exceptions.csv 为主事件异常，endpoints.parquet 包含对照及未决。scores.csv 和 annual.csv 保留完整精度。原项目内复算顺序为 events.py、replay.py、stats65.py、verify.py、charts.py、report.py，依赖项目既有行情与报价缓存。视觉抽查标签另存 blind.csv。</p>"""
(R/'report.html').write_text(h,encoding='utf8')
assert h.count('data:image/png')==7
for p in R.glob('*.png'):Image.open(p).verify()
guard()
with zipfile.ZipFile(R/'V65.zip','x',zipfile.ZIP_DEFLATED,compresslevel=2) as arc:
 for p in R.iterdir():
  if p.is_file() and p.suffix!='.zip':arc.write(p,'v65/'+p.name)
with zipfile.ZipFile(R/'V65.zip') as arc:assert arc.testzip() is None
print((R/'V65.zip').stat().st_size);guard()
