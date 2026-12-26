from pathlib import Path
import sys,pandas as pd,numpy as np,zipfile
from PIL import Image,ImageDraw,ImageFont
from base64 import b64encode
R=Path(__file__).resolve().parent
def read(k):return pd.read_csv(R/(k+'.csv'))
p=read('pred');s=read('scores');a=read('annual');t=read('trades');r=t[t.strategy=='r50'];first=t[t.strategy=='first']
def table(d,fields,heads):
 v=d[fields.split()].copy();v.columns=heads.split();return v.to_html(index=False,float_format=lambda x:'%.3f'%x,na_rep='—')
def txt(x,y,s,n=20,c='#173753'):pen.text((x,y),s,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=c)
def start(title,sub):
 global im,pen
 im=Image.new('RGB',(1520,1160),'#eff4f9');pen=ImageDraw.Draw(im)
 txt(35,18,title,36);txt(36,76,sub,21)
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
c=(x.bid_close+x.ask_close)/2
for page,g in enumerate([r,first[~first.date.isin(r.date)]]):
 start(['风险中位数过滤  /  保留的交易','风险中位数过滤  /  整天跳过的首笔机会'][page],'每类按两小时盈亏分组后取时间中位例。蓝色为决策前 1 小时，橙色为之后 2 小时。风险分越低越安全是待检验假设。')
 for i,((e,w),u) in enumerate(g.groupby(['E','win'])):
  row=u.iloc[len(u)//2];j=25+740*(i%2);k=124+340*(i//2)
  pen.rounded_rectangle((j,k,j+724,k+318),15,'white')
  txt(j+16,k+12,f'E{e}    {row.time[:16]} UTC    ID {row.id}',22)
  z=c.reindex(pd.date_range(pd.Timestamp(row.time)-pd.Timedelta(hours=1),periods=37,freq='5min')).values
  px=lambda b:j+20+b*12.5
  py=lambda v:k+265-(v-np.nanmin(z))*202/(np.nanmax(z)-np.nanmin(z))
  pen.line((px(12),k+50,px(12),k+271),'#a7b3c7',2)
  for b in range(1,37):
   if np.isfinite(z[b-1:b+1]).all():pen.line((px(b-1),py(z[b-1]),px(b),py(z[b])),'#1d55b5' if b<=12 else '#ca5021',3)
  for b,v in enumerate(['−60m','决策','+60m','+120m']):txt(px(b*12)-14,k+277,v,16)
  for b,v in enumerate([f'风险分  {row.riskScore:.3f}',f'原预测  {row.pnet120:+.2f}',f'校准后  {row.calpnet120:+.2f}',f'实际  {row.net120:+.2f} bp']):txt(j+495,k+75+b*49,v)
 im.save(R/f'chart{page}.png')
def pic(i):return '<img src="data:image/png;base64,'+b64encode((R/f'chart{i}.png').read_bytes()).decode()+'">'
html="""<!doctype html><meta charset=utf-8><title>V6.8 风险过滤与收益校准</title><style>body{font:17px/1.8 Microsoft YaHei,sans-serif;color:#173753;max-width:1150px;margin:3% auto}h2{color:#1959a6}article{padding:18px;background:#edf5fc}img,table{width:100%;margin:14px 0}table{text-align:center;border-collapse:collapse;font-size:14px}th,td{padding:5px;border:1px solid #dce5ef}th{text-align:center;background:#163752;color:white}pre{white-space:pre-wrap;font:inherit}</style>
XAUUSD　/　V6.8　/　2021–2025 逐年评估
<h1>每天最多一笔，风险过滤能否覆盖成本？</h1>
<article>没有策略通过。主策略没有入选交易，不能据此估计胜率。只看风险中位数的 r50 在五年中均落入目标频率，425 笔平均 −3.04 bp。净亏至少 20 bp 的比例从 25.69% 降到 20.24%，但胜率仍约 41%。建议保留风险分作诊断，暂停将它用于自动交易。</article>
<h2>一　机会与交易频率</h2>沿用 V6.5、V6.6 的 E1 上涨回调多、E5 上破多、E7 上涨背景下破空。V6.7 同批 1,312 个候选、759 个机会日，UTC 当天先到先用。first 取当天首笔。r75、r50、r25 是低于各自往年风险分位阈值的首笔。relative 在 r50 上要求校准收益超过历史预测中位，positive 要求校准收益为正，main 同时满足 positive 和 r50。没有当日事后排名，七套规则分别比较，不叠加执行。"""
html+=table(s,'rule y21 y22 y23 y24 y25 n win loss invalid net','方案 2021 2022 2023 2024 2025 合计 胜率 大亏率 失效率 每笔净bp')
html+='<h2>二　收益、成本与过滤效果</h2>每笔按入场中间价归一，1 bp 为万分之一。多单买 Ask 卖 Bid，空单相反，按 V6.5 历史 Tick 到期模拟，主成本为点差加往返 3bp 假设。延迟入场 30 秒，退出不动。空仓记零仅用于每机会日。'
html+=table(s,'rule only stress delay trim years low perDay delta deltaLow','方案 仅点差 加6bp 延迟 去最佳5笔 盈利年 每笔下界 每机会日 增量 增量下界')
html+=table(a[a.strategy=='r50'],'year size mean sum','年度 r50笔数 每笔净bp 固定名义合计bp')
html+='<p>r50 跳过 334 天，原首笔均值 −7.13 bp。保留日首笔原均值 −4.01，32 天换成后续信号，最终 −3.04。每机会日相对改善 +3.68 bp，但空仓仍优于该策略。额外事后随机抽取每年相同数量的首笔 20,000 次，均值 −5.59，95% 模拟范围 [−7.46,−3.68]。这项比较同时包含换单影响，未控制行情状态和日期相关性。所有 1,312 个候选不做日限额时，r50 内外净均值分别为 −4.27 和 −3.88，说明收益改善依赖当天选单方式。</p>'+pic(0)+pic(1)
html+='<h2>三　预测校准</h2>每年仅使用更早年度外推预测，以历史实际均值为中心，对预测偏离历史预测均值的部分乘以限制在 0 至 1 的回归斜率。pnet120 为原始两小时净收益预测，scaled 用过去 32 根 M15 波动率乘 √8 作尺度，先预测标准化收益再还原。pwin 为盈利，pinvalid 为等待确认期间结构失效，ploss 为到期净亏至少 20 bp。cal 表示校准后。连续指标为 R²，概率指标为 AUC，均方误差对概率即 Brier 分数。最高十分位按各行独立排序，仅作诊断。'
html+=table(read('metrics'),'key pred actual mse score top predTop realTop','目标 预测均值 实际均值 均方误差 评分 顶组数 顶组预测 顶组实际')
html+=table(read('params').query("key=='pnet120'"),'year n slope avg forecast','年份 校准样本 斜率 历史实际 历史预测')
html+='<p>同一组原预测最高的 132 笔，均值从 +1.36 调到 −4.14，实际 −15.35。整体 R² 接近零主要来自收缩。2025 年斜率被截为零，所有交易同分，relative 当年自然不触发。LightGBM 的 10% 至 90% 分位区间实际覆盖 74.77%，低于名义 80%。风险综合分区分大亏 AUC 0.537，结构失效 AUC 0.536，失效与最终亏损需要分开评估。</p>'
html+=table(read('bands'),'riskScore loss win invalid net120','固定风险分段 大亏率 胜率 失效率 每笔净收益')
html+='<h2>四　跨轮对照与复核</h2>V6.5 八类事件 32 组没有稳定盈利，V6.6 等待改善部分每机会损失。V6.7 原主筛选逻辑回归、LightGBM、XGBoost 分别 12、25、18 笔，均值 −27.62、−11.10、−5.09 bp。V6.8 同期重算三模型原始输出，与存档对齐。r50 属预设对照，事后关注表现较好的一组仍有选择偏差。下一步若研究，先固定 r50 做反例，检验同日机会顺序和交易成本对结果的影响，尤其是 2021–2023 年。不要根据目标笔数下调正收益门槛。<pre>'+(R/'protocol.txt').read_text(encoding='utf-8-sig')+'</pre>风险分取三项历史经验分位均值，使用未校准概率避免压平排序。每年从头拟合，参数沿用 V6.7，额外分位树深度以 7 叶约束。主评估前数年已用于研究，不是独立最终测试。重载 144 个估计器复算所有输出，核对七策略每日首笔。输入来自原项目 v67，执行顺序 fit.py、study.py、check.py、report.py。daily.csv 仅含机会日，空值为无交易，pred.csv 包含事后结果，切勿作为实时输入。'
(R/'report.html').write_text(html,encoding='utf8')
im.resize((608,464)).save(R/'preview.png')
with zipfile.ZipFile(R/'V68.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in R.iterdir():
  if f.is_file() and f.suffix!='.zip':z.write(f,'v68/'+f.name)
 for n in ['v67/features.csv','v67/labels.csv','v67/pred.csv','factor_deep3/guard.py']:z.write(R.parent/n,n)
with zipfile.ZipFile(R/'V68.zip') as z:assert z.testzip() is None
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()

