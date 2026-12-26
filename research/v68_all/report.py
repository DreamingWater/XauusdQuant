from pathlib import Path
import pandas as pd,numpy as np,zipfile,sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
v=pd.read_parquet(R.parent/'v65/candidates.parquet')
d=pd.read_csv(R/'three.csv');e=pd.read_csv(R/'eight.csv');days=pd.read_csv(R/'daily.csv',index_col=0)
assert len(e)==v.event.gt(0).sum()==12395 and len(d)==6461 and e.time.is_unique
assert d.groupby('date').size().sum()==days.three.sum()
a=pd.read_csv(R/'annual.csv');a[['跌','横','涨']]=pd.crosstab(v.time.dt.year,v.state,normalize='index').tail().values
a.columns='年 首价 末价 涨跌% 路径效率% 有效日 日均 无信号 仅1次 2至3次 至少4次 跌 横 涨'.split()
def tab(x):return x.to_html(index=False,float_format=lambda x:'%.3f'%x)
h="""<!doctype html><meta charset=utf-8><title>全信号复盘</title><style>body{font:17px/1.8 Microsoft YaHei,sans-serif;color:#19364a;max-width:1160px;margin:3% auto}table{border-collapse:collapse;width:100%;text-align:center;font-size:14px}td,th{padding:5px;border:1px solid #ddd}th{background:#215275;color:white;text-align:center}</style>
<h1>取消首笔限制后，信号在什么行情下有效？</h1>
2016–2025 全部八类 12,395 次，E1、E5、E7 共 6,461 次。以下聚焦 2021–2025。每个有效 M15 时点独立统计，同类重复和持仓重叠都保留。收益为历史双边价加往返 3 bp 后每笔均值，未决留空，不能把重叠收益直接累加为账户表现。
<h2>行情与三类信号频率</h2>价格为当年首末有效 M15 收盘中间价代理。效率为每日末价净位移绝对值与逐日变动绝对值和之比。跌横涨为全部候选时点前 20 个已完成纽约交易日状态占比。有效日要求有足够盘中历史。"""+tab(a)
h+='<h2>事件与顺序</h2>立即入场两小时。编号 4 表示当天第 4 次及以后。C、R 是 V6.6 等确认、等回踩实际触发后的两小时收益。'
for n in ['rank','event','pass50']:
 x=pd.read_csv(R/(n+'.csv'));x.columns=['年份组',n,'信号','立即','胜率','C','R'];h+=tab(x)
h+='<h2>八类事件两小时均值</h2>八类中有一项退出报价缺失。'
e=e[e.year>=2021];d=d[d.year>=2021]
h+=tab(e.pivot_table(index='year',columns='event',values='n120').reset_index())
h+='<h2>三类信号的筛选前后</h2>R50 沿用旧模型和旧阈值，训练时只见过同类首笔，后续信号仅作迁移检查。C、R 触发数按原始信号日计，不代表同时可独立成交。'
h+=tab(d.groupby('year').agg(全部=('seq','size'),立即均值=('n120','mean'),确认数=('C','count'),回踩数=('R','count')).join(d[d.pass50.eq(True)].groupby('year').n120.agg(['count','mean']).rename(columns={'count':'R50数量','mean':'R50均值'})).reset_index())
h+='<p>2024–25 年第二笔均值接近零，第四笔起反而较差，未发现普遍的越晚越好。三类事件按定义只覆盖上升与横盘背景。后续建议按同一段行情标记信号簇，保留每次触发并同时报告独立行情段统计。每日 2–3 次用作观察目标。未使用 2026 行情。</p>'
(R/'report.html').write_text(h,encoding='utf8')
with zipfile.ZipFile(R/'all_signals.zip','x',zipfile.ZIP_DEFLATED) as z:
 for f in R.iterdir():
  if f.is_file() and f.suffix!='.zip':z.write(f,f.name)
with zipfile.ZipFile(R/'all_signals.zip') as z:assert z.testzip() is None
guard()
