import sys,pandas as pd,numpy as np,zipfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from base64 import b64encode
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
def read(k):return pd.read_csv(R/(k+'.csv'))
d=read('signals');d=d[d.year>=2021];g=read('groups');daily=read('daily')
p=d[d.pn120>0];p.to_csv(R/'positive.csv',index=False)
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
c=(x.bid_close+x.ask_close)/2
def txt(a,b,t,n=20,color='#15364c'):pen.text((a,b),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=color)
im=Image.new('RGB',(1540,1460),'#edf4f8');pen=ImageDraw.Draw(im)
txt(32,15,'V6.9    /    八类事件与连续触发',35);txt(34,71,'每类取时间中位例。蓝线为信号前 2 小时，橙线为之后 2 小时。圆点标记同一窗口内其他信号，绿色通过风险过滤，灰色未通过。',19)
for i,(k,b) in enumerate(d.groupby('event')):
 r=b.iloc[len(b)//2];time=pd.Timestamp(r.time);a=20+i%2*760;y=115+i//2*335
 pen.rounded_rectangle((a,y,a+738,y+316),15,'white')
 txt(a+15,y+10,f'E{k}   '+['上涨回调多','下降反弹空','上沿空','下沿多','上破多','下破空','涨势破位空','跌势破位多'][i]+'    '+r.time[:16]+' UTC',22)
 grid=pd.date_range(time-pd.Timedelta(hours=2),periods=49,freq='5min');z=c.reindex(grid).values
 px=lambda j:a+16+j*12.6
 py=lambda u:y+246-180*(u-np.nanmin(z))/(np.nanmax(z)-np.nanmin(z))
 for u in [np.nanmin(z),np.nanmax(z)]:txt(a+628,py(u)-9,f'{u:.2f}',16)
 pen.line([px(24),y+50,px(24),y+253],'#a2adbe',2)
 for j in range(1,49):
  if np.isfinite(z[j-1:j+1]).all():pen.line([px(j-1),py(z[j-1]),px(j),py(z[j])],'#2358af' if j<=24 else '#c55727',3)
 for m in d[(d.date==r.date)].itertuples():
  j=grid.get_indexer([pd.Timestamp(m.time)])[0]
  if j>=0 and np.isfinite(z[j]):
   h=8 if j==24 else 5;pen.ellipse((px(j)-h,py(z[j])-h,px(j)+h,py(z[j])+h),'#008066' if m.R50 else '#9399a3')
 txt(a+15,y+266,f'当日第 {r.seq} 次    大亏概率 {r.ploss:.1%}    预测 {r.pn120:+.2f} bp    实际 {r.n120:+.2f} bp',19)
im.save(R/'charts.png');im.resize((539,511)).save(R/'check.png')
def tab(v,k,h):
 t=v[k.split()].copy();t.columns=h.split();return t.to_html(index=False,float_format=lambda u:'%.3f'%u,na_rep='—')
html="""<!doctype html><meta charset=utf-8><title>V6.9 全信号研究</title><style>body{font:17px/1.8 Microsoft YaHei,sans-serif;color:#17364e;max-width:1160px;margin:3% auto}article{background:#edf4fa;padding:20px}img,table{width:100%;margin:14px 0}table{text-align:center;border-collapse:collapse;font-size:14px}td,th{border:1px solid #d9e2eb;padding:5px}th{background:#183650;color:white}pre{white-space:pre-wrap;font:inherit}</style>
XAUUSD　/　V6.9　/　全信号与市场环境
<h1>每天有多少候选，哪些值得继续验证？</h1>
<article>2021–25 年每有效日 6.24 次原始触发、2.59 次低风险候选、1.69 个包含低风险候选的行情段。预设 Q 没有入选，不能估计其实际胜率。没有证据支持稳定日赚或固定每天交易次数。最值得追查的是 188 次正收益预测全部被风险线排除，可能同时筛掉了大波动中的盈利机会。</article>
<h2>一　先统计全部机会</h2>2016–25 的 69,936 个合格观察时点中，八类触发 12,395 次，同一类型重复全部保留。观察窗口 UTC 工作日 02–15 时，每 15 分钟，须有连续 8 小时历史及有效慢周期背景。2016–18 仅训练，2019–20 产生历史外推用于定风险阈值，主评估 2021–25 共 1,176 个有效日，含零信号日。未读取 2026 行情。
<p>风险筛选后 275 日零次、155 日一次、347 日两三次、399 日四次以上。最高 10 次。相邻信号不超过 30 分钟连成同日一段，可能跨事件和方向。另按前一入选后 122 分钟才再选，仅作为重叠敏感性检查。所有收益为平均每笔 bp，不能累加成组合收益。raw 为全量，R50 为低风险，Q 再加收益与胜率门槛。loss 为两小时净亏至少20bp。</p>"""
html+=tab(read('overall'),'rule n days win loss net only segments segNet solo soloNet','规则 次数 有信号日 胜率 大亏率 净收益 仅点差 段数 段首均值 互斥数 互斥均值')
html+='<h2>二　年度与频率</h2>'
u=daily.groupby(daily.date.str[:4]).agg(days=('date','size'),raw=('raw','sum'),low=('R50','sum'),avg=('R50','mean'),seg=('R50Seg','mean'),solo=('R50Solo','mean')).reset_index()
html+=tab(u,'date days raw low avg seg solo','年度 观察日 原始数 低风险数 日均低风险 日均段 日均互斥')
html+='<h2>三　市场适应性</h2>环境取当时已结束的 20 个纽约交易日，前后段均价及首尾位移合成分数，超过 ±0.30 判涨跌，其他为横盘。状态 1 涨、0 横、−1 跌，方向 1 多、−1 空。分组键顺序见小标题。E1 至 E8 依次为上涨回调多、下跌反弹空、箱体上沿空、下沿多、上破多、下破空、上涨破位空、下降破位多。不同环境触发规则不同，不能视为方向随机对照。</p>2021–23 年原始多空均值 −5.61、−4.53，2024–25 年为 −4.29、−4.90。R50 后两个阶段多空分别为 −6.04、−4.94 和 −0.62、−6.49。2025 年筛后多单 +1.54，空单 −9.82，年度整体 −0.81。牛市有利于部分多单，无法解释所有亏损。'
for key,title in [('state side','状态 / 方向'),('event','事件'),('year','年度'),('phase state side','时期 / 状态 / 方向'),('period','UTC 小时'),('rank','日内序号，4含以后')]:
 html+='<h3>'+title+'</h3>'+tab(g[(g.group==key)&(g.rule!='Q')],'rule key n win loss m30 m60 net m240 segNet','组别 键 次数 胜率 大亏率 30分 60分 120分 240分 段首120分')
html+='<h2>四　模型与失败原因</h2>以信号时已知的背景、箱体、波动、报价、涨跌幅、时段、顺序及事件类型，重新训练逻辑/岭回归、LightGBM、XGBoost，三者等权。每年重训，年初前隔离 7 天。训练目标为两小时大亏、净正及净收益。R50 只按历史外推大亏概率中位数过滤，与 V6.8 混合三项风险不同。'
html+=tab(read('metrics'),'model lossAUC winAUC R2','模型 大亏AUC 盈利AUC 收益R²')
html+='<p>所有 R50 信号中最高预测净收益仍为 −0.32 bp，所以 Q 无交易。事后单独看预测净正的 188 笔，121 个日期，平均预测 +5.88，实得 +3.13，胜率 48.4%，大亏率 31.4%。按段首 140 次降至 +1.44，去掉最佳五笔均值 −1.88。2021 和 2024 年为负。E7 的 58 笔均值 +13.22 bp，属于事后小组，不能晋级。建议冻结这一假设，重点检验大幅运动的收益是否集中于少数日期，以及仓位风险控制能否取代简单排除。</p>'
html+=tab(p.groupby('year').n120.agg(['size','mean']).reset_index(),'year size mean','事后年度 笔数 每笔净bp')
html+='<h2>五　跨轮对比和审计</h2>V6.7 每天只取首笔达标，主模型五年各 12–25 笔。V6.8 三事件 R50 限一笔 425 次、−3.04 bp，移除限额用旧模型 1,163 次、−3.30 bp。本轮扩大事件和重训后 3,049 次、−4.51 bp，多项变化同时发生，不能单独归因。全量两小时有 1 次无退出报价，保留记录，收益统计忽略未决。成交采用收盘后 1 秒指令严格下一笔买卖报价，60 秒超时，额外 3 bp 为假设。未模拟叠加仓位资金约束。沿用历史开发数据，非最终盲测。核对全部触发和四期限收益与旧库一致，全部同类首笔与 V6.5 一致，重载 63 份估计器复算。<pre>'+(R/'protocol.txt').read_text(encoding='utf-8-sig')+'</pre>Q 为空，区块验收无样本可算。signals.csv 的 n30 等为未来收益，ploss 等为预测，早期无预测或无阈值的 False 不表示被实际筛除。groups.csv 含完整交叉统计。复算需原工程，依次运行 fit.py、stats.py、check.py、report.py。<img src="data:image/png;base64,'+b64encode((R/'charts.png').read_bytes()).decode()+'">'
(R/'report.html').write_text(html,encoding='utf8')
with zipfile.ZipFile(R/'V69.zip','x',zipfile.ZIP_DEFLATED) as z:
 for f in R.iterdir():
  if f.is_file() and f.suffix!='.zip':z.write(f,'v69/'+f.name)
with zipfile.ZipFile(R/'V69.zip') as z:assert z.testzip() is None
guard()
