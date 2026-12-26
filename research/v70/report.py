from pathlib import Path
import pandas as pd,numpy as np,zipfile,xml.etree.ElementTree as ET
R=Path(__file__).resolve().parent
read=lambda k:pd.read_csv(R/(k+'.csv'))
s=read('scores');g=read('focus');p=g.dropna(subset=['base']);d=read('results');a=read('annual');paths=np.load(R/'paths.npz')
keys=list(s.rule.unique());names=dict(zip(keys,'到期 固定20 对称损20盈40 波幅2R 结构失效 移动止损 保本 30分检查 分批'.replace('对称损','损').split()))
def table(t,cols):
 t=t.copy();t.columns=cols.split()
 return t.to_html(index=False,float_format=lambda v:f'{v:.2f}',na_rep='—',border=0)
def svg(r):
 y=paths[str(r.id)];lim=max(abs(y).max(),40)*1.15
 Y=lambda v:155-110*v/lim
 z=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 320" style="font:14px Microsoft YaHei;background:white"><rect width="760" height="320" fill="white"/><text x="18" y="23">E{r.event} · #{r.id} · {r.time[:16]} UTC · {"空" if r.side<0 else "多"} · 到期 {r.base:+.1f} bp</text>'
 for v in [lim,0,-lim]:
  z+=f'<path d="M65 {Y(v)}h650" stroke="#b7c5cd"/><text x="9" y="{Y(v)+4}">{v:.0f}</text>'
 for i in range(0,121,30):z+=f'<text x="{60+i*5.3}" y="284">{i}分</text>'
 z+='<polyline fill="none" stroke="#146592" stroke-width="2" points="'+' '.join(f'{65+i*5.3},{Y(v)}' for i,v in enumerate(y))+'"/>'
 for i,(k,color) in enumerate(zip(['fixed','trail','clock'],['#cc4411','#8255ba','#008564'])):
  v=getattr(r,k);m=getattr(r,k+'Min')
  z+=f'<circle fill="none" stroke="{color}" stroke-width="2" cx="{65+m*5.3}" cy="{Y(v)}" r="{4+i*3}"/><text x="{65+215*i}" y="309" fill="{color}">{names[k]} {v:+.1f} bp</text>'
 z+='</svg>';ET.fromstring(z);return z
css='<meta charset="utf-8"><style>body{max-width:1140px;margin:36px auto;padding:0 16px;color:#15324a;font:16px/1.75 Microsoft YaHei}table{width:100%;font-size:14px;border-collapse:collapse}td,th{text-align:right;padding:5px;border-bottom:1px solid #dde8ed}th,h2{color:#076c73}tr:nth-child(odd){background:#f0f6fa}svg{width:100%}section{display:grid;grid-template-columns:1fr 1fr;gap:8px}h2{margin-top:36px}</style>'
z=css+'''<h1>XAUUSD ｜ V7.0　退出方式能改善盈利吗？</h1>
<p>2016–2025 全信号回放　／　2021–2025 滚动预测子集　／　每笔净收益单位 bp（1 bp 为入场中价的万分之一）</p>
<h2>结论　27 组检验，0 组通过</h2>
<p>三组均由两小时到期取得最高均值。整体去掉最佳日即转亏。E7 的盈利主要集中在少数大行情，移动止损尤其容易提前退出。E6 只有 29 个日期，2021、2022 均亏损。没有足够证据用新退出规则替换原基准，也不能认定基准稳定盈利。</p>
<h2>一　从 V6.9 的 188 条追到逐笔成交</h2>
<p>固定原 pn120 大于零的信号，不重新挑选。188 条到期均值 +3.13，去最佳五笔 −1.88。2021-03-29 的 #5392 间隔 232.163 秒，2025-04-04 的 #11408、#11409 间隔 137.119 秒。三笔到期分别 −7.82、+80.39、+16.37，无法确认缺口内触发次序。保留原值，九种退出统一用其余 185 条。</p>'''
t=g.groupby('event').agg({'n120':['size','mean'],'base':['count','mean']}).reset_index();t.columns=range(5)
z+=table(t,'事件 总数 原到期 可回放 同样本到期')
z+='<p>全部 12,395 条独立计分，每天不限次数。4 条端点不满足回放要求，18 条路径间隔超过 120 秒。下表为全库对照，早年没有同口径滚动预测。重叠交易共用行情，不能把信号收益相加当作账户收益。</p>'
u=d.rename(columns={'atr_y':'atr'})[keys].mean().reset_index();u.iloc[:,0]=u.iloc[:,0].map(names)
z+=table(u,'规则 全库可回放12373笔均值')
for e in [0,7,6]:
 b=p if not e else p[p.event==e];c=s[s.E==e].copy();c.rule=c.rule.map(names);c.win*=100;c['ratio']=c.gain/-c.loss
 z+='<h2>'+{0:'二　全部预测正收益',7:'三　E7 上涨背景下局部下破做空',6:'四　E6 下破做空'}[e]+f' ｜ {len(b)} 笔，{b.date.nunique()} 日</h2>'
 z+=table(c['rule mean median win gain loss ratio pf tail worst'.split()],'退出 均值 中位 胜率% 平均盈 平均亏 盈亏比 盈利因子 最差一成均值 最差')
 z+='<p>盈亏比按平均盈利除以平均亏损绝对值。盈利因子按总盈利除以总亏损绝对值。以下区间已校正 27 组比较，增量均与同笔到期配对。</p>'
 z+=table(c['rule stress trim noDay segment solo lo hi delta deltaLo deltaHi'.split()],'退出 加费 去前五 去最佳日 每段首笔 互斥 下界 上界 增量 增量下界 增量上界')
 f=a[a.E==e].iloc[:,1:].copy();f.rule=f.rule.map(names)
 z+=table(f,'退出 2021 2022 2023 2024 2025')
 w=b[b.base>0];l=b[b.base<=0]
 z+=f'<p>到期盈利 {len(w)} 笔，峰值中位 {w.mfe.median():.1f} bp，见顶时间中位 {w.peakMin.median():.0f} 分钟。到期亏损 {len(l)} 笔，对应 {l.mfe.median():.1f} bp 和 {l.peakMin.median():.0f} 分钟。固定 ±20 将 {sum(w.fixed<=0)} 笔盈利变为非盈利，挽回 {sum(l.fixed>0)} 笔亏损。移动止损对应 {sum(w.trail<=0)} 和 {sum(l.trail>0)} 笔。峰值只有事后可知。</p>'
 if e:
  z+='<section>'
  for group in [w,l]:
   r=next(group.loc[[(group.base-group.base.median()).abs().idxmin()]].itertuples());z+=svg(r)
  z+='</section><p>左、右分别取最接近到期盈利、亏损中位数的信号。蓝线为每分钟按当时可成交报价平仓的净盈亏，空单向上表示金价下跌。圆圈为逐 Tick 实际模拟退出，可能偏离分钟线。</p>'
z+='<h2>五　执行、稳健性与局限</h2><p>'+(R/'protocol.txt').read_text(encoding='utf-8-sig')+'</p>'
z+='''<p>信号时间加一秒后严格下一报价入场，多买 ask 卖 bid，空卖 bid 买 ask。到期为信号加两小时一秒后下一报价。保护性指令按模拟市价处理，最迟在到期平仓，实际损失可超过阈值。结构退出按对手价，固定、波幅、保本与分批按净收益触发。加费仅在原成交结果减 3 bp。分批假设成本按数量线性计算。</p>
<p>用 60 个月循环抽取 20 个连续三月块，保留同月信号相关性。每段首笔和互斥仅作敏感性检查，互斥按退出时长另留两分钟缓冲。样本少，区间近似，校正未涵盖前几轮研究选择。E7 仅覆盖 56/58，低于预设 98%，去前五转负。E6 去最佳日后也为负。年度平均不能说明每个市场阶段都有效。</p>
<p>建议冻结两小时基准，先按日期检验 E7 大盈利是否能由入场前信息区分，并对 E6 在不同年份的失败样本配对。当前不建议继续用同一批样本调阈值或实盘。未使用 2026，未训练新模型。</p>'''
(R/'report.html').write_text(z,encoding='utf8')
gallery=css+'<h1>V7.0　逐笔行情图</h1>纵轴为净收益 bp，横轴为分钟，圆圈表示退出。<section>'+''.join(svg(r) for r in p.itertuples())+'</section>'
(R/'gallery.html').write_text(gallery,encoding='utf8')
assert gallery.count('<svg')==185 and z.count('<svg')==4 and not s['pass'].any()
with zipfile.ZipFile(R/'V70.zip','w',zipfile.ZIP_DEFLATED) as out:
 for f in R.iterdir():
  if f.suffix in ['.py','.txt','.html','.csv','.npz']:out.write(f,f.name)
with zipfile.ZipFile(R/'V70.zip') as out:assert out.testzip() is None
print(s.iloc[::9][['E','median','win','pf','stress','tail']]);print(u);print('ok')
