from pathlib import Path
import pandas as pd,numpy as np,json,zipfile
R=Path(__file__).resolve().parent;P=R.parent
v=pd.read_csv(R/'out.csv',parse_dates=['time','utc'],low_memory=False)
s=pd.read_csv(R/'scores.csv');y=pd.read_csv(R/'annual.csv')
b=v[v.method=='V3']
assert (b.utc.dropna()<=b.time[b.utc.notna()]).all() and v.time.dt.year.max()==2025
assert np.allclose((v.price-v.level)*v.side/v.atr,v.distance)
assert v.net.notna().equals(v.trade)
assert b[b.trade].minute.between(5,60).all()
def tbl(t):
 return t.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}',na_rep='—')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
c=(m.ask_close+m.bid_close)/2
def plot(r):
 a=c.reindex(pd.date_range(r.time-pd.Timedelta(minutes=120),periods=49,freq='5min')).values
 low=min(np.nanmin(a),r.level-.25*r.atr);high=max(np.nanmax(a),r.level+.25*r.atr)
 Y=lambda p:230-170*(p-low)/(high-low)
 k=24+int(r.minute/5)
 text=f'<svg viewBox="0 0 660 290" style="font:15px Microsoft YaHei"><text x="15" y="22">{r.time}　{"支撑" if r.side>0 else "阻力"} {r.level:.2f}　净 {r.net:+.2f} bp</text><text x="15" y="44">重合周期 M5 / H1 / H4　{r.M5} / {r.H1} / {r.H4}　确认 +{r.minute:.0f} 分钟</text><rect x="327" y="{Y(r.level+.2*r.atr)}" width="288" height="{Y(r.level-.2*r.atr)-Y(r.level+.2*r.atr)}" fill="#ffe2a4"/><path d="M327 55V235" stroke="#386ccb"/><polyline fill="none" stroke="#097464" stroke-width="2" points="'+' '.join(f'{39+12*i},{Y(p)}' for i,p in enumerate(a) if np.isfinite(p))+f'"/><circle cx="{39+12*k}" cy="{Y(a[k])}" r="6" fill="#c34e22"/><text x="22" y="260">−120分　　　　　　　　　　观察时点　　　　　　　　　　+120分</text></svg>'
 return text
css='<meta charset="utf-8"><style>body{max-width:1200px;margin:auto;font:16px/1.8 Microsoft YaHei;color:#183451;padding:24px}table{width:100%;font-size:14px;border-collapse:collapse}td,th{text-align:right;padding:6px;border-bottom:1px solid #dde8ed}h2,th{color:#076c73}section{display:grid;grid-template-columns:1fr 1fr}</style>'
cases=b[b.trade&b.joint&(b.year==2025)]
gallery=css+'<h1>2025 年联合筛选 · 全部确认案例</h1>蓝线为观察时刻，黄色为固定观察区，红点为首次有效 M5 收盘确认。曲线为中价，实际成交用下一报价。<section>'+''.join(plot(r) for r in cases.itertuples())+'</section>'
(R/'gallery.html').write_text(gallery,encoding='utf8')
cols=['group','n','trades','days','win','spread','net','per','trim','years']
a=s[cols].copy();a.columns='方案 候选 笔数 日期 胜率 仅点差 净均值 每候选 去最佳五笔 正年'.split()
o=css+'<h1>V7.7A / B　黄金关键位与冻结模型</h1><a href="gallery.html">查看全部 18 个长短联合案例</a><p>2016–2025，单位 bp。V3 直接反向回归与打乱距离的对照均约 −5.4。没有全期方法出现盈利年份。2025 多周期重合组改善至 −2.22，加入两套模型只剩 18 笔且更差。暂不升级架构。</p><h2>独立关键位</h2>'+tbl(a[~a['方案'].str.endswith('-25')])+'<h2>2025 共同验证期</h2>'+tbl(a[a['方案'].str.endswith('-25')])+"""
<p>每个工作日仅取项目合格的 UTC 08、12、15 点，保留原 V7.6 信号库不变。每时点上下各取一个候选，可重复，无每日上限。M15 ATR 14，距离限制 0.3–6 ATR。H2/H8 用原两小时和八小时边界。V3 为仓库 V3Fusion 默认参数检测的分侧最高分中心，使用报价次数代理成交量，价格最小单位设 0.001，不使用原概率或股票校准。Pivot 用 160 根内两个以上已确认极值靠近的最近位置；Density 取 96 根收盘密集档；ATR 固定一倍；Flip 用过去反向极值且价格曾在另一侧，未实现完整失效追踪。Random 在全样本打乱 V3 距离，仅为事后对照；Mirror 同时点同距离反向。</p>
<p>MTF 要求 M5、H1、H4 中至少两者有已确认极值距 V3 中心不超过 0.8 M15 ATR。H1、H4 按 UTC 聚合完整 M15。只取当时已经收盘的棒和已确认极值。未来一小时首次 M5 收盘进入中心 ±0.2 ATR 后按支撑买、阻力卖，直接穿过区域则放弃。后延一秒下一报价成交，持有一小时，按买卖价差再扣 3 bp。仅点差列已扣历史点差，未计账户深度。每候选列把未交易记零。</p>
<p>short 为两模型均震荡，或 M5 顺交易方向且 M15 不反向；long 为上一个已完成的 V6.4 mirrorF 五日与二十日状态均不反对该方向；joint 同时满足。range 为双震荡；multi 为 MTF；allFilters 为联合加重合。Only 在有候选的时点按单一模型方向交易，跳过震荡，不使用触发，入场时间不同，仅供参考。2025 已被反复观察，无法据此确立优势。下一步如继续，宜对照触及后先反弹还是先穿透，检验不同距离与角色转换，不建议据此训练或交易。</p><h2>年度结果</h2>"""+tbl(y)+ '<p>参考源码版本 '+json.loads((R/'tree.json').read_text(encoding='utf8'))['sha']+'，复现依次运行 levels.py、study.py、report.py，需原项目和 ref 下源码。</p>'
(R/'report.html').write_text(o,encoding='utf8')
with zipfile.ZipFile(R/'V77.zip','w',zipfile.ZIP_DEFLATED) as f:
 for k in R.rglob('*'):
  if k.is_file() and (k.suffix in ['.py','.html','.csv','.json'] or k.name=='LICENSE'):f.write(k,k.relative_to(R))
with zipfile.ZipFile(R/'V77.zip') as f:assert f.testzip() is None
print(s[s.group.isin(['V3','Mirror','multi-25'])][['group','trades','spread','net']],len(cases))
