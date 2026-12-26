from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parent
q=np.load(R/'work.npz');d=pd.read_csv(R/'audit.csv');p=np.load(R/'prob.npz')
z=np.load(R.parent/'v60/batch.npz');w=z['w']
l='涨横跌'
def graph(i):
 k=q['idx'][q['a'][i]];a=w[k,1:];b=w[k-229:k+1,12,3];b=np.r_[w[k-229,1,0],b]
 s='<svg viewBox="0 0 520 210">'
 def y(x):return 86-80*(x-a.min())/np.ptp(a)
 for j,(o,h,lo,c) in enumerate(a):
  x=24+j*42;col='#cf483a' if c>=o else '#007e73'
  s+=f'<path d="M{x} {y(h)}V{y(lo)}" stroke="{col}" stroke-width="2"/><rect x="{x-10}" y="{min(y(o),y(c))}" width="20" height="{max(abs(y(o)-y(c)),1)}" fill="{col}"/>'
 s+='<polyline fill="none" stroke="#255cc0" stroke-width="1.8" points="'+' '.join(f'{5+j*2.2},{202-92*(v-b.min())/np.ptp(b):.2f}' for j,v in enumerate(b))+'"/></svg>'
 return s
out="""<!doctype html><meta charset=utf-8><title>V6.1 双周期盲判复核</title><style>body{max-width:1160px;margin:3% auto;font:17px/1.8 Microsoft YaHei,sans-serif;color:#18354a;background:#f1f5f9}article,section{background:white;padding:20px;border-radius:14px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}b{color:#1354a1}em{color:#ba3829;font-style:normal}table{width:100%;text-align:center;border-collapse:collapse}td,th{border-bottom:1px solid #ddd}section{break-inside:avoid}small{color:#53718b}</style>
<article><h1>V6.1　黄金双周期行情识别</h1>
<b>结论　保留 V5.9 与两层混合模型。用模型分歧提示复核，两周背景单列。</b>
<p>2025 年每月按 UTC 每 4 小时一个时段各随机抽一例，排除距旧视觉样本不足一小时的窗口。新样本属于历史开发年份。72 个独立抽样时点共 22 涨、26 横、24 跌，长期 37 涨、28 横、7 跌。重复 18 个打乱混入，同一次模型目视判读，两个周期分别 18/18 一致。同图可辨认，同一判读者，不能代表独立人员共识。盲标时上下图同时可见，可能相互影响。只计首次判读。两周窗口高度重叠。</p>
<table><tr><th>短期方法</th><th>命中</th><th>准确率</th><th>宏 F1</th></tr>"""
from sklearn.metrics import f1_score
for k,n in zip('rule oldL A Aplus B C C4 D pair LC mix middle long both'.split(),['净位移 / 极差 ±0.45','V5.9 原方向头','V6 原输入','V6 多通道','1D CNN','CNN + 2 层','CNN + 4 层','JEPA 改版','原方向头 + 多通道','原方向头 + CNN 两层（事后）','四模型平均','四模型 80% + M15 20%','四模型 80% + 长期 20%','四模型 60% + M15、长期各 20%']):
 a=d[k]==d.short;out+=f'<tr><td>{n}</td><td>{a.sum()}/72</td><td>{a.mean():.2%}</td><td>{f1_score(d.short,d[k],average="macro"):.3f}</td></tr>'
out+="""</table><p>四模型为 V5.9、多通道、CNN 两层、JEPA，各自先平均 3 个种子的概率。V6 复用冻结编码器和旧视觉标签训练的线性读出。M15 用 V5.9 最近 32 根有效线，跨休市最长约 58 小时。各周期只取当时已结束的线。融合为固定概率平均，未校准。</p>
<p>四者方向一致的 63 段判对 58 段（92.06%，覆盖 87.5%），其余 9 段只对 3 段。全一致仍误判 5 次。四模型在涨、横、跌各命中 21/22、19/26、21/24。横盘中有 3 段判涨、4 段判跌。示例 #16 急跌后收回多数失地，仍被一致判跌。#12 末端快速抬升，我判涨，模型仍判横。此类边界受视觉口径影响。高一致性筛选是事后观察，尚需新样本复核。</p>
<h2>两周背景为什么需要单列</h2>
最近 230 根有效 H1 来自连续完整 M5 窗口，允许周末、休市与缺口，跨度不足 18 天。每 5 根合并成一个 OHLC 片段，共 46 个，整段按极差缩放。GPU 训练 2 层、32 维、4 头、前馈 96 的 Transformer，3 个种子各 6 轮。2016–23 年学习，2024 年选轮次。以首开至末收的净变化除以最高最低极差，超过 ±0.45 判趋势。2025 年 5571 段拟合规则宏 F1 为 0.989。规则本身可直接计算。
<p>长期视觉命中 56/72，宏 F1 0.622，与直接规则同分。涨 30/37，横 25/28，跌 1/7，另 6 次跌均判横。#4 先涨后长时间走低，起点抵消了后段跌幅。长期趋势不能只依赖净位移。盲标长短方向有 48/72 不同，四模型短期与长期同时正确 49/72。尚不能把长短冲突直接解释为回调或反转。</p>
<p>建议固定短期两套基线。长期补充区间上下边界、触碰后回归、分段高低点与最近半段斜率，再在不同年份按不重叠周复核下降和箱体。未验证未来收益。未读取 2026 行情。</p></article>
<h2>全部图例　优先展示分歧</h2>上图为 12 根 M5，红涨绿跌。下图为 230 个有效小时收盘路径，独立缩放。红字表示与盲判不同。分数顺序为涨、横、跌，未经校准。<main>"""
for i in sorted(d.index,key=lambda i:(d.mix[i]==d.short[i],d.H[i]==d.background[i],d.id[i])):
 r=d.loc[i]
 def show(k,t='short'):return l[r[k]] if r[k]==r[t] else '<em>'+l[r[k]]+'</em>'
 out+=f"""<section><b>#{r.id}　{r.utc[:16]} UTC</b>{graph(i)}
短期盲判 {l[r.short]}　四模型 {show('mix')}　同向 {r.votes}/4<br>
原版 {show('oldL')}　多通道 {show('Aplus')}　混合 {show('C')}　JEPA {show('D')}<br>
<small>组合分数 {' / '.join(f'{v:.1%}' for v in p['mix'][i])}</small><br>
长期盲判 {l[r.background]}　长期模型 {show('H','background')}　M15 背景 {l[r.oldB]}</section>"""
assert out.count('<section>')==72
(R/'review.html').write_text(out+'</main>',encoding='utf8')
