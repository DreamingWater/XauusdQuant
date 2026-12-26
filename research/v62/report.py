from check import *
from base64 import b64encode
html="""<!doctype html><meta charset=utf-8><title>长期行情复核</title><style>body{font:17px/1.8 Microsoft YaHei,sans-serif;color:#16344d;max-width:1150px;margin:auto}img,table{width:100%}table{border-collapse:collapse;text-align:center}th{background:#155085;color:white;text-align:center}td{border:1px solid #dae2ed}tr:nth-child(even){background:#f0f5fa}b{color:#be351b}</style><h1>长期趋势复核 · 1 / 10 / 20 个交易日</h1>"""
html+=(R/'note.txt').read_text(encoding='utf-8-sig')+m.to_html(index=False)
html+="""<p>old 为原 230 个有效小时模型，按 10 日视觉判断近似对照，起点有差异。day 为单日小时序列，two 与 month 将每日最多 23 根 H1 的 OHLC 展平为一个向量，daily 只保留每日聚合 OHLC。20 个交易日近似一个月。按纽约 17 时收盘，取有数据的交易日，跳过休市，缺小时的日子末尾用末收作模型定长填充，未改源数据。仅限最后一天至少 20 个有效小时、首末交易日间隔不超过 34 天的样本。图按小时收盘路径绘制，不含高低影线。</p>
<p>新模型均为 2 层、4 头、32 维、前馈 96 的编码器，训练目标为净位移除以高低极差，阈值 ±0.45。2016–23 年 1588 个日末样本训练，2024 年 241 个选轮次，2025 年 247 个评估规则宏 F1。各训练 30 轮，取 3 个种子的概率均值。48 个等间距日末时点打乱后先目视判读再读取预测，非独立人工共识，窗口重叠。不同周期的真值不同，只有同周期可直接比较。2026 年行情未参与。</p>"""
for i in range(2):
 html+='<h2>图组 '+str(i+1)+'</h2>每格自上而下为 1 日、10 日、20 日，纵轴分别缩放。<img src="data:image/png;base64,'+b64encode((R/f'view{i}.png').read_bytes()).decode()+'">'
 b=d.iloc[i*24:i*24+24].copy()
 for k,j in zip(['old','day','two','month','daily','dailyrule'],['eye10','eye1','eye10','eye20','eye20','eye20']):
  b[k]=[('涨横跌'[u] if u==v else '<b>'+'涨横跌'[u]+'</b>') for u,v in zip(b[k],b[j])]
 for k in ['eye1','eye10','eye20']:b[k]=b[k].map(lambda i:'涨横跌'[i])
 html+='红字为与目视判断不同。'+b['id utc eye1 day eye10 old two eye20 month daily dailyrule'.split()].to_html(index=False,escape=False)
(R/'review.html').write_text(html,encoding='utf8')
