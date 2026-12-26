from pathlib import Path
import sys,zipfile,pandas as pd,numpy as np
from PIL import Image,ImageDraw,ImageFont
from base64 import b64encode
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()
s=pd.read_csv(R/'scores.csv').sort_values(['E','mode'],key=lambda x:x.map({'I':0,'C':1,'R':2}) if x.name=='mode' else x)
d=pd.read_csv(R/'results.csv',parse_dates=['time','order']);f=pd.read_csv(R/'features.csv');q=pd.read_parquet(R/'quotes.parquet')
assert len(d)==6678 and not d.duplicated(['id','mode']).any() and not s['pass'].any() and not f['pass'].any()
lag=q['fill']-q.index.as_unit('ms').asi8
assert lag.between(1,60000).all() and (q.ask>=q.bid).all() and max(q.index.year)==2025
assert d[d.solo].time.drop_duplicates().diff().dropna().min()>=pd.Timedelta(minutes=272)
v=d[d.order.notna()];assert v.net120.notna().all() and ((v.order-v.time).dt.total_seconds()==v.wait*60).all()
assert np.allclose(v.net0-v.immediate,v.same)
grid=pd.read_parquet(R.parent/'r7_run/grid.parquet');g=grid.reindex(v.order+pd.Timedelta(seconds=1));assert np.array_equal(g.when.values,v.entry.values)
x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
c=(x.bid_close+x.ask_close)/2
im=Image.new('RGB',(1600,1480),'#eff4f9');p=ImageDraw.Draw(im)
def txt(x,y,t,size=21,col='#18374c'):p.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=col)
txt(32,18,'V6.6    /    同一事件，三种入场时间',38)
txt(34,80,'各类取两种等待都触发时，即时入场两小时盈利、亏损组各自按时间排序的中位例。灰线为锚点，标记为下单信号。')
for k,E in enumerate([1,5,7]):
 b=d[d.E==E];ids=b.groupby('id').order.count();a=b[(b['mode']=='I')&b.id.isin(ids[ids==3].index)]
 for j in range(2):
  u=a[(a.net120>0)==(j==0)];r=u.iloc[len(u)//2];t=r.time
  xx=28+780*j;yy=136+440*k
  p.rounded_rectangle((xx,yy,xx+760,yy+416),14,'white')
  txt(xx+14,yy+12,'E%d    %s UTC    ID %d'%(E,str(t)[:16],r.id),23)
  z=c.reindex(pd.date_range(t-pd.Timedelta(minutes=60),t+pd.Timedelta(minutes=150),freq='5min'))
  lo=min(z.min(),r.anchor);hi=max(z.max(),r.anchor)
  px=lambda i:xx+20+i*15.2
  py=lambda a:yy+305-210*(a-lo)/(hi-lo)
  for price in [lo,r.anchor,hi]:
   p.line((px(0),py(price),px(42),py(price)),'#d0d9df',2);txt(xx+666,py(price)-10,'%.2f'%price,17)
  for i in range(1,43):
   if z.iloc[i-1:i+1].notna().all():p.line([px(i-1),py(z.iloc[i-1]),px(i),py(z.iloc[i])],'#254868',3)
  for i,(m,color,label) in enumerate(zip('ICR',['#2556b1','#aa4525','#007960'],['立即','确认','回踩'])):
   row=b[(b.id==r.id)&(b['mode']==m)].iloc[0];xx0=px(12+row.wait/5)
   p.line((xx0,yy+89,xx0,yy+310),color,2);txt(xx0-8,yy+52+14*i,m,17,color)
   txt(xx+16+i*246,yy+355,'%s +%dm  %+.2f'%(label,row.wait,row.net120),20,color)
  txt(xx+15,yy+314,'−60m                     信号                                    +120m         +150m',16)
im.save(R/'examples.png')
def tbl(a,keys,h):
 u=a[keys.split()].copy();u.columns=h.split();return u.to_html(index=False,float_format=lambda v:'%.3f'%v)
html="""<!doctype html><meta charset=utf-8><title>V6.6 黄金入场确认研究</title><style>body{max-width:1120px;margin:3% auto;font:17px/1.8 Microsoft YaHei,sans-serif;color:#16324a}h2{color:#15589b}article{background:#eef6fc;padding:20px}table,img{width:100%;text-align:center;border-collapse:collapse;font-size:14px}th,td{padding:6px;border:1px solid #dae1eb}th{background:#18374c;color:white;text-align:center}pre{white-space:pre-wrap;font:inherit}</style>
XAUUSD　/　2016–2025　/　盘中事件研究
<h1>等待确认或回踩，改善了什么？</h1>
<article>主期 9 组均亏损，连同敏感性期限共 36 组都没有正的平均净收益。E1 上涨回调等回踩最接近盈亏平衡，587 笔只扣点差均值约 +0.14 bp，加入 3 bp 后为 −2.86 bp，仅一年盈利。E5 向上突破两种等待均能减少每机会损失，但没有把策略变成盈利。E7 上涨背景跌破区间做空的信号不够稳定。暂不升级策略或训练新模型。</article>
<h2>一　实际成交结果</h2>每项为平均每笔基点，1 bp 等于入场中间价的万分之一。I 立即，C 确认，R 回踩。期限从各自指令时点起算。胜率为小数。4 小时有 8 个退出未决，其余期限完整。"""
html+=tbl(s,'E mode N fills wait m30 m60 m120 m240 win','事件 方式 原始 交易 平均等待分钟 30分钟 60分钟 120分钟 240分钟 胜率')
html+='<h2>二　分清少做与买得更好</h2>未触发按零计入每机会收益。增量是相对全做立即入场。配对立即仅保留等待最终触发的同一组样本，统一在原信号后两小时退出。时机差为等待减配对立即。'
html+=tbl(s,'E mode opp gain gainLow matched sameExit timing','事件 方式 每机会 增量 增量下界 配对立即 同到期等待 时机差')
html+='<p>E5 确认每机会少亏 2.89 bp，回踩少亏 2.39 bp，调整后的增量下界分别为 +0.46 和 +0.11。E5 确认组配对立即 +3.69，等确认则 −4.29。后段是否确认在信号当下未知，不能用配对立即的正数回填历史入场。E7 确认也是如此，时机差达到 −11.71 bp。六种等待的时机差都为负。</p><h2>三　稳健性</h2>主期双边报价另加往返 3 bp 为假设，未核对个人账户。互斥为 1580 个原始机会子集的实际成交均值。延迟只改变入场，退出不变。'
html+=tbl(s,'E mode early late years only stress delay solo low','事件 方式 前五年 后五年 盈利年 仅点差 加6bp 延迟 互斥 主期下界')
html+='<h2>四　能区分盈亏的信号</h2>117 项有效检验，均未通过校正。下表按复核 AUC 事后排序，不可直接据此选交易参数。正号取大于等于阈值，负号取小于等于阈值。AUC 为盈利样本排序领先亏损样本的比例，平局计半。'
html+=tbl(f.head(12),'E mode feature sign threshold train auc years n good bad low','事件 方式 特征 方向 分界 早期AUC 后期AUC 同向年 有利组数 有利组均值 其余均值 下界')
html+='<p>prior 为信号前一小时沿交易方向变动除以箱宽，trigger 为该根与前收差，body 为实体，均按交易方向与箱宽标准化。slot 为 UTC 午夜起分钟，preSpread 为下单前 M5 收盘点差基点。E7 确认前期运动较弱一组后期 57 笔平均 +1.67 bp，但早期 AUC 只有 0.525，后期校正下界 0.455。E7 确认实体和触发幅度具有相似方向，两者高度相关，不能当两份独立证据。后续若继续，应先检验初始破位力度与等待成本之间的关系，冻结阈值后再用新样本验证。</p><h2>五　同事件行情图</h2>M5 中间价代理。标记是决策时间，实际成交来自 Tick，图下为各自持仓 120 分钟的净收益。<img src="data:image/png;base64,'+b64encode((R/'examples.png').read_bytes()).decode()+'">'
html+='<h2>六　研究约定与局限</h2><pre>'+(R/'protocol.txt').read_text(encoding='utf-8-sig')+'</pre>延续 V6.5 的局部 8 小时箱体及已完成的长期背景。R 可在同一根内触及并收回，未要求先扩张再回踩。确认与回踩允许在同一时刻发生。按日历月循环抽连续三月，20000 次，配对差按原始机会，AUC 按后期 60 个月重算，117 项双侧校正。历史开发数据已多次查看，无独立样本外证明。未模拟订单队列、部分成交或滑点随波动动态变化。结果仅适用这些条件。<p>120 个月 Tick 校验 SHA-256，合入项目既有 2021 年 3 月九条恢复记录。全部立即入场收益与 V6.5 对齐，等待成交时间与 R7 缓存交叉核对。signals.csv 记录三种规则，未触发不使用其等待字段；results.csv 中 matched 对应统计表配对立即，逐行 immediate 为该事件即时收益，net0 为统一到期。所有事后结果和是否触发不得作为即时入场特征。复算顺序 build.py、stats.py、report.py，依赖原工程数据。</p>'
(R/'report.html').write_text(html,encoding='utf8')
im.resize((640,592)).save(R/'preview.png')
guard()
