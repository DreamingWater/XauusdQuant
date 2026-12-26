import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))
s=read('accounts');a=read('nav');q=read('paths');b=read('bands');c=read('corr')
names=dict(ten='十年触位',both='评分全集',high='分数≥0.6',top='分数≥0.8',turn='逆向后反弹',select='反弹且≥0.6',direction='方向同向且≥0.6')
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'


new(1670)
label(55,52,'结构分数与平仓净值  /  2024–2025',38)
label(55,105,'每次 1 盎司   ·   10 万美元起步   ·   历史点差与双边 3 bp   ·   各面板纵轴不同')
for i,h in enumerate([15,30,60]):
 g=a[(a.h==h)&(a.delay==1000)]
 y=165+i*490
 label(55,y,f'{h} 分钟',26)
 lo=min(1e5,g[g.tag!='ten'].nav.min())-1;hi=max(1e5,g[g.tag!='ten'].nav.max())+1
 X=lambda t:165+1360*(t-1704067200000)/63158400000
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.0f}',19,an='rm')
 for j in range(8):label(165+j*170,y+421,str(2024+j//4)+' Q'+str(j%4+1),19)
 for j,k in enumerate(['both','high','top','select']):
  col=['#195db1','#bd5031','#008276','#995094'][j];label(340+j*295,y,names[k],23,col)
  pts=[(165,Y(1e5))]
  for r in g[g.tag==k].itertuples():pts.extend([(X(r.time),pts[-1][1]),(X(r.time),Y(r.nav))])
  d.line(pts+[(1525,pts[-1][1])],fill=col,width=3)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})


new(1440)
label(50,48,'M5 行情  /  高分之后的不同路径',32)
label(50,104,'左侧盈利，右侧亏损。紫色 V3 位，蓝色入场，橙色退出。各取按时间排序的中间样本。',21)
for i,h in enumerate([15,30,60]):
 for col in [0,1]:
  z0=q[(q.h==h)&(q.delay==1000)&q.ready&(q.score>=.6)&((q.pnl>0)==(col==0))].sort_values('enter')
  r=z0.iloc[len(z0)//2];x=40+col*775;y=175+i*410
  label(x,y,f'{pd.to_datetime(r.enter,unit="ms"):%Y-%m-%d %H:%M} UTC   {h}分钟   '+('多' if r.side==1 else '空')+f'   {r.pnl:+.2f} 美元',23)
  label(x,y+39,f'编号 {r.uid}    分数 {r.score:.3f}    最大有利 {r.mfe:.2f}    最大不利 {r.mae:.2f}',19)
  l=r.enter-3600000;span=7800000
  z=m.loc[pd.to_datetime(l,unit='ms',utc=True):pd.to_datetime(l+span,unit='ms',utc=True)]
  low=min(z.low.min(),r.level);hi=max(z.high.max(),r.level)
  X=lambda t:x+10+695*(t-l)/span
  Y=lambda v:y+80+240*(hi-v)/(hi-low)
  d.line((x,Y(r.level),x+715,Y(r.level)),fill='#9259a1',width=2)
  for t,k in [(r.enter,'#136acb'),(r.leave,'#df790f')]:d.line((X(t),y+65,X(t),y+330),fill=k,width=2)
  for t,v in z.iterrows():
   j=X(t.value/1e6-150000);k='#008677' if v.close>=v.open else '#bf4a32'
   d.line((j,Y(v.high),j,Y(v.low)),fill=k,width=2)
   d.rectangle((j-5,Y(max(v.open,v.close)),j+5,Y(min(v.open,v.close))+1),fill=k)
cases=save('cases')
def tab(z,cols,title):
 f=z[cols.split()].copy()
 if 'tag' in f:f.tag=f.tag.map(names)
 if 'band' in f:f.band=f.band.map(dict(enumerate(['0–0.2','0.2–0.4','0.4–0.6','0.6–0.8','0.8–1'])))
 if 'feature' in f:f.feature=f.feature.replace(dict(score='结构总分',continuation='延续',reversal='反转',signed='带方向总分',trend='背景位移比',localMove='局部位移',interior='打乱内部'))
 if 'sample' in f:f['sample']=f['sample'].replace(dict(both='两年',clean='连续报价',turn24='2024反弹',turn25='2025反弹',all='十年'))
 f.columns=title.split()
 return '<section>'+f.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}')+'</section>'
def cor(x,y):return pd.Series(x).rank().corr(pd.Series(y).rank())
rng=np.random.default_rng(77);ci=[]
for h,z in q[q.ready&(q.delay==1000)&q.score.notna()].groupby('h'):
 blocks=list(z.groupby(pd.to_datetime(z.day).dt.to_period('W')).indices.values())
 x=z.score.values;y=z.pnl.values
 vals=[]
 for ids in rng.integers(len(blocks),size=(1500,len(blocks))):
  j=np.concatenate([blocks[k] for k in ids]);vals.append(cor(x[j],y[j]))
 ci.append([h,len(z),cor(x,y),*np.quantile(vals,[.025,.975])])
ci=pd.DataFrame(ci,columns='h n rho lo hi'.split());ci.to_csv(O/'intervals.csv',index=False);print(ci)
pr=read('probe')
pr.test=pr.test.replace(dict(background='遮住M15',local='遮住M5',flat='各通道改成均值',interior='保留两端打乱内部',order='全部打乱',wick='去除影线',mirror='上下镜像'))
body="""<!doctype html><meta charset=utf-8><title>V7.7I 结构分数与价格路径</title><style>body{margin:auto;max-width:1180px;padding:30px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:44px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 9px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>V7.7I　Transformer 结构分数与未来价格路径</h1>
<article>没有证据支持用高结构分数直接入场。模型会响应背景、振幅和形态变化，但高分同时伴随更大的逆向波动。主测与压力合计 42 个账户组合，全期净损益均为负。建议停止提高分数阈值，将模型暂时保留为行情描述工具。</article>
<h2>一　连续分数的检验</h2>
<p>2016–2025 年有 2,734 个 V3 触位，使用 M5 完整和观察期报价合格的记录。旧 V5.9 模型使用 2024 年前样本训练，2024 年参与选权重。因此十年只做价格行为基准，模型在 2024–2025 年 613 个时点重新推理，合格 609 个。2025 年也已反复研究。结构总分为延续与反转概率之和，方向仍由支撑做多、阻力做空决定。</p>
<p>下表是分数与到期净收益的 Spearman 秩相关，按触位自然周整体重抽 1,500 次，给出 95% 分位区间。按周期单独统计，样本可重叠，不能当成三倍独立数据。</p>"""+tab(ci,'h n rho lo hi','分钟 候选 相关 下界 上界')
body+='<p>最大有利运动 MFE 和最大不利运动 MAE 均按可平仓侧的报价相对入场成交价计算，均取非负数。下表前两列为美元幅度相关，随后为除以事前 M15 ATR 后的相关。差值指标准化 MFE 减 MAE。首向为先到有利 0.5 ATR 记 1，先到不利记 −1，均未到记零。连续报价组另排除期间间隔大于 120 秒或到期滞后超过 5 秒的路径，属于事后敏感性检查。</p>'+tab(c[c.feature=='score'],'h sample n mfe mae fav bad edge first pnl','分钟 分组 数量 MFE MAE 有利ATR 不利ATR 差值 首向 净收益')
body+='<h2>二　分数越高，空间越大吗？</h2><p>每档左开右闭。金额均按 1 盎司美元计，点差后尚未扣额外费。60 分钟最高档平均有利 4.71、不利 8.15；相邻较低档的净收益反而更好。极值仅供事后分析，不能假定能在极值成交。</p>'+tab(b[(b['sample']=='both')&(b.band>=0)],'h band n mfe mae gross pnl win first','分钟 分数 次数 有利 不利 点差后 净收益 胜率% 有利先到%')
body+='<h2>三　模型依赖什么</h2><p>三份冻结 S 权重（58、59、60）各用两层四头编码器。输入为最近 32 根 M15、12 根 M5 的实体、上下偏移与跳空特征，只取决策时已完成柱。三模型概率取均值。原训练标签用历史 M15 位移比、局部方向标签与近期高低点组合，监督目标为当下结构，未直接训练未来收益。</p>'+tab(pr,'test change flip rho','扰动 总分平均绝对变化 类别改变% 排名相关')
body+='<p>打乱在各周期内部独立进行，重复十次取均值，保留每个通道数值集合。遮住指将对应输入置零；镜像反转方向并交换高低；去影线仅保留实体。扰动可能偏离真实行情，衡量敏感性，不证明模型掌握因果关系。总分与历史 M15 绝对净位移占区间比的秩相关约 0.215，与 M5 一小时绝对位移除以 ATR 的相关约 0.325。模型对 M15 遮挡非常敏感，但对内部顺序相对不敏感，不能据此认定只看首尾。</p>'+tab(c[c['sample']=='both'],'h feature fav bad edge first pnl','分钟 变量 有利ATR 不利ATR 差值 首向 净收益')
body+='<p>带方向总分将过去一小时局部净位移与交易方向一致记正，反向记负。打乱内部列用第一次随机打乱的结果。反弹子组沿用上一轮逆向来势后收回的定义。上一轮 AUC 衡量路径分类，本轮直接衡量定时退出净收益，二者不能等同。</p><h2>四　净值与成交</h2>'+eq
body+='<p>各账户初始 10 万美元，每次 1 盎司，不加仓，已有仓位时跳过新信号。沿用触位后 15 分钟决策，之后分别持有 15、30、60 分钟，取消原有 ATR 止损以观察完整路径。曲线与回撤均按平仓余额，未计持仓内回撤。主测每边延迟 1 秒，按决策中价双边合计 3 基点，压力延迟 3 秒且合计 5 基点。买入 Ask、卖出 Bid，取严格晚于计划时点加延迟的第一条报价。费用为模拟值。十年触位的两年贡献列仅展示其中两年。方向同向组要求带方向分数至少 0.6。</p>'
for delay,label in [(1000,'主测'),(3000,'压力')]:body+='<h3>'+label+'</h3>'+tab(s[s.delay==delay],'tag h n net avg dd y24 y25 positive','策略 分钟 成交 净损益 每笔 平仓回撤 2024 2025 盈利年')
body+='<h2>五　逐笔行情与范围</h2>'+cases+'<p>每个持仓周期从评分至少 0.6 的候选中按盈亏分开取时间中位案例，图中为双侧 M5 对应 OHLC 平均值，实际成交和极值用 Tick。相同触位可能重复展示，不用于估计胜率。</p>'+tab(b[(b.band==-1)&b['sample'].isin(['all','2024','2025'])],'h sample n mfe mae gross pnl win','分钟 分组 数量 有利 不利 点差后 净收益 胜率%')
body+='<p>原触位来自 08、12、15 点 UTC 三个快照。120 个月报价逐月校验清单哈希与时间顺序，沿用既有 9 条修复记录。未使用 2026 行情。成本、深度和实际成交能力仍需另行核实。若后续继续验证，优先固定方向来源后检验双侧波动风险，保留独立未研究区间，不把本次阈值当作上线依据。</p>'
(O/'report.html').write_text(body,encoding='utf8')
