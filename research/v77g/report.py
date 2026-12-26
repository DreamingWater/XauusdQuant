from current_guard import guard,R as O
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
P=O.parent
def read(n):return pd.read_csv(O/(n+'.csv'))
s=read('summary');a=read('accounts');r=read('original61');y=read('annual');p=read('pairs')
def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'
new(1250)
label(55,52,'关键位首次触及   /   账户净值复核',38)
label(55,105,'2016–2025    ·    初始 10 万美元    ·    确认后入场    ·    两图纵轴不同，阶梯线为平仓净值')
sets=[[(n,g.exit,1e5+g.original.cumsum()) for k,n in zip(['spread','main','stress'],['仅点差','主测','压力']) for g in [r[r.sc==k].sort_values('exit')]],[(n,g.exit,g.nav) for k,n in zip(['V3C','fixedC','otherC'],['V3 原时段','箱体原时段','箱体其他时段']) for g in [a[(a.tag==k)&(a.wait==15)&(a.sc=='main')]]]]
for i,lines in enumerate(sets):
 h=190+i*520
 label(50,h,['原 61 笔  /  原仓位','统一 1 盎司  /  等待 15 分钟'][i],23)
 lo=min(1e5,min(v.min() for _,_,v in lines))-1;hi=max(1e5,max(v.max() for _,_,v in lines))+1
 def X(t):return 170+1370*(t-1451606400000)/315619200000
 def Y(v):return h+50+355*(hi-v)/(hi-lo)
 for j in range(6):
  val=lo+(hi-lo)*j/5
  d.line((170,Y(val),1540,Y(val)),fill='#dbe3ea')
  label(150,Y(val),f'{val:,.1f}',20,an='rm')
 for yr in range(2016,2026):label(X(pd.Timestamp(str(yr)).value/1e6),h+440,yr,21,an='mm')
 for j,(name,t,v) in enumerate(lines):
  color=['#087968','#255cb5','#b24c30'][j]
  label(570+j*330,h,name,23,color)
  pts=[(170,Y(1e5))]
  for x,z in zip(t,v):pts.extend([(X(x),pts[-1][1]),(X(x),Y(z))])
  d.line(pts+[(1540,pts[-1][1])],fill=color,width=4)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})
new(1440)
label(50,48,'原 61 笔   /   仅点差情景贡献最大的三笔盈利与三笔亏损',32)
label(50,104,'紫线 V3 关键位，灰线箱体边界，蓝线开仓，橙线平仓。展示极端案例，不能据此估算胜率。',21)
g=r[r.sc=='spread']
for col,f in enumerate([g.nlargest(3,'original'),g.nsmallest(3,'original')]):
 for i,b in enumerate(f.itertuples()):
  x=40+col*775;h=175+i*410
  label(x,h,f'{pd.to_datetime(b.entry,unit="ms"):%Y-%m-%d %H:%M} UTC   '+('多' if b.side==1 else '空')+f'   {b.oz:.0f} 盎司   {b.original:+.2f} 美元',23)
  label(x,h+40,f'编号 {b.uid}    V3 {b.level:.2f}    边界 {b.edge:.2f}    单盎司 {b.net:+.3f}',19)
  l=b.touch-5400000;span=10500000
  z=m.loc[pd.to_datetime(l,unit='ms',utc=True):pd.to_datetime(l+span,unit='ms',utc=True)]
  low=min(z.low.min(),b.level,b.edge);high=max(z.high.max(),b.level,b.edge)
  xx=lambda t:x+10+695*(t-l)/span
  yy=lambda v:h+80+235*(high-v)/(high-low)
  for val,c in [(b.edge,'#8997a1'),(b.level,'#9259a1')]:d.line((x,yy(val),x+715,yy(val)),fill=c,width=2)
  for t,c in [(b.entry,'#136acb'),(b.exit,'#df790f')]:d.line((xx(t),h+65,xx(t),h+325),fill=c,width=2)
  for t,k in z.iterrows():
   j=xx(t.value/1e6-150000);c='#008677' if k.close>=k.open else '#bf4a32'
   d.line((j,yy(k.high),j,yy(k.low)),fill=c,width=2)
   d.rectangle((j-5,yy(max(k.open,k.close)),j+5,yy(min(k.open,k.close))+1),fill=c)
  label(x,h+352,f'入场 {b.price:.3f}    退出 {b.close:.3f}',20)
cases=save('cases')
labels={'V3':'V3原时段','fixed':'箱体原时段','other':'箱体其他时段','all':'箱体全部时段'}
labels.update({k+'C':v+'确认' for k,v in list(labels.items())})
def tab(z,cols,names):
 f=z[cols.split()].copy()
 if 'tag' in f:f.tag=f.tag.map(labels)
 if 'sc' in f:f.sc=f.sc.replace(dict(main='主测',spread='仅点差',stress='压力'))
 f.columns=names.split()
 return '<section>'+f.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}')+'</section>'
rows=[]
for k,g in r.groupby('sc'):
 rows.append([k,len(g),g.original.sum(),g.net.sum(),g.original.nlargest(3).sum(),g.original.nsmallest(len(g)-3).sum(),g.net.nsmallest(len(g)-3).sum(),(g.original>0).sum()])
base=pd.DataFrame(rows,columns='sc n original net top rest one wins'.split())
body="""<!doctype html><meta charset=utf-8><title>V7.7G 关键位盈利归因</title><style>body{margin:auto;max-width:1160px;padding:32px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:46px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>黄金首次入场的盈利来源　V7.7G</h1><p>2016–2025　/　XAUUSD　/　时间 UTC　/　金额美元</p>__RESULT__
<h2>一　原 61 笔能否复现</h2>"""+tab(base,'sc n original net wins top rest one','情景 笔数 原仓总额 单盎司总额 盈利笔数 原仓前三 原仓去前三 单盎司去前三')
body+='<p>每个情景独立按其仓量排序剔除前三，检验利润集中度，事前无法预知。原仓按约 50 美元风险和 ATR 取整，统一 1 盎司保持原成交路径。两者风险敞口不同，金额大小不能直接解释为仓位管理优势。</p>'+eq
body+='<h2>二　同一机会配对</h2><p>按快照和方向对齐。V3 或 box 后的数字为等待分钟，减零代表与立即入场比较。V3−box 比较两个位置都触及的共同样本，分别按自己的首次触及时刻入场。左减右为正代表相对改善。这里不要求价格确认、允许重叠，不能当作账户收益。下界和上界来自以快照自然周为单位的 3,000 次重抽样，每笔差额的 95% 分位区间。小样本及重复检验限制推断。</p>'+tab(p,'pair n left right delta lo hi','比较 笔数 左侧均值 右侧均值 差额 下界 上界')
body+='<h2>三　可执行账户与确认筛选</h2><p>每组初始 10 万美元，固定 1 盎司，已有持仓则跳过，不加仓。净值图下半部分为主测。名称含确认时，要求等待结束已收回到关键位内至少 0.1 ATR，且较期间最不利位置恢复至少 0.2 ATR。不同等待时点筛选出不同机会，不能把组间差额全部归给时间。表中回撤额按持仓逐 Tick 峰谷计算。</p>'
main=s[s.sc=='main']
body+=tab(main,'tag wait candidates n net mean win dd floating positive','分组 分钟 候选 成交 净收益 均值 胜率% 回撤额 最大浮亏 盈利年')
body+='<h2>四　同一箱体规则的时段对照</h2><p>原快照为 08、12、15 点。其他整点来自旧状态库可用时段。以下使用 15 分钟确认，按快照归属，成交可能在下一小时。分小时比较只能描述关联，不能剥离不同时间的波动、流动性和样本组成差异。</p>'
z=a.query("tag=='allC' and wait==15 and sc=='main'").groupby('hour').net.agg(['size','sum','mean']).reset_index()
body+=tab(z,'hour size sum mean','小时 成交 净收益 每笔')
body+=tab(s.query("wait==15 and tag in ['V3C','fixedC','otherC']"),'tag sc n mid spread fee net early middle late','分组 情景 成交 中价损益 点差 附加费 净损益 2016–20 2021–23 2024–25')
body+='<h2>五　行情与逐笔复核</h2>'+cases+'<p>柱体是 M5 买卖两侧对应 OHLC 平均值。图包括平仓后走势，仅用于复核。下表按主测原仓损益从大到小排列。</p>'+tab(r[r.sc=='main'].sort_values('original',ascending=False),'uid time side level edge oz price close original net','编号 快照 方向 V3 边界 盎司 入场 退出 原仓损益 每盎司')
body+="""<h2>六　实验边界与核验</h2>
<p>以 V7.6 已存的稳定震荡整点快照为起点。前两小时各自净位移不超过小时振幅 30%，总净位移不超过箱宽 25%，M5 收盘跨中线至少三次。普通箱体以两小时最高最低作为上下沿。V3 沿用历史 V3Fusion 位置并要求距对应箱沿不超过箱宽 25%。普通边界距快照收盘须超过 0.3、至多 6 个尺度。原 V3 存在时使用旧 ATR 作接触尺度，否则使用严格 14 根 M15 ATR。时段对照因此还存在尺度差异。</p>
<p>快照后 1 秒起的一小时内，中价首次抵达距关键位 0.2 个尺度以内或穿越。等待 0、5、10、15 分钟，末次报价滞后不超过 5 秒且等待中无超过 120 秒的断档。使用 D-1 引擎，开仓外 1 个严格 ATR 止损，决策后 60 分钟到期。做多买 Ask 卖 Bid，做空相反。主测和仅点差延迟 1 秒，压力组 3 秒，取严格晚于请求加延迟的首条报价。主测双边共 3 基点，压力共 5 基点，按决策中价计。历史报价不能验证真实经纪商的费用或成交能力。</p>
<p>120 个月开发集逐月核验 SHA-256、报价顺序和买卖关系，沿用 2021 年 3 月已有 9 条修复记录。仅本轮监测起点取 2026 年 12 月 22 日 22:59:55 系统启动时刻，该日期仅用于系统日志。原 61 笔逐情景核验订单、成交时间、仓量及损益。没有重新训练、读取最终测试行情或执行实盘。历史样本重复使用，无法视为独立盲测。</p>"""
(O/'draft.html').write_text(body,encoding='utf8')
body=body.replace('<h2>三　','<h3>出现哪些不同的机会</h3><p>同一快照与方向，有一方未触发时该方计零。并集仅计算一次各自收益。表内包含重叠信号，属于机会归因。</p>'+tab(read('overlap'),'wait filt label n v3 box diff','分钟 筛选 触发 笔数 V3总额 箱沿总额 差额')+'<h2>三　')
(O/'draft.html').write_text(body,encoding='utf8')
