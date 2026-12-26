import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))

def new(h):
 global img,d
 img=Image.new('RGB',(1600,h),'#f7f9fc');d=ImageDraw.Draw(img)
def label(x,y,t,size=22,c='#223853',an='lm'):
 d.text((x,y),str(t),font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size),fill=c,anchor=an)
def save(n):
 img.save(O/(n+'.png'))
 img.resize((640,int(img.height*.4))).save(O/(n+'-small.png'))
 return '<img src="data:image/png;base64,'+base64.b64encode((O/(n+'.png')).read_bytes()).decode()+'">'






s=read('summary');e=read('events').set_index('id');a=pd.read_parquet(O/'nav.parquet',filters=[('delay','=',1000)])
names=dict(base='固定退出',below='低于均价',brake='末段减速',accel='未减速',deep='偏离≥1',near='偏离0至1',cheap='低相对点差',combo='三项联合',fast='超阈值20%',half='恢复一半',full='恢复全部',meansec='回到均价')
for prefix,desc in [('long5','5日'),('long20','20日'),('L','M5'),('B','M15')]:
 for i,k in enumerate('升平降'):names[prefix+str(i)]=desc+k
for yr in ['2024','2025']:
 for k,v in zip(['all','up','pull','flat','turn'],['全集','M15升','长升短跌','长平减速','长非跌背景升减速']):names[k+yr]=yr+' '+v
new(1670)
label(55,52,'V7.7Q   /   无支撑位条件的反弹交易',38)
label(55,105,'2016–2025   ·   固定 1 盎司   ·   初始 10 万美元   ·   主测平仓净值   ·   各面板独立刻度')
for i,series in enumerate([[('base',w,30,f'{w}秒') for w in [10,30,60,180,300]],[('base',60,n,f'持有{n}分') for n in [5,15,30,60]],[('below',60,30,'固定30分'),('below',60,0,'回均价退出'),('brake',60,30,'减速'),('combo',60,30,'联合')]]):
 g=[a[(a.tag==k)&(a.w==w)&(a.n==n)] for k,w,n,_ in series]
 y=165+i*490
 label(55,y,['尺度 · 持30分','60秒 · 退出','60秒 · 筛选'][i],24)
 lo=min(1e5,min(h.nav.min() for h in g))-1;hi=max(1e5,max(h.nav.max() for h in g))+1
 X=lambda t:165+1360*(t-1451606400000)/315619200000
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.1f}',19,an='rm')
 for j in range(10):label(165+j*136,y+421,2016+j,19)
 for j,h in enumerate(g):
  col=['#195db1','#bd5031','#008276','#995094','#ac8018'][j];label(360+j*228,y,series[j][-1],22,col)
  xx=np.r_[165,np.repeat(X(h.exit.values),2),1525]
  yy=Y(np.repeat(np.r_[1e5,h.nav],2))
  d.line(list(zip(xx,yy)),fill=col,width=3)
eq=save('equity')
sys.path.insert(0,str(P/'v77d12'))
from replay import quotes
month='2025-06'
t,bid,ask=quotes(month,list(pd.read_csv(P/'R1_QA/train_2016_2025.csv').itertuples())[113])
u=a.query("n==30 and tag=='base' and w==60").join(e[['mu','slow','drop','dev','meansec']])
u=u[(pd.to_datetime(u.D,unit='ms').dt.strftime('%Y-%m')==month)&(u.dev>0)].sort_values('D')
new(1500)
label(50,48,'一分钟快速下跌   /   回归目标与30分钟持仓结果',34)
label(50,103,'紫线为下跌前均价，橙线为触发，蓝点买入、红点平仓。左图为全程，右图放大触发前后。',22)
for row,(hit,win) in enumerate([(True,True),(True,False),(False,False)]):
 v=u[(u.meansec.between(0,1800)==hit)&(u.net.gt(0)==win)]
 h=v.iloc[len(v)//2]
 y=166+row*442
 label(50,y,('已回均价' if hit else '未回均价')+f'   {pd.to_datetime(h.D,unit="ms"):%Y-%m-%d %H:%M:%S} UTC    均价 {h.mu:.3f}    跌幅 {h["drop"]:.2f} 美元    偏离 {h.dev:.2f} ATR    净额 {h.net:+.3f} 美元',22)
 for col,(l,r) in enumerate([(h.D-900000,h.exit+60000),(h.D-300000,h.D+60000)]):
  x=48+col*776
  j,k=t.searchsorted([l,r]);vals=(bid[j:k]+ask[j:k])/2000
  low=min(vals.min(),h.price,h.mu,h.close if not col else h.price)-.03;hi=max(vals.max(),h.price,h.mu,h.close if not col else h.price)+.03
  X=lambda z:x+96+618*(z-l)/(r-l)
  Y=lambda z:y+60+290*(hi-z)/(hi-low)
  for val in np.linspace(low,hi,5):
   d.line((X(l),Y(val),X(r),Y(val)),fill='#d7e3eb');label(x,Y(val),f'{val:.2f}',17)
  d.line((X(l),Y(h.mu),X(r),Y(h.mu)),fill='#9b55af',width=2)
  d.line((X(h.D),Y(low),X(h.D),Y(hi)),fill='#d77712',width=3)
  d.line(list(zip(X(t[j:k]),Y(vals))),fill='#214e7a',width=2)
  for z,val,c in [(h.entry,h.price,'#1964db'),(h.exit,h.close,'#be3346')]:
   if z<=r:
    xx=X(z);yy=Y(val);d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=c)
  for z in np.linspace(l,r,4):label(X(z),y+380,pd.to_datetime(z,unit='ms').strftime('%H:%M:%S'),18,an='mm')
cases=save('cases')
guard()

def tab(t,cols,title):
 v=t[cols.split()].copy().replace(names)
 if 'n' in v:v['n']=v.n.replace(0,'回均价')
 v.columns=title.split()
 return '<section>'+v.to_html(index=False,float_format=lambda x:f'{x:.3f}',na_rep='—')+'</section>'
g=s[s.delay==1000].copy()
g['stress']=s[s.delay==3000].set_index(['tag','w','n']).avg.reindex(pd.MultiIndex.from_frame(g[['tag','w','n']])).values
def board(t):
 return tab(t,'w tag n size gross paid avg win net dd positive years before stress fresh lo hi','秒 条件 退出分钟 笔数 毛利 点差后 净额 胜率% 总净利 回撤 正年 年数 至24年 压力 及时 下界 上界')
html="""<!doctype html><meta charset=utf-8><title>V7.7Q 短期均值回归</title><style>body{max-width:1400px;margin:4% auto;padding:1%;font:17px/1.85 'Microsoft YaHei';color:#18344d}img,table{width:100%}table{font-size:14px;text-align:right;border-collapse:collapse;white-space:nowrap}th,td{padding:5px;border:1px solid #dce6ec}th{background:#124367;color:white}tr:nth-child(even){background:#eef5fa}h2{color:#087669}strong{color:#9e3818}section{overflow:auto}</style>
XAUUSD　 /　 2016–2025　 /　 冻结模型与历史买卖报价
<h1>V7.7Q　快速下跌后，价格回归能转化为利润吗？</h1>__FINDINGS__
<h2>01　价格恢复速度</h2>
跌幅为触发时相对窗口起点的中价跌幅，美元计。速度为每分钟跌幅折合ATR的中位数。恢复一半、全部均相对窗口起点。均价取窗口开始时及此前14个整分钟间隔点的中价平均，仅当触发低于该均价时统计回均价。恢复率为期限内至少一次触达的比例，秒数仅对60分钟内命中者取中位数。上行、下行为触发后30分钟中价最高、最低相对触发价的平均差额，不代表成交收益。"""
html+=tab(read('recovery'),'w target size drop speed slow m5 m15 m30 m60 seconds peak low','秒 目标 信号 跌幅 速度 减速% 5分% 15分% 30分% 60分% 命中秒数 上行 下行')
html+='<h2>02　均价退出与失败代价</h2>仅比较同一批低于均价的信号。首次中价触及均价就发出退出请求，否则30分钟退出。命中与未中列为各自的动态净额，命中胜率以净额大于0判定，晚到为入场成交不早于均价触及。差值为动态减固定。'+tab(read('exits'),'w size hit gain loss dynamic fixed delta lo hi win late','秒 对数 命中% 命中 未中 动态 固定 差值 下界 上界 命中胜率% 晚到')+cases+'图例取2025年6月60秒组，固定30分钟退出。按时间取各类中间一笔。均价被触及后仍可能继续下跌。'
html+='<h2>03　同小时对照</h2>在同一个UTC小时第15分钟后取首个合格报价作无条件做多对照，均持30分钟。事件与对照可能重叠且入场时间不同，配对仅诊断相对变化，无法单独归因于下跌。正年指差值为正的年份。'+tab(read('pairs'),'w size actual ctrl delta lo hi positive','秒 对数 事件净额 对照净额 差值 下界 上界 正年')
html+='<h2>04　账户表现</h2>每组10万美元起步、固定1盎司，持仓时跳过新单，组间不能相加。收益均为美元，除净利总额和回撤外均为单笔均值。毛利取成交时中价，点差后采用买卖报价，净额再扣3基点。回撤按平仓净值。至24年剔除2025年，压力取3秒与5基点，及时列事后排除额外等待超5秒的成交再回放。上下界按连续7日块重抽1000次取95%区间。0秒为无条件对照。'+board(g[g.tag.isin(['base','below'])].sort_values(['w','tag','n']))+eq
html+='<h2>05　速度与衰竭</h2>末段减速指最后四分之一窗口的平均跌速低于此前四分之三，含已经反弹的情况。偏离为均价减触发中价再除ATR，低相对点差≤0.2 ATR。三项联合取减速、偏离≥1及低相对点差交集。超阈值20%指首次触发时跌幅大于门槛1.2倍，可能反映跳价。'+board(g[g.tag.isin(['brake','accel','deep','near','cheap','combo','fast'])].sort_values(['w','tag']))
html+='<h2>06　已有模型的作用</h2>V6.4 mirror 三种子融合5日、20日状态，仅用2022年起已有留出预测。按纽约17时完成时刻向后匹配，最多96小时。V5.9按已完成K线推理，三种子平均。局部头用12根M5，背景头32根M15，要求模型输入历史完整。2024年参与过选模，2025单列。长为5日，短为M5，背景为M15。联合全集要求两种周期均有分数，升平降取最高分类。未重训，识别既有形态，不代表预测正确率。'
for yr in ['2024','2025']:
 html+='<h3>'+yr+' 联合样本</h3>'+board(g[g.tag.str.endswith(yr)].sort_values(['w','tag']))
html+='<details><summary>展开各个单周期模型的全部结果</summary>'+board(g[g.tag.str.match(r"^(long|L|B)")].sort_values(['w','tag']))+'</details>'
html+='<h2>07　年度净利与回放边界</h2>'+read('annual').query("tag=='base' and delay==1000 and n==30").pivot(index='year',columns='w',values='net').to_html(float_format=lambda x:f'{x:.2f}')
html+="""
<ul><li>不读任何支撑阻力表。按月核对历史逐笔报价哈希，沿用2021年3月九条恢复记录。每个UTC 01–20整点需14根连续合格M5，按截至该时的ATR14冻结门槛。前30分钟每个尺度只取首个合格触发，不穷举后续连续触发。月初预留20分钟、月尾预留90分10秒。不同尺度可捕捉同一跌势。</li>
<li>窗口w秒，中价相对w秒前下跌至少1.5 × ATR × √(w/300)，是预设波动尺度，并非统计显著性阈值。逐笔扫描，同毫秒使用最后一条。窗口起点、末四分之一分界点取不旧于5秒的历史报价，均价各点不旧于15秒。控制组沿用60秒历史质量条件。减速仅为价格代理，无法观察订单流耗竭。</li>
<li>主测信号后严格晚于1秒取下一卖价买入，退出请求后严格晚于1秒取下一买价卖出，额外往返费用按决策中价计。固定期限从触发起算，回均价早于入场成交则成交后立即请求卖出。仅低于均价者用于目标退出，原始数据 n=0 的其他记录不纳入该比较。缺报价可能延迟至休市后，未观察到恢复按未中统计，未取得实盘日志，不含隔夜费、冲击或拒单。短时间同价位间的跳价无法保证成交。</li>
<li>探索性多组测试未经多重检验校正，年份曾被用于此前研究。未读取2026年行情。events、scores、trades、nav以id连接，D为UTC毫秒，w为观察秒数，n为退出分钟，delay单位毫秒，meansec、half、full为目标用时，−1代表未观察到。</li></ul>
"""
(O/'draft.html').write_text(html,encoding='utf8')
guard()
