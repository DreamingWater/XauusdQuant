import sys
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
sys.path.insert(0,str(P/'v77g'))
from current_guard import guard
import pandas as pd,numpy as np,base64
from PIL import Image,ImageDraw,ImageFont
guard()
def read(k):return pd.read_csv(O/(k+'.csv'))


s=read('summary');a=read('nav');q=read('quotes');l=read('latency')
names=dict(ten='十年基准',tenLow='十年低成本',all='同期基准',low='低成本',risk='低预测风险',joint='联合',short='独立空',long='独立多',one='固定1盎司',atr='波动预算',dollar='预测美元预算')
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
label(55,52,'联合过滤与独立做空   /   平仓净值',38)
label(55,105,'2021–2025    ·    初始 10 万美元    ·    历史点差另加双边 3 bp    ·    各面板纵轴独立')
for i,(h,k) in enumerate([(30,'joint'),(60,'joint'),(30,'short')]):
 g=a[(a.h==h)&(a.tag==k)]
 y=165+i*490
 label(55,y,f'{h} 分钟 · '+names[k],25)
 lo=min(1e5,g.nav.min())-1;hi=max(1e5,g.nav.max())+1
 X=lambda t:165+1360*(t-1609459200000)/157766400000
 Y=lambda v:y+45+340*(hi-v)/(hi-lo)
 for j in range(6):
  v=lo+(hi-lo)*j/5;d.line((165,Y(v),1525,Y(v)),fill='#d2dfe6');label(150,Y(v),f'{v:,.1f}',19,an='rm')
 for j in range(5):label(165+j*272,y+421,2021+j,19)
 for j,key in enumerate(['one','atr','dollar']):
  col=['#195db1','#bd5031','#008276'][j];label(410+j*325,y,names[key],23,col)
  pts=[(165,Y(1e5))]
  for r in g[g.sizeRule==key].itertuples():pts.extend([(X(r.exit),pts[-1][1]),(X(r.exit),Y(r.nav))])
  d.line(pts+[(1525,pts[-1][1])],fill=col,width=3)
eq=save('equity')
m=pd.read_parquet(P/'bars_checked/train_2016_2025/M5.parquet')
m=m[m.full_minutes&m.in_23h_window&~m.ambiguous_close&~m.ambiguous_open].set_index('available_utc')
assert m.index.year.max()==2025
m=pd.DataFrame({k:(m['bid_'+k]+m['ask_'+k])/2 for k in ['open','high','low','close']})




v=pd.read_csv(P/'v77/out.csv',low_memory=False)
new(1440)
label(50,48,'30 分钟独立做空  /  每盎司贡献最大的三笔盈利与亏损',32)
label(50,104,'紫线为 V3 阻力，蓝线入场，橙线退出。按固定 1 盎司主测净额排序，非随机样本。',21)
g=a.query("h==30 and tag=='short' and sizeRule=='one'").merge(q.query('h==30 and delay==1000'),on=['uid','h'])
for col,f in enumerate([g.nlargest(3,'profit'),g.nsmallest(3,'profit')]):
 for i,b in enumerate(f.itertuples()):
  x=40+col*775;y=175+i*410;lev=v.loc[b.uid,'level']
  label(x,y,f'{pd.to_datetime(b.entry,unit="ms"):%Y-%m-%d %H:%M} UTC   净损益 {b.profit:+.2f} 美元',23)
  label(x,y+40,f'编号 {b.uid}    阻力 {lev:.2f}    点差 {b.half:.3f}    附加费 {b.fee:.3f}',19)
  start=b.entry-4200000;span=7200000
  z=m.loc[pd.to_datetime(start,unit='ms',utc=True):pd.to_datetime(start+span,unit='ms',utc=True)]
  low=min(z.low.min(),lev);hi=max(z.high.max(),lev)
  X=lambda t:x+10+695*(t-start)/span
  Y=lambda val:y+80+235*(hi-val)/(hi-low)
  d.line((x,Y(lev),x+715,Y(lev)),fill='#9259a1',width=2)
  for t,c in [(b.entry,'#136acb'),(b.exit,'#df790f')]:d.line((X(t),y+65,X(t),y+325),fill=c,width=2)
  for t,w in z.iterrows():
   j=X(t.value/1e6-150000);c='#008677' if w.close>=w.open else '#bf4a32'
   d.line((j,Y(w.high),j,Y(w.low)),fill=c,width=2)
   d.rectangle((j-5,Y(max(w.open,w.close)),j+5,Y(min(w.open,w.close))+1),fill=c)
  label(x,y+352,f'卖出 {b.price:.3f}    买回 {b.close:.3f}',20)
cases=save('cases')
def tab(z,cols,title):
 f=z[cols.split()].copy()
 for k in ['tag','rule']:
  if k in f:f[k]=f[k].map(names)
 f.columns=title.split()
 return '<section>'+f.to_html(index=False,border=0,float_format=lambda v:f'{v:,.3f}',na_rep='—')+'</section>'
j=s[s.rule=='one'];short=s.query("tag=='short' and h==30")
body="""<!doctype html><meta charset=utf-8><title>V7.7L 交易成本审计</title><style>body{margin:auto;max-width:1180px;padding:30px;font:17px/1.8 Microsoft YaHei;color:#21364b}h2{color:#086e73;margin-top:40px}img,table{width:100%}section{overflow:auto}td,th{padding:6px 10px;white-space:nowrap;text-align:right}tr:nth-child(even){background:#eef4f8}th{background:#23435f;color:white}article{padding:20px;background:#e6f4ef}</style>
<h1>V7.7L　交易成本与联合过滤盈利来源</h1><p>黄金 XAUUSD　/　2016–2025　/　USD　/　UTC</p>
<article>没有找到稳定盈利组合。42 组主测中仅 30 分钟独立做空的两种缩仓规则为正，五年合计分别赚 3.23 和 1.35 美元。剔除最佳三个交易日、排除 2025 或采用压力成本，均转为负数。建议不投入实盘资金。</article>
<h2>一　能够支付多少成本</h2>
<p>点差来自逐 Tick 双边报价。这里的盈亏平衡点是扣掉点差之后，还能承受的往返手续费、未建模滑点及其他费用之和。没有同期订单请求、成交日志或完整费率表，无法确认实际 MT5 费率。按 1 秒延迟固定交易路径，双边基点上限＝仅点差净额 ÷ Σ（决策中价 × 数量）× 10,000。美元上限＝仅点差净额 ÷ 总开仓盎司。两种上限是同一个预算，不能相加。负数表示点差已超过毛利。</p>"""
body+=tab(j[j.tag.isin(['joint','short','long'])],'h tag n zero breakBP breakUSD net won','分钟 账户 笔数 仅点差 双边上限bp 上限美元每盎司 主测 盈利年')
body+='<p>30 分钟独立空单的预算为每盎司往返 0.708 美元。若无额外佣金且两边相等，每边最多约 0.354 美元额外滑点。若往返佣金为每盎司 0.40 美元，每边只剩约 0.154 美元。这是条件算例，不是经纪商报价。真实下单时应扣掉已在报价回放中体现的影响，避免重复计费。</p>'
body+=tab(read('costs').query("h==30 and tag in ['short','joint']"),'tag rate net avg won lo hi','账户 双边bp 净额 单笔 盈利年 单笔下界 上界')
body+='<h2>二　联合过滤的收益来自哪里</h2><p>十年基准来自既有 V3 触位。2021 年起才有此前年度的样本外预测可用于设定风险门槛。低成本要求当时点差加 3 基点不超过 0.25 ATR；低预测风险要求 J 轮预测的不利运动倍数处于此前所有验证年预测的最低四分之一。改变收费情景不重新选样。同期基准、低成本、低预测风险及联合组分别独立开仓，侧重比较单笔。</p>'
body+=tab(j[~j.tag.isin(['short','long'])],'h tag n net avg adverse worst dd','分钟 组别 笔数 主测 单笔 平均逆向美元 最差逆向美元 回撤额')
body+='<p>30 分钟单笔从同期亏 0.896 降到亏 0.243，但平均逆向金额从 3.39 升至 3.80。低相对成本可源于较大的 ATR，不保证绝对点差和美元风险更小。以下从低成本池内匹配同年、同方向、同快照小时但未通过风险过滤的对照。绝对 ATR 对数差除以 0.30 加成本比差绝对值除以 0.05，距离不超过 1，按决策顺序贪心配对，不放回。样本少，所有差额区间均跨零，无法将改善独立归给风险分数。</p>'+tab(read('pairs'),'h n delta lo hi risk other','分钟 对数 联合减对照均值 下界 上界 联合逆向美元 对照逆向美元')
body+='<h2>三　分年、分方向与集中度</h2>'+tab(read('annual').query("tag=='joint' or (tag=='short' and h==30)"),'tag h year n gross spread zero net breakBP','账户 分钟 年份 笔数 中价 点差 仅点差 主测 上限bp')
body+='<p>60 分钟联合组 2025 年仅点差赚 118.12 美元，超过五年总计 97.52。30 分钟联合组去掉 2025 年后仅点差仍有约 37.32 美元，但按主测成本亏 57.00。30 分钟独立空单 2023、2024 两年连点差都未覆盖。V7.7K 双向账户的空单部分为 103 笔，亏 2.332；独立空单多了编号 55440、66210、62099、87015，合计改善约 0.099。独立多空不能相加成双向账户。</p>'
body+=tab(read('groups').query("tag=='short' and h==30 and field=='slot'"),'value n gross zero net top3','UTC快照 笔数 中价 仅点差 主测 最佳三笔')
body+='<h2>四　改变风险口径</h2>'+eq+'<p>每组初始资金 10 万美元，每次最多 1 盎司，不加仓、不复利。波动预算数量为 3 ÷（ATR + 每盎司主测附加费），预测美元预算为 3 ÷（预测最大不利 ATR 倍数 × ATR + 每盎司主测附加费），均封顶 1。允许连续小数盎司，未验证最小手数。这是 3 美元风险代理，不是硬止损，实际损失可超过 3 美元。平仓回撤不包含未平仓浮亏，最差逆向为历史可平仓侧相对入场价的最差移动乘数量。去三日按每天合计净利润排序，去 2025 则只留此前四年。</p>'
body+=tab(s[s.tag.isin(['joint','short','long'])],'tag h rule qty net dd worst drop3 ex25 lo hi','账户 分钟 规则 均量 净额 回撤 最差逆向 去三日 去2025 单笔下界 上界')
body+='<p>30 分钟空单若固定缩至相同平均数量，净额约 −1.15、−1.43 美元。动态权重相对这两个对照约改善 4.38、2.79 美元，远小于抽样波动。两种缩仓规则去最佳三日后分别亏 23.90 和 32.55 美元。没有证据支持扩大仓位。</p><h2>五　延迟与压力测试</h2><p>保持入场名单不变，按严格晚于请求加指定延迟的下一条报价成交。0 毫秒也需等待下一条报价。表中实际等待为入场中位毫秒。价格变动可能有利或不利，延迟影响不必单调。每行的 3、5 基点只改附加费。压力定义为 3 秒和 5 基点。</p>'
body+=tab(l.query("tag=='short' and h==30"),'rule ms median zero limit net stress','仓位 延迟ms 实际等待 仅点差 上限bp 3bp净额 5bp净额')
body+='<details><summary>全部联合组延迟结果</summary>'+tab(l.query("tag=='joint'"),'h rule ms median zero limit net stress','分钟 仓位 延迟ms 实际等待 仅点差 上限bp 3bp净额 5bp净额')+'</details><h2>六　极端案例与复核</h2>'+cases
body+='<p>图为 M5 双侧 OHLC 均值，包含平仓后的行情。单笔盈亏用 Tick 计算。主测每边延迟 1 秒，做多买 Ask 卖 Bid，做空相反。V3 触位后等 15 分钟，分别定时持有 15、30、60 分钟，账户有仓时跳过新决策。周区间按活跃自然周重抽 3,000 次，给出 95% 分位区间，未校正多重比较。30 分钟空单是前轮事后发现，历史已重复使用。</p><p>复用 K 轮十年成交库，54 个含联合候选的月份重新读取并核对 Tick 哈希、报价和一秒成交。数据只及 2025 年，无新训练。后续最有价值的证据是同合约真实订单和成交日志。如果无法核实，建议保留门槛表，暂停在这批样本上继续调参。</p>'
(O/'report.html').write_text(body,encoding='utf8')

