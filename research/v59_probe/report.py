from pathlib import Path
from PIL import Image
import pandas as pd,numpy as np,zipfile,base64
R=Path(__file__).resolve().parent
g=pd.read_csv(R/'results.csv');d=np.load(R.parent/'v59/data.npz')
assert (pd.DatetimeIndex(g.time).asi8==d['T']).all() and g.year.max()==2025
out=[]
for k in 'LB':
 for j,i in enumerate(np.load(R/(k+'.npy'))):
  r=g.loc[i]
  out.append([k,j+1,k+str(j//40)+'.png',j%40+1,'HD'+k+'%02d.png'%(1+j//12),j%12+1,r.time,*['涨震跌?'[int(r[k+h])] for h in ['0','1','hd','new']]])
pd.DataFrame(out,columns='周期 序号 盲图 图中位置 复核图 图中格 时间UTC 首标 复标 新标 模型'.split()).to_csv(R/'复核索引.csv',index=False,encoding='utf-8-sig')
assert len(out)==798 and len(list(R.glob('HD???.png')))==67
for f in R.glob('*.png'):Image.open(f).verify()
s=['''<!doctype html><html lang="zh"><meta charset="UTF-8"><title>黄金行情识别能力审计</title><style>body{max-width:1080px;margin:auto;padding:34px;font:17px/1.8 "Microsoft YaHei",sans-serif;color:#172f46}h1,h2{line-height:1.45}h2{border-top:2px solid #218675;padding-top:18px;margin-top:45px}img{width:100%}table{width:100%;border-collapse:collapse;font-size:15px}th,td{padding:7px;border-bottom:1px solid #ccd6de;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#ecf2f6}b{color:#087467}summary{cursor:pointer;padding:6px}</style><b>XAUUSD　 /　 V5.9 冻结权重审计　 /　 2021–2025</b>
<h1>模型认得K线顺序吗？</h1>
<p>短周期模型对路径、实体与影线组合敏感。背景模型的输出主要能由简单统计量解释，尚未显示稳定的时间顺序优势。两者的尺度归一化弱化了绝对力度。所有实验为离线诊断，未更新权重，未读取2026年行情。</p>
<h2>一　如何隔离首尾、顺序与力度</h2>
<p>加载V5.9每个周期三个种子，GPU推断概率取平均。原1000个时点两模型分类与原记录逐项一致。下面主表取2025年200个时点。M5输入12根，M15输入32根，均使用已收盘数据。输入为相对开盘的实体、上下价格差及前收跳空，先截断再除以窗口内实体均方根。缩放实验围绕第一开盘价同步缩放历史价差。无新增训练。</p>
<p>严格重排保留每根实体和上下影的美元长度，保留原位置的跳空，按重排顺序累加重建OHLC。第一开盘和末收盘不变。内部重排额外固定首尾两根，随机各做30遍。TV为三类概率差绝对值之和的一半。分类改变率分母为全部200个时点，重复变换不增加独立样本数。原图标签符合率仅比较原始明确标签，变换后形态可能应改标签，不能当作变换后的真实准确率。</p>''']
o=pd.read_csv(R/'order.csv');v=pd.read_csv(R/'tests.csv');v=v[v.period=='2025']
def table(cols,rows):
 s.append('<table><tr>'+''.join('<th>'+str(h)+'</th>' for h in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(h)+'</td>' for h in row)+'</tr>' for row in rows)+'</table>')
def pic(name):s.append('<img loading="lazy" src="data:image/png;base64,'+base64.b64encode((R/name).read_bytes()).decode()+'">')
rows=[]
for f,key,title in [(o,'inner','仅重排内部'),(o,'random','全窗口重排'),(o,'front','大实体优先'),(o,'back','小实体优先'),(v,'reverse','反序特征向量'),(v,'noWick','消除影线'),(v,'half','波幅减半'),(v,'double','波幅翻倍'),(v,'rough','偏离直线的残差加倍并去影线')]:
 row=[title]
 for k in 'LB':
  z=f[(f.task==k)&(f.iloc[:,1]==key)].iloc[0];row.extend(['%.2f%%'%(100*z.flip),'%.4f'%z.iloc[-1 if f is o else 4]])
 rows.append(row)
table(['输入改变','M5改判','M5 TV','M15改判','M15 TV'],rows)
s.append('<p>M5内部重排后与原图判定吻合度从87.30%降至79.38%，全重排为72.68%。M15从78.49%降至77.58%和77.42%。原先按顺序起作用不等于已学会反转。下图只选每组第一遍出现改判的前两个样本，右侧为诊断构造，未写入行情库。</p>')
pic('pairs.png')
s.append('''<h2>二　用间隔实验检查节奏</h2>
<p>把净变化均分为3次或8次等量推进，其余为零。用每根原始平均总影线的一半作为统一单侧影线，分别乘0.5、1、2，对比每四根出现一次和三种其他排列。这个人工信号只检验对时间间隔及位置的敏感性。真实行情没有固定周期的真值。</p>''')
r=pd.read_csv(R/'rhythm.csv')
table(['影线倍数','均匀推进改为','M5改判','M15改判'],[[z.wick,{'cluster':'集中开头','late':'集中末尾','phase':'整体推迟一根'}[z['mode']],f'{z.flip:.1%}',f'{r.iloc[i+9].flip:.1%}'] for i,z in r.iloc[:9].iterrows()])
s.append('''<p>无影线时，前四分之一与后四分之一集中推进两模型均无改判。M5标准影线下前置比后置影响大，可能是末端权重或位置偏好，无法仅凭此证明模型识别了节律。工程上应先把波动幅度、时间间隔及局部形态拆开评估。</p>
<h2>三　分歧样本的高清复核</h2>
<p>共623个不同锚点，415个M5和383个M15窗口，175个双周期均有分歧。各周期分别重排，逐幅看完整蜡烛，隐藏日期、旧标和未来。按高低点推进、折返及是否维持方向判断，明显急转、长影或多段矛盾保留未定。原始口径为Bid和Ask对应字段均值，极值为近似。每40格一页看图，另导出每12格一页共67张大图核对。由同一AI复看一次，接触过上一轮结果，无法排除记忆和录入偏差。保留原标，无多数投票覆盖。</p>
<p>M5涨97、震162、跌105、未定51。M15涨113、震110、跌94、未定66。2025年原分歧中，M5新标明确80段，模型同判71段；M15明确53段，同判39段。合并标签保留两轮原一致，分歧用新标，剩余未定不计。两轮一致也可能有误。模型与同一AI的吻合度不等同于专家正确率。</p>''')
table(['同一批2025年明确样本','M5 / 189','M15 / 186'],[['V5.9','165 / 87.30%','146 / 78.49%'],['V5.8','141 / 74.60%','—'],['V5.7','129 / 68.25%','—'],['仅首尾相对净变化','145 / 76.72%','149 / 80.11%'],['净变化 / 收盘路径极差','138 / 73.02%','147 / 79.03%'],['净变化 / 绝对步长之和','146 / 77.25%','153 / 82.26%'],['净变化 / 步长平方和开方','150 / 79.37%','150 / 80.65%']])
s.append('''<p>简单规则只在2021–23年明确合并标签上从绝对指标百分位中选一个阈值，低于阈值判震荡。首尾阈值分别为5.827和13.830基点。另一个问题是模拟模型自身的决定，scores.csv中的标量对照只对旧训练一致样本拟合模型输出，与此表目标不同。仅用首尾相对净变化就复现77%与82.5%的模型输出，加入路径效率为82.5%与84.5%。</p>
<h2>四　回调比例、价格位置、结构破坏</h2>
<p>增补研究使用2021–25严格M5，UTC整点，前8小时至后1小时同年、连续、完整。以前7小时收盘端点净位移至少占极差45%确定背景，最近1小时净位移反向。4993个时点，观察窗口重叠，非独立交易。下行背景取反统一计算。回调比例为反向净位移除以前7小时净位移绝对值。位置为末价在背景极差中相对弱侧的位置，0代表弱侧，1为强侧。深度为背景最后两小时弱侧收盘边界减末价，再除以前7小时极差。只统计5分钟收盘，不算影线。后续方向仅用于结果统计。</p>''')
b=pd.read_csv(R/'bins.csv');z=b[b.year==0]
names=['≤25%','25–50%','50–100%','>100%','位置越出弱侧','位置下部','位置中部','位置上部','刚越界或反复','未越界','越界后收回','末3根连续在外','深度≤0','深度0–10%','深度10–25%','深度>25%']
table(['分组','数量','30分原方向','60分原方向','1小时内收复起点','60分末仍在界外'],[[h,int(a.N),*[f'{v:.1%}' for v in [a.r30,a.r60,a.recover,a.still]]] for h,(_,a) in zip(names,z.iterrows())])
s.append('''<p>各维度独立分组不能相加。收复起点指至少一个未来5分钟收盘回到反向运动起点或更远。更大回撤天然需要走更远。持续越界和刚越界的60分钟原方向比例只差3.4个百分点。按年份、方向、绝对距边界和回调比例分箱，以组内较少样本量加权，227份配对权重下差3.15个百分点，末价留在外侧差5.64个百分点。收回与未破组366份配对权重，原方向差0.14个百分点。不是随机实验，不可解释为稳定盈利机会。2021–25收回后顺原趋势比例58.3%、56.7%、48.2%、47.5%、57.9%，跨年不稳。</p>''')
pic('levels.png')
s.append('''<h2>五　使用建议和复算</h2><p>保留M5作复盘辅助，M15先用价格效率、位置和绝对幅度作基准。后续用同位移、同振幅的真实路径配对盲评，区分短促脉冲、持续推进、往返和回踩失败。尚未验证未来收益，也没有进行交易。2025属于多轮开发评估数据。</p>
<p>复算顺序 panels.py、保留L/B两份视觉记录、probe.py、order.py、rhythm.py、structural.py、match.py、graphs.py、report.py。GPU实验依赖同级v59旧权重、v57模型定义与本地库。results.csv中hd列−2为没有复标，−1为未定，0涨1震2跌。复核索引可查图号和UTC时点。charts为展示，实验变形只保存在专项目录。</p>''')
for name in ['HDL01.png','HDB01.png']:pic(name)
s.append('</html>')
(R/'报告.html').write_text(''.join(s),encoding='utf8')
with zipfile.ZipFile(R/'研究包.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in R.iterdir():
  if f.suffix!='.zip':z.write(f,f.name)
with zipfile.ZipFile(R/'研究包.zip') as z:assert z.testzip()==None;print(len(z.namelist()))

