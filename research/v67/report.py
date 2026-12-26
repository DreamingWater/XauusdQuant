from pathlib import Path
import sys,pandas as pd,numpy as np,zipfile
from PIL import Image,ImageDraw,ImageFont
from base64 import b64encode
R=Path(__file__).resolve().parent
def read(n):return pd.read_csv(R/(n+'.csv'))
t=read('trades');t=t[t.strategy.str.endswith('_main')].copy();t.time=pd.to_datetime(t.time)
s=read('scores');x=pd.read_parquet(R.parent/'bars_checked/train_2016_2025/M5.parquet').set_index('available_utc')
c=(x.bid_close+x.ask_close)/2
def txt(a,b,v,n=19,color='#163451'):p.text((a,b),v,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n),fill=color)
def chart(g,name,title):
 im=Image.new('RGB',(1500,1130),'#eff4f9');global p;p=ImageDraw.Draw(im)
 txt(32,16,title,34);txt(32,69,'前 60 分钟为蓝色，后 120 分钟为橙色。竖线为决策时点，灰线为信号价。右侧为预测和实际净收益（bp）。',21)
 for j,r in enumerate(g.itertuples()):
  a=25+735*(j%2);b=120+334*(j//2);k=r.strategy.split('_')[0]
  p.rounded_rectangle([a,b,a+716,b+314],14,'white')
  txt(a+12,b+10,f'{k}    E{r.E}    {str(r.time)[:16]} UTC    ID {r.id}',21)
  v=c.reindex(pd.date_range(r.time-pd.Timedelta(hours=1),periods=37,freq='5min')).values
  yy=lambda u:b+256-193*(u-np.nanmin(v))/(np.nanmax(v)-np.nanmin(v))
  xx=lambda i:a+17+i*13
  p.line((xx(0),yy(v[12]),xx(36),yy(v[12])),'#abbace',2);p.line((xx(12),b+47,xx(12),b+264),'#9da2ae',2)
  for i in range(1,37):
   if np.isfinite(v[i-1:i+1]).all():p.line((xx(i-1),yy(v[i-1]),xx(i),yy(v[i])),'#2665ac' if i<=12 else '#c45123',3)
  for i,u in enumerate(['−60','信号','+60','+120']):txt(xx(i*12)-12,b+268,u,16)
  for i,(label,key) in enumerate([('确认概率',k+'_c30'),('盈利概率',k+'_win'),('预测',k+'_net120'),('实际','net')]):
   val=getattr(r,key);txt(a+505,b+62+i*43,label+'  '+(f'{val:.1%}' if i<2 else f'{val:+.2f}'),19)
  txt(a+505,b+246,'实际确认  '+('是' if r.c30 else '否'))
 im.save(R/(name+'.png'))
chart(pd.concat([g.iloc[[len(g)//2]] for _,g in t.groupby(['strategy','win'])]),'examples','V6.7    /    各模型盈利和亏损组的时间中位案例')
for i in range(10):chart(t.iloc[6*i:6*i+6],'p'+str(i),'全部入选记录   /   '+str(i+1)+' of 10')
def table(d,cols,heads):
 a=d[cols.split()].copy();a.columns=heads.split();return a.to_html(index=False,float_format=lambda v:'%.3f'%v,na_rep='—')
def pic(n):return '<img src="data:image/png;base64,'+b64encode((R/(n+'.png')).read_bytes()).decode()+'">'
html="""<!doctype html><meta charset=utf-8><title>V6.7 交易机会质量</title><style>body{max-width:1120px;margin:3% auto;font:17px/1.85 Microsoft YaHei,sans-serif;color:#18344c}article{background:#edf4fa;padding:18px}img,table{width:100%;margin:14px 0}table{text-align:center;border-collapse:collapse;font-size:14px}th,td{border:1px solid #d5deeb;padding:5px}th{text-align:center;background:#163451;color:white}h2{color:#17558c}pre{white-space:pre-wrap;font:inherit}</style>
XAUUSD　/　V6.7　/　历史滚动评估
<h1>能否在确认出现前筛出高质量交易？</h1>
<article>三个主策略均未通过。确认和波动幅度有弱排序信息，净收益预测失准。XGB 选中 18 笔，10 胜 8 负，平均盈利 44.35 bp，平均亏损 66.89 bp，净均值 −5.09 bp。不要依赖预测值重仓或为了增加交易数量放宽门槛。2026 年行情未读取。</article>
<h2>一　每天能看到多少信号</h2>
只统计 V6.5 有合格盘中观察窗口的 UTC 日期，不将数据不足的交易日记成零。2016–25 共 2,086 日，E1 上涨回调多、E5 上破多、E7 上涨背景下破空，原始重复触发 6,461 次，平均 3.10，最多 14。同类每天仅留首个后共 2,226 次，平均 1.07，最多 3。2021–25 评估期 1,176 日中 417 日零个，312 日一个，341 日两个，106 日三个。每种模型独立运行，严格取首个达标机会，三者不能相加当作组合。没有最低笔数要求。每日报表 daily.csv 中 count 为限额前达标数，bp 空白表示没有交易。</p>
<h2>二　与前两轮对照</h2>
V6.5 比较八类事件，V6.6 三类事件的确认和回踩都未稳定盈利。V6.7 只比较评估期内同样限额的基线。first 是当天首个立即做，wait 是 V6.6 当天最早完成确认后再做。main 为主策略，confirm 在预测确认概率达标时立即做，positive 只看预测收益为正，strict 追加确认和空间限制。诊断组不可替代主策略。每机会日按 759 天计，跳过为零。净收益按入场中间价的万分之一计，扣历史双边价差及额外往返 3 bp 假设，非账户实测。"""
html+=table(s,'strategy hits n win net perDay only stress delay years','策略 达标 交易 胜率 每笔净收益 每机会日 仅点差 加6bp 延迟30秒 正年数')
html+='<p>XGB_strict 的 +7.74 bp 来自 6 笔，最大盈利约 137 bp，最大亏损约 151 bp，不能晋级。主策略每机会日比 first 少亏，但空仓本身为零收益。下表比较每笔收益区间和每机会日改善区间。校正仅针对三个主策略。</p>'
main=s[s.strategy.str.endswith('_main')]
html+=table(main,'strategy trim low high delta diffLow diffHigh','策略 去最佳5笔 净下界 净上界 相对first 差下界 差上界')
html+=table(read('compare'),'model n expected actual random percentile win loss','模型 交易 预测均值 实际均值 随机均值 实际分位 平均盈利 平均亏损')
html+='<p>事后随机对照按入选的年份和事件数量，有放回抽同年同事件原始机会 20,000 次，不约束抽样日期重复，分位仅供诊断。三组均未超过相应随机均值。</p>'+pic('examples')
html+='<h2>三　未来结果预测</h2>c5、c15、c30 为 5、15、30 分钟内按 V6.6 完成确认，invalid 为等待失效，win 为立即入场两小时净盈利，tp 为两小时先达到净 +20 bp（−20 或均未达到算否）。路径不完整剔除。mfe 与 risk 是可平仓净收益的最大值及最小值取负。分类用 AUC 和 Brier 损失，连续用 R² 和平均绝对误差。末列为秩相关。'
html+=table(read('metrics'),'model target n truth prediction score loss rank','模型 目标 样本 实际均值 预测均值 AUC或R² 损失 秩相关')
html+='<p>评估期 1,312 个信号中，最终确认者若立即做平均 +3.66 bp，未确认者 −14.51 bp。该分组包含入场后已发生的价格移动，不能当成可执行收益。确认 AUC 最高 0.580，实际盈利 AUC 最高 0.541。三种净收益 R² 都为负。下一步建议固定数据先检查收益高估，逐年比较预测分位与实得净收益，并分解确认前后剩余空间。</p><h2>四　复核与限制</h2>'
html+=table(read('annual').query("strategy.str.endswith('_main')",engine='python'),'strategy year size mean sum','策略 年 笔数 均值 固定名义累计bp')
html+='<p>每年从头拟合，仅用 10 个事件特征、3 个事件类别指示及过去 4/12/32 根 M15 的收益、波动和路径效率。无等待结果输入。标准化线性模型 C=0.1、岭惩罚100，树模型各 60 棵、深度 3、学习率 0.045。五年度 135 个估计器逐一重载复算，并复核每日首个达标及时间顺序。模型比较均用相同历史报价标签。高度相关的重叠窗口、旧研究已看过的市场时段和小样本限制了外推。未训练新的 Transformer。</p><pre>'+(R/'protocol.txt').read_text(encoding='utf-8-sig')+'</pre><h2>五　全部主策略图例</h2>曲线为 M5 收盘中间价代理，实际收益取 V6.5 Tick 成交模拟。不同模型可能选择同一事件。'+''.join(pic('p'+str(i)) for i in range(10))
(R/'report.html').write_text(html,encoding='utf8')
im=Image.open(R/'examples.png');im.resize((600,452)).save(R/'preview.png')
with zipfile.ZipFile(R/'V67.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in R.iterdir():
  if f.is_file() and f.suffix!='.zip':z.write(f,'v67/'+f.name)
with zipfile.ZipFile(R/'V67.zip') as z:assert z.testzip() is None
sys.path.insert(0,str(R.parent/'factor_deep3'))
from guard import guard
guard()


