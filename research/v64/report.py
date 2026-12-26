from pathlib import Path
from base64 import b64encode
import pandas as pd
R=Path(__file__).resolve().parent
def pic(s):return '<img src="data:image/png;base64,'+b64encode((R/(s+'.png')).read_bytes()).decode()+'">'
def table(name,heads,keep=None):
 d=pd.read_csv(R/(name+'.csv'))
 if keep:d=d[d.model.isin(keep)]
 d.columns=heads.split();return d.to_html(index=False,float_format=lambda v:'%.3f'%v)
html="""<!doctype html><meta charset=utf-8><title>黄金多周期结构 V6.4</title><style>body{font:17px/1.8 Microsoft YaHei,sans-serif;color:#152e46;max-width:1120px;margin:3% auto;padding:2%}h2{color:#1659a1}img{width:100%;margin-top:20px}article{background:#eff5fb;padding:18px 24px}table{width:100%;text-align:center;border-collapse:collapse;font-size:15px}th,td{padding:5px;border:1px solid #dae4ee}th{text-align:center;background:#193754;color:white}tr:nth-child(even){background:#f0f5fa}@media print{img,tr{break-inside:avoid}}</style>
XAUUSD　/　V6.4　/　RTX 4060 Laptop GPU
<h1>长期方向与近期运动能否分清？</h1><article>"""+(R/'notes.txt').read_text(encoding='utf-8-sig')+'</article>'+pic('compare')+pic('cases')
html+="""
<h2>研究设计</h2>
沿用修复后的 H1 时槽与缺失掩码。以纽约 17 时收盘为界，先看 20 个有报价的交易日，后看与之不重叠的 5 日。整段限定在同年、首尾间隔最多 41 个自然日。训练期 2016–2020 年 846 个日末时点，验证期 2021 年 222 个时点，评估期 2022–2025 年 841 个时点。每年均为同一冻结模型推理，未用后续年份更新参数。2026 年行情未参与。单期头读取各自窗口，跨日版首日基准引用上一有效日收盘。融合头的近期结果可使用截止当日的更长历史。背景只用 5 日前截止的输入。
<p>排除 V6.2 和 V6.3 的旧盲标终点，按年分 24 段各随机抽一例，共 96 例。混入 12 次重复，先目视标涨、横、跌与越界、反转候选，再训练，首次标签计分。同一 AI 判读者，图上两个阶段同时可见，背景判读可能受后段影响。样本存在窗口重叠，历史年份曾用于其他研究，不能当成真实未来盲测。</p>
<h2>固定架构和训练对照</h2>
V6.3 的日内 2 层、外层 4 或 6 层、64 维、4 头、前馈 128 不变。窗口 1、5、10、20 日，共享骨干，独立与融合方向头共同训练，效率辅助损失权重 0.15，辅助阈值只用训练期。AdamW 16 轮，批量 128，学习率从 0.0008 降至 0.00008，裁剪 1。3 个种子各自按 2021 年 5 日和 20 日单期宏 F1 均值选检查点，平均概率。验证分数对照的弱标签不同，图集展示按此分选择的配置，不能直接拿验证分做最终比较。
<ul><li>base 是同切分重训的 V6.3 四层模型，日内价格相对当天首开。gap 改用前一日最后有效收盘保留跨日变化。</li>
<li>aug 在 gap 上每隔一批在对数空间镜像并交换高低价、涨跌标签。mirror 再调整方向标签，deep 仅把外层改为 6 层。F 后缀使用同一模型融合头。</li>
<li>oldRule 用 35% 净位移和 65% 前后四分之一平均收盘差，按全段高低极差缩放，阈值 ±0.32。newRule 将权重改为 35%、45%，其余 20% 取前后十分之一平均价差，阈值 ±0.30。无 F 的模型用单周期头。规则可以直接计算。</li></ul>
<h2>方向与关系命中</h2>
背景及近期满分各 96。双对要求两者同时正确。背景 20 段跌，另 76 段用于计误报。关系分五类，原背景横盘归区间，方向相反归回调或反弹，同向归延续，趋势后走平归整理。区间类不要求近期方向正确。关系真值由两项视觉判断组合，未对五类独立标注。"""
html+=table('scores','方法 背景 宏F1 下跌 误报 近期 双对 关系 关系宏F1')
html+='<h2>分年结果</h2>各年满分 24，完整表见 byyear.csv。'+table('byyear','方法 年份 背景 近期 关系 下跌命中 下跌总数',['base','gap','mirror','mirrorF','deep','newRule'])
html+='<h2>回调、反弹、越界和反转</h2>背景边界为首开及各小时收盘的最高和最低。末收超出边界记突破候选。逆原趋势且末收穿过背景中点记反转候选，和回调或反弹可重叠。两者的视觉标记来自同一幅图，未验证后续站稳、未来反转或交易回报。'+table('events','方法 类别 命中 误报 漏报',['base','mirror','mirrorF','deep','newRule','close'])
html+='<h2>全年份评估时点的模型输出</h2>以下是 841 个日末窗口的分类次数，同一段趋势可能重复出现，未标注部分没有准确率。'+table('counts','方法 区间 回调 反弹 延续 整理 反转候选')
html+='<h2>训练明细</h2>'+table('logs','配置 种子 选择轮 验证宏F1 秒')
html+='<h2>96 组盲判与预测</h2>灰线为价格边界，后 5 日横轴略放宽。连线跨过无报价区间，网络使用掩码。audit.csv 方向 0 涨、1 横、2 跌，Rel 0–4 依次为区间、回调、反弹、延续、整理，X 为反转候选，breakout 的正负代表向上或向下。'+''.join(pic('page'+str(i)) for i in range(12))
(R/'review.html').write_text(html,encoding='utf8')

