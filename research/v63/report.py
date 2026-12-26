from evaluate import *
from base64 import b64encode
def pic(n):return '<img src="data:image/png;base64,'+b64encode((R/(n+'.png')).read_bytes()).decode()+'">'
def table(m,n):
 m=m.copy();m.columns=n.split();return m.to_html(index=False,float_format=lambda v:'%.3f'%v,na_rep='—')
def load(n):return pd.read_csv(R/(n+'.csv'))
def change(k):
 u=pred[k+'S'][q]==y;v=pred[k+'F'][q]==y
 return [k,*((v.astype(int)-u).sum(0)),np.sum(~u&v),np.sum(u&~v),np.sum((~u&v).sum(1)>(u&~v).sum(1)),np.sum((~u&v).sum(1)<(u&~v).sum(1))]
html="""<!doctype html><meta charset=utf-8><title>V6.3 黄金多周期识别</title>
<style>body{max-width:1100px;margin:auto;padding:4%;font:17px/1.8 Microsoft YaHei,sans-serif;color:#193752}img{width:100%;margin:20px 0}h2{color:#19539e;margin-top:2em}article{background:#eff5fb;padding:18px 24px}table{border-collapse:collapse;text-align:center;width:100%;font-size:15px}th{text-align:center;background:#193752;color:white}th,td{padding:6px;border:1px solid #dce6ef}tr:nth-child(even){background:#f0f6fa}@media print{img,tr{break-inside:avoid}}</style>
XAUUSD　/　V6.3　/　2016–2025　/　RTX 4060 Laptop
<h1>增加编码层和跨周期融合，能更准确识别当前行情吗？</h1><article>"""+(R/'notes.txt').read_text(encoding='utf-8-sig')+'</article>'+pic('compare')
html+="""
<h2>一　数据修复与边界</h2>
沿用 2016–2025 M5，保留完整分钟、参考时段内、开收盘无歧义的报价。按 UTC 自然小时独立聚合 12 根有效 M5，买卖两侧对应 OHLC 先取均值，属于中间价代理。重新计算并逐根核对 57,935 根 H1。比原库多 2,356 根，纽约 18 时开盘首小时占 2,299 根，2025 年恢复 237 根首小时。缺失的原始报价未补造。
<p>按纽约 18 时到次日 17 时排列 23 个时槽。2,580 个有数据的交易日中 1,821 日含全部时槽。缺小时在数据中为 NaN，转网络张量后置零并屏蔽，日内均值只取有效位置。整日无报价不计入序列。最后一天至少 20 根有效 H1 且有收盘小时，20 个交易日首尾间隔不超过 34 个自然日。只评估日末，尚未验证盘中未完成日。首个交易日可以取之前年度的已知历史。</p>
2016–2023 年 1,600 个训练时点，2024 年 241 个验证时点，2025 年 247 个开发评估时点。2026 行情未读取。旧版 48 个时点全部排除后，将剩余日期依时间分成 48 组，每组随机抽一例。调乱再加入 12 个重复。按 1、5、10、20 日看小时收盘路径，先记录涨、横、跌再训练。第一次判读计分。重复一致数为 12、12、11、11。盲图隐藏日期和预测，同一 AI 判读者可同时看见四个周期，重复图可能被记住。各周期分别有 10、7、2、2 个下跌例，窗口重叠，192 个判断不能视为 192 次独立试验。
<h2>二　标签与架构</h2>
对每个窗口，以最高最低极差为尺度。新分数为 35% 首尾位移加 65% 后四分之一和前四分之一的平均收盘差，再除以极差。超过 +0.32 标涨，低于 −0.32 标跌，中间标横。旧规则只用首尾位移与 ±0.45。这是预设的描述性弱标签。辅助头按绝对净位移与相邻有效小时收盘绝对变动和的比值，分为高低效率两档，按训练中位数切分，跨缺口的差值跳过。方向与效率可组合区分震荡上行和较顺畅的上行，细类没有人工真值。当前价格位置和反转未单独训练。
<p>H1 的 OHLC 相对当日首个有效开盘取对数，乘 1000 后做 asinh 压缩。日内两层编码器配位置向量，池化后拼入日高、低、收相对开盘的特征。0 号对照跳过日内编码，用投影均值加同样的日特征，外层 2 层。其余编号为外层深度，64 维、4 头、前馈 128、预归一化。不同日之间的跳空及绝对价位未显式输入，箱体边界仍须单独计算。</p>
<p>四个截取窗口共享外层编码器。S 头只读本窗口，F 头将四个向量拼接后由两层感知机输出各周期方向。两头共同训练，共享表示，检验的是推理时融合的增量。按验证年两头四周期平均宏 F1 选择每次检查点，按三种子验证均分选图集展示配置。AdamW、余弦学习率 0.0008 至 0.00008、批量 128、16 轮、梯度裁剪 1，两个方向损失等权，辅助损失权重 0.15。种子 58、59、60。训练预算按轮数对齐。</p>
<h2>三　视觉盲标与规则复现</h2>四列为命中数，各满分 48。视觉宏 F1 是各周期三分类宏 F1 再等权平均。规则 F1 用全年 247 个时点，不能替代视觉评估。两条规则均作用于修复后数据。"""
html+=table(df,'模型 验证 1日 5日 10日 20日 视觉准确率 视觉宏F1 规则F1')
html+='<h3>融合相对单周期的变化</h3>周期列为净增命中。末两列按每个时点四个判断加总后统计。'+table(pd.DataFrame([change(str(k)) for k in (0,2,4,6)]),'配置 1日 5日 10日 20日 纠正 改错 改善时点 退步时点')
html+='<h2>四　历轮比较</h2>V6.0 局部 M5 视觉方向最高 164/189。V6.1 的短周期最佳 64/72，约两周模型 56/72。任务及抽样不同，不能按百分比直接排名。下表使用 V6.2 原有 48 个时点及旧视觉判读，保留旧图的缺陷，作为迁移复核。'+table(load('history'),'模型 1日 10日 20日')
html+='<p>V6.2 原版同批分别为 41、37、35 段。新数据、标签、样本筛选、架构一起变化，跨版差异不可归因于某一项。旧版没有 5 日输出。</p><h3>训练明细</h3>'+table(load('train'),'配置 种子 参数 秒 选择轮 验证 S准确率 F准确率')
html+='<h3>辅助效率头与规则一致率</h3>'+table(load('smooth'),'配置 1日 5日 10日 20日')
html+='<h2>五　全部视觉样本</h2>依第一张盲图编号排列。audit.csv 的标签 0、1、2 依次为涨、横、跌。'+''.join(pic('gallery'+str(i0)) for i0 in range(6))
(R/'review.html').write_text(html,encoding='utf8')
html=html.replace('<h2>五','<h3>合成镜像压力测试</h3>在对数空间翻转涨跌并交换高低价。前四列为全年 247 段中方向对换或横盘保持的比例。末两列为 139 个规则上涨月窗中判涨数和镜像后判跌数。6S 为 116 和 114，表明能响应明显下行，无法证明真实下跌识别可靠。'+table(load('mirror'),'配置 1日 5日 10日 20日 原涨 镜像跌')+'<h2>五')
(R/'review.html').write_text(html,encoding='utf8')
