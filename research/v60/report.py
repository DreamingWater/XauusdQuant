from metrics import *
from base64 import b64encode
def pic(n):return '<img src="data:image/png;base64,'+b64encode((R/(n+'.png')).read_bytes()).decode()+'">'
def load(n):return pd.read_csv(R/(n+'.csv'))
def table(df,heads):
 d=df.copy();d.columns=heads.split();return '<div>'+d.to_html(index=False,float_format=lambda v:'%.4f'%v)+'</div>'
df=load('scores');avg=df[df.seed=='avg'];single=df[df.seed!='avg'];pair=load('pairs')
summary=(R/'findings.txt').read_text(encoding='utf-8-sig')
h=f"""<!DOCTYPE html><meta charset="utf-8"><title>黄金形态识别 V6.0</title>
<style>body{{max-width:1100px;margin:auto;padding:4%;font:17px/1.8 'Microsoft YaHei',sans-serif;color:#152e46}}h1,h2{{line-height:1.4}}h2{{color:#1659a1;margin-top:2em}}div{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:15px;white-space:nowrap}}td,th{{padding:5px 9px;text-align:right;border:1px solid #dae4ee}}th{{background:#163455;color:white}}tr:nth-child(even),article{{background:#eff5fb}}article{{padding:18px 27px}}img{{width:100%;margin-top:20px}}a{{color:#0869ad}}@media print{{table{{font-size:10px}}td,th{{padding:3px}}img,tr{{break-inside:avoid}}}}</style>
XAUUSD　 /　 V6.0　 /　 M5 × 12　 /　 RTX 4060 Laptop GPU
<h1>模型能读懂黄金的路径、力度和节奏吗？</h1>
<article>{summary}</article>
{pic('scores')}
<h2>一　固定研究对象与证据边界</h2>
每个 UTC 整点回看 12 根已结束的 M5，另取前一根收盘计算缺口。按买卖 OHLC 对应字段均值近似中间价。仅保留完整分钟、23 小时交易窗口内、开收盘无歧义、13 根连续且同年的窗口。相邻整点不重复使用主体 K 线，仍存在时序相关。训练 2016–2023 年 44,313 段，2024 年 5,637 段验证，2025 年 5,629 段开发评估。历史项目多次查看过 2025 年，不能将其视为全新盲测。2026 年行情封存。本轮聚焦 M5 局部窗口，未联合 M15 或引入事件。
<p>从第一根开盘起，依次取 12 个收盘。令 d 为这 12 次价格增量。三个分类任务分别按以下规则定义。</p>
<ul><li>路径效率 |Σd| / Σ|d| 按 0.13、0.36 分折返、混合、单向。低效率包括往返震荡和 V 形反转，高效率也可能来自一次跳动。此项不区分涨跌。</li>
<li>绝对力度 √Σd² / 起点 × 10000，按训练期三分位 9.6353 和 15.6044 基点分弱、中、强。使用平方和开根，未除以根数。</li>
<li>运动时点 Σ(i × |dᵢ|) / Σ|d|，i 从 1 到 12。按 5.9、7.1 分前段、居中、后段。双峰和均匀运动可能有相同重心，节奏另用换向次数检验。</li></ul>
规则直接计算三项均可达到 1.000。模型高分说明能近似这些描述量。扩展输入显式提供路径和尺度，任务难度随之降低。这里没有预测未来，也没有模拟成交或扣费。
<h2>二　四种路线与两项控制</h2>
<ul><li>A 复建 V5.9 局部编码器，2 层、32 维、4 头、前馈 64、后归一化、均值池化。实体、高开差、低开差和开盘缺口按开盘转基点并限幅 ±100，再除以实体均方根，下限 0.25。位置表按 12 根裁定长度，三任务输出替换原方向头，重新训练。</li>
<li>Aplus 与 A 骨干相同，增加标准化累计路径、增量、二阶差分、保留幅度的增量和累计路径、对数高低幅、对数尺度和时间位置。B、C、C4、D 均使用这 12 通道及 64 维注意力池化。</li>
<li>B 四个残差 1D 卷积层，核宽 3，膨胀率 1、2、4、1，无降采样。C 用前两个卷积层，再接 2 层预归一化 Transformer，每层 4 头、前馈 192。C4 仅增加至 4 层。所有 Transformer 使用 GELU、可学习位置、0.1 dropout。B 到 C 同时改变卷积层数，不能单独归因于注意力。</li>
<li>D 采用 C 骨干。参照 <a href="https://github.com/sehunfromdaegu/ECG_JEPA">ECG-JEPA</a> 遮挡连续 4 根，在隐空间拟合完整输入教师，EMA 0.99，预测头 64→128→64。先用 AdamW 0.0007 训练 12 轮，再全量微调。遮挡发生于特征生成之后，窗口尺度和后续路径可能透露被遮挡信息。属于金融改版，未使用医学权重。卷积与编码器组合参考 <a href="https://github.com/mazder1/ECG">ECG</a>，冻结表征评估参考 <a href="https://github.com/bowang-lab/ecg-fm">ECG-FM</a> 的迁移思路。</li></ul>
每组 58、59、60 三个种子，批量 512，监督训练 14 轮，每轮 87 步，AdamW 学习率 0.001 余弦降至 0.0001，梯度裁剪 1。三头交叉熵等权，按验证三项宏 F1 均值选择检查点。主表先平均三个种子的概率再分类。D 额外消耗预训练计算。
<h2>三　2025 年识别结果</h2>
{table(avg.drop(columns='seed').iloc[:,:8],'模型 参数 路径F1 力度F1 时点F1 平均F1 方向F1 方向准确率')}
<p>方向列为独立任务。冻结各编码器，通过标准化逻辑回归读取旧版视觉涨、横、跌标签。2021–2023 年 572 段拟合，2024 年 188 段选正则 C，2025 年 189 段评估。沿用 Lmix，排除 51 个模糊标签，属于视觉弱标注。相同样本 V5.7、V5.8、V5.9 分别命中 129、141、165 段。专门训练的方向头和冻结读出训练方式不同。</p>
{pic('real')}{pic('direction')}
<h2>四　模型是否只看首尾</h2>
{table(pair.iloc[:,[0,2,4,6,8,10]],'模型 加大折返 力度翻倍 力度减半 大步提前 大步推后')}
<p>仅统计相应真值改变的配对，分母依次为 {', '.join(str(int(n)) for n in pair.iloc[0,1::2])}。得分要求原图和变换图都判对目标项。折返试验将偏离平均步幅的增量放大两倍。提前和推后按绝对增量排序。三者都固定首尾并重建影线。翻倍和减半围绕首开等比例变换，保留相对形状，改变净位移。合成图用于诊断，不代表真实出现概率。</p>
{pic('paired')}
<h2>五　未直接监督的能力</h2>
{table(load('transfer'),'模型 逆向回撤R² 峰值冲击R² 换向次数R²')}
<p>冻结骨干，从训练期每四段抽一段拟合岭回归，验证年每项从 1、100、1000 选惩罚强度。2025 年三种子预测均值计算 R²。end 仅用有符号净变化及其绝对值。按净方向统一朝向后，以最大逆向回撤除以全程收盘路径极差。冲击为最大绝对一步的基点数。相邻增量异号计一次换向。R² 为 0 相当于用评估均值，负值更差。线性读出较弱不排除非线性信息。</p>
<h2>六　稳定性与投入</h2>
按 2025 年起始时刻切成连续 7 天块，配对有放回抽取 2,000 次，重算平均宏 F1 差的 95% 分位区间。只反映该年内块间波动，未做多重比较校正。
{table(load('ci'),'前者减后者 下界 上界')}
<h3>季度拆分</h3>{table(load('quarter'),'模型 季度 样本 路径 力度 时点')}
<h3>单次训练明细</h3>{table(single.iloc[:,[0,1,3,4,5,6,8,9,10,11]],'模型 种子 路径 力度 时点 均值 方向准确率 最佳轮 验证均值 秒')}
<p>秒数包含模型初始化、D 的预训练、监督训练与推理，不含准备数据及外部探针。每个 npz 中 log 最后一批损失仅作诊断。pred.csv 三列后缀 0、1、2 分别为路径、力度、时点，类别编号均按上文顺序从 0 开始。visual.csv 为方向，0 涨、1 横、2 跌。复查顺序为 train.py、stress.py、transfer.py、metrics.py、extra.py、plots.py、report.py。前 3 步需要 CUDA。保留原工程的 guard.py 和视觉标签依赖。</p>"""
(R/'report.html').write_text(h,encoding='utf-8')


