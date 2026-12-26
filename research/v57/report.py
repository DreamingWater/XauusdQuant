from pathlib import Path
import pandas as pd,numpy as np,zipfile
from PIL import Image
R=Path(__file__).resolve().parent
m=pd.read_csv(R/'metrics.csv').merge(pd.read_csv(R/'random.csv'))
assert len(m)==8 and m.notna().all().all()
y=pd.read_csv(R/'year.csv')
t=np.load(R/'truth.npz')
b=np.load(R/'S.npz')['pred'];c=np.bincount(t['y']*4+b,minlength=16).reshape(4,4)
scratch=(2*c.diagonal()/(c.sum(0)+c.sum(1)))[:3].mean()
f=R/'研究报告.md'
out=['''# 黄金行情识别 V5.7 ｜八种窗口 GPU 实验
## 读数边界
比较的是最近一小时已形成的路径，分数表示模仿规则的能力。没有人工盲标，没有未来收益或实盘结论。直接执行标签公式可得到满分。所有开发年份曾被反复研究，末三年仅作时间外开发评估。没有加载2026行情。按 UTC 分年，图中为北京时间。
## 数据和程序
读 bars_checked/train_2016_2025 的 M5、M15。以收盘可用时刻为准，15分钟序列向后找最近已完成的K线，滞后0、5或10分钟。按最长窗口取共同连续样本，排除非完整、非交易窗、开收盘有歧义的K线。较长窗口筛选会排除开盘附近样本。输入为买卖报价对应OHLC取平均，最高最低是近似值。每根用相对开盘的实体、上影方向高差、下影方向低差、开盘相对前收差四维，基点截断±100，再按可见实体均方根缩放。第一根的跳空特征也引用前一根收盘。相邻时点高度重叠，不视作独立事件。
2016–21 共260796时点训练，2022年46032时点按三类宏F1选检查点，2023–25共135544时点评估。最近12根M5从第一根开盘到逐根收盘构成13点。净位移除以12步变化的平方和平方根为z，净位移绝对值除以路径极差为r。|z|≥1.15且r≥0.65按方向标涨跌，|z|≤0.65且r≤0.45标震荡，其余未定。未定也是训练类，错分会影响前三类F1。
## 模型
RTX 4060 Laptop，2层编码器、4头、32维、前馈64、可学习位置、dropout 0.08。M5和M15按固定区段拼接做联合注意力，各段均值池化，H另取最近12根均值。窗口内双向可见，只判窗口终点。两轮随机遮挡25% M5重建，双周期重建时遮住全部M15防止聚合泄漏，故M15内容融合主要在分类微调中学习。再七轮加权交叉熵，AdamW 0.002，批512，每轮轮换抽三分之一时点，随机种子57。未做多种子检验。
## 窗口比较
F1、覆盖和切换用百分数。覆盖指给出涨跌震荡之一。切换指连续5分钟四种输出发生改变。NMI为自监督簇与四类标签的归一化互信息，不等于准确率。
|组|M5/M15 根|验证|宏F1|涨|跌|震荡|未定|覆盖|切换|预训练NMI|随机编码NMI|
|---|---|---|---|---|---|---|---|---|---|---|---|''']
for (_,r),win in zip(m.iterrows(),['12/0','24/0','30/0','48/0','72/0','24/16','48/32','48+局部12/32']):
 out.append('|'+r.model+'|'+win+'|'+'|'.join('%.2f'%(100*r[k]) for k in 'val macro3 up down range unknown coverage switch'.split())+'|%.4f|%.4f|'%(r.NMI,r.randomNMI))
out+=['## 年度宏F1','|窗口|2023|2024|2025|','|---|---|---|---|']
for n,z in y.groupby('model'):out.append('|'+n+'|'+'|'.join('%.2f'%(100*v) for v in z.macro3)+'|')
out+=['## 对照与判断',f'按2022年选出 {m.loc[m.val.idxmax(),"model"]}，末三年最高为 {m.loc[m.macro3.idxmax(),"model"]}。A相同架构跳过重建、同样七轮微调为 {scratch:.2%}。原始12根归一化实体及高低差直接聚类NMI为0.0149。随机权重的A也有明显分组能力，不能把聚类的全部效果归给自监督学习。对于固定一小时规则优先直接计算。判断回调与反转是否需要更久背景，要让人遮住未来独立标记后再测试。','## 读图','自监督微调前取训练每12个时点拟合标准化和8簇KMeans，固定种子57，10次初始化。末三年每3个时点取一段，共45182段。每行两段靠近中心、三段固定种子随机抽取。不同图的簇号无对应关系。统一展示末一小时，图中绿涨红跌。A的C3明显偏上涨，C5偏下降，C4偏震荡。C7混有下降、震荡与未定，不能直接命名为交易信号。']
for n in m.model:
 p=R/(n+'_clusters.png');Image.open(p).verify()
 out.append(f'![{n}]({p.name})')
out+=['## 复算','顺序运行 train.py、control.py、scratch.py、plot.py、report.py。前三项使用GPU环境，后两项使用项目环境。predictions.csv.gz中0涨、1跌、2震荡、3未定。pre权重为重建结束，单字母权重为验证最佳分类模型。']
f.write_text('\n\n'.join([])+'\n'.join(out),encoding='utf-8-sig')
with zipfile.ZipFile(R/'V57.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in R.iterdir():
  if p.suffix in ['.csv','.md','.py','.png','.gz','.pt']:z.write(p,p.name)
with zipfile.ZipFile(R/'V57.zip') as z:assert z.testzip() is None
print(scratch)
