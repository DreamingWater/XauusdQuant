# XAUUSD Research

黄金（XAUUSD）量化研究与离线回测框架，涵盖 Tick 行情审计、多周期 K 线、因子挖掘、行情识别、交易成本和仓位风险分析。

项目已归档。代码用于复查研究方法，不提供实盘下单、账户凭据、预训练权重或收益承诺。

## 快速开始

使用 Python 3.11 或更高版本。在仓库根目录执行以下命令。基础检查使用合成行情，无需下载历史数据。

```bash
python -m venv .venv
```

Windows PowerShell 执行 `.\.venv\Scripts\Activate.ps1`。macOS 或 Linux 执行 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements.txt
python -m xau_quant models
python -m pytest -q
```

`models` 列出已注册的估计器。默认测试检查 Tick 与 K 线回放、时间边界、数据可见性和交易成本，跳过模型拟合、插件及依赖私有行情的测试。扩展依赖见 [requirements-research.txt](requirements-research.txt)，无需为基础检查安装 GPU 环境。

## 代码导航

| 目录 | 用途 |
|---|---|
| [xau_quant](xau_quant/) | 核心 Python 包。包含数据目录、因子、模型接口和离线研究流程，以及早期 R1–R8 实验模块 |
| [xau_tests](xau_tests/) | 合成测试及各轮专项测试 |
| [gold_label](gold_label/使用说明.md) | 中文历史回放与标注工具，支持 M5、M15、日线和月线 |
| [research](research/README.md) | 多周期 Transformer、支撑阻力、价格路径和账户研究的源码快照 |

核心入口可从 [报价回放](xau_quant/execution.py)、[因子计算](xau_quant/factors.py)、[模型注册](xau_quant/models.py) 和 [滚动验证](xau_quant/research.py) 阅读。历史实验没有接入默认命令。

## 数据与验证

开发区间为 2016–2025 年。2026 年独立留出，公开版基础审计只遍历开发区。数据文件、个人标注、账户资料和本地运行产物不随仓库分发。使用自备数据前请阅读 [数据格式](DATA.md)。

时间戳使用 UTC。特征按行情可用时间对齐。模拟成交使用买卖双边报价并考虑成本。不同实验的持仓时长、计费及仓位假设可能不同。

## 研究结论

最后完整核验的阶段为 V7.8F。高波动、低相对成本做空样本经过两小时去重后保留 297 个事件。每次按 1 盎司计算，60 分钟到期净胜率为 42.42%，合计净收益约 40.78 美元。剔除最大盈利一笔后合计约为 −19.28 美元。这组结果显示重复信号和极端行情会明显影响评估，尚未验证稳定盈利能力。

V7.8G 仅保留中止时的源码，不列作完成的研究。历史行情经过多轮探索，不能作为独立样本外证据。

## 参考项目

- [MT5 AI XAUUSD Trader](https://github.com/triqbit/mt5-ai-xauusd-trader) — 回测接口与成本压力测试思路
- [AlphaMaster](https://github.com/rosemarycox5334-debug/AlphaMaster) — 公式因子与候选去重思路
- [Detect support and resistance levels](https://github.com/rosemarycox5334-debug/Detect_support_and_resistance_levels) — 部分历史实验使用的支撑阻力检测器

第三方仓库源码和数据未随本仓库打包。各依赖遵循其自身许可。
