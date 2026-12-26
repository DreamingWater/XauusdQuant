# 本地数据约定

基础测试无需行情。要运行 `python -m xau_quant audit`，请按 [Catalog](xau_quant/data.py) 的校验规则准备以下本地文件。该命令只核查准备好的数据，不下载行情。

| 相对路径 | 内容 |
|---|---|
| `R1_QA/train_2016_2025.csv` | 120 行，按月份升序，包含 file、sha256、rows、first_utc、last_utc。file 指向本地月文件 |
| `ticks/development/YYYY-MM.parquet` | timestamp 为 UTC 毫秒时间戳。bid、ask 以千分之一美元存储，source 为 0 至 4 的来源编号 |
| `bars_checked/summary.csv` | split、minutes、sha256、rows、ticks。开发分区名称 train_2016_2025 |
| `bars_checked/train_2016_2025/M1.parquet` 等 | 同时需要 M1、M5、M15。timestamp 是 UTC 开始时间索引，available_utc 是收盘可用时间，ticks 是报价数 |

行情特征还会读取 bid_open、bid_high、bid_low、bid_close 及对应的 ask 字段，以及 full_minutes、ambiguous_open、ambiguous_close 等质量标识。[合成样本](xau_tests/test_framework.py) 展示了基础表结构。读取 Tick 后，框架把报价换算为美元。

中文标注工具可单独使用 M5 文件。标注数据库和 CSV 导出文件均保留在本地。历史实验可能还要求原始来源清单、外部行情或特定的中间文件，不能仅凭基础行情重现全部历史结果。
