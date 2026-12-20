# 私有研究数据

此目录默认不入库。当前本地research_v2_20261220/包含：source_probes与inventory名单/回执、qfq年度前复权分区、provider-pilot-full在线样本、provider-supplement补数，以及固定版本开发回放结果。原行情和证据保留不动。

原始OHLC、复权因子/价格、历史集合及代码映射、状态/终止事件分开保存；下载清单不能替代历史集合。公开摘要和真实小样例在results/research_v2/。完整行情、模型、股票级持仓、凭据和受限数据不提交，见[数据说明](../docs/DATA.md)与[运行命令](../docs/REPRODUCIBILITY.md)。

当前固定版本为research_v3_20261220/qfq_verified/；securities_verified.csv和no_trade_episodes.csv位于其父目录，研究封板信息research_seal.json与年度分区、状态及证据摘要一起核对。包含1个特殊估值假设，封板不表示所有源报价已独立验证真值。新增数据只能创建下一版本，不覆盖v2/v3价格及旧模型结果。
