# 数据处理与来源

当前数据合同是“历史点时集合＋原始OHLC＋支持前复权＋状态”，不要求逐户股息现金流或成交可行性。研究设置见[config/research.json](../config/research.json)。

## 四层流程

1. **历史集合与下载清单分开。** 保留历史股票池、退市记录、稳定security_id及当日instrument_id。官方及供应商当前名单只用于发现待下载证券，不回填过去集合。旧代码终止不等于公司经济退市。
2. **逐股下载。** 沪深BaoStock原价flag=3、前复权flag=2；北交所东方财富公开日线fqt=0/1。保存原始响应、接收时间、区间、摘要及失败回执；北交所成交量从手换算成股。无券商凭据也可采集，不声称使用了券商直供。
3. **价格层。** 已有1,642万行缓存按每条连续链的最终因子归一化，输出qfq_factor和qfq_OHLC；新下载直接保留供应商复权OHLC，close比值仅为诊断因子。不同来源、锚点及断段不直接拼接。保留原价、连续段及复权方法，不从开盘跳空推断分红。
4. **状态与检查。** normal/suspended/unknown用供应商状态或已发生的正成交量报价标注；缺K线不判停牌。终止事件单独记录，按当日代码而非旧稳定代码连接。状态不阻止研究成交，缺价沿用估值须审计，退市按最后有效估值退出是显式研究假设。

末端锚点是事后展示尺度；同一连续段的收益和比率特征不随股票固定缩放改变。绝对复权价格不能冒充当时盘前报价。本轮新旧账户使用相同冻结评分和历史风险输入，未重新训练。

## 当前覆盖与未覆盖

| 项目 | 范围 |
| --- | --- |
| 下载清单 | 5,932个代码，当前在市沪2,318/深2,905/北360，含终止及历史代码 |
| 固定研究价格 | 2006-01-04—2026-11-25，16,424,251行，5,884稳定ID/5,885连续段 |
| 日状态 | 正常15,881,717；停牌542,533；未知1 |
| 新补数 | 9个原未覆盖代码配对成功，单独缓存；原清单另外35个代码在2006年前已终止 |
| 在线最新日期 | 样本可到2026-12-18，全市场尾部尚未统一刷新 |
| 官方核验缺口 | 深交所当前列表仅118/146页，供应商补名单；退市官方分页网络失败，保留供应商和原历史证据，不宣称全历史官方全量逐条核验 |

[全量价格摘要](../results/research_v2/prices_manifest.json) · [名单覆盖](../results/research_v2/universe_summary.json) · [数据审计和真实样例](../results/research_v2/data_audit.json)。样例包括供应商返回了旧北交所代码的场外历史，已排除该错误市场映射，未补造上市日期。

## 字段与单位

| 字段 | 含义 |
| --- | --- |
| security_id / instrument_id | 稳定证券身份 / 当天实际交易代码 |
| trade_date / available_date | 业务日期 / 研究使用门槛，不代表完整历史接收时刻证据 |
| open/high/low/close | 原价，元/股；保留原始报价 |
| volume / amount | 股 / 人民币元 |
| qfq_open/high/low/close | 前复权研究价格，元/股；与因子、方法、连续段共同使用 |
| qfq_factor | 缓存累计尺度的末端归一化；在线层为供应商复权close/raw close隐含比例，受报价舍入影响 |
| trading_state | normal / suspended / unknown；终止日期另记生命周期 |
| adjustment_segment / adjustment_method | 价格可比较的连续段 / 派生方法 |
| reference_proxy_return | 已核对参考价的连续收益代理，小数；不等同逐户股息到账财富收益 |

[当前真实投影](../results/research_v2/qfq_example.csv)；[原数据字典](data/schema.json)和[原权益样例](data/examples.json)保留作既有输入溯源，不表示新研究必须重建权益账本。

## 指数来源

历史篮子来自官网工作簿、DoltHub及固定GitHub聚源归档；官方000852价格指数与H00852全收益指数用于对照。参考日、生效日、披露日分开，事后篮子复现不等于能在当时盘前收到权重。GitHub固定提交0f82423c61ffa37057fc1e8dcc8888d2b0ed0cdb含137期快照，主要用于核对与补早期7期，不能把所有月份称为官网直接下载。

供应商日线为公开采集渠道，不是交易所全库直供。[BaoStock复权说明](https://www.baostock.com/mainContent?file=localdatafactorInfo.md) · [上交所股票](https://www.sse.com.cn/assortment/stock/home/) · [北交所](https://www.bse.cn/)；实际API及请求参数在ingestion.py和inventory.py。完整原行情、修正证据、逐股篮子和模型留在本地，不向GitHub上传受限全库数据或凭据。
