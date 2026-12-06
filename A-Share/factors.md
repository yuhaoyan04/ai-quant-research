# 因子设计参考

> 以下为研究候选方向，不等于全部已进入模型。当前活动池为61列，具体以`config/final_factor_columns_v32.yaml`及[项目报告](PROJECT.md)为准；当前报告集中在PROJECT.md维护。

01
质量 Quality

盈利能力、经营效率、财务健康


02
成长 Growth

营收、利润、现金流增长及持续性


03
价值 Value

估值水平、资产定价与现金流收益率


04
规模 Size

市值、流通市值及规模效应


05
动量 Momentum

价格趋势、收益持续性、相对强度


06
反转 Reversal

短期反转、中期反转、过度反应


07
波动率与风险 Risk

历史波动、下行风险、尾部风险


08
流动性与交易 Liquidity

换手率、冲击成本、交易活跃度


09
资金流与市场情绪 Flow & Sentiment

主力资金、成交结构、投资者行为


10
预期与分析师 Expectations

盈利预测、预期修正、分歧程度


11
公司行为与事件 Corporate Events

回购、增减持、分红、股权质押


12
创新与另类数据 Alternative & Novel

复合因子、市场微观结构、行业关联、信息效率

1. 质量因子（Quality）
衡量一家公司的盈利能力、经营效率、财务健康程度，以及盈利是否真实可靠。

这是我认为值得重点建设的一个板块。
子类别	候选因子	计算思路
盈利能力	ROE	净利润 / 平均净资产
	ROA	净利润 / 平均总资产
	ROIC	NOPAT / 平均投入资本
	毛利率	毛利润 / 营业收入
	营业利润率	营业利润 / 营业收入
	净利率	净利润 / 营业收入
盈利稳定性	ROE稳定性	ROE滚动标准差的负值
	毛利率稳定性	毛利率滚动标准差的负值
	盈利波动	净利润滚动波动率的负值
运营效率	总资产周转率	营业收入 / 平均总资产
	应收账款周转率	营业收入 / 平均应收账款
	存货周转率	营业成本 / 平均存货
	固定资产周转率	营业收入 / 平均固定资产
财务健康	资产负债率	总负债 / 总资产（反向）
	流动比率	流动资产 / 流动负债
	利息保障倍数	EBIT / 利息费用
	Altman Z-score	综合财务困境指标
盈利质量	CFO/净利润	经营现金流 / 净利润
	应计利润率	(净利润-CFO) / 平均总资产
	自由现金流率	FCF / 总资产
	盈利现金含量	经营现金流 / 营业利润

值得额外关注的创新方向：
- ROIC趋势：不仅看ROIC高低，还看最近几个季度是否持续改善。
- 盈利质量背离：利润增长很快，但经营现金流没有同步增长。
- 资本配置效率：新增投入资本带来的新增营业利润。
- 盈利韧性：经济或行业下行阶段，公司利润的抗跌程度。
- 利润可持续性：经常性经营利润占总利润的比例。
例如：
\[
ROIC\ Improvement=ROIC_t-ROIC_{t-4}
\]

相比单纯使用ROIC水平，变化率可能捕捉到公司经营质量正在发生的改善。
2. 成长因子（Growth）
衡量公司未来盈利扩张的潜力。
子类别	候选因子	计算思路
营收增长	Revenue Growth YoY	营收同比增长率
	Revenue Growth QoQ	营收环比增长率
利润增长	Net Profit Growth	净利润同比增长率
	Operating Profit Growth	营业利润同比增长率
	EPS Growth	每股收益增长率
现金流增长	CFO Growth	经营现金流同比增长
	FCF Growth	自由现金流同比增长
增长质量	Margin Expansion	利润率改善幅度
	ROE Growth	ROE变化
	Asset Growth	总资产增长率
	Equity Growth	净资产增长率
增长持续性	Revenue Growth Stability	营收增长稳定性
	Earnings Growth Stability	盈利增长稳定性

这里需要特别注意：

高增长不一定是好事。

例如，一家公司通过大量举债扩张资产，营收增长很快，但ROIC持续下降，这可能意味着增长正在破坏股东价值。

因此建议同时保留：
- 增长水平（Growth Level）
- 增长速度变化（Growth Acceleration）
- 增长质量（Growth Quality）
- 增长持续性（Growth Persistence）
3. 价值因子（Value）
衡量股票相对于企业盈利、现金流、净资产和资产价值是否便宜。
子类别	候选因子	计算思路
盈利估值	EP	净利润 / 总市值
	EBIT/EV	EBIT / 企业价值
	EBITDA/EV	EBITDA / 企业价值
	CFO/Market Cap	经营现金流 / 市值
	FCF/Market Cap	自由现金流 / 市值
资产估值	BP	净资产 / 总市值
	NCFP	净现金流 / 市值
	Sales/Market Cap	营收 / 市值
股息价值	Dividend Yield	股息 / 市值
	Dividend Payout	分红 / 净利润
综合估值	EP-BP	盈利收益率与账面市值比组合
	Value Composite	多个估值指标综合评分

创新候选：
- Earnings Yield Stability：盈利收益率的历史稳定性。
- FCF Yield Growth：自由现金流收益率的改善程度。
- Relative Valuation：相对于同行业的估值折价。
- Quality-adjusted Value：在控制ROIC、盈利质量后衡量估值。
- Valuation Spread：当前估值与自身历史估值分位数的差异。
我尤其建议保留 Quality-adjusted Value。

因为低估值股票可能是便宜，也可能是经营质量恶化导致的价值陷阱。
4. 规模因子（Size）
因子	计算思路
Total Market Cap	总市值
Float Market Cap	流通市值
Free-float Market Cap	自由流通市值
Log Market Cap	市值对数
Market Cap Change	市值变化率
Relative Size	相对行业市值排名
Size Nonlinearity	市值的非线性项，如平方项

规模效应是经典股票横截面研究的重要现象。

需要注意：规模因子经常与流动性、波动率、市场关注度等存在关联。不能直接将小市值等同于高预期收益。
三、市场交易行为因子
这部分主要通过股票历史价格、成交量、成交额和交易结构，提取市场对股票的定价行为。
5. 动量因子（Momentum）
动量的核心思想是：过去表现较好的股票，在未来一段时间可能继续表现较好。
子类别	候选因子	计算思路
经典动量	MOM20	过去20日收益率
	MOM60	过去60日收益率
	MOM120	过去120日收益率
	MOM240	过去240日收益率
跳过近期	MOM12-1	过去12个月收益，跳过最近1个月
	MOM6-1	过去6个月收益，跳过最近1个月
相对动量	Relative MOM	个股收益 - 市场指数收益
	Industry Relative MOM	个股收益 - 行业收益
动量变化	Momentum Acceleration	短期动量 - 长期动量
	Momentum Consistency	正收益窗口占比
趋势质量	Trend R²	价格对时间趋势回归的拟合优度
	Trend Slope	对数价格时间序列的回归斜率
	Up-day Ratio	上涨交易日占比

值得重点尝试的创新因子：
1. 动量一致性：过去60日中，收益为正的周数占比。
2. 动量加速度：短期趋势是否比长期趋势更强。
3. 动量稳定性：上涨是否由少数几个交易日贡献。
4. 动量回撤：上涨趋势中的最大回撤。
5. 行业剥离动量：剔除行业整体上涨后，个股自身的趋势强度。
尤其是 Trend R²，值得单独保留。

假设两只股票过去60天上涨幅度都是20%：
- 股票A：每天稳步上涨。
- 股票B：前59天几乎不动，最后一天突然涨20%。
二者的累计收益相同，但趋势结构明显不同。Trend R² 能帮助区分这种情况。
6. 反转因子（Reversal）
与动量相反，反转因子认为部分股票在经历短期异常涨跌后，可能出现价格修正。
子类别	候选因子	计算思路
短期反转	REV1	过去1日收益率取反
	REV5	过去5日收益率取反
	REV10	过去10日收益率取反
	REV20	过去20日收益率取反
中期反转	REV60	过去60日收益率取反
极端反转	Max Return Reversal	过去窗口最大单日涨幅
	Drawdown Rebound	从近期最大回撤中恢复的程度
超额反转	Residual Reversal	剔除市场和行业影响后的反转
	Overnight Reversal	隔夜收益反转
	Intraday Reversal	日内收益反转

这里可以进一步拆分：
- 隔夜反转：前收盘到今开盘的价格变化。
- 日内反转：今开盘到今收盘的价格变化。
- 日间反转：今日收盘与前一日收盘之间的价格变化。
三者可能代表不同的市场行为，不应该简单合并。
7. 波动率与风险因子（Volatility & Risk）
波动率不只是风险指标，也可能反映投资者情绪、信息不确定性和未来收益分布。
子类别	候选因子	计算思路
历史波动率	VOL20	20日收益率标准差
	VOL60	60日收益率标准差
	VOL120	120日收益率标准差
下行风险	Downside Vol	负收益率标准差
	Semi-deviation	相对目标收益的下偏差
	Maximum Drawdown	最大回撤
尾部风险	VaR	收益率分布的分位数
	CVaR	尾部平均损失
	Skewness	收益率偏度
	Kurtosis	收益率峰度
波动率结构	VOL Ratio	短期波动率 / 长期波动率
	Volatility Trend	波动率变化趋势
	Parkinson Vol	基于最高价、最低价估计波动率
	Garman-Klass Vol	利用开高低收估计波动率
Beta	Market Beta	对市场收益的回归系数
	Industry Beta	对行业收益的回归系数
	Residual Volatility	市场和行业回归残差波动率
特殊风险	Overnight Risk	隔夜收益波动
	Gap Risk	跳空幅度及频率
	Limit Hit Frequency	涨跌停发生频率

创新候选：
- Volatility of Volatility：波动率自身的波动程度。
- Volatility Asymmetry：上涨和下跌期间的波动率差异。
- Crash Sensitivity：市场大跌时个股的下跌敏感度。
- Tail Dependence：个股与市场在极端行情下的联动程度。
- Volatility-adjusted Momentum：考虑风险后的动量收益。
需要注意，低波动率效应和高波动率异象并不意味着低波动股票在所有市场环境下都占优。建议同时保留波动水平和波动结构。
8. 流动性与交易活跃度（Liquidity）
这部分既可以用于预测收益，也可以用于控制组合的交易成本。
子类别	候选因子	计算思路
成交规模	ADV20	20日平均成交额
	ADV60	60日平均成交额
	Volume Mean	平均成交量
换手率	Turnover20	20日平均换手率
	Turnover Change	换手率变化
	Turnover Volatility	换手率波动率
价格冲击	Amihud Illiquidity	收益率绝对值 / 成交额
	Roll Spread	基于价格变化协方差估算价差
	High-Low Spread	基于最高最低价估算交易价差
成交结构	Volume Ratio	成交量相对历史均值
	Volume Concentration	成交量集中程度
	Turnover Concentration	换手率集中程度
交易稳定性	Zero Return Ratio	零收益交易日占比
	Non-trading Days	无交易日占比
	Price Limit Frequency	涨跌停频率

创新方向：
- Liquidity Shock：流动性突然恶化的程度。
- Liquidity Recovery：流动性冲击后的恢复速度。
- Volume-price Divergence：价格与成交量趋势背离。
- Turnover Efficiency：单位换手率带来的价格变化。
- Crowded Trading：成交额、换手率同时异常升高的程度。
四、资金、情绪与投资者行为因子
这一部分在A股市场尤其值得重视，因为不同类型投资者的交易行为可能产生可观测的价格效应。
9. 资金流与市场情绪（Flow & Sentiment）
子类别	候选因子	计算思路
资金流入	Net Inflow	净流入金额
	Main Force Flow	主力资金净流入
	Large Order Flow	大单净流入
	Super Large Order Flow	超大单净流入
资金持续性	Flow Momentum	资金流入的滚动累计
	Flow Consistency	资金净流入为正的天数占比
	Flow Acceleration	资金流入变化速度
资金效率	Flow-to-Return	资金流入对应的价格变化
	Flow/Market Cap	净流入 / 市值
交易情绪	Up Volume Ratio	上涨日成交量占比
	Down Volume Ratio	下跌日成交量占比
	Buy-Sell Imbalance	买卖交易不平衡
市场关注	Abnormal Volume	异常成交量
	Price Attention	价格波动与成交活跃度综合指标

特别值得研究的几个因子：
- 资金流入与价格背离：价格下跌但资金持续净流入。
- 大单与小单行为差异：不同成交规模的资金流向是否一致。
- 资金流入持续性：连续流入比单日大额流入是否更有预测价值。
- 资金流入效率：同等资金流入规模下，价格上涨幅度是否异常。
- 情绪拥挤度：交易活跃、价格偏离和资金集中程度的综合指标。
这里有一个重要的数据问题：很多数据供应商提供的所谓主力资金、大单净流入，是根据成交单分类算法估计的，并不等同于真实机构持仓或真实资金所有权。需要单独验证其数据定义和历史一致性。
10. 预期与分析师因子（Expectations）
这一板块在传统行情因子库中容易被忽视，但我认为很有研究价值。
子类别	候选因子	计算思路
盈利预测	Forecast EPS	分析师预测EPS
	Forecast Revenue	分析师预测营收
	Forecast Profit	分析师预测净利润
预期修正	EPS Revision	EPS预测上调幅度
	Revenue Revision	营收预测修正幅度
	Revision Breadth	上调分析师占比
预期分歧	EPS Dispersion	分析师预测标准差
	Forecast Range	最高与最低预测差异
预期趋势	Revision Momentum	预测修正持续性
	Estimate Acceleration	预期改善速度
预测准确性	Forecast Error	历史预测误差
	Analyst Accuracy	分析师历史预测准确率

创新候选：
- Revision Surprise：预测修正幅度相对于历史正常水平的异常程度。
- Consensus Divergence：市场一致预期与实际经营表现的背离。
- Expectation Gap：当前估值隐含的预期与分析师预测之间的差异。
- Analyst Coverage Change：分析师覆盖数量的变化。
- Forecast Stability：预测值随时间变化的稳定程度。
注意：分析师预测数据需要保留预测发布时间、预测对象和预测有效期，不能直接使用事后修订的历史数据。
五、公司事件与另类数据
11. 公司行为与事件因子（Corporate Events）
子类别	候选因子	计算思路
股东回报	Buyback Yield	回购金额 / 市值
	Dividend Growth	分红增长率
	Dividend Stability	分红稳定性
股东行为	Insider Net Buying	高管及股东净增持金额
	Insider Selling	高管及股东减持金额
	Institutional Ownership Change	机构持股变化
股权结构	Pledge Ratio	股权质押比例
	Pledge Change	质押比例变化
	Shareholder Concentration	股东集中度
股本变化	Equity Dilution	股本稀释程度
	Unlock Ratio	限售股解禁比例
公司事件	M&A Events	并购事件
	Asset Restructuring	重大资产重组
	Regulatory Penalty	监管处罚
	Earnings Announcement Surprise	财报超预期程度

其中值得关注：
- 回购强度：不仅考虑回购金额，也考虑回购价格相对于市场价格的位置。
- 股东增持信号：关注增持主体、规模及持续性。
- 解禁压力：未来解禁规模相对于流通股本和成交能力的比例。
- 股权质押风险：质押比例与股价距离潜在平仓区间的关系。
事件因子尤其要注意事件发生时间、公告时间和真正可交易时间的区别。
12. 创新与另类因子（Alternative & Novel）
这是我建议重点拓展的板块。它不局限于传统金融指标，而是尝试从信息传播、市场微观结构、公司经营变化和行业关联中提取预测信息。
方向	候选因子	核心思想
信息效率	Price Delay	个股对市场信息反应的滞后程度
	Price Synchronicity	个股收益与市场、行业收益的同步程度
	Information Diffusion	信息在不同股票之间传播的速度
	Return Autocorrelation	收益率自相关结构
微观结构	Order Imbalance	买卖订单不平衡
	Order Flow Toxicity	订单流的信息不对称程度
	Intraday Momentum	日内不同时间段的趋势强度
	Overnight Premium	隔夜收益相对日内收益的贡献
	Opening Gap Continuation	跳空后的趋势延续程度
行业关联	Industry Momentum Spillover	行业动量向个股的传导
	Peer Valuation Gap	个股与同行估值差异
	Peer Earnings Surprise	同行业其他公司业绩超预期的影响
	Supply Chain Exposure	上下游公司经营变化的影响
资金行为	Institutional Crowding	机构持仓集中程度
	Ownership Change Acceleration	机构持仓变化加速程度
	Retail Attention	散户关注度变化
信息关注	Search Attention	搜索关注度变化
	News Sentiment	新闻情绪
	News Novelty	新闻信息的新颖程度
	Information Disagreement	不同信息来源之间的分歧
复合信号	Momentum Quality	动量与趋势稳定性组合
	Quality Acceleration	质量改善速度
	Value-Momentum Interaction	价值与动量的交互
	Growth-Quality Interaction	成长与质量的交互
	Risk-adjusted Value	风险调整后的价值因子

这里再展开几个我认为比较有潜力的研究方向。
A. Price Delay：价格信息反应滞后
直观理解：市场已经出现了某个信息，但部分股票没有及时反映出来。

可以通过回归来估计：
\[
r_{i,t}=\alpha_i+
\sum_{k=0}^{K}\beta_{i,k}r_{m,t-k}+\epsilon_{i,t}
\]

其中：
- \(r_{m,t}\)：当期市场收益。
- \(r_{m,t-k}\)：历史市场收益。
- \(\beta_{i,k}\)：个股对市场信息的响应。
如果个股主要依赖滞后市场收益才能解释其变化，说明价格反应可能存在延迟。

可以进一步构造 Price Delay 指标，研究信息反应迟缓是否意味着未来存在价格调整机会。
B. Earnings Quality Divergence：盈利质量背离
核心思想：

一家公司的净利润增长20%，但经营现金流下降30%，可能意味着利润增长的质量值得怀疑。

可以构造：
\[
Divergence=
Z(\text{Profit Growth})-
Z(\text{CFO Growth})
\]

也可以分别保留利润增长、现金流增长和二者背离，不必一开始就合成。
C. Momentum Quality：动量质量
传统动量仅关注累计收益，但不考虑收益的形成路径。

可以结合：
- 累计收益率。
- 趋势回归 \(R^2\)。
- 最大回撤。
- 上涨日占比。
- 收益率偏度。
例如：
\[
MQ=MOM_{60}\times TrendR^2_{60}
\]

这是一个可尝试的复合因子，而不是已经证明有效的独立异象。
D. Industry Information Spillover：行业信息溢出
假设一家上游公司的订单大幅增加，可能预示着下游相关企业的未来经营改善。

可以研究：
- 同行业其他股票的收益动量。
- 同行业其他公司的盈利预测修正。
- 上游企业的营收、订单及库存变化。
- 供应链上下游的经营指标变化。
这类因子的价值在于捕捉尚未充分反映到目标股票价格中的行业信息。
E. Factor Regime Sensitivity：因子环境适应性
传统因子经常在不同市场环境下表现不同。

例如：
- 高波动环境中，动量策略可能出现更大的反转风险。
- 流动性收紧时，小市值因子的表现可能恶化。
- 经济复苏时，盈利改善因子可能更有价值。
可以研究因子在不同市场状态下的条件收益：
\[
IC_{f,s}=Corr(f_{i,t},r_{i,t+1}\mid S_t=s)
\]

其中 \(S_t\) 是市场状态，例如市场波动率、市场趋势、流动性环境等。

进一步可以构造因子条件权重，而不是始终使用固定的因子权重。
六、我建议额外建立的复合因子体系
上面主要是单因子。实际上，很多有价值的预测信息来自不同因子之间的交互。

我建议单独建立一个 Derived Factors 板块。
复合因子	构造思路	试图捕捉的现象
Quality-Momentum	质量 × 动量	经营改善且股价趋势向好
Value-Quality	价值 × 质量	便宜且经营健康
Growth Acceleration	增长率 × 增长加速度	业绩正在加速
Cashflow Confirmation	利润增长 × 现金流确认	盈利增长是否有现金支持
Momentum Stability	动量 × 趋势稳定性	上涨是否具有持续性
Liquidity-adjusted Momentum	动量 / 流动性风险	扣除流动性影响的趋势
Risk-adjusted Momentum	动量 / 波动率	单位风险的趋势收益
Sentiment Divergence	资金流与价格变化背离	潜在供需变化
Valuation Reversal	历史估值偏离 × 估值变化	估值修复机会
Earnings Surprise Momentum	业绩超预期 × 预期修正	基本面信息持续反映
Industry-relative Quality	个股质量 - 行业质量	行业内的相对经营优势
Crowding-adjusted Momentum	动量 × 拥挤度调整	拥挤交易下的动量风险