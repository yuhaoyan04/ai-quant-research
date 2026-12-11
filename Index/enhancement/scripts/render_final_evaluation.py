"""Render concise project documentation from sealed public evidence, never private data."""
import json
from pathlib import Path

import pandas as pd

INDEX = Path(__file__).resolve().parents[2]
A = INDEX/'enhancement/analysis'
E = A/'csi1000-final-evaluation-20261211-v1'


def pct(x, digits=4):
    return f'{100*float(x):.{digits}f}%'


def render():
    seal = json.loads((E/'seal.json').read_text())
    summary = json.loads((E/'summary.json').read_text())
    audit = json.loads((A/'csi1000-final-reserved-independent-audit-20261211-v1/receipt.json').read_text())
    metrics = pd.read_csv(E/'metrics.csv').set_index('window')
    f = metrics.loc['full']
    infer = summary['inference']
    state = '通过预设数值门槛' if seal['strategy_target_validated'] else '未通过预设收益目标'
    result_table = '\n'.join(f"| {name} | {int(r.days)} | {r.active_ir:.4f} | {pct(r.geometric_net_active)} | {pct(r.realized_annual_te)} | {pct(r.absolute_max_drawdown)} | {pct(r.relative_max_drawdown)} |"
        for name, r in metrics.iterrows())
    inference_table = '\n'.join(f"| {r['window']} | {r['block']} | [{pct(r['geometric_net_active_ci95'][0])}, {pct(r['geometric_net_active_ci95'][1])}] | [{r['active_ir_ci95'][0]:.3f}, {r['active_ir_ci95'][1]:.3f}] | {r['holm3_net_positive_p']:.4f} |" for r in infer)
    gates_table = '\n'.join(f"| {k} | {'通过' if v else '未通过'} |" for k, v in seal['performance_gates'].items())
    project = r'''# A股指数复现与周频增强

## 1. 总体概览

研究先建立可追溯的历史指数基线，再研究个股打分、因子风险、组合优化和含成本的交易回放。重点是把信号质量、风险约束和可成交结果分开验证。

**最终结论：@STATE@。** 冻结候选 `hgb_mean_fast20` 在2025-01-02至2026-11-25完成一次历史保留期验证：主动IR **@IR@**、几何年化净超额 **+@EXCESS@**、年化实际TE **@TE@**。两个年度净超额均正，收益区间跨零，未达到IR≥2。研究结论与版本已归档封板，不能宣传为已验证的高Sharpe或实盘策略。2026仅为截至11月25日的YTD。

开发期2020–2024已反复研究，部分旧版2025–2026结果也曾被查看，因此本次称“冻结版本的历史保留期验证”，不能称全新独立样本。未来的验证需要另行登记真正新增的时间区间。[最终设置、结果与审计](FINAL_EVALUATION.md) · [交互看板](https://yuhaoyan04.github.io/ai-quant-research/)

## 2. 数据：先修正，再按时间连接

**表1｜固定输入及用途。** 行情覆盖全历史证券身份，训练和持仓分别使用其当时可用的记录，不能用今天仍上市的股票替换历史集合。原始数据与私有股票级产物留在本地。

| 输入 | 范围与处理 | 用途 |
| --- | --- | --- |
| 个股研究行情 | 2006-01-04至2026-11-25，16,424,251条；身份、ST、停退市、OHLCV、公司行动与来源清单 | 收益、18个价量特征、风险与流动性 |
| 历史成分和权重 | 官方及公开归档；区分参考日、生效日、披露日；部分事后重建 | 指数基准与增强的条件股票池 |
| 历史行业、规模和动量 | 保留日期、缺失及过期标记；未满足时点要求的PB/价值字段排除 | 因子风险与行业约束 |
| 中证1000官方价格/全收益指数 | 本次只作独立对比，不反向拟合权重或选参数；旧CSI300价格Beta另属冻结风险输入 | 指数误差核验 |

处理顺序为稳定证券ID→交易日与状态→争议报价隔离→真实除权参考价→连续收益→比例复权。简称只作展示，不用简称关联旧财报。

普通日用前收，公司行动日用已核实参考价 $P_t^{ref}$：

$$r_t=C_t/P_t^{ref}-1,\qquad \widetilde C_t=\widetilde C_{t-1}(1+r_t).$$

例如前收15.55元、派息0.06元，参考价15.49元；若开盘15.64元，保留相对参考价的真实跳空，不能再将跳空当成分红。未知连接保留分段，禁止跨段算动量或填零标签。开高低价同比例连接，不重复加股息。

这是一套参考价估值代理；配股缴款、股份交付和股息实际到账并未全部建成逐户实股账本。新两年保留1条北京市场断点NaN；旧仓无来源估值延续也单独报告，不能称全量真实经济收益已无缺口。[数据修复](FULL_HISTORY_DATA.md) · [复权与独立核对](ADJUSTED_RESEARCH.md) · [最终输入及不足](enhancement/analysis/csi1000-final-gross-reference-diagnostic-20261211-v1/NOTE.md)

## 3. 指数复现：从篮子到日频净值

### 3.1 对齐换样与权重

先核实生效成员，再校准参考日权重；正式调样使用生效事件，期间按个股收益漂移。月末快照用于初始化、核验和按既定规则维护，不把后来披露的收盘权重直接当作过去开盘可见权重。

$$R_t=\sum_i b_{i,t-1}r_{i,t},\qquad b_{i,t}=\frac{b_{i,t-1}(1+r_{i,t})}{1+R_t}.$$

例：两只股票各50%，一只涨2%，另一只不变，组合涨1%，前者收盘权重变为50.50%。指数点位按规则维护，不承担基金佣金、滑点和冲击；增强账户另行扣费。

### 3.2 按误差定位修复

依次补正式调样、更新公告、临时退出事件、公司行动参考价，并核查同期快照。2022年6月首版名单遗漏更正导致残留错误成员，补更正后恢复完整成员。早期两处退出仍含规则推断，不冒充官方原件。

**表2｜中证1000定版复现。** 两行区间不同，不能相减宣称改进；均以官方全收益指数为主参照，包含所有当期收益日。TE是日收益差的年化标准差，不是累计净值差。

| 区间 | 年化TE | 最大63日滚动TE | 同期快照重合度 |
| --- | --- | --- | --- |
| 2014-10-31至2024-12-31 | 0.135306% | 0.363059% | 123期平均999.79/1000，最低995 |
| 2025-01-02至2026-11-25 | 0.119141% | 0.209065% | 25期平均999.2/1000，最低994 |

新增区间累计净值差为−0.214340个百分点；相对净值比差为−0.225675%，两种单位不同。对价格指数的TE为0.161843%，含除息代理与不含股息点位的结构差异。2025–2026临时调整台账缺少覆盖证据，不能理解为没有临调。

沪深300、中证500、中证800和中证A50保留各自归档结果，区间与输入版本不同，未借中证1000本次验收替它们放行。[历史结果](replication/reports/replication_summary_final/stability.csv) · [本次独立指数核验](enhancement/analysis/csi1000-final-gross-reference-diagnostic-20261211-v1/metrics.csv)

## 4. 指数增强：从分数到完整持仓

### 4.1 先建立可解释的旧信号

旧分数把20至120日动量、五日反转、负60日波动率分别截面排名、居中、等权平均。这是低成本的基线，避免一开始就把复杂模型效果当作进步。

### 4.2 用时间有序的监督学习产生打分

18特征涵盖多期限动量/反转、波动、下行风险、振幅、趋势效率、隔夜/日内、成交额、流动性和距高点。按当日全市场有效样本排名至[-1,1]；当期资格只依赖X，不以未来是否交易或标签是否存在筛股票。

标签为下一开盘入场后五个交易日的开盘到开盘收益，截面1%/99%截尾后去均值；训练日等总权重。每年1月1日训练此前四年，只纳入 `label_known < fit_date` 的样本。例如2025模型用2021–2024；年底尚未成熟的标签不能进入2025拟合。2026按事前算法正常使用已成熟2025标签，不按2025策略表现决定是否重训。

固定浅层直方图提升树HGB产生两种同源打分：A保留预测相对幅度；B将模型排名与旧分数各半融合后作固定三次方变换。各源先与旧分数同标准差、乘0.0025；最后固定平均：

$$\alpha_t=\tfrac12\alpha^A_t+\tfrac12\alpha^B_t.$$

最后均值不再重配标准差，两个头不是独立模型。0.0025是冻结的打分尺度，不是校准的5日预期收益。单股X不合格回退旧信号；本次98期覆盖98%–99.8%，共923个成员次回退。[特征公式](enhancement/scripts/build_final_quote_supervised_features.py) · [变换与回退](enhancement/scripts/build_alpha_shapes.py)

### 4.3 建模风险，再修正预测尺度

$$r=Bf+\epsilon,\quad \Sigma=BFB^\top+D,\quad TE_{pred}=\sqrt{252(w-b)^\top\Sigma(w-b)}.$$

B包含市场、粗行业、规模、动量共24列，是暴露而非相关系数；F是因子日协方差，D是扣除因子后的特异方差对角阵。F使用此前252日的标准化因子收益做Ledoit–Wolf收缩后恢复波动尺度；D向行业中位数收缩，少样本和过期暴露采用保守规则。独立日期的旧CSI300标准化价格Beta用于约束，不将它误当市场暴露1或新Beta。

未经水平校准的滚动F/D仍会低估近期组合风险。因此保留两个固定未缩放参考账户，按严格更早的未缩放目标主动权重生成代理风险标签，不用成交后持仓收益冒充目标簿收益。慢反馈用各目标固定持有的已成熟20日窗口、向1收缩；快反馈用此前最多252个日标签、半衰期20日的指数权重估计实现/预测方差比。各源取慢快较高值，均值组合再取两源较高倍率：

$$\Sigma_t^{used}=\max(\kappa_t^A,\kappa_t^B)\Sigma_t^{raw}.$$

只缩放一次，不改因子相关结构；参考账户不是测试后挑选的备用策略。252、20、先验26等均为开发期冻结参数，不是数学上唯一最优值。长窗口降低噪声，短半衰期响应结构变化，实际效果需靠前向误差与真实TE检验。[具体公式与时钟](FINAL_EVALUATION.md)

### 4.4 同时优化净收益、风险和换手成本

令主动权重 $a=w-b$，交易偏离 $\Delta w=w-w_{prev}$：

$$\min_w\;25a^\top\Sigma_t^{used}a-\alpha_t^\top a+\mathrm{cost}(\Delta w).$$

cost含双边费率、卖出印花税与平方根冲击的总成本 $|\Delta w|^{3/2}$。多头、现金、4%主动份额、0.4个百分点单股主动偏离、1.6个百分点行业偏离、0.04标准化Beta、0.64%事前TE、通常15%单边换手和5%ADV共同约束。单股绝对上限为 `max(1%,基准权重)`；例如基准0.2%的股票同时受主动0.4个百分点限制，最多0.6%。主动份额为 `(股票主动权重绝对值合计+现金)/2`；换手为股票目标与前收持仓差的绝对值合计除2，15%是每期计划预算。锁仓、退出旧仓和现金全部进入账户。

该问题为凸优化，风险和冲击用等价二阶锥表示，由Clarabel求解，核实原始/对偶残差和金融约束。最终固定SOC表示；数值失败仅按既定均衡/步长设置重试。未获合格证书或未满足硬约束时延续实际持仓并留档，不放宽预算，也不将数值失败等同经济不可行。成交后另验0.8%预测TE等外限，不能把计划可行当成实际成交后可行。[优化器](enhancement/scripts/consensus_impact_optimizer.py)

## 5. 研究如何递进，以及什么没有奏效

**表3｜同版2020–2024开发过程。** 全为探索结果，不是独立验证；最高值来自多轮选择。各轮完整候选、成本及统计均在链接报告，不只保留赢家。

| 改进环节 | 开发主动IR | 得到的经验 |
| --- | --- | --- |
| 旧三信号＋完整成本约束 | 0.957 | 先保证同执行被动对照与完整账本 |
| 仅成熟风险校准 | 0.998 | 风险下降不保证收益增加 |
| 18特征Ridge/HGB排名与融合 | 0.568–0.911 | IC改善不一定转化为持仓净收益 |
| 保留预测幅度、固定立方强调尾部 | 最高1.394 | 排序相近时，幅度仍改变优化持仓 |
| 信号专属慢风险反馈 | 最高1.645 | 风险水平比固定全局收缩更需校准 |
| 因果daily反馈HL20/60 | 最高1.969 | 更快响应有效，但净增量不稳健 |
| 固定50/50均值 | 2.167 | 开发点估计改善，未证明稳定胜两个父源 |
| box及整向量稳健惩罚 | 均未胜均值 | 惩罚可能过度压缩有效主动仓，不因复杂就采纳 |
| 冻结版本2025–2026验证 | @IR@ | 正超额但目标未达；不得用测试继续选优 |

研究细节：[监督学习](SUPERVISED_RESEARCH.md) → [分数幅度](ALPHA_SHAPE_RESEARCH.md) → [慢反馈](SHAPE_RISK_RESEARCH.md) → [快反馈](FAST_RISK_RESEARCH.md) → [均值与box](CONSENSUS_RESEARCH.md) → [共同风险与整向量](COHERENT_RESEARCH.md)。共同协方差控制揭示部分增益来自κ变化，不能全部归功于信号互补；跨轮反复探索无法被单轮Holm校正消除。

<a id="4-从目标到成交"></a>
<a id="5-验收与复现"></a>

## 6. 从目标到成交，再到最终验收

原始资金为2020年10亿元，本次接续2024年底真实模拟持仓和现金，策略起始约11.9108亿元，被动约11.1338亿元，不在2025重置资金。每周首个交易日开盘执行；跨年延续同一周历，2024-12-30已交易，所以2025-01-02只持有原仓，首个新目标为1月6日。459个收益日、98个目标日全部保留。

前收决定冻结的比例份额，旧仓先承担隔夜损益，实际成交后的新仓承担日内损益，再扣实际模型费用：

$$\Delta V_t=\mathrm{隔夜损益}_t+\mathrm{日内损益}_t-\mathrm{fees}_t.$$

历史佣金/经手/过户/印花税按日期，另加单边3bp价差和冲击；容量取5%前日ADV与5%实际日量按开盘估值的较小值。买入需现金、停牌及涨跌停限制保留，卖不掉旧仓继续估值。它仍是日频容量和比例份额模型，不是真实开盘竞价或逐户实股系统。

主动指标相对同执行被动，官方无费用点位单列：

$$TE=\sqrt{252}\,sd(R^s-R^b),\quad IR=\sqrt{252}\frac{mean(R^s-R^b)}{sd(R^s-R^b)},$$
$$g_{rel}=\exp\!\left(252\,mean\log\frac{1+R^s}{1+R^b}\right)-1.$$

**表4｜唯一冻结验证的扣费结果。** IR是主动收益风险比，不能称账户总Sharpe；几何超额是净值比年化，不等于两个年化总收益简单相减。

| 区间 | 日数 | 主动IR | 几何年化净超额 | 年化TE | 总回撤 | 相对回撤 |
| --- | --- | --- | --- | --- | --- | --- |
@RESULT_TABLE@

事前主标准为正几何净超额、IR≥2、全期TE≤0.8%；另要求每年超额为正、完整252日TE峰值≤0.8%、成交后外限与数据/记账审计通过。当前仅IR门槛失败，不能把其余通过改写成整体达标。独立审计覆盖4个账户、1,836个账户日、392期决策、@STOCK_ROWS@个股票决策行，以及920条日风险标签和204个慢窗口。[审计回执](enhancement/analysis/csi1000-final-reserved-independent-audit-20261211-v1/receipt.json)

## 7. 最终定论与复用边界

封板的是研究代码、数据版本、实验记录和诚实结论。指数基线已达到较低误差；增强有正的条件净超额，但本次未证明稳定高IR收益。保留负结果体现可审计性，不能为了简历将开发IR2.167写成最终测试IR。

框架可复用于新指数、新信号和新时间区间：输入带日期与SHA→因果X/Y→F/D风险→完整账户优化→受限成交→独立审计→预登记验收。后续实盘仍需补当时可见篮子与09:15前接收证据、真实权益与退市兑付、整数股/T+1批次、竞价容量和真实订单回报。

公开仓库可复核汇总与合成案例；完整回放需本地私有数据及权限。一次性目录拒绝覆盖，不可为“复现”重开本次保留期。运行方法见[最终报告](FINAL_EVALUATION.md#7-复核与复现)。
'''
    replacements = {'@STATE@': state, '@IR@': f'{f.active_ir:.4f}', '@EXCESS@': pct(f.geometric_net_active),
        '@TE@': pct(f.realized_annual_te), '@RESULT_TABLE@': result_table,
        '@STOCK_ROWS@': f"{audit['stock_rows']:,}"}
    for key, value in replacements.items(): project = project.replace(key, value)
    (INDEX/'PROJECT.md').write_text(project, encoding='utf-8')

    detailed = r'''# 冻结版本的最终历史验证

## 1. 结论先行

**@STATE@。** 唯一候选 `hgb_mean_fast20` 的完整2025–2026保留期IR为@IR@，低于2；几何年化净超额+@EXCESS@，年化实际TE@TE@。两个年度均正，但两种块长下的收益区间均跨零。研究归档封板，策略的“高IR目标已验证”标志为false，不按结果改参数或补测另一赢家。[机器结论](enhancement/analysis/csi1000-final-evaluation-20261211-v1/seal.json)

本次并非全新未见样本：旧访问政策记录部分旧版2021–2026结果曾被查看。2020–2024经多轮开发选出该候选；本次仅冻结算法后验证其延伸表现，不消除既往选择偏差。HGB两个头同源，不能用模型数量包装独立性。

## 2. 一次测试如何锁定

**表1｜揭晓前固定的设置。** 日历元数据最初写99期，按2020起连续周历纠正为98期；更正在任何策略结果生成前登记，未在1月2日额外调仓。

| 项目 | 冻结设置 |
| --- | --- |
| 收益区间 | 2025-01-02至2026-11-25，459日；2025为243日，2026YTD为216日 |
| 决策 | 每周首个交易日，2025共52期、2026共46期；首期2025-01-06 |
| 资金与状态 | 2020起始10亿元；接续2024年底每个账户持仓、现金、原始NAV，不重置 |
| 训练 | 每年1月1日，前四完整年、周频锚点、当时已成熟open5d标签；2025用2021–24，2026用2022–25 |
| 固定HGB | MSE，lr0.05，100轮，15叶，叶最少200，L2=10，63bins，关闭early stopping，seed42 |
| 打分 | 18全市场价量截面秩；保幅度A与排名/旧分数融合立方B各50%；源各乘0.0025，最终不再匹配SD |
| 风险 | rawv5的24因子F/D、252历史、数据驱动LW收缩、特异风险行业收缩；沿用独立日期的旧CSI300标准化Beta约束 |
| 反馈 | 两未缩放源账户、slow成熟20日方差、fast半衰期20日、均值取两源较高κ |
| 优化 | 多头、资金约束、风险罚25、0.64%预测TE、完整旧仓/现金与固定交易成本；Clarabel等价SOC |
| 对照 | 相同周历、资本起点规则、费用和容量的 `passive_weekly`；官方gross指数单独对比 |
| 统计 | 配对循环块20日为主、60日敏感性；2000次、seed852；每块3报告窗口做Holm3净收益检验 |

源码及输入在经济运行前提交：冻结代码 `003bfd29331ac6e1222abd4a32c66a8872d6071e`；唯一登记 `c1a3ef61061870467c1c3e624565fd3928870f78`。O_EXCL登记与消费文件拒绝第二次运行。独立审计源码在结果查看前另行登记。协议、源码包、输入摘要与原始失败诊断均保留。[协议](enhancement/analysis/csi1000-final-freeze-20261211-v1/protocol.json) · [日历更正](enhancement/analysis/csi1000-final-freeze-20261211-v1/calendar-addendum.json) · [唯一登记](enhancement/analysis/csi1000-final-freeze-20261211-v1/attempt-001.json)

输入准备出现三个工程问题：初次准备路径不正确；风险矩阵乘法线程不同产生约1e−18舍入；BLAS库存枚举顺序随进程变化。分别保留失败原文，用正确路径、单线程矩阵乘法、排序后的运行环境元数据修复；旧257个context全部字段和1699×25开发因子收益前缀精确一致。最终有效锁为 `inputs-v2.json`，原锁不覆盖。都发生于经济回放前，经济回放只运行一次。

## 3. 风险反馈为什么需要两个参考账户

固定目标的实际主动方差与F/D预测可能错位。不能拿今天刚优化出来的组合未来收益修正今天风险，因此使用当时已经生成的未缩放目标主动权重 $a_\tau=w^{target}_\tau-b_\tau$，严格 $\tau<d$；并非成交后真实持仓：

$$z_d=a_\tau^\top r_d,\qquad v_d=a_\tau^\top\Sigma_\tau^{raw}a_\tau.$$

日标签可用日为 `max(标签日的下一交易日, 采用报价available_date)`；决策只使用 `known < decision_day` 且标签日早于risk_date的数据。fast每天选严格更早的最近目标簿，slow则对每个目标固定a取其后NEXT20日的样本方差，不将不同目标拼接后的日标签当作同一慢窗口。risk_date为前一交易日，raw F/残差历史保守止于再前一日。20日慢窗包括跨2024/2025仍未成熟的8个窗口，保留期末右删失窗口，不凭未来补齐。

慢反馈按源决策日筛此前364自然日内不少于13个已成熟窗口，以26个窗口为先验向1收缩：

$$k_{slow}=\frac{26+n\,\sum V_{real}/\sum V_{pred}}{26+n}.$$

快反馈在此前252个候选日中使用不少于60个已成熟标签，按交易日年龄加权 $u_d\propto2^{-age_d/20}$，$\sum u=1$：

$$\rho=\frac{\sum_d u_d(z_d-\bar z)^2/(1-\sum_d u_d^2)}{\sum_d u_d v_d},\qquad
k_j=\max(k_{slow,j},\rho_j),\quad k=\max(k_A,k_B).$$

样本不足沿用slow。对F/D整体方差乘k一次；预测风险约束、成交后风险检查都用同一口径。两个源账户是固定算法输入，未根据它们在测试期的收益改选策略。日频估值缺源时的延续也会进入代理风险标签，不能把它解释为真实经济零风险。

## 4. 交易、记账与费用

前一收盘生成数量，先记旧仓close→open，再按实际成交后的持仓记open→close。比例权益代理下：

$$V_t=V_{t-1}+PnL^{overnight}_t+PnL^{intraday}_t-fees_t.$$

佣金3bp，买卖各3bp价差，另加当期经手/监管/过户费用，卖出印花税按历史日期；原2020–2024开发经历2022过户费、2023印花税/经手费变更。本次2025–2026印花税为5bp、过户费0.1bp，经手费0.341bp、监管0.2bp按模型相加；因此冲击前买入6.641bp、卖出11.641bp。佣金是显式场景假设，不是取得的机构真实费率。

单股冲击总额为 $0.5\sigma |Q|^{3/2}/\sqrt{ADV}$，Q与ADV为元、σ为日波动；交易容量为 `min(5%前日20日ADV, 5%当日日量×开盘价)`。前日60日波动只估冲击，不与组合F/D或κ混用。卖出先受到方向/容量限制，再按实际可用现金缩放买入，费用进入现金根；未成交部分和卖不掉旧仓持续保留。

事前主动份额4%、单股主动0.4个百分点、行业1.6个百分点、标准化Beta0.04、现金0.5%、通常单边换手15%。成交后外线依次为5%、0.5个百分点、2个百分点、0.05及使用尺度预测TE0.8%；基准风险诊断同样保留。它们是当期检查，不承诺未来实际收益TE恒在预算内。

## 5. 完整结果与验收

**表2｜唯一冻结验证，扣费后的固定三窗。** 年化统一252；IR相对同执行被动，回撤分别为账户和净值比。2026不是全年，年化只用于统一量纲。

| 区间 | 日数 | 主动IR | 几何年化净超额 | 年化TE | 总回撤 | 相对回撤 |
| --- | --- | --- | --- | --- | --- | --- |
@RESULT_TABLE@

全期账户总收益Sharpe（rf=0）为@TOTAL_SHARPE@，总年化收益@TOTAL_RETURN@、总波动@TOTAL_VOL@、总Calmar@CALMAR@；主动IR与账户Sharpe差别很大。全期实际累计相对收益@CUMREL@，是净值比累计值。最大完整252日TE为@MAX252@，20日短窗另在看板展示，不用全期TE掩盖局部波动。

实际策略费用@FEES@万元，被动@PASSIVE_FEES@万元；年化费用率分别@COST@/@PASSIVE_COST@，年化单边换手@TURNOVER@/@PASSIVE_TURNOVER@。这些已在净值中扣除。资金接续、成本、方向和容量都按各账户实际规模计算，不能用归一化曲线替换真实资金。

将全期最强5天的相对log收益置0（即这些天策略收益设为被动收益）后，年化净超额由+@EXCESS@降至+@TOP5@；2026YTD同样处理后为@TOP5Y26@。这是事后收益集中度压力分析，不是额外策略或新的显著性证据。

**表3｜事前登记的数值门槛。** 仅IR≥2失败；其余通过不等于策略整体达标。独立审计为额外必需条件，不能由收益良好代替。

| 检查 | 结果 |
| --- | --- |
@GATES_TABLE@
| 独立输入、风险、成交和记账审计 | 通过 |

![冻结策略与被动的绝对净值](dashboard/final_absolute_nav.png)

**图1｜绝对净值，从2024-12-31收盘各归一化100。** 保留首个测试日收益，实际账户资金仍延续原值；全期曲线不随年度表格切换。它展示市场风险，正主动收益不能免除绝对亏损。

![扣费相对净值](dashboard/final_relative_nav.png)

**图2｜策略净值除同执行被动净值，再以期初比值归一化。** 这才是条件增强的主参照；官方无费用指数不能直接当作可投资对照。

![滚动主动风险](dashboard/final_realized_te.png)

**图3｜20日与252日滚动实际年化主动TE。** 只画完整窗口，红线0.8%为预算参照，不将20日短窗与预先登记的252日门槛混淆。

![交易费用](dashboard/final_costs.png)

**图4｜上图为两个账户累计费用（万元），下图为主动账户缺源估值、未知ST及篮外持仓占NAV比例。** 固定完整测试区间，费用已计入净值，不能再次从净超额扣除；下图明确标出条件数据的未覆盖风险。

**表4｜配对块统计的全部六行。** 一侧中心化null检验净相对log收益均值为正；每块跨三窗Holm3。95%百分位区间未作多重校正。开发选择与旧版测试暴露仍存在，表中p值不是纯净独立验证。

| 窗口 | 块长 | 几何年化净超额95%区间 | 主动IR95%区间 | Holm3净收益p |
| --- | --- | --- | --- | --- |
@INFERENCE_TABLE@

开发IR2.1666降至本次0.7798，主要算术表现是主动收益年化均值从约1.3278%降至0.5186%，而实际TE从0.6129%小幅升至0.6651%。本次没有成交后外限违约，不能把回落简单归因风险约束失效。信号时变、模型泛化和既往选择偏差均可能参与；这一次结果不足以确定因果，更不能用它再次挑选参数。

## 6. 审计与仍存在的实盘差距

独立审计重建4个账户、1,836个账户日、392组决策、@STOCK_ROWS@个股票决策行；独立计算方向限额、资金根、费用、现金、隔夜/日内PnL、完整factor/specific风险与暴露、κ一次缩放。再重建920条日风险标签、204个慢窗口与196个源倍率。未调用生产账户、成交、优化或反馈函数。F/D使用已封输入逐项计算组合风险，没有假装另拟合了第二套风险模型。[完整回执](enhancement/analysis/csi1000-final-reserved-independent-audit-20261211-v1/receipt.json)

**表5｜当前结果的边界。** 检查通过意味着模型按所述规则运行，不意味着每个历史事实都已证实，也不等于实盘可成交。

| 边界 | 对结论的影响 |
| --- | --- |
| 后披露篮子、重建开盘权重 | 可以做事后指数复现与条件增强，不能证明当年下单可获得相同基准 |
| 仅日期级available，缺09:15证据 | 因果日期检查通过，开盘前真实接收时刻仍未证实 |
| 比例复权、缺源旧仓沿估值 | 不是逐户实股权益；欠缺退市兑付、缴款/股息到账的真实经济现金流 |
| 本次两公开账户缺源旧仓估值权重峰值0.423334%，未知ST持仓峰值0.431819% | 这些头寸保持并披露，不能将估值延续误称真实零收益或声称无缺行情风险 |
| ST持仓峰值0.822805%、退出篮子外持仓峰值3.705048% | 原仓和无法即时退出的资产不能从账本消失；比例为持仓而非新买入合规证明 |
| 日量容量、固定平方根冲击 | 未取得竞价逐笔深度、真实成交与费用；10亿元情景不是已证明容量 |
| 比例份额、无真实券商订单/完整T+1批次 | 还需手数/整数股、账户权益、成交回报及运营风控 |
| 临调覆盖不足、行业/规模代理与旧结果暴露 | 最终评价仍是条件历史研究；统计不确定性与资料缺口分别保留 |

本次gross基准独立核验全期TE0.119141%、最高63日0.209065%；25期同期快照平均999.2/1000、最低994。对price与TR使用同一参考价代理，不声称生成了两套精确经济指数。本次中证1000官方price/TR对照序列只用于这一独立诊断，未进入alpha、风险或权重拟合；旧CSI300价格指数用于已冻结Beta约束，二者需区分。[基准诊断](enhancement/analysis/csi1000-final-gross-reference-diagnostic-20261211-v1/NOTE.md)

![官方价格、全收益与复现净值](dashboard/final_gross_reference.png)

**图5｜无基金费用的指数对照。** 上图为官方价格指数、官方全收益指数与固定参考价复现序列，统一2024-12-31收盘=100；下图为同一复现代理分别相对price/TR的完整63日TE。代理不能被解释成已验证的逐户股息再投资财富，亦不能直接替代含费被动账户。

## 7. 复核与复现

从仓库根目录，使用Index的Python3.12锁定环境。公开核验不读取私有股票数据，不训练或再次运行经济测试：

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH=Index/replication/src:Index/enhancement/scripts
Index/.venv/bin/python Index/enhancement/scripts/check_final_evaluation.py --require-seal
Index/.venv/bin/python Index/enhancement/scripts/audit_final_reserved.py --check
Index/.venv/bin/python -m pytest -q Index/enhancement/tests/test_final_reserved_statistics.py Index/enhancement/tests/test_final_reserved_clock.py Index/enhancement/tests/test_audit_final_reserved.py
Index/.venv/bin/python Index/dashboard/build.py --check
```

`inputs-v2.json`绑定全部公共清单、私有接口和冻结金融源码；公开目录提供汇总CSV、SHA、审计回执、代码、文档和图表，行情/权重/模型/逐股计划不公开。完整重建需相同私有数据与授权，新研究使用独立新目录、另行预登记；不能删除consumed或覆盖失败记录来重跑本次验证。[有效输入锁](enhancement/analysis/csi1000-final-reserved-20261211-v1/inputs-v2.json) · [验证状态](enhancement/config/final-evaluation-stage.json)

项目可展示的贡献是可追溯数据管线、低误差指数基线、因果风险反馈、完整约束与费用的凸优化、独立记账审计和一次验证机制。不能把开发IR2.167替换成测试结果、宣称收益已显著为正，或称其已达到机构实盘资格。
'''
    fields = {**replacements, '@TOTAL_SHARPE@':f'{f.total_sharpe_zero_rf:.4f}', '@TOTAL_RETURN@':pct(f.annual_total_return),
        '@TOTAL_VOL@':pct(f.annual_total_vol), '@CALMAR@':f'{f.total_calmar:.4f}', '@CUMREL@':pct(f.cumulative_relative),
        '@MAX252@':pct(summary['max_complete252_te']), '@FEES@':f'{f.strategy_fees_cny/1e4:.2f}',
        '@PASSIVE_FEES@':f'{f.passive_fees_cny/1e4:.2f}', '@COST@':pct(f.annual_strategy_cost_fraction),
        '@PASSIVE_COST@':pct(f.annual_passive_cost_fraction), '@TURNOVER@':pct(f.annual_oneway_turnover),
        '@PASSIVE_TURNOVER@':pct(f.passive_annual_oneway_turnover),
        '@TOP5@':pct(f.top5_log_relative_neutralized_geometric_net_active),
        '@TOP5Y26@':pct(metrics.loc['2026_YTD'].top5_log_relative_neutralized_geometric_net_active),
        '@GATES_TABLE@':gates_table, '@INFERENCE_TABLE@':inference_table}
    for key, value in fields.items(): detailed = detailed.replace(key, value)
    (INDEX/'FINAL_EVALUATION.md').write_text(detailed, encoding='utf-8')
    readme = f'''# A股指数研究

[![Python](https://img.shields.io/badge/Python-3.12-306998)](requirements.lock)
[![研究状态](https://img.shields.io/badge/research-archived-555555)](FINAL_EVALUATION.md)
[![策略目标](https://img.shields.io/badge/IR_target-not_met-orange)](enhancement/analysis/csi1000-final-evaluation-20261211-v1/seal.json)
[![看板](https://img.shields.io/badge/dashboard-live-096652)](https://yuhaoyan04.github.io/ai-quant-research/)

从历史数据、公司行动与权重构建指数基线，再研究周频截面选股、因子风险、凸优化和含费用成交。Index合并了原Index-Build与Index-Enhance。

**最终历史验证：主动IR {f.active_ir:.4f}，几何年化净超额+{pct(f.geometric_net_active)}，年化TE {pct(f.realized_annual_te)}。** 区间2025-01-02至2026-11-25，一次冻结运行。两个年度均有正超额，但收益区间跨零、IR未达到2，研究已归档，策略目标未通过。开发期IR2.166590不等于测试结果。

指数基线在2014–2024全收益TE为0.135306%，新增2025–2026为0.119141%；长期两处退出含规则推断。后来披露的篮子、参考价权益与日量容量使增强结果仍为条件研究，非实盘业绩；部分旧版保留期结果曾被查看，不能称纯净独立样本。

**表1｜阅读与复核入口。** 历史研究保留全部失败和候选，最新结论以封板文件为准。

| 入口 | 内容 |
| --- | --- |
| [PROJECT.md](PROJECT.md) | 数据→指数复现→打分与风险→优化→交易→评估的完整主线 |
| [FINAL_EVALUATION.md](FINAL_EVALUATION.md) | 冻结设置、全部测试窗、统计、审计、费用与实盘差距 |
| [交互看板](https://yuhaoyan04.github.io/ai-quant-research/) | 最终曲线、年度/块长切换、风险与历史探索档案 |
| [验证合同](VALIDATION.md) | 当前状态、访问范围与历史正式准入的区别 |
| [技术选型](TECHNICAL_DESIGN.md) | 系统设计与模型替代方案 |
| [历史开发结果](COHERENT_RESEARCH.md) | 共同风险对照及完整负结果；更早轮次由主报告索引 |
| [代码入口](enhancement/scripts/study_final_reserved.py) | 单次回放与账户延续；已有目录拒绝重复消费 |
| [正式指数文档](replication/GUIDE.md) | 其他宽基与自编指数的归档工作 |

<a id="开发环境"></a>

## 公开复核

```bash
cd Index
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONPATH=replication/src:enhancement/scripts
.venv/bin/python enhancement/scripts/check_final_evaluation.py --require-seal
.venv/bin/python -m pytest -q enhancement/tests/test_final_reserved_statistics.py enhancement/tests/test_final_reserved_clock.py enhancement/tests/test_audit_final_reserved.py
.venv/bin/python dashboard/build.py --check
```

<a id="真实数据回放"></a>
<a id="实物股数回放"></a>

公开验证可重算汇总收益、账本、实际TE与统计，不读取许可数据。股票级独立审计以单独回执绑定，完整复现另需本地行情、权重和模型文件。环境与私有接口SHA见[最终输入清单](enhancement/analysis/csi1000-final-reserved-20261211-v1/inputs-v2.json)。不能通过删除消费记录再次选择本次测试赢家。正式实物回放需要已准入篮子、实股权益、可卖数量及真实成交证据，当前条件回放没有替代这些要求；详见[验证合同](VALIDATION.md)。

看板可离线打开：`.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory dashboard`。Index的旧开发状态保留为历史快照；[当前状态指针](enhancement/config/active-research-stage.json)指向已封板的最终验证。
'''
    (INDEX/'README.md').write_text(readme, encoding='utf-8')
    print('Rendered PROJECT.md, FINAL_EVALUATION.md and README.md from sealed evidence')


if __name__ == '__main__':
    render()
