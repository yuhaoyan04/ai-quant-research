"""Publish one report from the repaired full-market data and fresh audited runs."""
import os
os.environ["PAIRED_RESEARCH_CONFIG"] = "config/end_to_end_v60.yaml"
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from publish_report_review_v46 import Document
import publish_physical_progress_v56 as graphics

DATA = ROOT / "data/processed/a_share_audited_research_v60"
FITS = ROOT / "data/processed/a_share_end_to_end_v60"
P = ROOT / "data/processed/a_share_entitlements_v60"
EVIDENCE = ROOT / "data/processed/a_share_full_rebuild_v60"
FIG = ROOT / "docs/figures/full_v60"
NAMES = graphics.NAMES


def load(path):
    return json.loads(path.read_text())


def span(values, digits=3):
    a = np.asarray(values, float)
    assert len(a) and np.isfinite(a).all()
    return f"{np.median(a):.{digits}f} [{a.min():.{digits}f}, {a.max():.{digits}f}]"


def figure(doc, name, caption):
    doc.figures += 1
    doc.add(f"![图 {doc.figures} {caption}](docs/figures/full_v60/{name})\n\n*图 {doc.figures}　{caption}*")


def checked_results():
    snapshot = Path(load(ROOT / "data/processed/a_share_physical_replays_v61/active_snapshot.json")["path"])
    receipt = load(snapshot / "analysis/receipt.json")
    assert receipt["accounts"] == 638 and not receipt["holdout_accessed"]
    assert not receipt["winner_selected"] and not receipt["primary_performance_accepted"]
    assert receipt["journal_sha256"] == digest(snapshot / "all_matrix_status.json")
    assert receipt["integrity_sha256"] == digest(snapshot / "all_matrix_integrity.json")
    for name, sha in receipt["files"].items():
        assert digest(snapshot / "analysis" / name) == sha
    fits = load(P / "fit_acceptance.json")
    assert fits["fits_checked"] == 958 and not fits["holdout_outcomes_accessed"]
    assert fits["acceptance_sha256"] == digest(P / "fit_acceptance.csv")
    for filename in ("release.json",):
        release = load(DATA / filename)
        for name, sha in release["files"].items():
            assert digest(ROOT / name) == sha, name
    for filename in ("data_release.json", "training_table_release.json", "statistics_release.json"):
        for name, sha in load(FITS / filename)["files"].items():
            assert digest(FITS / name) == sha, name
    quality = load(EVIDENCE / "minute_quality_release.json")
    assert quality["data_release_sha256"] == digest(DATA / "release.json")
    assert quality["quality_implementation_sha256"] == digest(ROOT / "src/quant_research/full_market_minute_view.py")
    assert quality["changed_research_decision_entry_exit_bars"] == 0
    overrides=load(EVIDENCE/"minute_override_quality_acceptance.json")
    assert overrides["quality_implementation_sha256"]==quality["quality_implementation_sha256"]
    for row in overrides["records"]:
        assert row["sha256"]==digest(DATA/row["file"])
        assert row["effective_trade_eligibility_changes"]==row["quoted_price_time_key_conflicts"]==0
    return snapshot, pd.read_csv(snapshot / "analysis/core_summary.csv"), pd.read_csv(snapshot / "analysis/paired_accounts.csv")


def result_figures(core, snapshot):
    fig, axes = plt.subplots(1, 3, figsize=(14, 7), sharey=True, layout="constrained")
    for ax, metric, title, scale in zip(axes, ("sharpe", "cagr", "calmar"), ("Sharpe", "CAGR %", "Calmar"), (1, 100, 1)):
        for label, shift, color in (("close5d", -.13, "#b76328"), ("open5d", .13, "#24738a")):
            g = core.loc[core.label.eq(label)].set_index("model").loc[list(NAMES)]
            mid, low, high = [g[f"{metric}_{s}"].to_numpy() * scale for s in ("median", "min", "max")]
            ax.errorbar(mid, np.arange(len(g)) + shift, xerr=[mid-low, high-mid], fmt="o", capsize=2, color=color, label=label)
        ax.set_xlabel(title); ax.grid(axis="x", alpha=.2); ax.axvline(0, color="gray", lw=.7)
    axes[0].set_yticks(np.arange(len(NAMES)), list(NAMES.values())); axes[0].invert_yaxis(); axes[0].legend()
    fig.savefig(FIG / "net_metrics.png", dpi=170); plt.close(fig)
    # Fixed, named examples; do not choose curves after seeing maximum Sharpe.
    frame = pd.read_csv(snapshot / "analysis/all_accounts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, label in zip(axes, ("close5d", "open5d")):
        for model in ("ridge", "xgb", "rf", "extratrees"):
            row = frame.loc[frame.group.eq("core") & frame.label.eq(label) & frame.model.eq(model) & frame.cut.eq("2020-01-01")]
            assert len(row) == 1
            folder = snapshot / "accounts" / row.iloc[0]["id"]
            nav = pd.read_parquet(folder / "nav.parquet")
            ax.plot(pd.to_datetime(nav.trade_date), nav.nav / 1e8, label=NAMES[model], lw=1)
        ax.set_title(label + " · 2020–2024"); ax.grid(alpha=.2); ax.legend(fontsize=8)
    axes[0].set_ylabel("账户净值 / 初始1亿元")
    fig.savefig(FIG / "nav_examples.png", dpi=170); plt.close(fig)


def paired_table(doc, pairs, group, variants, caption):
    rows = []
    for key, title in variants.items():
        g = pairs.loc[pairs.group.eq(group) & pairs.variant.eq(key)]
        assert len(g) == 20
        rows.append([title, *[span(g.loc[g.model.eq(m), "delta_sharpe"]) for m in ("ridge", "xgb")],
                     f"{g.delta_annual_turnover.median():+.2f}", f"{g.delta_sharpe.gt(1e-9).sum()}/20"])
    doc.table(caption + " 每个模型合并两标签×五切分，显示ΔSharpe中位数[最小,最大]；换手为20场景的年换手变化中位数。", ["替换项", "Ridge ΔSharpe", "XGB ΔSharpe", "Δ年换手", "改善数"], rows)
    return sorted([(int((pairs.loc[pairs.group.eq(group) & pairs.variant.eq(k), "delta_sharpe"] > 1e-9).sum()), t) for k, t in variants.items()], reverse=True)


def improvement_counts(pairs, group, variants):
    return "；".join(f"{title}改善{int(pairs.loc[pairs.group.eq(group)&pairs.variant.eq(key),'delta_sharpe'].gt(1e-9).sum())}/20组" for key,title in variants.items())


def factor_groups():
    """Reuse the fresh v60 diagnostic only after verifying its training weights."""
    from factor_ic_groups_v55 import build
    diagnostic=P/"factor_ic_group_diagnostics.json"
    if not all(p.exists() for p in (diagnostic,P/"factor_ic_groups.csv",FIG/"factor_ic_groups.png")):
        build(FIG,output_dir=P)
    receipt=load(diagnostic)
    assert receipt["source_sha256"]==digest(ROOT/"scripts/factor_ic_groups_v55.py")
    assert receipt["table_sha256"]==digest(P/"factor_ic_groups.csv")
    assert receipt["training_only_groups"] and not receipt["holdout_accessed"]
    frame=pd.read_csv(P/"factor_ic_groups.csv")
    assert len(frame)==100
    weights={}
    for label in ("close5d","open5d"):
        for cut in range(2020,2025):
            path=FITS/"fits"/f"{label}__rank_equal_direction__rank_median__2010-01-01_{cut}-01-01_2025-01-01__core"/"factor_weights.csv"
            w=pd.read_csv(path);names=w.factor.to_numpy();ic=w.train_ic.to_numpy()
            ordered=np.lexsort((names,np.abs(ic)))
            g=frame.loc[frame.label.eq(label)&frame.cut.eq(cut)].set_index("group")
            for j,cols in enumerate(np.array_split(ordered,10),1):
                assert g.loc[j,"factors"]==len(cols)
                np.testing.assert_allclose(g.loc[j,"train_abs_ic"],np.mean(abs(ic[cols])),rtol=1e-12,atol=1e-14)
            weights[str(path.relative_to(FITS))]=digest(path)
    write_json(P/"factor_group_input_binding_v60.json",dict(data_release_sha256=digest(FITS/"data_release.json"),
        training_weights=weights,table_sha256=digest(P/"factor_ic_groups.csv"),figure_sha256=digest(FIG/"factor_ic_groups.png"),
        diagnostic_sha256=digest(diagnostic),source_sha256=digest(ROOT/"scripts/factor_ic_groups_v55.py"),holdout_accessed=False))


def main():
    snapshot, core, pairs = checked_results()
    exchange_effect=load(EVIDENCE/"share_exchange_effect_v61.json")
    assert exchange_effect["accounts"]==638 and not exchange_effect["holdout_accessed"]
    assert exchange_effect["new_snapshot_sha256"]==digest(snapshot/"snapshot.json")
    assert exchange_effect["table_sha256"]==digest(EVIDENCE/"share_exchange_effect_v61.csv")
    coverage=[]
    for file in sorted((FITS/"prepared_daily").glob("year=*/data.parquet")):
        labels=("open1d","close1d","vwap1d","open5d","close5d","vwap5d")
        f=pd.read_parquet(file,columns=["model_eligible",*labels]);f=f.loc[f.model_eligible]
        coverage.append(dict(year=int(file.parent.name.split("=")[1]),candidate_rows=len(f),**{n:int(np.isfinite(f[n]).sum()) for n in labels}))
    pd.DataFrame(coverage).to_csv(EVIDENCE/"candidate_label_coverage.csv",index=False)
    coverage=pd.DataFrame(coverage).drop(columns="year").sum()
    assert coverage.candidate_rows==11448840
    all_fits = pd.read_csv(FITS / "core_model_results.csv")
    core_ic = all_fits.loc[all_fits.group.eq("core")]
    assert len(core_ic) == 130 and len(core) == 26
    graphics.DATA, graphics.FITS, graphics.FIG = DATA, FITS, FIG
    graphics.figures(core_ic)
    factor_groups()
    result_figures(core, snapshot)
    diagnostic = load(P / "factor_ic_group_diagnostics.json")
    inventory = load(P / "entitlement_inventory.json")
    d = Document()
    d.add(r"""# A股截面选股：数据、模型、持仓与真实权益账本

<!-- end-to-end-study: v60 -->

> 更新：2026-12-06。全市场修订版Data60已重建，958组拟合使用新数据重新训练；权益账本61重新回放638组只多账户并独立复核。2025–2026继续隔离；下列结果只描述2010–2024研究协议。

## 1. 研究内容与结论

用每日收盘后可得的因子预测下一交易日起的五日收益，再构建1亿元股票组合。分别训练close5d、open5d，按同样的五组时间切分比较X/Y预处理、模型、训练窗口、持仓权重和流动性门槛。

**本次完成的是数据与实验链的修复和复现，不是重新搜索最高Sharpe。** 补回600387遗漏的2,616条日线，重算全市场因子、标签和截面变换，重新训练所有模型，再使用原价权益账本回放。全量回放还发现首商换股仓位被旧报价挂账，现按实施公告接入跨股票权益转换。所有绩效表和净值图均来自修订后的账本，不沿用修订前预测。预测排序能力与扣费后的赚钱能力分别检验；最终模型尚未选定。
""")
    figure(d, "workflow.png", "完整流程。复权价格用于因子和标签；原价、真实持股与权益用于成交和每日净值。t日信号最早t+1交易。")
    d.add("## 2. 数据：从免费原始档案到研究表\n\n日线OHLC、成交股数、成交额、换手、估值和历史状态来自BaoStock及公开归档；分钟线来自OpenFinMind、StockChina-Minute、neigezhu及免费补档。保存下载来源、时间、文件哈希与修订证据。保留历史退出股票，按稳定证券标识连接，不能用今天的股票名单筛过去。")
    d.table("Data60研究范围。2006–2009仅预热，2010–2024用于研究；2025之后的归档不进入本轮。", ["数据", "数量", "用途"], [
        ["历史日线", "13,916,308行", "原价、历史状态、行动与长窗预热"],
        ["2010–2024日频研究表", "12,448,093行", "61因子、六标签、隔夜与日内分量"],
        ["信号日模型候选", "11,448,840行", "按当时资格筛选，先于标签有效性筛选"],
        ["已检查五分钟父分区", "32,210个 / 644,029,909根研究期原始柱", "不可变原始柱+修订层+日级复权映射"],
        ["open5d / close5d有效标签", "11,865,116 / 11,792,025行", "无端点、无成交或跨未知调整段时保持缺失"],
        ["候选池内open5d / close5d覆盖",f"{coverage.open5d/coverage.candidate_rows:.2%} / {coverage.close5d/coverage.candidate_rows:.2%}","缺Y只影响监督训练与IC统计，不提前筛预测/回测股票池"],
    ])
    d.add("### 2.1 已修复的问题与剩余缺失\n\n600387旧下载恰好停在第2,000行。现按年重新请求免费BaoStock，补齐2014-04-03至2024年底；该股3,630个分钟交易日统一到五分钟。全市场61因子重新计算，其他股票与原版一致，重叠历史前缀一致。000018在2013-06-21的错误日线四价已修订并贯穿因子、标签。北交所80股/368元保留真实股数，VWAP为4.60元；因历史ST状态不足，北交所本轮不进入模型候选。\n\n五分钟32,210个父分区逐文件扫描无内部重复键、错日期和非五分钟时间戳；活动索引另核验13,313,314个研究期证券日，键唯一。归档发现164条原先标为有效的OHLC冲突和7条负成交额记录：44条属于未选用的备用版本、127条没有进入活动索引，实际选用0条，不影响本轮标签与成交端点。另检查6,553,168根补档/修订柱，报价几何与时序键无新增异常，有效成交判定与已有价格/正成交量规则一致。有效读取层仍校验每根柱，保留原值，不编造替代价格。有效尾盘价格与日线范围核对无超界候选；这一步仅作离线质量审计，不用未来的全天最高最低价筛盘中订单。成交量的小口径差异允许保留；零量延续报价不能当作成交。\n\n2018-08-20之前沪市官方收盘采用最后一笔交易前一分钟的成交量加权均价（含末笔）；官方日收盘与最后一分钟末价不同，不自动视为坏值，也不用日收盘强行覆盖分钟末价。\n\n**财务时点假设：** PE/PB/PS等按既定约定信任供应商已处理available date；缺少逐值公告日和修订版本，不声称已独立证明财报PIT。")
    d.add(r"""### 2.2 除权除息：只连接真实公司行动

价格调整使用**除权除息日**，实际现金使用**派息到账日**，送转股可卖还需满足披露的到账和上市日期。它们不是同一天的同一个概念。普通开盘跳空不调整；停牌期间发生的行动保留实际日期，在首次恢复报价时连接一次。

目前41,926个非单位连接具有对应日期/条款证据：41,923条日期证明加3条特别公告例外，其中保留477条补充公告修订。13,931条未确认记录分为13,566条缺可比前收/参考价、365条真实参考价变化待确认；不把它们都叫漏分红。无法确认的连接断段，相应跨段标签留缺，不从价格跳变猜分红。

设前收为$C$、现金条款为$D$、送转为$b$、配股为$r$、认购价为$K$：

$$
P^{\mathrm{ref}}=\frac{C-D+rK}{1+b+r},\qquad q=\frac{P^{\mathrm{ref}}}{C}.
$$

参考价条款可能按总股本摊薄，不直接等于股东实际到账股数。参考价按报价精度核验，实际股息保留公告精度，不先把每股红利四舍五入到一分钱。用经核验的$q$连接历史价格；日线与同日分钟四价使用同一倍率，成交股数和金额不缩放。完整历史链独立复算，最大浮点误差$8.89\times10^{-16}$，没有无证据的调整连接。

**真实算例：** 海越2014-07-10收盘15.55元，次日按实施公告每股派0.06元。参考价$15.55-0.06=15.49$元，历史缩放倍率$15.49/15.55=0.99614148$。实际开盘15.64元，相对参考价的上涨必须保留，不能抹成股息。

图中统一到期末尺度便于展示；模型X按截至信号日已发生的行动滚动计算，截掉未来数据后过去因子值不变。比例调整是价格建模尺度，不冒充精确的股东总财富。
""")
    figure(d, "moutai.png", "茅台2006–2024全研究期：未复权原价、供应商直接比例复权与公司行动核验后复权；下图为对数轴。曲线接近处不人为制造差别。")
    d.add(f"### 2.3 实际权益只记一次\n\n主回测使用原价：登记日持股确定权益，除权日确认应收现金与锁定新股，披露派息日收盘后现金可用，满足股份到账及上市条件后新股可卖；卖掉原股不消灭已取得的应收。本轮补证47笔实施记录，增加43笔可记账权益、4笔代码别名去重，另保留18笔独立股份到账日。研究期2020–2024的{inventory['recent_reference_connections']:,}个已确认连接无缺失实际权益记录。档案另有6,219笔早期身份、日期或特殊分配待补证，不能把研究数据封板等同于全历史特殊事件无遗漏。\n\n配股在最后缴款交易日、开盘订单前用当时现金认购，资金不足按比例分配；未认购部分保留稀释损失。付款形成认购款资产，除权后成为锁定股，上市后可卖；不免费增加配股，不重复扣放弃损失。37次研究期配股有74份发行前后公告，认购额度按每十股条款用十进制精确计算。发行成功事后公告仅核对结果，不能提前参与决策。")
    d.add(r"""$$
V_d=\mathrm{Cash}_d+\sum_i Q_{i,d}C_{i,d}+\mathrm{CashClaim}_d+\sum_i B_{i,d}C_{i,d}+\mathrm{SubscriptionDeposit}_d.
$$

$Q$为实际股数，$B$为锁定新股；股息应收转现金、锁定股转可卖股本身不产生收益。浦发2010年每股现金0.15元、送股0.3股：6月9日登记1000股，6月10日除权后确认150元应收与300股锁定权益；6月11日新股上市可卖，6月18日现金才到账可用。天齐2019年每10股配3股：1000股额度300股，价格8.75元，需付2625元；不能把摊薄参考价比例当认购额度。

已撤销的永泰能源2024年8月分红不记账，使用11月实际日程。重整转增区分原股东与债权人，不把债权人新股免费加给策略。首商吸收合并按公告将旧股注销、转换为锁定的王府井股份，登记与上市可卖分开；新股上市后按现有目标与成交规则处理。原问题账户的14,600股首商按每股换0.3058股，在2021年10月22日注销、取得4,464股锁定请求权；10月28日登记、11月2日上市后，按当日分钟窗口模拟卖出4,464股，均价29.766882元、费用175.40元。0.68股零碎差额按既定保守取整近似记录，逐户登记分配无法由公开资料精确恢复。原先挂到2024年底的130,378元旧报价资产已移除，不能把换股当成归零或现金卖出。红利暂为投资者特定税项之前；零碎股取整、失败配股退款、其他重整/换股及借券合同仍须逐项确认适用边界。

## 3. 因子与输入输出处理

活动因子是61列经过公式核验的基础池，旧探索的两百余列不混入本次模型。原始因子缺失先在信号日合格候选截面用有限值中位数填补，全缺补0；无穷值保留相对排序，模型接口当前没有NaN或Inf。Y、原始OHLC和未知行动不填补。缺失填补只使用当日已知X，不根据未来Y选择截面。
""")
    d.table("因子类型与代表公式。滚动窗仅向过去；市值用原价，价格动量用已核验调整价，换手为小数、成交额为元。", ["类型", "代表", "公式"], [
        ["市值", "流通市值估计", r"$C_t^{raw}\mathrm{Volume}_t/\mathrm{Turnover}_t$"],
        ["价值", "盈利收益率 / 账面市值比", r"$1/\mathrm{PE}_{TTM},\ 1/\mathrm{PB}_{MRQ}$"],
        ["质量代理", "ROE / 净利率代理", r"$\mathrm{PB}/\mathrm{PE},\ \mathrm{PS}/\mathrm{PE}$"],
        ["动量 / 反转", "20日动量 / 5日反转", r"$\widetilde C_t/\widetilde C_{t-20}-1,\ -r_{5,t}$"],
        ["波动", "20日收益波动率", r"$\operatorname{std}_{20}(r_t;ddof=1)$"],
        ["技术", "20日均线偏离", r"$\widetilde C_t/\operatorname{mean}_{20}(\widetilde C)-1$"],
        ["流动性", "Amihud", r"$10^8\operatorname{mean}_{20}(\lvert r_t\rvert/\mathrm{Amount}_t)$"],
    ])
    d.add("滚动因子要求连续交易日记录；停牌缺报价或未知调整断段后重新预热，产生的缺失按当日规则填补。零分母与非法定义域留缺；质量代理不是逐份财报直接算出的真实ROE。")
    figure(d, "factor_ic_groups.png", "只用训练期绝对IC将61因子分10组，方向也只取训练期。各组评分最高10%股票的五日相对收益，点为五切分中位数，线为最小—最大；未扣费、标签重叠，不是净值。")
    rho = {r['label']: r['group_monotonic_rank_correlation'] for r in diagnostic['summary']}
    d.add(f"组号与收益中位数的秩相关：close5d {rho['close5d']:.2f}、open5d {rho['open5d']:.2f}。该诊断不证明高训练IC因子必然带来更高可交易收益。")
    d.add(r"""### 3.1 X、Y与严格时序

比较X原值、RankX、截面Z；原值线性缩放只在训练期拟合。Rank用平均并列秩，Z在当日候选截面计算后截到$[-3,3]$；单个样本或零方差时取0。Y比较原收益、减当日截面中位数、截面Z和截面排名。

$$
\operatorname{RankX}_{i,t}=2\frac{\operatorname{rank}(x_{i,t})-1}{N_t-1}-1,\qquad Z_{i,t}=\operatorname{clip}\left(\frac{x_{i,t}-\bar x_t}{s_t},-3,3\right).
$$

t日收盘后才能得到完整因子，最早t+1成交。五日是t+1至t+6的五个交易日间隔：

$$
y_t^{close5d}=\frac{\widetilde P_{t+6,14:55}}{\widetilde P_{t+1,14:55}}-1,\qquad y_t^{open5d}=\frac{\widetilde O_{t+6}}{\widetilde O_{t+1}}-1.
$$

close标签用14:55五分钟柱收价；尾盘VWAP端点为同一14:50–14:55窗口的实际成交额/股数，另按t+1至t+2、t+1至t+6的价格比保留vwap1d/5d，不是用全天成交均价替代尾盘。主尾盘执行用14:50–14:55柱内真实VWAP加成本，标签端点与成交价偏差如实体现在回测。open标签用官方开盘价。六列标签在12,448,093行上按证券与日历独立复算一致；两类五日标签均保守t+7成熟，训练要求known_date严格早于截止日，而不是机械只删五行。

open调仓按昨日持仓计算昨收到今开的损益，再按新成交持仓计算今开到今收损益，最后扣费用与偏差。首次建仓前隔夜收益属于零持仓。close调仓同样按成交发生前后实际持股逐段计价，不能把当日收盘后信号应用到当天收益。
""")
    samples=[]
    for security, day in (("sh.600387","2014-07-10"),("sz.000018","2013-06-21"),("sh.600519","2024-06-18")):
        f=pd.read_parquet(DATA/f"daily/year={day[:4]}/data.parquet", filters=[("security_id","=",security),("trade_date","=",pd.Timestamp(day))]).iloc[0]
        samples.append([security + " / " + day, f"{f.close:.2f}", f"{f.momentum_20d:.3%}", f"{f.volatility_20d:.3%}", str(f.entry_date.date()), str(f.exit5d_date.date()), f"{f.close5d:.3%} / {f.open5d:.3%}"])
    d.table("新研究表的真实样本。价格为当日原价，动量/波动为原始因子值；收益标签已经向后移动到下一交易日入场，不在信号日买入。", ["证券 / 信号日", "原价收盘", "20日动量", "20日波动", "入场", "五日退出", "close5d / open5d"], samples)
    d.add(r"""## 4. 模型：相同切分下逐项对照

五个静态截止年2020、2021、2022、2023、2024，均评估至2024年底；另比较扩展与固定5/8年滚动训练、1/3/6月更新。超参事先固定，不通过测试期搜索。五组评估区间有重叠，范围不是独立样本置信区间；2020–2024属于反复研究区间。

### 4.1 无参数统计基线与模型设置

训练期日均Spearman IC统一用RankX和原始收益、只在标签已成熟的训练日计算；Rank与Z基线共用这组方向/权重，只替换加权的因子表示。四个基线分别对RankX或Z加方向等权或IC权重，不让测试期收益决定正负号：

$$
\bar I_j=\frac{1}{T_j}\sum_{t\in\mathcal T_j}\operatorname{Spearman}(x_{j,t},y_t),\quad w_j^{eq}=\frac{\operatorname{sign}(\bar I_j)}{\sum_k|\operatorname{sign}(\bar I_k)|},\quad w_j^{IC}=\frac{\bar I_j}{\sum_k|\bar I_k|}.
$$

线性模型用MSE，不同日期等权、每日截面内等权，截距不惩罚；树模型使用相同逐日样本权重。全部958组通过purge边界、保存预测复算、训练IC权重和L1模型KKT检查。
""")
    d.table("固定超参。8个树深探索仅为2020单截点，不混入五切分证据。", ["模型", "设置"], [
        ["OLS / Ridge", "MSE；Ridge归一化惩罚0.01"], ["Lasso / ElasticNet", "α=2e−5 / 4e−5；L1比例1 / 0.5，KKT误差<1e−8"],
        ["XGBoost", "300树，深5，学习率0.035，min_child_weight256，subsample0.75，colsample0.8，L2=100"],
        ["HistGBDT", "240轮，深6，31叶，学习率0.04，叶最少256，L2=1，无验证早停"],
        ["CatBoost", "240轮，深6，学习率0.04，L2=100，Bernoulli0.75，RMSE，无验证早停"],
        ["RF / ExtraTrees", "128树，深12，叶最少256，特征比例0.5，bootstrap样本比例0.10"],
    ])
    d.table("主预测对照：RankX、Y减截面中位数。日均Rank IC的五切分中位数[最小,最大]。", ["方法", "close5d", "open5d"], [[NAMES[m], *[span(core_ic.loc[core_ic.model.eq(m) & core_ic.label.eq(t), 'rank_ic'], 4) for t in ("close5d", "open5d")]] for m in NAMES])
    figure(d, "model_ic.png", "13类方法的预测排序能力。正IC不保证扣除交易成本后赚钱，不能据此直接宣布最终策略。")
    d.add("### 4.2 预处理是否带来稳定改善\n\n以下每次只替换X或Y，其余训练与回测规则相同。基准为RankX、Y减截面中位数、静态训练、等权五袖。")
    xy=[]
    for title,x,y in (("主对照","rank","median"),("X原值","raw","median"),("X截面Z","z","median"),("Y原收益","rank","raw"),("Y截面Z","rank","z"),("Y截面排名","rank","rank")):
        row=[title]
        for model in ("ridge","xgb"):
            for label in ("close5d","open5d"):
                v=all_fits.loc[all_fits.model.eq(model)&all_fits.label.eq(label)&all_fits.x.eq(x)&all_fits.y.eq(y),"rank_ic"]
                assert len(v)==5
                row.append(span(v,4))
        xy.append(row)
    d.table("X/Y预测层对照，日均Rank IC五切分中位数[最小,最大]；下一表继续检查净收益，避免只优化IC。",["替换项","Ridge·close","Ridge·open","XGB·close","XGB·open"],xy)
    paired_table(d, pairs, "x", {"raw": "X原值", "z": "X截面Z"}, "替换X，比较扣费后账户；其余设置相同。")
    paired_table(d, pairs, "y", {"raw": "Y原收益", "z": "Y截面Z", "rank": "Y截面排名"}, "替换Y，比较扣费后账户；其余设置相同。")
    d.add(improvement_counts(pairs,"x",{"raw":"原值X","z":"截面Z"})+"。"+improvement_counts(pairs,"y",{"raw":"原收益Y","z":"Z标签","rank":"排名标签"})+"。改善次数与完整配对范围一起判断，不能用单个最高值决定选型。")
    d.add("### 4.3 是否需要更频繁重训")
    training = {f"{r}_{m}m": f"{title}·{m}月" for r, title in (("expanding", "扩展"), ("rolling5", "5年滚动"), ("rolling8", "8年滚动")) for m in (1, 3, 6)}
    paired_table(d, pairs, "training", training, "每次重训只加入已成熟标签，再预测下个固定窗口。与同标签/模型/切分静态对照配对。")
    counts=[]
    for regime,title in (("expanding","扩展"),("rolling5","5年滚动"),("rolling8","8年滚动")):
        g=pairs.loc[pairs.group.eq("training")&pairs.variant.str.startswith(regime+"_")]
        assert len(g)==60
        counts.append(f"{title}改善{g.delta_sharpe.gt(1e-9).sum()}/60组")
    d.add("；".join(counts)+"。这些是对相同静态模型的配对变化；更新频率不能单独当作改进证据。")
    depth_names={"xgb_shallow":"XGB深3","xgb_deep":"XGB深7","rf_shallow":"RF深8","rf_deep":"RF深16"}
    depth_ic=pd.read_csv(FITS/"depth_model_results.csv")
    depth_rows=[]
    for model,title in depth_names.items():
        cells=[title]
        for label in ("close5d","open5d"):
            ic=depth_ic.loc[depth_ic.model.eq(model)&depth_ic.label.eq(label),"rank_ic"].iloc[0]
            delta=pairs.loc[pairs.group.eq("depth")&pairs.model.eq(model)&pairs.label.eq(label),"delta_sharpe"].iloc[0]
            cells.append(f"{ic:.4f} / {delta:+.3f}")
        depth_rows.append(cells)
    d.table("树深探索：每格为Rank IC / 相对默认深度的Δ净Sharpe。仅2020单切分，不作为五切分稳健选型。",["设置","close5d","open5d"],depth_rows)
    d.add(r"""## 5. 持仓：从得分到实际股票数量

资金1亿元、目标已投99%，不使用市场头压低仓位来减少损失。Y减中位数预测的是相对收益，分数为负不直接意味着清仓。五个目标袖共享现金和净库存，每日刷新一袖；每袖选前200、旧成员留到400，目标股数变化10%内不调。200不是全账户持股上限。五日是信号与刷新周期，缓冲及未成交可能使个股持有超过五日，不强制卖掉再买回。

因子数据截止t日收盘；模型候选使用t日ST/停牌状态、t+1下单前可用的历史退市公告，上市不足30个日历日的新股剔除。X填补与截面变换在这一已知候选池内计算，不用t+1价格或未来标签；执行时再复查当时已知状态。日期级公告只在下一交易日起可用，晚间公告不冒充t日收盘前已知。未成交不事后换成别的股票，余量与目标偏离继续记录。收益由实际持股产生，不能拿目标权重替代真实仓位。

在每袖已选集合$S$内，用分数的相对排名$u_i\in[0,1]$、截面标准分$z_i$或已知波动率$\sigma_i$生成非负权重：

$$
w_i=\frac{a_i}{\sum_{j\in S}a_j},\qquad a_i\in\left\{1,\ 0.5+u_i,\ \exp(\operatorname{clip}(z_i,-3,3)),\ \frac{0.5+u_i}{\max(0.005,\sigma_i)}\right\}.
$$

等权、排名倾斜、Z-softmax与逆波动逐项对照。风险处理方案先将模型分数转为$[-1,1]$截面Rank，再扣除60日波动、下行波动、残差波动三个RankX的均值：

$$
s_i^{risk}=\operatorname{Rank}(\widehat y_i)-\frac{0.65}{3}\left(\operatorname{RankX}(\sigma_{60,i})+\operatorname{RankX}(\sigma_{60,i}^{down})+\operatorname{RankX}(\sigma_{60,i}^{res})\right).
$$

无风险处理的对照保留原预测分数。该方案同时改变输出表示和风险扣分，不能单独拆出两者贡献，尤其Z-softmax依赖得分的相对大小。另比较历史成交额门槛；每袖先分配$0.99V/5$预算，再校核全账户现金、整数手和容量。
""")
    portfolio = {f"{w}_risk{r:g}": title + ("+风险扣分" if r else "") for w, title in (("equal", "等权"), ("rank_tilt", "排名倾斜"), ("z_softmax", "Z-softmax"), ("inverse_vol", "排名/波动")) for r in (0, .65)}
    paired_table(d, pairs, "portfolio", portfolio, "持仓规则对照；等权零扣分为重复控制，应与主对照完全一致。")
    paired_table(d, pairs, "liquidity", {f"adv_{v:g}": f"成交额门槛{v/1e4:g}万元" for v in (2e7, 5e7, 1e8)}, "只替换持仓候选层的历史流动性门槛，未同时重训股票池。")
    port=pairs.loc[pairs.group.eq("portfolio")]
    joined=port.loc[port.risk.eq(.65)].merge(port.loc[port.risk.eq(0)],on=["label","model","cut","weights"],suffixes=("_risk","_plain"),validate="one_to_one")
    assert len(joined)==80
    turnover=(joined.annual_turnover_risk-joined.annual_turnover_plain).median()
    gain=(joined.sharpe_risk-joined.sharpe_plain).gt(1e-9).sum()
    d.add(f"在相同权重规则内改用上述风险处理方案，80组的年换手变化中位数为{turnover:+.2f}，Sharpe改善{gain}/80组。"+improvement_counts(pairs,"liquidity",{f"adv_{v:g}":f"{v/1e4:g}万元门槛" for v in (2e7,5e7,1e8)})+"。换手更低与收益更高不是同一目标；流动性实验只替换持仓过滤，不能推论重新训练高流动性股票池也无效。")
    d.add(r"""## 6. 回测：价格、费用与权益怎样进入净值

**尾盘：** 14:45已知报价用于定量，14:50–14:55真实VWAP用于事后成交，再叠加不利半价差和平方根冲击；单窗口参与率5%，涨跌停、停牌、T+1、整数手及部分成交约束保留。半价差取2bp与半个最小价位的较大者，冲击系数0.5。波动率用截至前日的60日值，缺失只向前延续、无历史时取2%；ADV用截至前日20个交易日成交额均值，停牌缺成交额记0。

对本次成交$q$股、同窗口此前已成交$u$股，积分平均冲击比例为：

$$
I(q;u)=0.5\,\sigma_{past}\frac{2\big((u+q)^{3/2}-u^{3/2}\big)}{3q}\sqrt{\frac{P}{\mathrm{ADV}_{past}}}.
$$

$P$为执行基准原价、ADV为历史日均成交额。买入加成本、卖出减成本；分段积分防止拆单凭空降低冲击。本轮5%硬容量内没有“低参与率免费冲击”区域。

**开盘：** 按已选口径，以官方开盘价加不利成本模拟成交；真实竞价量未观测，用首五分钟量的5%代理容量。这是条件假设，不是证明开盘一定可成交。先按已知价格上限和费用预留买单资金，不用同一竞价卖出回款或事后节省的钱追加下单。首柱VWAP可以另作执行敏感性，但不把它当成官方开盘成交证明。

**历史费用：** 卖出印花税2023-08-28由10bp降至5bp；过户费2022-04-29由0.2bp降至0.1bp；交易所经手费按当时0.487/0.341bp等日程维护。净经纪佣金使用固定合同2.313bp，与适用经手/监管费用合计后每笔最低5元；它不是每只股票真实券商合同。按实际子单收费，不按目标成交额收费。

**退市与异常：** 已知ST/退市禁止新买；冻结仓位不凭空消失。300090、300156、300362摘牌日已补公告。财务退市多头在实际退出且信息可用后按预先固定的保守终值归零，不表示法律权益或退市板残值必为零；换股合并不能照搬。未知原股东重整分配不擅自发股。

每日正式收盘汇总现金、原价持股、应收、锁定股与认购款，逐股损益和费用再汇总到袖及总账户。open账户明确拆开隔夜和日内持股，避免新仓赚到买入前隔夜收益。638个账户逐一通过现金、股数、应收、配股、每日收益和五袖归因复核，期末陈旧报价持仓无候选异常。

## 7. 新数据下的最终对照结果

以下638个只多账户全部采用新拟合和新权益档案；130个核心对照涵盖13类方法×两标签×五切分。Sharpe取零无风险利率、252交易日年化；CAGR按实际日历跨度，Calmar为CAGR/最大回撤。表中统计量分别取中位数；重叠切分不是独立验证。仓位统计略过首次20个建仓日，收益统计仍包含完整建仓过程。
""")
    rows = []
    for m in NAMES:
        g = core.loc[core.model.eq(m)].set_index("label")
        rows.append([NAMES[m], *[f"{g.loc[t,'sharpe_median']:.3f} / {g.loc[t,'cagr_median']:.2%} / {g.loc[t,'calmar_median']:.3f}" for t in ("close5d", "open5d")], " / ".join(f"{g.loc[t,'mean_gross_median']:.1%}" for t in ("close5d", "open5d"))])
    d.table("扣费后的真实权益账本；各指标分别取五切分中位数，最小—最大见图。", ["方法", "close5d：Sharpe / CAGR / Calmar", "open5d：Sharpe / CAGR / Calmar", "已投比例 close / open"], rows)
    figure(d, "net_metrics.png", "新数据下核心只多账户：点为五切分中位数，横线为最小—最大。两种标签分别拟合和回放；不代表留出期或实盘收益。")
    figure(d, "nav_examples.png", "预先固定展示Ridge、XGB、RF、ExtraTrees的2020–2024完整净值。包含建仓与成本，不按最高Sharpe挑曲线；其余切分保留在本地账户归档。")
    best = core.sharpe_median.max()
    d.add(f"核心对照Sharpe中位数范围为{core.sharpe_median.min():.3f}至{best:.3f}。数据修复不保证收益提升，也不据此宣布已获得1.5或2以上的稳定Sharpe。正IC与净收益之间仍受持仓、市场暴露、换手与执行成本影响；研究结果应按全表判断。")
    d.add("### 7.1 本轮封板范围与可复核边界\n\nData60日频表、61因子、六标签、有效五分钟读取规则与新实验输入固定并记录哈希；旧版本不覆盖。958组拟合及638组只多账本的输入、模型、预测和账户逐一对应，报告不复用Data54绩效。可直接训练的日频prepared_daily包含填补后的X、标签和资格字段，不必训练时重新扫描分钟归档。\n\n封板是研究快照验收，不是全市场实盘执行认证。竞价排队、投资者红利税、零碎股、特殊重整/换股、失败配股退款和真实借券仍须更细资料。首商→王府井的跨证券转换已加入本轮验收，其他特殊交易不据此自动视为已支持。当前不把旧代理账本的只空/多空结果搬来与这批只多账户比较，空头实际权益与借券条件需另行验收。\n\n2025–2026未进入本轮行情计算、拟合或评估；旧项目曾看过其中部分历史结果，不能将其重新称为从未见过的独立验证。所有设置比较均在反复使用的研究区间完成，最终方案确定后才另行决定是否开启留出评估。")
    archive = EVIDENCE / "provenance/PROJECT_before_full_rebuild.md"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists(): shutil.copy2(ROOT / "PROJECT.md", archive)
    (ROOT / "PROJECT.md").write_text("\n\n".join(d.parts) + "\n")
    write_json(EVIDENCE / "report_receipt.json", dict(report_sha256=digest(ROOT / "PROJECT.md"), figures={p.name:digest(p) for p in FIG.glob("*.png")}, data_release_sha256=digest(DATA / "release.json"), fits_acceptance_sha256=digest(P / "fit_acceptance.json"), analysis_receipt_sha256=digest(snapshot / "analysis/receipt.json"), snapshot=str(snapshot.relative_to(ROOT)), tables=d.tables, figure_count=d.figures, source_sha256=digest(__file__), holdout_accessed=False))
    print("New-data single report published", d.tables, "tables", d.figures, "figures", flush=True)


if __name__ == "__main__": main()
