"""One concise current report, published only after all cases and audits are complete."""
import json,subprocess,os
from pathlib import Path
import numpy as np,pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B,P,save
from quant_research.research_recipe_v82 import resolve

def table(headers,rows):return pd.DataFrame(rows,columns=headers).to_markdown(index=False,disable_numparse=True)

def main():
    for stage in ["analysis","selection_clarification","protocol_resolution","scalar_factor_v2","daily","factor_decile","audit_models","audit_accounts","attribution","execution_stress"]:
        require(json.loads((B/f"{stage}_acceptance.json").read_text())["status"]=="PASS","Missing "+stage)
    a=pd.read_csv(B/"paired_summary.csv");m=pd.read_csv(B/"model_results.csv")
    selected=json.loads((B/"selection.json").read_text())["selected"]
    model_audit=json.loads((B/"audit_models_acceptance.json").read_text())
    account_audit=json.loads((B/"audit_accounts_acceptance.json").read_text())
    audit_text=(f"850模型共重放{sum(r['checked_predictions'] for r in model_audit['results'])/1e8:.2f}亿条float32预测，逐值一致；"
        if max(r["maximum_error"] for r in model_audit["results"])==0 else "850模型保存预测的独立重放通过精度验收；")
    audit_text+=f"630个账户的独立账本差异均小于0.000001元，10个控制账户净值逐值重现。"
    require(max(r["ledger_max_error"] for r in account_audit["results"])<1e-6,"Ledger exceeds published bound")
    plans=json.loads((B/"physical_plan.json").read_text())["specs"]
    chosen=next(s for s in plans if s["variant82"]==selected and s["label"]=="close5d" and s["cut"]=="2020-01-01")
    effective=resolve(chosen)
    pools=json.loads((B/"selections.json").read_text())["pools"];pool=effective["factor_pool"];factors=pools[pool]
    def pair(v,metric="sharpe_median",precision=3):
        return " / ".join(f"{a.loc[a.variant.eq(v)&a.label.eq(l),metric].iloc[0]:.{precision}f}" for l in ["close5d","open5d"])
    def local_conclusion(variants,reference,scope="本组"):
        winner=max(variants,key=lambda v:float(a.loc[a.variant.eq(v),"sharpe_median"].min()))
        deltas=[]
        for label in ["close5d","open5d"]:
            value=float(a.loc[a.variant.eq(winner)&a.label.eq(label),"sharpe_median"].iloc[0])-float(a.loc[a.variant.eq(reference)&a.label.eq(label),"sharpe_median"].iloc[0])
            deltas.append(f"{value:+.3f}")
        return f"{scope}中，两标签较低Sharpe最高的是{winner}，相对{reference}的close/open变化为{' / '.join(deltas)}。局部最优不直接替换完整策略。"
    def ic(model,p):
        return " / ".join(f"{m.loc[m.model.eq(model)&m.pool.eq(p)&m.label.eq(l)&m.stage.isin(['pool','tree']),'rank_ic'].median():.4f}"
            if len(m.loc[m.model.eq(model)&m.pool.eq(p)&m.label.eq(l)&m.stage.isin(['pool','tree'])]) else "—" for l in ["close5d","open5d"])
    old=pd.read_csv(ROOT/"data/processed/a_share_end_to_end_v60/core_model_results.csv")
    old=old.loc[old.group.eq("core")]
    forests=json.loads((P/"fit_acceptance.json").read_text())["results"]
    def control_ic(model):
        if model in ["rf","extratrees"]:
            return " / ".join(f"{np.median([r['daily_ic'] for r in forests if r['task'][0]==l and r['task'][2]==model and r['task'][3]==12]):.4f}" for l in ["close5d","open5d"])
        return " / ".join(f"{old.loc[old.model.eq(model)&old.label.eq(l),'rank_ic'].median():.4f}" for l in ["close5d","open5d"])
    modelrows=[]
    for model in ["ols","ridge","lasso","elasticnet","rf","extratrees","xgb","gbdt","catboost","rank_equal","rank_ic","z_equal","z_ic"]:
        pruned="prune98" if model in ["rf","extratrees","xgb","gbdt","catboost"] else "prune90"
        base=ic(model,"base61")
        if base=="— / —":base=control_ic(model) if model!="ols" else "旧截断基线"
        net_variant=("prune98_forest" if model in ["rf","extratrees"] else f"{pruned}_{model}")
        net=("组合 " if model in ["rf","extratrees"] else "")+pair(net_variant)
        modelrows.append([model,str(len(pools[pruned])),base,ic(model,pruned),ic(model,"full"),net])
    modeltable=table(["模型","精简池列数","61列RankIC","精简池RankIC","279列RankIC","精简池净Sharpe"],modelrows)
    xy=[["RankX / Y减中位数",pair("base61_ridge"),pair("prune90_ridge")]]
    xy += [[f"X={x} / Y减中位数",pair("base61_X"+x),pair("prune90_X"+x)] for x in ["raw","z"]]
    xy += [[f"RankX / Y={y}",pair("base61_Y"+y),pair("prune90_Y"+y)] for y in ["raw","z","rank"]]
    xytable=table(["Ridge预处理","61列净Sharpe close / open","197列净Sharpe close / open"],xy)
    schedules=[["静态","一次",pair("prune90_ridge")]]
    schedules += [[mode,f"{months}个月",pair(f"{mode}_{months}m")] for mode in ["expanding","rolling5","rolling8"] for months in [1,3,6]]
    scheduletable=table(["训练方式","更新间隔","净Sharpe close / open"],schedules)
    weights=[]
    for method in ["minvar_turnover","equal","rank","float_cap","sqrt_float_cap","industry_risk"]:
        v="control" if method=="minvar_turnover" else "weights_"+method
        weights.append([method,pair(v),pair(v,"annual_turnover_median",1)])
    allaccounts=pd.read_csv(B/"accounts.csv")
    continuous=allaccounts.loc[allaccounts.variant82.eq(selected)&allaccounts.cut.eq("2020-01-01")]
    continuous_text="；".join(f"{r.label}：Sharpe {r.sharpe:.3f}、CAGR {r.cagr:.2%}、回撤{r.max_drawdown:.2%}" for r in continuous.sort_values("label").itertuples())
    for row in weights:
        variant="control" if row[0]=="minvar_turnover" else "weights_"+row[0]
        row.append(" / ".join(f"{allaccounts.loc[allaccounts.variant82.eq(variant)&allaccounts.label.eq(l),'mean_gross'].median():.1%}" for l in ["close5d","open5d"]))
    weighttable=table(["权重方法","净Sharpe close / open","年换手 close / open","实际平均暴露 close / open"],weights)
    final=[]
    for v in dict.fromkeys(["control",selected,"prior_only"]):
        for label in ["close5d","open5d"]:
            r=a.loc[a.variant.eq(v)&a.label.eq(label)].iloc[0]
            final.append([v,label,f"{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]",
                f"{r.cagr_median:.2%}",f"{r.calmar_median:.3f}",f"{r.max_drawdown_max:.2%}",f"{r.annual_turnover_median:.1f}"])
    finaltable=table(["方案","标签","净Sharpe中位数 [最小, 最大]","CAGR中位数","Calmar中位数","最坏回撤","年换手"],final)
    attribution=pd.read_csv(B/"performance_attribution.csv")
    attrrows=[]
    for variant in dict.fromkeys(["control",selected]):
        for label in ["close5d","open5d"]:
            r=attribution.loc[attribution.variant.eq(variant)&attribution.label.eq(label)&attribution.cut.eq("2020-01-01")].iloc[0]
            t=lambda x:f"{x:.2f}" if pd.notna(x) else "—"
            attrrows.append([variant,label,f"{r.market_beta:.2f}",f"{r.market_alpha_annual:.2%}",t(r.market_alpha_t),
                f"{r.style_adjusted_alpha_annual:.2%}",t(r.style_adjusted_alpha_t)])
    attrtable=table(["方案","标签","市场β","市场调整α","HAC t","再控制风格α","HAC t"],attrrows)
    stress=pd.read_csv(B/"execution_stress/results.csv");stressrows=[]
    for (label,scenario),g in stress.groupby(["label","scenario"]):
        stressrows.append([label,"冲击系数1.0" if scenario=="impact_double" else "参与率1%",
            f"{g.sharpe.median():.3f} [{g.sharpe.min():.3f}, {g.sharpe.max():.3f}]",f"{g.max_drawdown.max():.2%}",f"{g.mean_gross.median():.1%}"])
    stresstable=table(["标签","固定压力条件","净Sharpe中位数 [最小, 最大]","最坏回撤","实际暴露中位数"],stressrows)
    diversity=pd.read_csv(B/"incremental_factor_diversity.csv")
    bins=pd.read_csv(B/"factor_decile_summary.csv")
    scalar=json.loads((B/"scalar_factor_v2_acceptance.json").read_text())
    bin_text=[]
    for label in ["close5d","open5d"]:
        g=bins.loc[bins.label.eq(label)].sort_values("bin")
        bin_text.append(f"{label}的组号与测试IC秩相关为{g.bin.corr(g.rank_ic,method='spearman'):.2f}，首/末组IC为{g.rank_ic.iloc[0]:.4f}/{g.rank_ic.iloc[-1]:.4f}")
    bin_conclusion="；".join(bin_text)+"。整体上升但不要求逐组单调；这是条件预测诊断，不能替代净收益检验。"
    examples=table(["低重合候选","训练期原值覆盖率","与61列最大绝对秩相关"],
        [[r["name"],f'{r["training_coverage"]:.2%}',f'{r["max_abs_base_rank_corr"]:.3f}'] for r in diversity.head(5).to_dict("records")])
    cv=pd.read_csv(B/"factor_coverage.csv");missing=int(cv.missing.sum());cells=int(cv.rows.sum())
    models=effective["model_families"]
    recipe=dict(variant=selected,factor_pool=pool,factor_columns=factors,models=models,input=effective["input"],fit_task_input=effective["fit_task_input"],
        target=effective["target"],allocation=chosen["allocation"],training_policy=effective["training_policy"],
        test_months=chosen.get("test_months"),signal_source=chosen["signal_source"],execution="unchanged_v81_actual_ledger",production_approved=False)
    recipe.update(style_factor_columns=effective["style_factor_columns"],construction_factor_columns=effective["construction_factor_columns"],
        frozen_fit_plan_sha256=sha256(B/"fit_plan.json"),frozen_physical_plan_sha256=sha256(B/"physical_plan.json"))
    holdings=[]
    for spec in plans:
        if spec["variant82"]!=selected:continue
        folder=B/"physical/accounts"/spec["id"]
        nav=pd.read_parquet(folder/"nav.parquet",columns=["trade_date","nav"])
        positions=pd.read_parquet(folder/"positions.parquet",columns=["trade_date","security_id","value"])
        positions=positions.loc[positions.value.gt(0)];keep=nav.trade_date.iloc[20:]
        counts=positions.groupby("trade_date").security_id.nunique().reindex(keep,fill_value=0)
        largest=positions.groupby("trade_date").value.max()/nav.set_index("trade_date").nav
        holdings.append(dict(label=spec["label"],cut=spec["cut"],mean_names=float(counts.mean()),max_name_weight=float(largest.reindex(keep).max())))
    hold=pd.DataFrame(holdings);hold.to_csv(B/"selected_holdings_characteristics.csv",index=False)
    actual_holdings="；".join(f"{label}平均持股数的五切分中位数{g.mean_names.median():.0f}只，观察到的最大单股净值权重{g.max_name_weight.max():.2%}" for label,g in hold.groupby("label"))
    save(B/"final_strategy.json",recipe)
    selectedtext=f"{pool}（{len(factors)}列）、{'+'.join(models) or '仅风格'}、X={recipe['input']}、Y={recipe['target']}、{recipe['training_policy']}、{chosen['allocation']}"
    mult=pd.read_csv(B/"multiplicity_diagnostic.csv")
    pvalues="本轮未替换控制方案" if selected=="control" else "；".join(
        f"{l}={mult.loc[mult.label.eq(l)&mult.variant.eq(selected),'p_familywise'].iloc[0]:.3f}" for l in ["close5d","open5d"])
    significance=("本轮未替换控制方案。" if selected=="control" else
        "相对控制的日均净收益增量，经本轮多重比较校正后未达到5%门槛；经济指标改善不等于已确认新的alpha。"
        if (mult.loc[mult.variant.eq(selected),"p_familywise"]>.05).all() else
        "部分标签达到本轮固定策略路径诊断的5%门槛，仍不能视为独立验证。")
    make_figures(plans,selected)
    oldreport=(P/"publication/PROJECT.md").read_text()
    data=oldreport[oldreport.index("## 2."):oldreport.index("## 3.")]
    data=data.replace("全市场61因子、6标签重新生成","全市场279候选因子、6标签").replace("原值、RankX、Z与Y转换重新生成","点时状态筛选，缺失Y不改变预测股票池")
    data=data.replace("原始异常保留，活动视图隔离坏柱","研究仅用至2024；原始异常保留，活动视图隔离坏柱")
    data=data.replace("除权除息日现金比例为$D_t$","除权除息日每股现金红利为$D_t$")
    data+="研究日表到2024-12-31；预测矩阵到12-30，避免次日执行越过冻结边界，末端未成熟Y保留缺失。研究行业信息有267期历史快照，模型行覆盖99.77%；只使用更新日≤快照日≤信号日的证监会大类，未知分类单列。供应商未提供独立修订版本。\n\n"
    data+="绩效归因另用中证官网沪深300全收益H00300，覆盖3,643个研究交易日。官方序列含2018-06-18休市记录，保留原档，先对齐实际交易收盘价再算收益，使休市期间变化计入下一交易区间。模型风险特征与原价格指数协议保持一致。\n\n"
    intro=r"""# A股横截面选股研究

## 1. 研究目标与结论

用收盘后可用的因子预测下一交易日起的五日收益，构建1亿元只多组合，检验预测、持仓和执行共同带来的收益。研究期2010–2024年，2006–2009年预热；2025–2026年不新增评估。保留区间曾被历史项目查看，不称为从未见过的独立验证。

本轮登记850个拟合、630个实盘约束账户，候选库279列；本轮确定的研究方案为 **@@SELECTED@@**。选型只适用于已登记候选及复用研究区间，不宣称全局最优或未来收益保证。

五切分净Sharpe中位数，所选close/open为@@SELECTED_SHARPE@@，控制为@@CONTROL_SHARPE@@。@@SIGNIFICANCE@@

@@AUDIT_SUMMARY@@

![图 1 信号、组合、成交与权益时序。](docs/figures/research_v82/workflow.png)

*图 1　t收盘后产生因子，t+1执行；真实现金、库存、权益与成交决定每日净值。*

"""
    body=r"""## 3. 因子池与XY预处理

279列由61列控制因子、32列价格结构、162列历史候选和24列新扩展组成，覆盖价值/质量代理、市值、动量、反转、波动、趋势、流动性和交易活跃度。真实财报增长、应计及经营现金流仍缺公告/修订版本，未将估值代理冒充这些数据。[完整公式目录](config/factor_catalog_v82.json)单独保存定义，不另写一份研究报告。控制因子遇不连续交易日重置；扩展使用有效成交观察窗口，市场回归排除跨多日配对。

例如动量为$§widetilde C_t/§widetilde C_{t-n}-1$，盈利收益率为$1/PE$，ROE代理为$PB/PE$；隔夜方差占比为$§sum gap^2/§sum(gap^2+intra^2)$；趋势终点偏离为$(§log C_t-§widehat{§log C_t})/§operatorname{Std}(§log C)$。滚动窗口只向后读取，未确认公司行动处重置。

**表 2　训练期低重合候选示例；2010–2019，每天最多抽128股测相关。**

@@EXAMPLES@@

218个扩展中，@@LOWCORR@@个与61列的最大抽样绝对秩相关低于0.90，低相关不代表有预测力。训练期覆盖率至少80%，依覆盖率、预设回看长度、名称的固定次序去冗余，得到197列（阈值0.90）、240列（0.98）。不按测试期IC筛选；因子池在2020前固定，滚动模型只更新模型训练窗口。

全表检查键、有限性与控制61列RankX逐值一致；双窗口实现交叉检查50,509,809个有限值、234次历史截断。另用独立标量公式对新增24列复算@@SCALAR_CELLS@@个有限值，覆盖5只股票、含北交所及公司行动连接；这属于抽查，不冒充全部因子单元逐个独立复算。

原始模型截面共@@CELLS@@个单元，填补前缺失@@MISSING@@个。X用当日合格截面有限值中位数填缺失，全缺填0。源inf保留顺序，有限估计器显式编码到有限极值外。RankX并列取平均秩；Z按当日均值/总体标准差计算，截断±3。raw保持单位，线性模型的惩罚尺度只由训练期估计。源值与模型矩阵分开保存，Y不填补。

$$
X_{i,t}^{rank}=2§frac{§operatorname{rank}(x_{i,t})-1}{N_t-1}-1,§qquad
Y_{i,t}^{median}=y_{i,t}-§operatorname{median}_{j:§operatorname{isfinite}(y_{j,t})}y_{j,t}.
$$

Y的z变换为$§operatorname{clip}((y-§mu_t^Y)/§sigma_t^Y,-3,3)$，rank变换在当日有限Y中按与RankX相同规则计算；z的零方差截面置0。所有Y统计只在标签成熟后进入训练，不进入当时的预测输入。

**表 3　XY配对对照，五切分净Sharpe中位数；其余模块一致。**

@@XY@@

这是Ridge的对照，不外推为所有模型的最优预处理。最终选型按完整策略净收益，不能只看IC。

@@XY_CONCLUSION@@

![图 3 训练因子强度能否延续。](docs/figures/research_v82/factor_bins.png)

*图 3　197列因子按训练期绝对平均IC分10组，方向只用训练期；在2020–2024、已知ADV≥5000万元的股票上评价。右图为条件五日毛收益差，留存标签覆盖统计；不含成本且持有期重叠，不能解释为策略净收益。*

@@BIN_CONCLUSION@@

## 4. 标签、模型与训练窗口

$$
y_t^{close5d}=§frac{§widetilde P_{t+6,14:55}}{§widetilde P_{t+1,14:55}}-1,§qquad
y_t^{open5d}=§frac{§widetilde O_{t+6}}{§widetilde O_{t+1}}-1.
$$

t收盘后形成因子，t+1入场，t+6同一时钟退出；另保留open/close/VWAP的1d与5d标签。统一t+7保守成熟，训练要求known_date严格早于模型切分日，按交易日历purge。无成交端点、跨价格段及未成熟Y保持缺失，不删除对应预测行。

五组训练始于2010，切分于2020/2021/2022/2023/2024年初，各自测试至2024年底。扩展、滚动5/8年按1/3/6个月更新，只纳入当时已经成熟的标签。五组测试重叠，中位数是研究稳健性描述，不是五份独立验证。

监督训练按日期等权，以平方误差为基准，CatBoost采用RMSE。四个规则打分基线先按成熟训练标签计算每日因子RankIC，再对训练日期取平均；方向等权使用sign(IC)，IC加权使用IC，按绝对权重和归一，分别作用于RankX和Z。正负号不读取测试期。旧模型字段training_ic在IC加权时存的是归一权重，独立审计另存原始训练IC，预测权重已核对公式。

$$
L(§theta)=§frac{1}{T}§sum_t§frac{1}{n_t}§sum_i§frac{(Y_{i,t}-f_§theta(X_{i,t}))^2}{2},§quad
w_j^{equal}=§frac{§operatorname{sign}(§overline{IC}^{train}_j)}{§sum_k§lvert§operatorname{sign}(§overline{IC}^{train}_k)§rvert},§quad
w_j^{IC}=§frac{§overline{IC}^{train}_j}{§sum_k§lvert§overline{IC}^{train}_k§rvert}.
$$

OLS用加权设计矩阵直接SVD，截断1e−8；Ridge加$0.01§lVert§beta§rVert_2^2/2$，Lasso加$2§times10^{-5}§lVert§beta§rVert_1$，ElasticNet系数4e−5、L1比例0.5。截距不惩罚，惩罚模型验KKT。RF/ExtraTrees为128树、深12、叶最少256、bootstrap比例0.1、每节点30变量、种子42。固定节点预算控制扩池计算量，也降低广池特征抽样比例；不能据此断言广池不存在更优参数。日期等权作用于bootstrap概率，单棵树有抽样误差。

XGBoost：300轮、深5、学习率0.035、min_child_weight=256、行/列采样0.75/0.8、L2=100。GBDT：240轮、31叶、深6、学习率0.04、叶最少256。CatBoost：240轮、深6、学习率0.04、L2=100、Bernoulli采样0.75。未按测试期early stopping或做大规模参数搜索。

**表 4　模型日均RankIC与对应净策略的五切分中位数；单元格为close/open。**

@@MODELS@@

RF/ET的净值列为两者等权秩组合，单个模型只报IC。61列提升树复用已审计IC，未按新账本重跑对应净值，不将跨家族胜出等同于扩池的纯收益。OLS旧截断正规方程不冒充新SVD对照。完整模型表另含流动性合格股票IC，避免将小股票预测优势误当作可兑现收益。

扩池的净策略对照：Ridge的61/197/279列分别为@@RIDGE_POOL@@；森林组合61/240/279列分别为@@FOREST_POOL@@，均按close/open列出。@@POOL_CONCLUSION@@

CatBoost的240/279列分别为@@CAT_POOL@@；两者差距较小，所选规模只按本轮完整策略的双标签规则确定，不能推出越多越好。XY和更新窗口只在Ridge上配对，未把局部最优设置直接移植给CatBoost。

**表 5　训练更新方式，固定197列Ridge及其他模块。**

@@SCHEDULES@@

@@SCHEDULE_CONCLUSION@@

## 5. 持仓与实盘约束

各模型输出先转当日截面秩；森林组合等权混合两模型秩。固定质量、低波、低beta先验，另设模型贡献m=0的账户对照。只多，无市场择时现金头。

$$
s_i=0.20m_i+0.25q_i-0.25v_i-0.30b_i,§qquad
§max_w§ §alpha^§top w-50w^§top§Sigma w-0.0015§lVert w-p§rVert_1.
$$

q为盈利/账面/销售收益率、ROE代理、净现金流/盈利代理均秩；v为总/下行/残差波动均秩；b为beta秩。$§Sigma$为60日残差方差对角项加市场单因子协方差，beta限于[-1,3]，日残差波动限于[0.5%,15%]、市场波动限于[0.3%,4%]。$§alpha=0.002§times rank(s)$，此处rank为候选袖内的对称秩。

资金1亿元，股票目标99%，五袖每日刷新一袖。每袖200候选，旧成员在400名内保留，股数变化≤10%不调。按已知状态排除ST/*ST、停牌、退市、上市不足30个自然日和ADV20不足5000万元的新买入。旧库存按真实状态、权益及终值处理；未成交目标继续维护，实际库存不强写成目标。

每袖每5个交易日重新决策，连续入选视为续持，缓冲和未成交可使个股实际持有超过5天。每袖权重和1、个股上限max(3%,1/n)、beta上限0.65，不可行时记录最小可行beta。等权、评分秩、市值/平方根市值偏好投影到相同个股及beta约束。行业QP在相同风险/换手目标上限制证监会大类权重≤当日信号池占比+10个百分点，不可行先解最小公共松弛并留痕。约束针对刷新袖；其他四袖、价格和未成交会使真实账户偏离。

**表 6　权重配对比较；相同模型、信号、费用和容量。**

@@WEIGHTS@@

@@WEIGHT_CONCLUSION@@ 实际暴露同时列出，便于识别现金变化对Sharpe的贡献。

close：14:45已知报价定量，14:50–14:55真实VWAP加不利价差及冲击成交。open：前收及确认行动定量，官方开盘价加成本成交；首5分钟量的5%是批准采用的竞价容量代理，不证明真实竞价量。统一窗口参与率5%、交易单位、T+1、涨跌停及部分成交。

印花税、过户费、经手/证管费按历史日期设置；券商净佣金2.313bp为合同假设，子订单最低5元。半价差至少2bp或半个报价单位；冲击按已知波动、ADV与累计成交量平方根估计，系数0.5。成交价格计成本一次，明细不重复扣费；未计投资者特定股息税。冲击和竞价假设仍待真实订单校准。

按每日收盘市值计净值：旧持股先承担close→open，开盘后实际库存承担open→close，新权重不得倒用于隔夜收益。现金、持股、应收权益及每袖归因独立核对总账；分红和送转只记一次。

## 6. 完整策略及结论

**表 7　1亿元只多净收益；五切分中位数与范围，回撤为五组最坏值。**

@@FINAL@@

最长的2020–2024连续账户为@@CONTINUOUS@@。五切分中位数不等于这条五年连续业绩。

@@ACTUAL_HOLDINGS@@。候选数与实际持股数不同；此处去掉前20个建仓日，期末未强制清仓。

原协议要求两标签Sharpe中位数均提高，各至少4/5切分改善，最坏回撤不增加；通过后按两标签较低的Sharpe中位数排序。代码原先只检验配对差值中位数，最终选型已额外要求实际Sharpe中位数提高，只收紧不放松，原结果保留。未通过保留控制。最终设置：@@RECIPE@@。各模块最好的设置未经联合回测不能直接拼接。

![图 4 连续净值与回撤。](docs/figures/research_v82/final_nav.png)

*图 4　2020切分的2020–2024连续账户，从现金起步、不按年度重置；展示控制、所选及仅风格账户。期末库存按收盘价计值，未假设全部清仓成交。*

![图 5 非重叠年度收益。](docs/figures/research_v82/annual_returns.png)

*图 5　同一连续账户按自然年分解，保留真实年初市值，用于检查是否依赖单一年份。*

2024年贡献最大，2020年两标签的年度收益都为负；这些结果不能概括成每年稳定盈利。

**表 8　2020切分连续账户的收益归因；α为252倍日均回归截距，HAC滞后20日。**

@@ATTRIBUTION@@

市场因子使用含分红的官方全收益；风格因子为同切分已扣费的仅风格账户。回归描述风险和风格暴露，不能直接证明模型带来因果alpha；指数未计基金费及跟踪误差，双方股息按投资者特定税前口径比较。

**表 9　所选策略执行压力：五切分、两标签，信号与目标生成规则固定。**

@@STRESS@@

压力情景不参与选型。保留控制时复核已封板的20个原账户，否则新跑20个账户；冲击加倍和容量收紧均继续维护部分成交及真实库存。成交改变资金和持股，后续目标股数会随真实账本演化，不强行固定为基准订单。

Sharpe按252交易日、零无风险利率，CAGR按自然时间，Calmar=CAGR/最大回撤。年换手为日均买卖两边成交额/调仓前资金市值再乘252；暴露去掉前20个建仓日，净值指标使用全段。本轮63方案共同用20日循环区块、2000次、种子42评价相对控制收益，多重比较校正p值：@@PVALUES@@。该诊断考虑本轮策略相关性，不能消除此前反复研究或非平稳市场的影响。

全部登记案例、失败尝试、成熟日、哈希、预测与账本留存在本轮证据目录。[完整配对统计](data/processed/a_share_research_v82/paired_summary.csv)与[有效设置及账户结果](data/processed/a_share_research_v82/accounts_resolved.csv)用于逐项复核。公开源可用日期、单市场因子风险近似和成交假设仍是边界；2025–2026继续冻结，待方案审核再决定是否追加评估。
"""
    body=body.replace("§",chr(92))
    report=intro+data+body
    values=dict(SELECTED=selected,SELECTED_SHARPE=pair(selected),CONTROL_SHARPE=pair("control"),SIGNIFICANCE=significance,AUDIT_SUMMARY=audit_text,EXAMPLES=examples,LOWCORR=str(int((diversity.max_abs_base_rank_corr<.9).sum())),
        CELLS=f"{cells:,}",MISSING=f"{missing:,}",XY=xytable,MODELS=modeltable,SCHEDULES=scheduletable,
        WEIGHTS=weighttable,FINAL=finaltable,RECIPE=selectedtext,PVALUES=pvalues,ATTRIBUTION=attrtable,STRESS=stresstable,BIN_CONCLUSION=bin_conclusion,ACTUAL_HOLDINGS=actual_holdings,SCALAR_CELLS=f"{scalar['checked_finite_values']:,}",CONTINUOUS=continuous_text)
    values.update(XY_CONCLUSION="\n\n".join(local_conclusion([p+"_ridge",p+"_Xraw",p+"_Xz",p+"_Yraw",p+"_Yz",p+"_Yrank"],p+"_ridge",scope) for p,scope in [("base61","61列Ridge子对照"),("prune90","197列Ridge子对照")]),
        RIDGE_POOL="；".join(pair(v) for v in ["base61_ridge","prune90_ridge","full_ridge"]),
        FOREST_POOL="；".join(pair(v) for v in ["control","prune98_forest","full_forest"]),
        CAT_POOL="；".join(pair(v) for v in ["prune98_catboost","full_catboost"]),
        POOL_CONCLUSION=local_conclusion(["control","prune98_forest","full_forest"],"control","森林扩池子对照"),
        SCHEDULE_CONCLUSION=local_conclusion(["prune90_ridge"]+[f"{mode}_{n}m" for mode in ["expanding","rolling5","rolling8"] for n in [1,3,6]],"prune90_ridge"),
        WEIGHT_CONCLUSION=local_conclusion(["control"]+["weights_"+v for v in ["equal","rank","float_cap","sqrt_float_cap","industry_risk"]],"control"))
    for k,v in values.items():report=report.replace("@@"+k+"@@",v)
    require("@@" not in report,"Unfilled template")
    (ROOT/"PROJECT.md").write_text(report)
    required=list(dict.fromkeys(factors+effective["style_factor_columns"]+effective["construction_factor_columns"]))
    (ROOT/"config/final_factor_columns_v82.yaml").write_text(yaml.safe_dump(dict(factor_columns=factors,
        style_factor_columns=effective["style_factor_columns"],construction_factor_columns=effective["construction_factor_columns"],
        required_signal_factor_columns=required,candidate_library_columns=279,selected=len(factors)),sort_keys=False))
    current=yaml.safe_load((ROOT/"config/current_research.yaml").read_text())
    current.update(version="modular_research_v82",status="RESEARCH_ONLY_PENDING_REVIEW",active_research_entry="scripts/run_modular_v82.py",
        active_execution_entry="scripts/run_modular_v82.py",active_research_protocol="config/research_v82.yaml",daily=str((B/"daily").relative_to(ROOT)),
        protocol_resolution="config/effective_protocol_v82.yaml",
        prepared=str((B/"inputs").relative_to(ROOT)),factor_columns="config/final_factor_columns_v82.yaml",factor_count=len(factors),candidate_factor_count=279,
        models=models,selected_strategy=recipe,delivery_release=str((B/"delivery_release.json").relative_to(ROOT)),report_evidence=str(B.relative_to(ROOT)),
        report_publisher="scripts/publish_modular_v82.py",report_renderer="scripts/render_modular_v82.js",production_approved=False)
    current["holdout"].update(outcome_evaluation_enabled=False,model_fitting_enabled=False,model_selection_enabled=False,evaluation_completed=False)
    current.update(logical_data_release=str((B/"daily_acceptance.json").relative_to(ROOT)),release=str((B/"factor_acceptance.json").relative_to(ROOT)),
        source_data_release=str((P/"data_acceptance.json").relative_to(ROOT)),benchmark_total_return=str((B/"benchmark_total_return/csi300_total_return.parquet").relative_to(ROOT)))
    current["selected_strategy"]={k:v for k,v in recipe.items() if k!="factor_columns"}
    current["selected_strategy"]["factor_columns_ref"]="config/final_factor_columns_v82.yaml"
    current.pop("selected_depth",None)
    if any(model in ["rf","extratrees"] for model in models):current["selected_depth"]=12
    (ROOT/"config/current_research.yaml").write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    (ROOT/"README.md").write_text("# A股横截面选股研究\n\n[研究报告](PROJECT.md) · [公式与图片阅读版](docs/PROJECT.html)\n\n279列候选因子、滞后收益标签、1亿元只多、分钟成交与实际权益账本。本轮研究方案："+selected+"。\n\n研究截至2024年底，2025–2026不新增评估，历史查看记录如实保留。本地数据与模型不上传Git。\n\n已封板入口只验证哈希：PYTHONPATH=src:scripts .venv/bin/python scripts/run_current_research.py --phase audit\n")
    subprocess.run(["node","scripts/render_modular_v82.js","/tmp/quant-report-math/node_modules"],cwd=ROOT,check=True)
    save(B/"publication_acceptance.json",dict(status="PASS",selected=selected,report_sha256=sha256(ROOT/"PROJECT.md"),source_sha256=sha256(__file__),holdout_accessed=False))

def make_figures(plans,selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import YearLocator,DateFormatter
    from matplotlib.patches import FancyBboxPatch
    from matplotlib import font_manager
    figs=ROOT/"docs/figures/research_v82";figs.mkdir(parents=True,exist_ok=True)
    font=Path(os.environ.get("QUANT_REPORT_CJK_FONT","/tmp/quant-report-font.otf"))
    if font.exists():font_manager.fontManager.addfont(str(font))
    fonts={f.name for f in font_manager.fontManager.ttflist}
    cn=next((n for n in ["Noto Sans CJK SC","Noto Sans CJK JP","WenQuanYi Zen Hei"] if n in fonts),"DejaVu Sans")
    fig,ax=plt.subplots(figsize=(12,5.8));ax.set(xlim=(0,12),ylim=(0,6));ax.axis("off")
    boxes=[(0,3.5,"① 数据与公司行动","日线、五分钟、历史状态\n原价与实际权益分开入账"),
           (4.15,3.5,"② 收盘后预测","279候选 → 已选因子、X、模型\n预测秩 + 固定质量/风险评分"),
           (8.3,3.5,"③ 下一交易日目标","1亿元、99%股票预算、五袖\n个股/Beta约束、换手惩罚、缓冲"),
           (8.3,.4,"④ 真实成交约束","开盘 / 14:50–14:55\n历史费用、容量、冲击、部分成交"),
           (4.15,.4,"⑤ 原价权益账本","每袖、每股、现金、锁定/应收权益\n分红送转一次；配股实付现金"),
           (0,.4,"⑥ 每日收盘净值","旧股承担隔夜；成交后持股承担日内\nSharpe / CAGR / Calmar与归因")]
    for x,y,title,detail in boxes:
        ax.add_patch(FancyBboxPatch((x+.06,y),3.55,1.9,boxstyle="round,pad=.04",fc="#edf4f8",ec="#648da3"))
        ax.text(x+1.83,y+1.42,title,ha="center",va="center",fontfamily=cn,color="#174c6e",fontsize=11)
        ax.text(x+1.83,y+.68,detail,ha="center",va="center",fontfamily=cn,fontsize=9.5,linespacing=1.65)
    for a,b in [((3.68,4.45),(4.14,4.45)),((7.83,4.45),(8.29,4.45)),((10.13,3.45),(10.13,2.35)),
                ((8.29,1.35),(7.83,1.35)),((4.14,1.35),(3.68,1.35))]:
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=1.7,color="#46768a"))
    ax.annotate("",xy=(5.98,2.35),xytext=(1.83,3.45),arrowprops=dict(arrowstyle="->",lw=1.2,linestyle="--",color="#a46c28"))
    ax.text(3.7,3.15,"原价 / 权益条款",ha="center",fontfamily=cn,fontsize=9,color="#a46c28",bbox=dict(facecolor="white",edgecolor="none",pad=1))
    ax.text(6,.08,"每日循环：真实现金、库存与未成交目标进入下一次决策",ha="center",fontfamily=cn,fontsize=9,color="#526775")
    ax.text(6,5.72,"t收盘后可得 → t+1执行；5d标签到t+6，保守t+7成熟",ha="center",fontfamily=cn,fontsize=13,color="#344f61")
    fig.tight_layout();fig.savefig(figs/"workflow.png",dpi=170,bbox_inches="tight");plt.close(fig)
    dec=pd.read_csv(B/"factor_decile_summary.csv");fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for label,g in dec.groupby("label"):
        axes[0].plot(g.bin,g.rank_ic,"o-",label=label);axes[1].plot(g.bin,100*g.conditional_gross_spread_5d,"o-",label=label)
    axes[0].set_ylabel("Liquid-universe daily RankIC");axes[1].set_ylabel("Conditional 5d gross spread (%)")
    for ax in axes:ax.set_xlabel("Increasing TRAIN |IC| bin");ax.set_xticks(range(1,11));ax.axhline(0,color="gray",lw=.6);ax.legend()
    fig.tight_layout();fig.savefig(figs/"factor_bins.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,6.2),sharex="col")
    for col,label in enumerate(["close5d","open5d"]):
        for v in dict.fromkeys(["control",selected,"prior_only"]):
            s=next(s for s in plans if s["variant82"]==v and s["label"]==label and s["cut"]=="2020-01-01")
            nav=pd.read_parquet(B/"physical/accounts"/s["id"]/"nav.parquet")
            dates=pd.to_datetime(nav.trade_date);peak=np.maximum.accumulate(np.r_[1e8,nav.nav])[1:]
            axes[0,col].plot(dates,nav.nav/1e8,label=v);axes[1,col].plot(dates,nav.nav/peak-1,label=v)
        benchmark=pd.read_parquet(B/"benchmark_total_return/csi300_total_return.parquet")
        benchmark=benchmark.loc[benchmark.trade_date.ge("2020-01-01")]
        axes[0,col].plot(pd.to_datetime(benchmark.trade_date),(1+benchmark.total_return).cumprod(),"--",color="gray",label="CSI300 total return (no fund costs)")
        axes[0,col].set_xlim(pd.Timestamp("2020-01-01"),pd.Timestamp("2024-12-31"))
        axes[1,col].xaxis.set_major_locator(YearLocator())
        axes[1,col].xaxis.set_major_formatter(DateFormatter("%Y"))
        axes[0,col].set_title(label);axes[0,col].legend(fontsize=7);axes[0,col].set_ylabel("Net NAV");axes[1,col].set_ylabel("Drawdown")
    fig.tight_layout();fig.savefig(figs/"final_nav.png",dpi=160);plt.close(fig)
    annual=pd.read_csv(B/"annual_results.csv");g=annual.loc[annual.cut.eq("2020-01-01")&annual.variant.eq(selected)]
    heat=g.pivot(index="label",columns="year",values="total_return");fig,ax=plt.subplots(figsize=(9,2.2));lim=max(.05,float(abs(heat).to_numpy().max()))
    im=ax.imshow(heat,cmap="RdYlGn",vmin=-lim,vmax=lim,aspect="auto");ax.set_xticks(range(len(heat.columns)),heat.columns);ax.set_yticks(range(len(heat.index)),heat.index)
    for i in range(len(heat.index)):
        for j in range(len(heat.columns)):ax.text(j,i,f"{heat.iloc[i,j]:.1%}",ha="center",va="center")
    ax.set_title("Selected strategy: annual net returns");fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(figs/"annual_returns.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
