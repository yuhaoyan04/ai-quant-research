"""One concise report: original data/protocol plus the latest training-alignment evidence."""
import json,os,re,subprocess
from pathlib import Path
import numpy as np,pandas as pd,yaml
from quant_research.strict_integrity import require,sha256
from quant_research.performance_attribution_v82 import hac_regression
from train_alignment_v84 import B,CONTROL as PARENT,ROOT,save
from quant_research.training_alignment_v84 import parameters
LABELS=["close5d","open5d"]
DISPLAY={"control":"V82全市场训练对照","liquid_rmse":"原始流动性筛选＋RMSE","liquid_huber":"相同样本＋Huber","liquid_cost":"相同样本＋成本目标"}

def markdown(headers, rows):
    return pd.DataFrame(rows, columns=headers).to_markdown(index=False, disable_numparse=True)


def selected_characteristics(selected_specs):
    rows = []
    for s in selected_specs:
        folder = B / "physical/accounts" / s["id"]
        n = pd.read_parquet(folder / "nav.parquet")
        p = pd.read_parquet(folder / "positions.parquet")
        eligible = n.trade_date.iloc[20:]
        counts = p.loc[p.shares.gt(0)].groupby("trade_date").security_id.nunique().reindex(eligible, fill_value=0)
        largest = p.groupby("trade_date").value.max()/n.set_index("trade_date").nav
        rows.append(dict(label=s["label"], cut=s["cut"], mean_names=float(counts.mean()), max_name_weight=float(largest.reindex(eligible).max())))
    frame = pd.DataFrame(rows); frame.to_csv(B / "selected_holdings_characteristics.csv", index=False)
    return "；".join(f"{label}平均持股数的五切分中位数{g.mean_names.median():.0f}只，观察到的最大单股净值权重{g.max_name_weight.max():.2%}" for label, g in frame.groupby("label"))


def attribution(selected_specs):
    benchmark = pd.read_parquet(PARENT / "benchmark_total_return/csi300_total_return.parquet").set_index("trade_date").total_return
    benchmark.index = pd.DatetimeIndex(benchmark.index).as_unit("ns"); rows = []
    for s in selected_specs:
        n = pd.read_parquet(B / "physical/accounts" / s["id"] / "nav.parquet")
        prior = pd.read_parquet(PARENT / "physical/accounts" / f'modular82__{s["label"]}__{s["cut"][:4]}__prior_only' / "nav.parquet")
        require(n.trade_date.equals(prior.trade_date), "Attribution calendar differs")
        index = pd.DatetimeIndex(pd.to_datetime(n.trade_date)).as_unit("ns")
        market = benchmark.reindex(index).to_numpy(); y = n["return"].to_numpy()
        capm = hac_regression(y, market, 20)
        style = hac_regression(y, np.column_stack([market, prior["return"].to_numpy()]), 20)
        rows.append(dict(label=s["label"], cut=s["cut"], market_beta=capm["beta"][0],
            market_alpha_annual=capm["alpha_annual_arithmetic"], market_alpha_t=capm["alpha_t_hac"],
            style_adjusted_alpha_annual=style["alpha_annual_arithmetic"], style_adjusted_alpha_t=style["alpha_t_hac"]))
    frame = pd.DataFrame(rows); frame.to_csv(B / "selected_performance_attribution.csv", index=False)
    return frame


def figures(selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    dest = ROOT / "docs/figures/research_v84"; dest.mkdir(parents=True, exist_ok=True)
    paths = {"V82": lambda l: PARENT / "physical/accounts" / f"modular82__{l}__2020__full_catboost",
             "Selected": lambda l: B / "physical/accounts" / f"alignment84__{l}__2020__{selected}"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex="col")
    fig2, ax2 = plt.subplots(1, 2, figsize=(13, 4))
    for j, label in enumerate(LABELS):
        for k, (name, path) in enumerate(paths.items()):
            f = pd.read_parquet(path(label) / "nav.parquet"); d = pd.to_datetime(f.trade_date)
            wealth = f.nav.to_numpy()/1e8; dd = 1-wealth/np.maximum.accumulate(np.r_[1., wealth])[1:]
            axes[0,j].plot(d, wealth, label=name, linewidth=1.6)
            axes[1,j].plot(d, -100*dd, label=name, linewidth=1.1)
            years = sorted(d.dt.year.unique()); r = []
            for year in years:
                ix = np.flatnonzero(d.dt.year.eq(year)); opening = 1e8 if ix[0]==0 else f.nav.iloc[ix[0]-1]
                r.append(100*(f.nav.iloc[ix[-1]]/opening-1))
            ax2[j].bar(np.arange(len(years))+(k-.5)*.35, r, width=.35, label=name)
            ax2[j].set_xticks(np.arange(len(years)), years)
        axes[0,j].set_title(label); axes[0,j].set_ylabel("NAV / initial capital")
        axes[1,j].set_ylabel("Drawdown (%)"); axes[0,j].legend()
        axes[1,j].set_xlim(pd.Timestamp("2020-01-01"), pd.Timestamp("2024-12-31"))
        axes[1,j].xaxis.set_major_locator(mdates.YearLocator()); axes[1,j].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax2[j].set_title(label); ax2[j].set_ylabel("Calendar-year net return (%)"); ax2[j].legend()
    for ax in axes.ravel(): ax.grid(alpha=.2)
    for ax in ax2: ax.axhline(0, color="gray", linewidth=.7)
    for f, name in [(fig, "final_nav.png"), (fig2, "annual_returns.png")]:
        f.tight_layout(); f.savefig(dest/name, dpi=150); plt.close(f)


def main():
    for stage in ['model_audit','accounts','analysis','diagnostic','stress']:
        require(json.loads((B/f'{stage}_acceptance.json').read_text())['status']=='PASS','Incomplete '+stage)
    from describe_alignment_v84 import main as describe
    describe()
    selected=json.loads((B/'selection.json').read_text())['selected'];summary=pd.read_csv(B/'paired_summary.csv');ic=pd.read_csv(B/'model_diagnostics.csv')
    plan=json.loads((B/'plan.json').read_text());chosen=[s for s in plan['specs'] if s['variant84']==selected]
    final_name='full_catboost' if selected=='control' else 'catboost_'+selected
    pair=lambda v,key='sharpe_median': ' / '.join(f"{summary.loc[summary.variant.eq(v)&summary.label.eq(l),key].iloc[0]:.3f}" for l in LABELS)
    rows=[]
    for variant in ['control','liquid_rmse','liquid_huber','liquid_cost']:
        g=summary.loc[summary.variant.eq(variant)]
        liq=' / '.join(f"{ic.loc[ic.variant.eq(variant)&ic.label.eq(l),'liquid_rank_ic'].median():.4f}" for l in LABELS)
        gross=' / '.join(f"{summary.loc[summary.variant.eq(variant)&summary.label.eq(l),'mean_gross_median'].iloc[0]:.1%}" for l in LABELS)
        rows.append([DISPLAY[variant],liq,pair(variant),pair(variant,'annual_turnover_median'),gross,'固定对照' if variant=='control' else '通过' if g.passed.all() else '未通过'])
    table=markdown(['训练改动','流动性RankIC close/open','净Sharpe close/open','年换手 close/open','暴露 close/open','双标签门槛'],rows)
    mult=pd.read_csv(B/'multiplicity_diagnostic.csv')
    conclusion='无候选同时通过预设门槛，保留V82；不以单个切分或IC改善升级。' if selected=='control' else DISPLAY[selected]+'通过双标签经济门槛，作为本轮研究候选；本轮多重比较p值（close/open）为'+' / '.join(f"{mult.loc[mult.variant.eq(selected)&mult.label.eq(l),'p_familywise'].iloc[0]:.3f}" for l in LABELS)+'，仍不称独立验证。'
    report=(PARENT/'publication/PROJECT.md').read_text()
    for n in [9,8,7,6]:report=report.replace(f'**表 {n}　',f'**表 {n+1}　')
    section='### 训练股票池与目标的匹配\n\n'
    section+='V83的12项组合/模型混合对照未稳健升级，原档保留。本轮V84新增30次CatBoost拟合及40个账户，其他模块固定。三个新方案共用当时原始ADV20≥5000万元、σ20有限且为正的成熟训练样本；缺失流动性不填补后判合格。RankX仍在完整当日合格截面计算，预测不按未来标签缺失删股。\n\n'
    section+='原始Y仍为t+1到t+6收益。三个方案分别采用原中位数Y＋RMSE、相同Y＋Huber（δ=0.05）、相同RMSE＋成本目标。每日训练权重相等，其余240轮、深6、学习率0.04、L2=100、seed42不变。Huber沿用原生零初始化，RMSE从均值初始化，对照包含此差异；对象的全部有效参数另存。成本代理仅用已知数据、代表性子订单50万元，不读取未来分钟量。\n\n'
    section+=r'$$'+'\n'+r'c_{i,t}=\operatorname{clip}(\sigma_{20,i,t},0.005,0.15)\sqrt{500000/\operatorname{ADV}_{20,i,t}},\quad Y^c_{i,t}=Y^{median}_{i,t}-(c_{i,t}-\operatorname{median}_{j\in L_t}c_{j,t}).'+'\n$$\n\n'
    section+=r'L为当日已知的流动性合格截面，成本中位数不依赖未来Y；代理只含冲击并只改变学习目标，税费/价差仍按原账本计算，不重复扣费。Huber取$e=Y-f(X)$；$|e|\le\delta$时$l=e^2/2$，否则$l=\delta|e|-\delta^2/2$，δ按收益率单位固定。'+'\n\n'
    section+='**表 6　训练域/目标配对，五切分中位数；IC在相同原始流动性合格股票上计算。**\n\n'+table+'\n\n'
    section+='升级门槛沿用V83：两标签中位Sharpe各提高≥0.02、各赢4/5组、最坏回撤和中位CAGR不变差、每组平均暴露≥90%，中位暴露至多降1个百分点。'+conclusion+'\n\n'
    report=report.replace('## 5. 持仓与实盘约束',section+'## 5. 持仓与实盘约束')
    report=report.replace('本轮登记850个拟合、630个实盘约束账户，候选库279列；本轮确定的研究方案为 **full_catboost**。',f'V82登记850个拟合、630个账户；本轮V84新增30拟合、40账户，候选库仍为279列，当前研究方案为 **{final_name}**。')
    report=report.replace('630个账户的独立账本差异均小于0.000001元，10个控制账户净值逐值重现。','本轮模型的训练样本、目标、日期权重和最终损失均独立复核；40个新增账户通过账本复算，10个控制账户精确重现V82。')
    audits=json.loads((B/'model_audit_acceptance.json').read_text())['results']
    proof=f"本轮30模型共重放{sum(a['checked_predictions'] for a in audits)/1e8:.3f}亿条float32预测，误差为0；训练损失独立复算的最大差异{max(a['loss_error'] for a in audits):.2e}。"
    report=re.sub(r'850模型共重放.*?逐值一致；',proof,report)
    report=report.replace('**表 4　模型日均RankIC与对应净策略的五切分中位数；单元格为close/open。**','**表 4　V82模型日均RankIC与净策略五切分中位数；单元格为close/open。**')
    report=report.replace('**表 7　权重配对比较；相同模型、信号、费用和容量。**','**表 7　V82权重配对；固定61列森林组合、费用与容量。**')
    report=report.replace('CatBoost采用RMSE','V82 CatBoost采用RMSE，本轮训练损失见表6')
    characteristics=selected_characteristics(chosen);attr=attribution(chosen)
    if selected!='control':
        report=report.replace('五切分净Sharpe中位数，所选close/open为1.334 / 1.335，控制为1.222 / 1.156。',f'五切分净Sharpe中位数，当前close/open为{pair(selected)}，V82全市场Cat固定对照为{pair("control")}。')
        report=report.replace('相对控制的日均净收益增量，经本轮多重比较校正后未达到5%门槛；经济指标改善不等于已确认新的alpha。','当前仅通过研究区间经济门槛；本轮多重比较p值见表6，不直接宣称发现独立alpha。')
        report=re.sub(r'原协议要求两标签Sharpe中位数均提高.*?未通过保留控制。','本轮按表6预设门槛升级；原V82/V83完整结果与失败候选保留。',report)
        report=re.sub(r'最终设置：full（279列）.*?各模块最好的设置未经联合回测不能直接拼接。',f'最终设置：{final_name}；279列RankX、静态CatBoost、表6所选训练范围与损失、原五袖风险/换手优化。各模块局部最优未经联合回测不能直接拼接。',report)
        accounts=pd.read_csv(B/'accounts.csv');continuous=accounts.loc[accounts.variant84.eq(selected)&accounts.cut.eq('2020-01-01')]
        text='；'.join(f'{r.label}：Sharpe {r.sharpe:.3f}、CAGR {r.cagr:.2%}、回撤{r.max_drawdown:.2%}' for r in continuous.sort_values('label').itertuples())
        report=re.sub(r'最长的2020–2024连续账户为.*?五切分中位数不等于这条五年连续业绩。','最长的2020–2024连续账户为'+text+'。五切分中位数不等于这条五年连续业绩。',report)
        report=re.sub(r'close5d平均持股数的五切分中位数.*?候选数与实际持股数不同',characteristics+'。候选数与实际持股数不同',report)
        final=[]
        for v in ['control',selected]:
            for label in LABELS:
                r=summary.loc[summary.variant.eq(v)&summary.label.eq(label)].iloc[0]
                final.append(['V82' if v=='control' else final_name,label,f'{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]',f'{r.cagr_median:.2%}',f'{r.calmar_median:.3f}',f'{r.max_drawdown_max:.2%}',f'{r.annual_turnover_median:.1f}'])
        ft=markdown(['方案','标签','净Sharpe中位数 [最小, 最大]','CAGR中位数','Calmar中位数','最坏回撤','年换手'],final)
        report=re.sub(r'(\*\*表 8　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+',lambda m:m[1]+ft+'\n',report)
        ar=[[final_name,r.label,f'{r.market_beta:.2f}',f'{r.market_alpha_annual:.2%}',f'{r.market_alpha_t:.2f}',f'{r.style_adjusted_alpha_annual:.2%}',f'{r.style_adjusted_alpha_t:.2f}'] for r in attr.loc[attr.cut.eq('2020-01-01')].itertuples()]
        at=markdown(['方案','标签','市场β','市场调整α','HAC t','再控制风格α','HAC t'],ar)
        report=re.sub(r'(\*\*表 9　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+',lambda m:m[1]+at+'\n',report)
        st=pd.DataFrame([dict(r['result'],label=r['label'],scenario=r['scenario']) for r in json.loads((B/'stress_acceptance.json').read_text())['rows']]);sr=[]
        for (label,scenario),g in st.groupby(['label','scenario']):sr.append([label,'参与率1%' if scenario=='capacity_one_percent' else '冲击系数1.0',f'{g.sharpe.median():.3f} [{g.sharpe.min():.3f}, {g.sharpe.max():.3f}]',f'{g.max_drawdown.max():.2%}',f'{g.mean_gross.median():.1%}'])
        tt=markdown(['标签','固定压力条件','净Sharpe中位数 [最小, 最大]','最坏回撤','实际暴露中位数'],sr)
        report=re.sub(r'(\*\*表 10　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+',lambda m:m[1]+tt+'\n',report)
        figures(selected);report=report.replace('docs/figures/research_v82/final_nav.png','docs/figures/research_v84/final_nav.png').replace('docs/figures/research_v82/annual_returns.png','docs/figures/research_v84/annual_returns.png')
        report=report.replace('展示控制、所选及仅风格账户','展示V82固定对照与本轮所选账户').replace('2024年贡献最大，2020年两标签的年度收益都为负；这些结果不能概括成每年稳定盈利。','图5拆分连续账户的年度贡献，不能概括成每年稳定盈利。')
        report=report.replace('本轮63方案共同用20日循环区块、2000次、种子42评价相对控制收益，多重比较校正p值：close5d=0.935；open5d=0.336。','V84的3个候选用20日循环区块、2000次、种子84共同评价相对V82的收益增量，p值见表6。')
        if selected=='liquid_huber':report=report.replace('CatBoost：240轮','当前所选Cat采用Huber（δ=0.05），其余与V82参数相同。CatBoost：240轮')
    report=report.replace('本轮63方案共同用','V82原63方案共同用').replace('data/processed/a_share_research_v82/paired_summary.csv','data/processed/a_share_research_v84/paired_summary.csv').replace('data/processed/a_share_research_v82/accounts_resolved.csv','data/processed/a_share_research_v84/accounts.csv')
    require(len(report.splitlines())<=300 and len(report)<=19000,'Concise report budget exceeded');(ROOT/'PROJECT.md').write_text(report)
    settings=dict(chosen[0],name=final_name,input='rank',training_policy='static',factor_count=279,
        training_population='full_market' if selected=='control' else 'native_liquid',training_parameters=parameters('liquid_rmse' if selected=='control' else selected),
        training_target='median_minus_centered_exante_impact' if selected=='liquid_cost' else 'median',production_approved=False)
    save(B/'final_strategy.json',settings);(ROOT/'config/final_strategy_v84.yaml').write_text(yaml.safe_dump(settings,sort_keys=False,allow_unicode=True))
    current=yaml.safe_load((ROOT/'data/processed/a_share_research_v83/publication/config/current_research.yaml').read_text())
    current.update(version='training_alignment_v84',active_research_entry='scripts/run_training_alignment_v84.py',active_execution_entry='scripts/run_training_alignment_v84.py',
        active_research_protocol='config/training_alignment_v84.yaml',selected_strategy=settings,delivery_release=str((B/'delivery_release.json').relative_to(ROOT)),
        report_evidence=str(B.relative_to(ROOT)),report_publisher='scripts/publish_alignment_v84.py',report_renderer='scripts/render_alignment_v84.js',protocol_resolution='config/final_strategy_v84.yaml')
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    (ROOT/'README.md').write_text((PARENT/'publication/README.md').read_text().replace('研究方案：full_catboost','研究方案：'+final_name))
    subprocess.run(['node','scripts/render_alignment_v84.js',os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    save(B/'publication_acceptance.json',dict(status='PASS',selected=selected,final_strategy=final_name,source_sha256=sha256(__file__),report_sha256=sha256(ROOT/'PROJECT.md'),holdout_accessed=False))
    print('Published',final_name,len(report.splitlines()),'lines',flush=True)


if __name__=='__main__':main()


