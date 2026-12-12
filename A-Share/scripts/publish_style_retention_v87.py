"""Concise current protocol plus candidate-pool mapping evidence and per-clock research traces."""
import json,os,re,subprocess
from pathlib import Path
import numpy as np,pandas as pd,yaml
from quant_research.strict_integrity import require,sha256
from quant_research.performance_attribution_v82 import hac_regression
from research_style_retention_v87 import B,CONTROL as PARENT,ROOT,save,source_folder
LABELS=["close5d","open5d"]
POLICY={"full":"全范围秩","pool_rank":"池内秩/全部保留","amplitude":"零保留/残差幅度","retain25":"保留25%重合","retain50":"保留50%重合","retain75":"保留75%重合"}
def display(v):
    if v=="control":return "V82固定对照"
    family,policy=v.split("_",1)
    return ("分时点参考" if family=="reference" else "Huber")+" / "+POLICY[policy]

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


def figures(clock,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    dest=ROOT/'docs/figures/research_v87';dest.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(13,7),sharex='col');fig2,axs=plt.subplots(1,2,figsize=(13,4))
    for j,label in enumerate(LABELS):
        curves=[('V82','control'),('Clock reference','reference_full')]
        if selected not in ['control','reference_full']:curves.append(('Default candidate',selected))
        if clock[label] not in [v for _,v in curves]:curves.append(('Clock challenger',clock[label]))
        width=.8/len(curves)
        for k,(name,variant) in enumerate(curves):
            f=pd.read_parquet(B/'physical/accounts'/f'overlap87__{label}__2020__{variant}'/'nav.parquet');d=pd.to_datetime(f.trade_date)
            nav=f.nav.to_numpy()/1e8;dd=1-nav/np.maximum.accumulate(np.r_[1,nav])[1:]
            axes[0,j].plot(d,nav,label=name,linewidth=1.4);axes[1,j].plot(d,-100*dd,linewidth=1.2)
            years=sorted(d.dt.year.unique());annual=[]
            for y in years:
                ix=np.flatnonzero(d.dt.year.eq(y));opening=1e8 if ix[0]==0 else f.nav.iloc[ix[0]-1];annual.append(100*(f.nav.iloc[ix[-1]]/opening-1))
            axs[j].bar(np.arange(len(years))+(k-(len(curves)-1)/2)*width,annual,width=width,label=name);axs[j].set_xticks(range(len(years)),years)
        axes[0,j].set_title(label);axes[0,j].set_ylabel('NAV / initial capital');axes[1,j].set_ylabel('Drawdown (%)');axes[0,j].legend(fontsize=9)
        axes[1,j].set_xlim(pd.Timestamp('2020-01-01'),pd.Timestamp('2024-12-31'));axes[1,j].xaxis.set_major_locator(mdates.YearLocator());axes[1,j].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        axs[j].set_title(label);axs[j].set_ylabel('Calendar-year net return (%)');axs[j].axhline(0,color='gray',linewidth=.7);axs[j].legend(fontsize=9)
    for ax in axes.ravel():ax.grid(alpha=.2)
    for f,name in [(fig,'final_nav.png'),(fig2,'annual_returns.png')]:f.tight_layout();f.savefig(dest/name,dpi=150);plt.close(f)


def retention_figure(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,6),sharex=True)
    policies=['amplitude','retain25','retain50','retain75','pool_rank'];levels=[0,.25,.5,.75,1]
    for j,label in enumerate(LABELS):
        for family,color in [('reference','tab:blue'),('huber','tab:orange')]:
            f=summary.loc[summary.label.eq(label)].set_index('variant')
            for i,key in enumerate(['sharpe_median','annual_turnover_median']):
                axes[i,j].plot(levels,[f.loc[family+'_'+p,key] for p in policies],marker='o',label=family,color=color)
                axes[i,j].axhline(f.loc[family+'_full',key],linestyle='--',color=color,alpha=.5)
        axes[0,j].set_title(label);axes[0,j].set_ylabel('Median net Sharpe');axes[1,j].set_ylabel('Median annual turnover (two-sided)')
        axes[1,j].set_xlabel('Fraction of style-explained model rank retained');axes[1,j].set_xticks(levels)
        axes[0,j].legend()
    for ax in axes.ravel():ax.grid(alpha=.2)
    fig.suptitle('Five overlapping research cuts; fixed forecasts and execution')
    fig.tight_layout();fig.savefig(ROOT/'docs/figures/research_v87/style_retention.png',dpi=150);plt.close(fig)


def main():
    for stage in ['accounts','signal_audit','analysis','diagnostic','stress']:
        require(json.loads((B/f'{stage}_acceptance.json').read_text())['status']=='PASS','Missing '+stage)
    plan=json.loads((B/'plan.json').read_text());selection=json.loads((B/'selection.json').read_text());selected=selection['selected']
    clock={l:(selection['clock_challengers'][l][0] if selection['clock_challengers'][l] else 'reference_full') for l in LABELS}
    summary=pd.read_csv(B/'paired_summary.csv');accounts=pd.read_csv(B/'accounts.csv');diagnostic=pd.read_csv(B/'candidate_diagnostics.csv')
    pair=lambda v,key='sharpe_median': ' / '.join(f"{summary.loc[summary.variant.eq(v)&summary.label.eq(l),key].iloc[0]:.3f}" for l in LABELS)
    rows=[]
    for policy in ['full','pool_rank','amplitude','retain25','retain50','retain75']:
        v='reference_'+policy;h='huber_'+policy;g=summary.loc[summary.variant.eq(v)]
        gross=' / '.join(f"{summary.loc[summary.variant.eq(v)&summary.label.eq(l),'mean_gross_median'].iloc[0]:.1%}" for l in LABELS)
        dd=' / '.join(f"{summary.loc[summary.variant.eq(v)&summary.label.eq(l),'max_drawdown_max'].iloc[0]:.1%}" for l in LABELS)
        passed='参考' if policy=='full' else '通过' if g.passed.all() else '未通过'
        rows.append([POLICY[policy],pair(v),pair(h),pair(v,'annual_turnover_median'),gross,dd,passed])
    table=markdown(['映射方式','参考净Sharpe close/open','Huber净Sharpe close/open','参考年换手 close/open','参考暴露 close/open','参考最坏回撤 close/open','参考双标签门槛'],rows)
    paired=[]
    for label in LABELS:
        top=summary.loc[summary.label.eq(label)&summary.variant.isin(['reference_retain25','reference_retain50','reference_retain75'])].sort_values(['sharpe_median','variant'],ascending=[False,True]).iloc[0]
        gate=next(a['vs_reference'] for a in selection['gates'] if a['label']==label and a['variant']==top.variant)
        paired.append(label+'最高中位数方案'+display(top.variant)+'仅胜'+str(gate['wins'])+'/5组，配对Sharpe差中位数'+f"{gate['paired_median_sharpe_gain']:+.3f}")
    conclusion='本轮无共同方案同时通过两标签门槛，统一主策略保留V82。' if selected=='control' else '共同候选'+display(selected)+'通过预设经济门槛，仍待审核。'
    conclusion+=' 分时点研究候选：'+'；'.join(l+'='+display(clock[l])+('（参考未替换）' if not selection['clock_challengers'][l] else '') for l in LABELS)+'。'
    report=(ROOT/'data/processed/a_share_research_v84/publication/PROJECT.md').read_text()
    # Keep original evidence in immutable versions; the current report shows representative prior contrasts.
    report=re.sub(r'61列Ridge子对照中，.*?\n\n','',report)
    report=re.sub(r'197列Ridge子对照中，.*?\n\n','',report)
    report=re.sub(r'本组中，两标签较低Sharpe最高的是control，.*?\n\n','',report)
    for mode in ['expanding','rolling5','rolling8']:
        for months in ['1个月','3个月']:
            report='\n'.join(line for line in report.split('\n') if not (line.startswith('| '+mode) and months in line))
    for method in ['float_cap','sqrt_float_cap','industry_risk']:
        report='\n'.join(line for line in report.split('\n') if not line.startswith('| '+method))
    report=report.replace('**表 5　训练更新方式，固定197列Ridge及其他模块。**','**表 5　V82训练更新方式代表对照：197列Ridge，展示固定6个月更新间隔。**')
    for n in [10,9,8]:report=report.replace(f'**表 {n}　',f'**表 {n+1}　')
    section='### 候选股票范围与分数到权重的映射\n\n'
    section+='V87复用已审计预测，重放130个账户，不重训模型。分时点参考在本轮前固定为close的V84流动性RMSE、open的V82模型；另测Huber。原始预测仍覆盖完整输入截面；筛选仅用信号日已知的原始ADV20和σ20，实际成交另检查次日已知状态。\n\n'
    section+=r'将模型池内秩$m$对当日九列先验及常数$Z$回归，$e=m-ZZ^{+}m$。模型分量改为$u=\mathrm{clip}((1-\rho)e+\rho m,-1,1)$，预设$\rho=0.25,0.50,0.75$；$\rho=0$为残差幅度，$\rho=1$为池内秩。SVD阈值$10^{-10}$，$e$舍入$10^{-12}$；不再排名、不读Y。裁剪和混合后不宣称中性。'+'\n\n'
    section+='**表 8　保留部分先验重合的配对实验；五组切分中位数，其余模块固定。**\n\n'+table+'\n\n'
    section+='![图 4 先验重合保留比例与净表现。](docs/figures/research_v87/style_retention.png)\n\n*图 4　五切分中位数；横轴为模型重合分量保留比例，虚线为原全范围秩参考。两端点及中间比例使用相同合格股票池。*\n\n'
    modelic=' / '.join(f"{diagnostic.loc[diagnostic.variant.eq('reference_full')&diagnostic.label.eq(l),'candidate_model_ic'].median():.4f}" for l in LABELS)
    positive=' / '.join(f"{diagnostic.loc[diagnostic.variant.eq('reference_full')&diagnostic.label.eq(l),'positive_target_fraction'].median():.1%}" for l in LABELS)
    section+='调仓前参考候选池内，模型RankIC为'+modelic+'；约'+positive+'的候选获得正优化权重。它们是经过内生筛选后的条件统计，不是独立预测验证；完整池IC不能直接等同于最终持仓收益。\n\n'
    section+='共同升级须对V82及分时点参考、两标签均通过原门槛（中位Sharpe≥+0.02、赢4/5、最坏回撤与中位CAGR不变差、暴露约束）；另按同一门槛登记单标签候选，不自动替换共同策略。'+conclusion+' '+'；'.join(paired)+'。逐组配对结果与分别取中位数的差不同。'+'\n\n'
    report=report.replace('![图 5 ', '![图 6 ').replace('*图 5　','*图 6　').replace('![图 4 ', '![图 5 ').replace('*图 4　','*图 5　')
    report=report.replace('## 6. 完整策略及结论',section+'## 6. 完整策略及结论')
    final_name='full_catboost' if selected=='control' else 'overlap87_'+selected
    report=report.replace('本轮V84新增30拟合、40账户，候选库仍为279列，当前研究方案为 **full_catboost**',f'V84新增30拟合、40账户；本轮V87重放130账户，候选库仍279列，当前统一研究方案为 **{final_name}**')
    report=report.replace('本轮30模型共重放1.013亿条float32预测，误差为0；训练损失独立复算的最大差异1.85e-11。','V84模型保存预测与训练损失已独立复核。本轮390个信号截面复算通过，130个账户逐一核对账本和调仓前候选。')
    report=report.replace('本轮模型的训练样本、目标、日期权重和最终损失均独立复核；40个新增账户通过账本复算，10个控制账户精确重现V82。','70个全范围秩、池内秩及残差幅度影子账户精确重现旧净值；其余60个账户仅更改重合保留比例。')
    report=report.replace('**表 7　V82权重配对；固定61列森林组合、费用与容量。**','**表 7　V82权重代表对照：固定61列森林组合、费用与容量。**')
    report=report.replace('资金1亿元，股票目标99%',r'$p$为上次本袖目标权重，L1项属于目标平滑；实际库存单独维护。资金1亿元，股票目标99%')
    shown=[]
    for label in LABELS:
        names=list(dict.fromkeys(['control','reference_full',selected,clock[label]]))
        for v in names:
            r=summary.loc[summary.variant.eq(v)&summary.label.eq(label)].iloc[0]
            role='统一主策略' if v==selected else 'V82对照' if v=='control' else '分时点参考' if v=='reference_full' else '分时点研究候选'
            shown.append([role if v in ['control','reference_full'] else role+' / '+display(v),label,f'{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]',f'{r.cagr_median:.2%}',f'{r.calmar_median:.3f}',f'{r.max_drawdown_max:.2%}',f'{r.annual_turnover_median:.1f}'])
    finaltable=markdown(['角色/方案','标签','净Sharpe中位数 [最小, 最大]','CAGR中位数','Calmar中位数','最坏回撤','年换手'],shown)
    report=re.sub(r'(\*\*表 9　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+',lambda m:m[1]+finaltable+'\n',report)
    specs=[s for s in plan['specs'] if s['variant87']==clock[s['label']]]
    selected_characteristics(specs);attr=attribution(specs)
    ar=[[display(clock[r.label]),r.label,f'{r.market_beta:.2f}',f'{r.market_alpha_annual:.2%}',f'{r.market_alpha_t:.2f}',f'{r.style_adjusted_alpha_annual:.2%}',f'{r.style_adjusted_alpha_t:.2f}'] for r in attr.loc[attr.cut.eq('2020-01-01')].itertuples()]
    at=markdown(['分时点方案','标签','市场β','市场调整α','HAC t','再控制风格α','HAC t'],ar)
    report=re.sub(r'(\*\*表 10　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+',lambda m:m[1]+at+'\n',report)
    report=report.replace('**表 10　2020切分连续账户的收益归因；α为252倍日均回归截距，HAC滞后20日。**','**表 10　分时点研究候选的2020切分收益归因；α为252倍日均截距，HAC滞后20日。**')
    stress=json.loads((B/'stress_acceptance.json').read_text());sr=[]
    for role,key in [('统一主策略','rows'),('分时点候选','clock_rows')]:
        f=pd.DataFrame([dict(a['result'],label=a['label'],scenario=a['scenario']) for a in stress[key]])
        for (label,scenario),g in f.groupby(['label','scenario']):sr.append([role,label,'参与率1%' if scenario=='capacity_one_percent' else '冲击系数1.0',f'{g.sharpe.median():.3f}',f'{g.max_drawdown.max():.2%}',f'{g.mean_gross.median():.1%}'])
    st=markdown(['角色','标签','压力','Sharpe中位数','最坏回撤','暴露中位数'],sr)
    report=re.sub(r'(\*\*表 11　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+',lambda m:m[1]+st+'\n',report)
    report=report.replace('**表 11　所选策略执行压力：五切分、两标签，信号与目标生成规则固定。**','**表 11　统一主策略及分时点研究候选执行压力：规则固定，五切分。**')
    text=[]
    for label in LABELS:
        r=accounts.loc[accounts.variant87.eq(clock[label])&accounts.label.eq(label)&accounts.cut.eq('2020-01-01')].iloc[0]
        text.append(f'{label}：Sharpe {r.sharpe:.3f}、CAGR {r.cagr:.2%}、回撤{r.max_drawdown:.2%}')
    report=re.sub(r'最长的2020–2024连续账户为.*?五切分中位数不等于这条五年连续业绩。','分时点研究候选的2020–2024连续账户为'+'；'.join(text)+'。五切分中位数不等于连续五年业绩。',report)
    report=re.sub(r'close5d平均持股数的五切分中位数.*?候选数与实际持股数不同.*?期末未强制清仓。','候选数、优化目标和实际成交持仓不同；期末库存按原价收盘计值，未强制清仓。',report)
    report=re.sub(r'原协议要求两标签Sharpe中位数均提高.*?各模块最好的设置未经联合回测不能直接拼接。\n\n','',report)
    figures(clock,selected)
    retention_figure(summary)
    report=report.replace('docs/figures/research_v82/final_nav.png','docs/figures/research_v87/final_nav.png').replace('docs/figures/research_v82/annual_returns.png','docs/figures/research_v87/annual_returns.png')
    report=report.replace('展示控制、所选及仅风格账户','展示V82、分时点参考及合格研究候选；未自动更换统一主策略')
    report=report.replace('2024年贡献最大，2020年两标签的年度收益都为负；这些结果不能概括成每年稳定盈利。\n\n','')
    report=report.replace('压力情景不参与选型。保留控制时复核已封板的20个原账户，否则新跑20个账户；冲击加倍和容量收紧均继续维护部分成交及真实库存。','统一主策略与分时点候选各20个压力情景均核对，不参与选型；重复情景按原收据与账本复核，新方案另行执行。冲击加倍和容量收紧均维护部分成交及真实库存。')
    report=re.sub(r'V82原63方案共同用20日循环区块.*?close5d=0.935；open5d=0.336。','V87仅对2020切分连续账户的24个非控制方案/标签组合，以分时点参考为基准，用共同20日区块、2000次、seed87做多重比较诊断。',report)
    mult=pd.read_csv(B/'multiplicity_diagnostic.csv');pv=[]
    for l in LABELS:
        g=mult.loc[mult.variant.eq(clock[l])&mult.label.eq(l)];pv.append(l+'='+('参考未替换' if not len(g) or clock[l]=='reference_full' else f"{g.p_familywise.iloc[0]:.3f}"))
    report=report.replace('该诊断考虑本轮策略相关性','五切分测试期重叠，不视为五次独立验证。分时点候选校正p值：'+'；'.join(pv)+'。该诊断考虑本轮策略相关性')
    report=report.replace('data/processed/a_share_research_v84/paired_summary.csv','data/processed/a_share_research_v87/paired_summary.csv').replace('data/processed/a_share_research_v84/accounts.csv','data/processed/a_share_research_v87/accounts.csv')
    report=report.replace('相对控制的日均净收益增量，经本轮多重比较校正后未达到5%门槛；经济指标改善不等于已确认新的alpha。','统一主策略与分时点研究候选分开报告；当前研究不能视为独立alpha确认。')
    report=report.replace('五切分净Sharpe中位数，所选close/open为1.334 / 1.335，控制为1.222 / 1.156。','统一主策略净Sharpe中位数为'+pair(selected)+'；本轮分时点参考为'+pair('reference_full')+'。')
    require(len(report.split('\n'))<=300 and len(report)<=19000,'Current report exceeds concise budget')
    (ROOT/'PROJECT.md').write_text(report)
    def recipe(v):
        s=dict(next(s for s in plan['specs'] if s['variant87']==v));sources={}
        for l in LABELS:
            folder=source_folder(l,'2020-01-01',s['forecast']);r=json.loads((folder/'receipt.json').read_text())
            sources[l]=dict(representative_cut='2020-01-01',parameters=r['parameters'],training_population='full_market' if folder.is_relative_to(PARENT) else 'native_liquid',
                target='median',receipt=str((folder/'receipt.json').relative_to(ROOT)))
        s.update(name='full_catboost' if v=='control' else 'overlap87_'+v,input='rank',factor_count=279,training_policy='static',models=['catboost'],forecast_sources_by_label=sources,production_approved=False)
        return s
    settings=recipe(selected);clock_recipes={l:recipe(clock[l]) for l in LABELS}
    save(B/'final_strategy.json',dict(default=settings,clock_research_candidates=clock_recipes,not_independent_validation=True))
    (ROOT/'config/final_strategy_v87.yaml').write_text(yaml.safe_dump(dict(default=settings,clock_research_candidates=clock_recipes),sort_keys=False,allow_unicode=True))
    current=yaml.safe_load((ROOT/'data/processed/a_share_research_v84/publication/config/current_research.yaml').read_text())
    current.update(version='style_retention_v87',active_research_entry='scripts/run_style_retention_v87.py',active_execution_entry='scripts/run_style_retention_v87.py',active_research_protocol='config/style_retention_v87.yaml',selected_strategy=settings,
        clock_research_candidates=clock,delivery_release=str((B/'delivery_release.json').relative_to(ROOT)),report_evidence=str(B.relative_to(ROOT)),report_publisher='scripts/publish_style_retention_v87.py',report_renderer='scripts/render_style_retention_v87.js',protocol_resolution='config/final_strategy_v87.yaml')
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    (ROOT/'README.md').write_text((ROOT/'data/processed/a_share_research_v84/publication/README.md').read_text().replace('研究方案：full_catboost','研究方案：'+final_name))
    subprocess.run(['node','scripts/render_style_retention_v87.js',os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    save(B/'publication_acceptance.json',dict(status='PASS',source_sha256=sha256(__file__),selected=selected,clock=clock,report_sha256=sha256(ROOT/'PROJECT.md'),holdout_accessed=False))
    print('Published',final_name,clock,len(report.splitlines()),'lines',flush=True)


if __name__=='__main__':main()


