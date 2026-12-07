"""Extend the sealed long-only research report with causal liquidity costs."""
import json
from pathlib import Path
import numpy as np,pandas as pd,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from publish_deep_long_v71 import table

BASE=ROOT/'data/processed/a_share_liquidity_impact_v72'
PARENT=ROOT/'data/processed/a_share_finance_dependence_v71'
NAMES=dict(control='防御评分，L1成本',impact025='防御评分，冲击0.25',impact05='防御评分，冲击0.50',
           model_control='纯模型，L1成本',model_impact025='纯模型，冲击0.25',model_impact05='纯模型，冲击0.50')


def main():
    snapshot=Path(json.loads((BASE/'active_snapshot.json').read_text())['path']);out=snapshot/'analysis'
    accepted=json.loads((out/'acceptance.json').read_text())
    assert accepted['accounts']==60 and accepted['all_audited'] and accepted['all_long_only']
    assert len(accepted['exact_control_checks'])==20 and accepted['max_control_nav_error']<1e-8
    for name,sha in accepted['files'].items():assert digest(out/name)==sha,name
    summary=pd.read_csv(out/'summary.csv');accounts=pd.read_csv(out/'accounts.csv')
    gate=json.loads((out/'gate.json').read_text())
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    figdir=ROOT/'docs/figures/liquidity_impact_v72';figdir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(14,4.6),layout='constrained')
    for ax,label in zip(axes,['close5d','open5d']):
        for i,(variant,name) in enumerate(NAMES.items()):
            r=summary.loc[summary.label.eq(label)&summary.variant.eq(variant)].iloc[0]
            ax.plot([r.sharpe_min,r.sharpe_max],[i,i],color='#80a7bc',lw=2)
            ax.scatter(r.sharpe_median,i,color='#166d9c',s=45,zorder=3)
        ax.set_yticks(np.arange(len(NAMES)),list(NAMES.values()),fontsize=9);ax.invert_yaxis()
        ax.set_title(label+'：固定实际撮合，只改优化目标');ax.set_xlabel('Sharpe中位数与最小—最大');ax.grid(axis='x',alpha=.2)
    fig.savefig(figdir/'comparison.png',dpi=165);plt.close(fig)
    report=(PARENT/'publication/PROJECT.md').read_text()
    report=report.replace('<!-- strategy-study: v71; research-only deep long portfolio and feature checks -->',
        '<!-- strategy-study: v72; causal liquidity costs plus audited deep long research -->')
    report=report.replace('第11–13节增加200组只多账户与20次研究区森林重训；没有新增2025–2026评估。',
        '第11–15节合计260组已验收只多账户及20次研究区森林重训；没有新增2025–2026评估。')
    report=report.replace('尚非账户联合风险/非线性成本优化','非线性成本见第15节，账户联合风险仍未完成')
    text='\n## 15. 将可知流动性带入优化器\n\n'
    text+='上一轮纯模型组合因较高换手和不同持仓风格，实际多仓只有约75%–77%。本轮保留相同成交约束，优化时使用过去同一执行窗口的成交额，检验是否能减少难以执行的目标调整。收盘组使用过去尾盘五分钟，开盘组使用过去首五分钟；开盘竞价容量仍只是代理。\n\n'
    text+='每个证券按日期排序，只用严格早于下单日的最近20个记录计算平均窗口成交额；不足5个观测时，用下单前已知日均成交额除以48，成交额下限1万元。估计值可能不准，但不得使用当天尚未完成的执行窗口。未来成交额扰动测试与全表已知日期检查均通过。\n\n'
    text+='在相同满额、单股和beta约束下，新增凸冲击项：\n\n'
    text+='$$\n'+r'\min_w J_{L1}(w)+\sum_i\eta\widehat\sigma_i\sqrt{\frac{B}{\widehat D_i}}\,|w_i-p_i|^{3/2},\qquad\eta\in\{0,0.25,0.5\}.'+'\n$$\n\n'
    text+='这里的波动截至信号日，窗口成交额估计截至下单前。原排序效用、风险系数和L1惩罚不变；alpha仍是固定尺度的排名效用，不冒充已校准预期收益。冲击项只影响配权，实际净值仍只扣一次真实模拟的手续费和价差。实际撮合统一保留冲击系数0.5、5%参与率、涨跌停、T+1及部分成交；没有把优化器参数当成回测费用开关。\n\n'
    text+=r'负的净额中心$p_i$在$|w_i-p_i|^{3/2}$中必须保留，截零不再只是删除常数。每个权重的一维近端解可化为关于$u=\sqrt{|w_i-p_i|}$的二次方程，再以单调对偶价格满足预算和beta约束。用独立SLSQP对照小型问题，并检查实际运行中的原始约束、互补松弛与驻点残差。'+'\n'
    rows=[]
    for variant,name in NAMES.items():
        vals=[];turn=[];cost=[];exposure=[]
        for label in ['close5d','open5d']:
            r=summary.loc[summary.label.eq(label)&summary.variant.eq(variant)].iloc[0]
            g=accounts.loc[accounts.label.eq(label)&accounts.variant.eq(variant)]
            vals.append(f'{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]')
            turn.append(f'{r.annual_turnover_median:.1f}');cost.append(f'{(g.annual_fee_drag+g.annual_slippage_drag).median():.2%}')
            exposure.append(f'{g.mean_long.median():.1%}')
        rows.append([name,*vals,' / '.join(turn),' / '.join(cost),' / '.join(exposure)])
    text+=table(30,'60账户的五切分结果。每个Sharpe为中位数[最小,最大]；其余为五切分中位数，年换手为双边。实际多仓排除前20日建仓段。',
        ['评分/优化成本','close5d Sharpe','open5d Sharpe','年换手 close/open','年成本 close/open','实际多仓 close/open'],rows)
    cap='图 15　历史已知窗口流动性与凸冲击惩罚的受控比较。撮合规则固定；点为五切分中位数，线为最小—最大。范围不是置信区间，重叠窗口也不是独立验证。'
    text+=f'![{cap}](docs/figures/liquidity_impact_v72/comparison.png)\n\n*{cap}*\n\n'
    rows=[]
    for variant in list(NAMES)[1:]:
        a=[r for r in gate['per_label'] if r['variant']==variant]
        vals=[]
        for label in ['close5d','open5d']:
            r=next(r for r in a if r['label']==label)
            vals.append(f"{r['sharpe_wins']}/5，{r['paired_sharpe_gain_median']:+.3f}")
        rows.append([NAMES[variant],*vals,'通过' if variant in gate['research_candidates'] else '未通过'])
    text+=table(31,'按预先声明的父方案做配对，再检查是否优于原冻结只多方案。单元格为Sharpe改善窗口数、配对变化中位数；仍需同时满足CAGR、回撤和90%实际多仓门槛。',
        ['候选','close5d配对','open5d配对','两标签联合门槛'],rows)
    g=accounts.loc[accounts.label.eq('close5d')].groupby('variant')
    med=lambda variant,column:float(g.get_group(variant)[column].median())
    cost=lambda variant:float((g.get_group(variant).annual_fee_drag+g.get_group(variant).annual_slippage_drag).median())
    text+=f"防御评分下，冲击0.5使close5d实际多仓中位数从{med('control','mean_long'):.1%}升至{med('impact05','mean_long'):.1%}，年成本从{cost('control'):.2%}降至{cost('impact05'):.2%}，但Sharpe未改善。纯模型下，实际多仓从{med('model_control','mean_long'):.1%}升至{med('model_impact05','mean_long'):.1%}，实际持股数从{med('model_control','actual_names_median'):.0f}增至{med('model_impact05','actual_names_median'):.0f}，总成本反而上升。分散单笔冲击、提高资金利用率，不保证总换手或净收益改善；不能把优化器成本代理当成真实总成本。\n\n"
    for variant in ['impact025','impact05','model_impact025','model_impact05']:
        a=[r for r in gate['per_label'] if r['variant']==variant]
        text+=f"{NAMES[variant]}：close/open的配对Sharpe变化中位数分别为{a[0]['paired_sharpe_gain_median']:+.3f}/{a[1]['paired_sharpe_gain_median']:+.3f}。\n\n"
    candidates=gate['research_candidates']
    text+=('通过联合门槛的研究候选为'+ '、'.join(NAMES[v] for v in candidates)+'。' if candidates else '本轮没有方案通过两标签及原冻结对照的全部升级门槛，保留原只多主方案。')
    text+='通过门槛也只代表研究候选，不替换冻结成绩或视为实盘批准。冲击参数未经真实订单校准，历史窗口量不是保证成交量；本轮仍是其他四袖固定时的条件优化，尚未完成全账户联合风险优化。\n\n'
    proof=json.loads((BASE/'engineering_solver_attempt1/repair_evidence.json').read_text())
    text+=f"工程检查曾将小于10⁻⁷但非零的调整误当L1拐点，40个冲击场景因驻点检查停止。修正为真实非零调整的平方根次梯度，并增加边界KKT检查；目标函数和参数未变。合成回归样例复现旧错误，修正后残差为{proof['current_guard_error']:.2e}；原记录保留，60组账户在新代码快照下整体重跑后全部验收，20组旧对照净值精确复现。\n\n"
    text+='完成这组矩阵不代表策略空间已穷尽。当前仍需研究账户联合风险、真实执行校准、损失与持仓目标的一致性、扩展因子在现修订链下的重建，以及新增样本验证；不能用不断搜索同一历史区间代替这些证据。2025–2026依然没有新增评估。\n'
    (ROOT/'PROJECT.md').write_text(report+text)
    current=yaml.safe_load((PARENT/'publication/config/current_research.yaml').read_text())
    current.update(version='causal_liquidity_long_research_v72',status='research_only_frozen_evaluation_unchanged',
        active_research_entry='scripts/run_deep_long_v72.py',active_execution_entry='scripts/run_deep_long_v72.py',
        report_publisher='scripts/publish_liquidity_impact_v72.py',report_renderer='scripts/render_liquidity_impact_v72.js',
        report_evidence=str(snapshot.relative_to(ROOT)),delivery_release=str((BASE/'delivery_release.json').relative_to(ROOT)))
    current['liquidity_impact_iteration']=dict(protocol='config/liquidity_impact_v72.yaml',accounts=60,
        research_candidates=candidates,optimizer_eta_levels=[0,.25,.5],actual_execution_impact_coefficient=.5,
        new_holdout_evaluations=0,frozen_strategy_changed=False,production_promoted=False)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    readme=(PARENT/'publication/README.md').read_text().replace('run_deep_long_v71.py','run_deep_long_v72.py').replace('render_deep_long_v71.js','render_liquidity_impact_v72.js')
    readme+='\n最新第15节增加60组截至下单前的窗口流动性/凸冲击对照。当前这轮累计260组研究账户、20个新拟合；父版研究和2025–2026冻结验证均保持原样。入口`PYTHONPATH=src:scripts python scripts/run_deep_long_v72.py`，已有封板时只校验。\n'
    (ROOT/'README.md').write_text(readme)
    write_json(BASE/'publication_evidence.json',dict(accounts=60,parent_accounts=200,combined_accounts=260,
        snapshot=str(snapshot.relative_to(ROOT)),acceptance_sha256=digest(out/'acceptance.json'),
        parent_delivery_sha256=digest(PARENT/'delivery_release.json'),report_sha256=digest(ROOT/'PROJECT.md'),
        figure_sha256=digest(figdir/'comparison.png'),new_holdout_evaluations=0,frozen_strategy_changed=False))
    print('Causal liquidity report updated:260 accepted research accounts overall; no new holdout evaluation',flush=True)


if __name__=='__main__':main()
