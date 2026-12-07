"""Add the predeclared training-pool and ordinal-target forest comparisons."""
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

BASE=ROOT/'data/processed/a_share_forest_objective_v73'
PARENT=ROOT/'data/processed/a_share_liquidity_impact_v72'
NAMES=dict(control='广池/收益，模型20%',base_model='广池/收益，纯模型',rank20='广池/收益秩，模型20%',
 rank_model='广池/收益秩，纯模型',liquid20='流动池/收益，模型20%',liquid_model='流动池/收益，纯模型',
 liqrank20='流动池/收益秩，模型20%',liqrank_model='流动池/收益秩，纯模型')


def main():
    snapshot=Path(json.loads((BASE/'active_snapshot.json').read_text())['path']);out=snapshot/'analysis'
    accepted=json.loads((out/'acceptance.json').read_text());assert accepted['accounts']==80 and accepted['all_audited']
    assert accepted['all_long_only'] and accepted['max_control_nav_error']<1e-8 and len(accepted['exact_control_checks'])==20
    for name,sha in accepted['files'].items():assert digest(out/name)==sha,name
    fits=json.loads((BASE/'fit_acceptance.json').read_text());assert fits['fits']==60 and not fits['holdout_accessed']
    summary=pd.read_csv(out/'summary.csv');accounts=pd.read_csv(out/'accounts.csv');gate=json.loads((out/'gate.json').read_text())
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    figdir=ROOT/'docs/figures/forest_objective_v73';figdir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(14,5.2),layout='constrained')
    for ax,label in zip(axes,['close5d','open5d']):
        for i,(variant,name) in enumerate(NAMES.items()):
            r=summary.loc[summary.label.eq(label)&summary.variant.eq(variant)].iloc[0]
            ax.plot([r.sharpe_min,r.sharpe_max],[i,i],color='#8bb1c5',lw=2)
            ax.scatter(r.sharpe_median,i,s=40,color='#196f9e',zorder=3)
        ax.set_yticks(np.arange(len(NAMES)),list(NAMES.values()),fontsize=8);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        ax.set_title(label+'：训练池×训练目标×评分占比');ax.set_xlabel('Sharpe中位数及最小—最大')
    fig.savefig(figdir/'comparison.png',dpi=165);plt.close(fig)
    report=(PARENT/'publication/PROJECT.md').read_text()
    report=report.replace('<!-- strategy-study: v72; causal liquidity costs plus audited deep long research -->',
        '<!-- strategy-study: v73; audited training-universe and rank-target forests -->')
    report=report.replace('第11–15节合计260组已验收只多账户及20次研究区森林重训；没有新增2025–2026评估。',
        '第11–16节合计340组已验收只多账户、80次研究区森林训练；没有新增2025–2026评估。')
    report=report.replace('## 1. 研究内容与主要结论\n',
        '## 1. 研究内容与主要结论\n\n最新一轮340账户、80次训练尚未产生通过双标签联合门槛的替代方案，原冻结只多框架继续保留。收益秩目标提高了排序相关性，却降低了所选头部股票的条件收益幅度；更精细的成本目标也没有稳定提高净Sharpe。完整对照见第11–16节，不能把研究期局部最好结果替换为第8节冻结成绩。\n')
    text='\n## 16. 训练股票池与收益秩目标：模型是否学对任务\n\n'
    text+='此前模型在较广的信号日股票池训练，交易时再要求日均成交额至少5000万元；两者可能存在分布差异。另外，收益MSE更重视绝对幅度较大的样本，而最终持仓先看截面排序。这一轮分开检验训练池与训练目标，不更改原股票池的预测行，也不改变真实撮合。\n\n'
    text+='形成2×2训练设置：广股票池/已知流动性达标池，收益减截面中位数/截面收益秩。原广池收益模型复用；另三格×两标签×五切分×RF/ExtraTrees，共60次新训练。每格再比较20%模型加固定先验与纯模型评分，共80账户。20%指评分权重，所有方案目标股票预算均为99%，实际仓位另行报告。输入始终为相同61列RankX；128棵树、深度12、叶最少256、特征采样0.5、bootstrap比例0.1、种子42均不搜索。\n\n'
    text+='流动性筛选取信号日收盘后已知、尚未填补的原始20日平均成交额，NaN和inf不进入流动池；不得拿模型接口中填过中位数的金额代替准入数据。按日期等权，再在当天训练池内等权。过滤会改变样本组成和数量，而最小叶样本数仍固定，不能把全部差异归结为单一机制。\n\n'
    text+='收益秩仍在原广信号截面、已知有效收益上定义；切换训练池不重算标签归一化。训练目标为：\n\n'
    text+='$$\n'+r'z_i=2\frac{\operatorname{rank}(y_i)-1}{N-1}-1,\qquad L=\frac1T\sum_t\frac1{N_t}\sum_{i\in\mathcal U_t^{train}}(\widehat z_{i,t}-z_{i,t})^2.'+'\n$$\n\n'
    text+='$N$为广信号截面有效Y数，$N_t$为当天训练池样本数，$T$为训练日期数。并列使用平均秩，缺Y仍缺失。收益秩MSE是排序学习的代理，不是直接优化Spearman、Sharpe或成本后收益。模型预测保留完整原信号日截面，只有训练样本按已知流动性筛选；不以未来Y能否观测决定预测股票池。全部新拟合按成熟日期严格早于切分日，保持原五日标签的lag与purge。\n'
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
    text+=table(32,'80账户、五切分对照。Sharpe为中位数[最小,最大]；成本为费税和执行价差的实际年化净资产拖累，换手为双边年化倍数；多仓排除前20日建仓段。纯模型只指评分不含手工先验，风险约束仍在。',
        ['训练/评分','close5d Sharpe','open5d Sharpe','年换手 close/open','年成本 close/open','实际多仓 close/open'],rows)
    cap='图 16　训练池、训练目标与模型评分占比的预先声明对照。点为五切分中位数，线为最小—最大；全部为已反复研究区间，不是独立样本置信区间。'
    text+=f'![{cap}](docs/figures/forest_objective_v73/comparison.png)\n\n*{cap}*\n\n'
    rows=[]
    for variant in list(NAMES)[1:]:
        per=[r for r in gate['per_label'] if r['variant']==variant]
        values=[]
        for label in ['close5d','open5d']:
            r=next(r for r in per if r['label']==label)
            values.append(f"{r['sharpe_wins']}/5，{r['paired_sharpe_gain_median']:+.3f}")
        rows.append([NAMES[variant],*values,'通过' if variant in gate['research_candidates'] else '未通过'])
    text+=table(33,'配对父方案与原冻结只多框架同时验收。改善窗口数、Sharpe变化中位数之外，还要求回撤、最差CAGR及实际仓位满足原门槛。',
        ['候选','close5d配对','open5d配对','联合门槛'],rows)
    diagnosis=json.loads((BASE/'prediction_comparison_acceptance.json').read_text())
    assert diagnosis['forecasts']==80 and not diagnosis['holdout_accessed']
    for name,sha in diagnosis['files'].items():assert digest(BASE/name)==sha,name
    ic=pd.read_csv(BASE/'prediction_comparison_summary.csv');rows=[]
    for r in ic.itertuples():
        rows.append([r.label,('广池' if r.pool=='broad' else '流动池')+'/'+('收益' if r.recipe=='median' else '收益秩'),
            f'{r.global_rank_ic_median:.4f} [{r.global_rank_ic_min:.4f}, {r.global_rank_ic_max:.4f}]',
            f'{r.liquid_rank_ic_median:.4f} [{r.liquid_rank_ic_min:.4f}, {r.liquid_rank_ic_max:.4f}]',
            '—' if r.pool=='broad' and r.recipe=='median' else f'{r.liquid_ic_wins}/10'])
    text+=table(34,'单模型预测诊断：RF/ET×五切分，共十项日均RankIC的中位数[最小,最大]。金额筛选只用信号日已知信息，不代表保证成交；该表不是混合模型IC，也不是组合收益。',
        ['标签','训练设置','全预测截面IC','已知金额达标截面IC','金额达标IC配对改善数'],rows)
    text+='收益秩目标在已知金额达标样本中的排序改善覆盖了两模型×五切分，但IC是相对排序指标，仍需与上面的实际仓位、成本和净收益一起判断。\n\n'
    tail_acceptance=json.loads((BASE/'predictor_tail_acceptance.json').read_text())
    assert tail_acceptance['posthoc'] and tail_acceptance['new_backtests']==0 and tail_acceptance['select_before_label_mask']
    for name,sha in tail_acceptance['files'].items():assert digest(BASE/name)==sha,name
    tail=pd.read_csv(BASE/'predictor_tail_summary.csv');rows=[]
    for r in tail.loc[tail.model_share.eq(1.)].itertuples():
        rows.append([r.label,('广池' if r.pool=='broad' else '流动池')+'/'+('收益' if r.recipe=='median' else '收益秩'),
            f'{r.mean_top200_gross:.3%}',f'{r.mean_top200_excess:.3%}',f'{r.mean_positive_fraction:.2%}',f'{r.mean_observed_fraction:.2%}'])
    text+=table(35,'事后头部诊断：纯模型在信号日已知金额达标池选前200，先选股票再检查标签，缺Y不替换、不填补；报告有已知标签日期上的日均五日毛收益，再取五切分中位数。收益差相对同日该金额池，未扣费，不能复合或年化成策略净值；覆盖率也仅对应这些可观测日期。',
        ['标签','训练设置','前200五日毛收益','相对金额池毛收益差','正收益样本占比','所选标签可观测率'],rows)
    text+='例如广池close5d纯模型：收益秩目标将金额达标样本IC中位数从约0.083提高到0.102，但前200的条件五日毛收益中位数从约0.579%降到0.430%；正收益样本占比略升，收益幅度却减小。排序准确性、头部收益幅度和实盘净收益是三个目标。此诊断尚受标签可观测性和持仓差异影响，不能单独证明全部回测差异的因果来源。\n\n'
    for variant in ['rank20','liquid20','liqrank20','rank_model','liquid_model','liqrank_model']:
        per=[r for r in gate['per_label'] if r['variant']==variant]
        values=[next(r for r in per if r['label']==label)['paired_sharpe_gain_median'] for label in ['close5d','open5d']]
        text+=f'{NAMES[variant]}：相对声明父方案，close/open配对Sharpe变化中位数为{values[0]:+.3f}/{values[1]:+.3f}。\n\n'
    candidates=gate['research_candidates']
    text+=('通过联合门槛的研究候选为'+ '、'.join(NAMES[v] for v in candidates)+'。' if candidates else '本轮没有变体通过全部升级门槛，继续保留原冻结只多主方案。')
    text+='研究门槛不是独立样本验证，也不把原测试成绩替换为研究期最好结果。\n\n'
    text+='本轮60新拟合通过训练日期、成熟边界、61列特征、序列化参数与抽样预测重算检查；逐年抽查了未填补金额和矩阵行的对齐，并考虑float32并列组检查收益秩。边界外29854行、两标签全部变换列均为NaN，没有带入2025之后收益。80个原价账户全部通过，20个原对照净值精确复现；预测仍覆盖未来Y缺失样本。\n\n'
    text+='到此已把持仓成本参照、跨袖净额、模型/风格贡献、财务依赖、流动性冲击与训练池/目标做成可复核对照。仍不能声称穷尽：排名效用没有校准成真实预期收益，单袖优化不等于账户联合优化，供应商财务可用日期与竞价容量也未获得完整证据。进一步研究应围绕这些具体缺口、成本敏感损失及新增数据验证推进，而不是无限搜索同一历史区间的最高Sharpe。\n'
    (ROOT/'PROJECT.md').write_text(report+text)
    current=yaml.safe_load((PARENT/'publication/config/current_research.yaml').read_text())
    current.update(version='forest_pool_and_ordinal_objective_v73',active_research_entry='scripts/run_forest_objective_v73.py',
        active_execution_entry='scripts/run_forest_objective_v73.py',report_publisher='scripts/publish_forest_objective_v73.py',
        report_renderer='scripts/render_forest_objective_v73.js',report_evidence=str(snapshot.relative_to(ROOT)),
        delivery_release=str((BASE/'delivery_release.json').relative_to(ROOT)))
    current['forest_objective_iteration']=dict(protocols=['config/forest_objective_v73.yaml','config/forest_objective_portfolio_v73.yaml'],
        accounts=80,new_research_fits=60,research_candidates=candidates,combined_current_accounts=340,combined_new_fits=80,
        production_promoted=False,new_holdout_evaluations=0,frozen_strategy_changed=False)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    readme=(PARENT/'publication/README.md').read_text().replace('run_deep_long_v72.py','run_forest_objective_v73.py').replace('render_liquidity_impact_v72.js','render_forest_objective_v73.js')
    readme='\n'.join(line for line in readme.splitlines() if not line.startswith(('最新研究见报告第11','最新第15节')))
    readme=readme.replace('只多持仓迭代见报告第10节，仅在2010–2024研究区新增50组配对账户；冻结测试期未重跑。',
        '最新研究见报告第11–16节，累计340组已验收研究账户、80个新拟合；均在2010–2024，冻结测试期未重跑。')
    readme+='\n第16节新增训练池×收益秩目标×评分占比的80账户，以及60个全研究期森林拟合。本轮连续研究累计340账户、80个新拟合；均未新增2025–2026评估，已有封板入口仅校验。\n'
    (ROOT/'README.md').write_text(readme)
    write_json(BASE/'publication_evidence.json',dict(accounts=80,new_research_fits=60,combined_accounts=340,combined_new_fits=80,
        snapshot=str(snapshot.relative_to(ROOT)),acceptance_sha256=digest(out/'acceptance.json'),
        fit_acceptance_sha256=digest(BASE/'fit_acceptance.json'),parent_delivery_sha256=digest(PARENT/'delivery_release.json'),
        prediction_comparison_acceptance_sha256=digest(BASE/'prediction_comparison_acceptance.json'),
        predictor_tail_acceptance_sha256=digest(BASE/'predictor_tail_acceptance.json'),
        report_sha256=digest(ROOT/'PROJECT.md'),figure_sha256=digest(figdir/'comparison.png'),new_holdout_evaluations=0,frozen_strategy_changed=False))
    print('One report updated:340 accepted research accounts,80 new research fits overall; no new holdout evaluation',flush=True)


if __name__=='__main__':main()
