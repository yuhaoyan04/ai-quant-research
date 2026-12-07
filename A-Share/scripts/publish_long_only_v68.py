"""Maintain the single report with paired, research-only long portfolio evidence."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

BASE = ROOT / 'data/processed/a_share_long_only_v68'
NAMES = dict(control='冻结只多对照', turnover_2x='换手惩罚×2', retention_3x='保留前600',
             compact_100='每袖100目标', beta_045='beta上限0.45')


def table(n, caption, cols, rows):
    return f'\n\n**表 {n}　{caption}**\n\n| ' + ' | '.join(cols) + ' |\n| ' + ' | '.join(['---']*len(cols)) + ' |\n' + '\n'.join('| ' + ' | '.join(map(str,r)) + ' |' for r in rows) + '\n\n'


def main():
    snapshot = Path(json.loads((BASE / 'active_snapshot.json').read_text())['path'])
    out = snapshot / 'analysis'
    accepted = json.loads((out / 'acceptance.json').read_text())
    assert accepted['accounts'] == 50 and accepted['all_audited'] and accepted['all_long_only']
    for name, sha in accepted['files'].items(): assert digest(out / name) == sha
    cfg = yaml.safe_load((ROOT / 'config/long_only_iteration_v68.yaml').read_text())
    summary = pd.read_csv(out / 'summary.csv')
    pairs = pd.read_csv(out / 'paired.csv')
    gate = json.loads((out / 'gate.json').read_text())
    candidates = gate['research_candidates']
    diagnostics=[]
    for spec in json.loads((snapshot/'experiment_plan.json').read_text())['specs']:
        folder=snapshot/'accounts'/spec['id']
        n=pd.read_parquet(folder/'nav.parquet')
        d=pd.read_parquet(folder/'portfolio_diagnostics.parquet')
        pos=pd.read_parquet(folder/'positions.parquet')
        diagnostics.append(dict(id=spec['id'],label=spec['label'],variant=spec['variant'],cut=spec['cut'],
            annual_volatility=float(n['return'].std(ddof=1)*np.sqrt(252)),
            beta_cap_active_fraction=float(d.eta_beta.gt(1e-7).mean()),
            beta_cap_relaxed_fraction=float(d.beta_cap_relaxed.mean()),
            mean_optimizer_beta=float(d.portfolio_beta.mean()),
            max_actual_stock_weight=float((pos.value/pos.trade_date.map(n.set_index('trade_date').nav)).max())))
    diagnostic_frame=pd.DataFrame(diagnostics)
    diagnostic_frame.to_csv(BASE/'constraint_activity.csv',index=False)
    font = Path('/tmp/quant-report-font.otf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    figdir = ROOT / 'docs/figures/long_only_v68'; figdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2,2, figsize=(13.8,8.8), layout='constrained')
    colors = dict(zip(NAMES, ['#263746','#e38923','#5c9b62','#9f5ca2','#277fbd']))
    for j, label in enumerate(cfg['labels']):
        for variant in NAMES:
            folder = snapshot / 'accounts' / f'long68__{label}__2020__{variant}'
            n = pd.read_parquet(folder / 'nav.parquet')
            axes[0,j].plot(pd.to_datetime(n.trade_date), n.nav/1e8, color=colors[variant],
                           label=NAMES[variant], lw=2 if variant == 'control' else 1.2)
        axes[0,j].set_title(label+'：2020切分，完整研究期净值')
        axes[0,j].set_xlim(pd.Timestamp('2020-01-01'),pd.Timestamp('2024-12-31'))
        axes[0,j].set_ylabel('净值（初始=1）'); axes[0,j].legend(fontsize=8)
        variants = list(NAMES)[1:]; x = np.arange(len(variants))
        for k, variant in enumerate(variants):
            p = pairs.loc[pairs.label.eq(label)&pairs.variant.eq(variant)].sort_values('cut')
            offsets = np.linspace(-.16,.16, len(p))
            axes[1,j].scatter(k+offsets, p.sharpe_delta, color=colors[variant], s=30)
            axes[1,j].hlines(p.sharpe_delta.median(), k-.25,k+.25,color=colors[variant],lw=2)
        axes[1,j].set_xticks(x,[NAMES[v] for v in variants],rotation=15)
        axes[1,j].set_title(label+'：五组配对Sharpe变化')
        axes[1,j].set_ylabel('候选减对照'); axes[1,j].axhline(0,color='#777',lw=.8)
    for ax in axes.flat: ax.grid(alpha=.2)
    figure = figdir / 'paired_long_only.png'; fig.savefig(figure,dpi=170); plt.close(fig)
    report = (ROOT / 'data/processed/a_share_posthoc_attribution_v67/publication/PROJECT.md').read_text()
    report = report.replace('<!-- strategy-study: v67; fixed-evaluation plus posthoc-attribution -->',
                            '<!-- strategy-study: v68; research-only long portfolio iteration -->')
    report = report.replace('> 更新：2026-12-06。', '> 更新：2026-12-07。第10节新增只多持仓对照，仅使用2010–2024研究区；2025–2026历史保留期已查看，本轮未新增结果评估，不能恢复独立留出身份。此前')
    text = '\n## 10. 只多策略：固定预测后的持仓迭代\n\n'
    text += '实际部署以只多为主，多空保留为研究对照。以下50组账户复用已验收的Data60、61因子和各切分的RF/ExtraTrees预测；不重训，不改变X/Y、手续费、成交量或股东权益账本，只改变一个持仓参数。训练仍止于各切分前，原有五日标签成熟边界及purge不变。\n\n'
    text += '### 10.1 先声明比较与验收规则\n\n'
    text += '共同设置为1亿元、五袖共享现金、目标股票预算99%、每日更新一袖；预测排序结合质量、波动和beta形成既有只多信号。每袖权重和为1，避免用空仓降低换手或回撤。实际仓位由真实成交决定，并非保证始终达到99%。\n'
    text += table(22,'一次只改变一个持仓参数。close5d/open5d各跑2020–2024五个训练截止年，并评估至2024年底；共50账户。',
                  ['方案','相对只多对照的唯一变化','希望检验的问题'],[
                      [NAMES['control'],'200目标/袖，保留前400，10%调整缓冲；L1=0.0015，beta≤0.65','复现原始对照'],
                      [NAMES['turnover_2x'],'L1换手惩罚0.0015→0.003','减少调整能否覆盖信号损失'],
                      [NAMES['retention_3x'],'200目标/袖，保留前400→前600','降低换股频率是否划算'],
                      [NAMES['compact_100'],'200→100目标/袖，其余比例不变','更集中是否提高资金效率'],
                      [NAMES['beta_045'],'beta上限0.65→0.45','更低市场风险是否改善回撤与Sharpe']])
    text += '候选门槛在回测前固定：两种标签分别至少4/5窗口Sharpe改善，配对提升中位数≥0.05；回撤中位数恶化≤1个百分点，最差CAGR下降≤1个百分点；每组平均实际多头仓位≥90%，所有账户通过独立算术审计。通过只代表研究候选，不自动实盘升级。\n\n'
    text += 'L1惩罚参照的是该袖上一轮目标按当前已知价格计算的权重，是目标变动代理；它不等于部分成交后真实持仓的完整交易成本函数。费用、价差和实际换手仍由逐笔成交账本计算。beta上限只约束被刷新袖的估计风险，不是全账户实时beta保证；不可行时沿用已记录的最低可行上限放宽规则。\n\n'
    text += '### 10.2 五窗口结果及一致性\n'
    rows=[]
    for label in cfg['labels']:
        for variant in NAMES:
            r = summary.loc[summary.label.eq(label)&summary.variant.eq(variant)].iloc[0]
            rows.append([label,NAMES[variant],f'{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]',
                         f'{r.cagr_median:.2%}',f'{r.max_drawdown_median:.2%}',f'{r.annual_turnover_median:.1f}',
                         f'{r.mean_long_median:.1%}',f'{r.actual_names_median_median:.0f}'])
    text += table(23,'五窗口统计。Sharpe给中位数[最小,最大]，其余列为中位数；换手为买卖成交额合计/净资产的年化倍数，持股数为全账户实际持股数。重叠窗口不代表独立置信区间。',
                  ['标签','方案','Sharpe','CAGR','最大回撤','双边换手/年','实际多仓','实际持股数'],rows)
    cap = '图 11　上排为2020切分的全研究期净值，包含建仓、费用及实际部分成交；下排每个点为一个切分下候选相对同切分对照的Sharpe差，横线为中位数。没有展示或重新评估2025–2026。'
    text += f'![{cap}](docs/figures/long_only_v68/paired_long_only.png)\n\n*{cap}*\n'
    rows=[]
    for variant in list(NAMES)[1:]:
        gs=[r for r in gate['per_label'] if r['variant']==variant]
        vals=[]
        for label in cfg['labels']:
            r=next(r for r in gs if r['label']==label)
            vals.append(f"{r['sharpe_wins']}/5；{r['paired_sharpe_gain_median']:+.3f}")
        rows.append([NAMES[variant],*vals,'通过' if variant in candidates else '未通过'])
    text += table(24,'预先固定的研究候选门槛。每格为配对Sharpe改善窗口数与变化中位数；通过还需同时满足回撤、CAGR和实际仓位条件。',
                  ['候选','close5d：改善数；变化','open5d：改善数；变化','联合门槛'],rows)
    for variant in list(NAMES)[1:]:
        parts=[]
        for label in cfg['labels']:
            r=summary.loc[summary.variant.eq(variant)&summary.label.eq(label)].iloc[0]
            b=summary.loc[summary.variant.eq('control')&summary.label.eq(label)].iloc[0]
            delta=pairs.loc[pairs.variant.eq(variant)&pairs.label.eq(label)].sharpe_delta.median()
            parts.append(f'{label}配对Sharpe中位变化{delta:+.3f}，双边换手变化{r.annual_turnover_median-b.annual_turnover_median:+.1f}倍/年')
        text += f'\n{NAMES[variant]}：'+ '；'.join(parts)+'。\n'
    control=summary.loc[summary.label.eq('close5d')&summary.variant.eq('control')].iloc[0]
    penalty=summary.loc[summary.label.eq('close5d')&summary.variant.eq('turnover_2x')].iloc[0]
    text += f'\n降低换手的代价不能简单说成收益下降：close5d的CAGR中位数由{control.cagr_median:.2%}升至{penalty.cagr_median:.2%}，但最大回撤中位数由{control.max_drawdown_median:.2%}扩大到{penalty.max_drawdown_median:.2%}，Sharpe中位数反而下降。各列中位数可能来自不同窗口，不能将它们拼成一个账户。\n\n'
    text += '每袖100个候选在open5d下5/5窗口Sharpe改善，但close5d仅3/5；实际全账户持股数中位数只是从约67–72只降到61–66只。原优化器已经将许多候选权重压到零，所以候选数减半并不等于实际持股数减半。更窄的候选集合伴随更高换手，尚不能作为两种标签统一升级的证据。\n\n'
    activity=diagnostic_frame.groupby(['label','variant']).median(numeric_only=True)
    text += f"原beta上限在五窗口的约束生效比例中位数为0；降至0.45后，close5d/open5d仅约{activity.loc[('close5d','beta_045'),'beta_cap_active_fraction']:.1%}/{activity.loc[('open5d','beta_045'),'beta_cap_active_fraction']:.1%}的刷新触及约束。原优化组合的估计beta均值约0.26，所以下调上限多数时候不改变解；这不保证全账户实际beta也是0.26。约束放宽比例及实际单股最大权重另存constraint_activity.csv。\n"
    text += '\n### 10.3 当前结论与研究边界\n\n'
    if candidates:
        text += '通过本轮联合门槛的研究候选为：'+ '、'.join(NAMES[v] for v in candidates)+'。这说明改动在本轮历史配对中较一致，不代表新增样本验证通过；冻结只多策略与第8节成绩仍保留原样。\n\n'
    else:
        text += '四项改动均未同时通过两种标签的联合门槛，继续保留原只多框架。降低换手、减少持股或压低beta各有代价，不能仅凭局部最好Sharpe宣布整体升级。\n\n'
    text += f"全部50账户通过原价现金/股数/权益/费用审计，没有空头或保证金缺口；10组对照与原v63净值最大差为{accepted['max_control_nav_error']:.8f}元。沿用实际涨跌停、T+1、历史费税、五分钟量5%参与率及滑点冲击；open5d依然按官方开盘价成交、以首五分钟量代理竞价容量，该容量没有竞价逐笔证据。\n\n"
    text += '第一次技术接入将无空头预算的空列表误交给只多优化器，所有账户在形成有效成绩前停止；失败目录保留。修复空列表返回后，以新代码哈希建立新快照，实验设置未更改，未删掉困难股票或失败成绩。\n\n'
    text += '五组窗口重叠、已反复参与选型；本轮又发生在保留期结果已知之后。因此研究改善只能作为后续候选证据，不能据此宣称独立泛化或再把2025–2026当新测试集。2020长窗口的20日区块、1000次配对重采样区间保存在paired.csv，仅描述历史路径不确定性，未校正多轮选型偏差。\n\n'
    text += '后续重点是将成本惩罚从旧目标改为真实已成交持仓、处理跨袖净额与退出成本，并在账户层面检验集中度和风险，而不是只在单袖压低beta；这些尚未通过本轮验证，不计入当前成绩。\n'
    (ROOT/'PROJECT.md').write_text(report+text)
    current=yaml.safe_load((ROOT/'data/processed/a_share_posthoc_attribution_v67/publication/config/current_research.yaml').read_text())
    current.update(version='long_only_research_iteration_v68',status='research_candidates_only_frozen_test_unchanged',
                   active_research_entry='scripts/run_long_only_v68.py',active_execution_entry='scripts/run_long_only_v68.py',
                   report_publisher='scripts/publish_long_only_v68.py',report_renderer='scripts/render_long_only_v68.js',
                   report_evidence=str(snapshot.relative_to(ROOT)),delivery_release=str((BASE/'delivery_release.json').relative_to(ROOT)))
    current['long_only_iteration']=dict(protocol='config/long_only_iteration_v68.yaml',accounts=50,
        research_candidates=candidates,production_promoted=False,frozen_strategy_changed=False,new_holdout_evaluations=0)
    current['deployment_preference']='long_only'
    current['short_research_only']=True
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    readme=ROOT/'README.md'; original=(ROOT/'data/processed/a_share_posthoc_attribution_v67/publication/README.md').read_text()
    original=original.replace('事后归因见报告第9节；归因只读取已封板账本，不重训或运行新回测。',
        '只多持仓迭代见报告第10节，仅在2010–2024研究区新增50组配对账户；冻结测试期未重跑。第9节事后归因只读取已封板账本，不重训或运行新回测。')
    original=original.replace('node scripts/render_reversal_v67.js', 'node scripts/render_long_only_v68.js')
    original=original.replace('python scripts/run_current_research.py --phase audit',
                              'python scripts/run_long_only_v68.py --phase audit')
    original+='\n最新只多持仓研究：`config/long_only_iteration_v68.yaml`；入口为`PYTHONPATH=src:scripts python scripts/run_long_only_v68.py --workers 24`，封板后再次调用仅校验。仅使用2010–2024与原有预测，已查看的保留期不再用于选型；结论见报告第10节。渲染使用`node scripts/render_long_only_v68.js /path/to/node_modules`。\n'
    readme.write_text(original)
    write_json(BASE/'publication_evidence.json',dict(snapshot=str(snapshot.relative_to(ROOT)),
        acceptance_sha256=digest(out/'acceptance.json'),report_sha256=digest(ROOT/'PROJECT.md'),
        figure_sha256=digest(figure),constraint_activity_sha256=digest(BASE/'constraint_activity.csv'),
        research_candidates=candidates,frozen_test_results_changed=False))
    print('Single report updated; no reserved-period retest; research candidates',candidates)


if __name__ == '__main__': main()
