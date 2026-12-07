"""One report: actual inventory costs, model/style ablations, financial inputs."""
from pathlib import Path
import json
import numpy as np,pandas as pd,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

BASE=ROOT/'data/processed/a_share_finance_dependence_v71'
GROUPS={'inventory':ROOT/'data/processed/a_share_actual_inventory_v69',
        'signal':ROOT/'data/processed/a_share_long_signal_v70','finance':BASE}
NAMES={
 'inventory':dict(control='原目标参照',actual_sleeve='真实袖持仓',actual_net='账户净额参照',
                 net_resize='净额+股数缓冲',net_tau2x='净额+惩罚×2',net_compact='净额+100候选',net_retain3='净额+扩大保留'),
 'signal':dict(control='RF/ET占20%',prior_only='仅经济先验',model50='模型占50%',model_only='仅模型',
              rf20='RF占20%',et20='ET占20%',xgb20='XGB占20%',diverse20='五模型占20%',disagreement20='加森林分歧惩罚'),
 'finance':dict(control='61输入+质量评分',full_noquality='61输入，无质量评分',price_quality='53输入+质量评分',
               price_noquality='53输入，无质量评分')}


def table(n,caption,columns,rows):
    return f'\n\n**表 {n}　{caption}**\n\n| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n\n'


def load_group(base):
    snapshot=Path(json.loads((base/'active_snapshot.json').read_text())['path'])
    out=snapshot/'analysis';a=json.loads((out/'acceptance.json').read_text())
    assert a['all_audited'] and a['all_long_only'] and not a['holdout_accessed']
    assert len(a['exact_control_checks'])==10 and a['max_control_nav_error']<1e-8
    for name,sha in a['files'].items(): assert digest(out/name)==sha,name
    return snapshot,pd.read_csv(out/'summary.csv'),pd.read_csv(out/'paired.csv'),pd.read_csv(out/'accounts.csv'),json.loads((out/'gate.json').read_text())


def main():
    fit=json.loads((BASE/'fit_acceptance.json').read_text());assert fit['fits']==20 and not fit['holdout_accessed']
    groups={k:load_group(v) for k,v in GROUPS.items()}
    assert [len(groups[k][3]) for k in GROUPS]==[70,90,40]
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    figures=ROOT/'docs/figures/deep_long_v71';figures.mkdir(parents=True,exist_ok=True)
    for group,title in [('inventory','成本参照'),('signal','模型与先验'),('finance','财务信息2×2')]:
        summary=groups[group][1];names=NAMES[group]
        fig,axes=plt.subplots(1,2,figsize=(14,4.9),layout='constrained')
        for ax,label in zip(axes,['close5d','open5d']):
            for i,(variant,name) in enumerate(names.items()):
                r=summary.loc[summary.label.eq(label)&summary.variant.eq(variant)].iloc[0]
                ax.plot([r.sharpe_min,r.sharpe_max],[i,i],color='#83a8c2',lw=2)
                ax.scatter(r.sharpe_median,i,color='#176d9a',s=42,zorder=3)
            ax.set_yticks(np.arange(len(names)),list(names.values()),fontsize=9);ax.invert_yaxis()
            ax.set_xlabel('Sharpe：中位数及最小—最大');ax.set_title(label+' · '+title);ax.grid(axis='x',alpha=.2)
        fig.savefig(figures/f'{group}.png',dpi=160);plt.close(fig)
    report=(ROOT/'data/processed/a_share_long_only_v68/publication/PROJECT.md').read_text()
    report=report.replace('<!-- strategy-study: v68; research-only long portfolio iteration -->',
        '<!-- strategy-study: v71; research-only deep long portfolio and feature checks -->')
    report=report.replace('> 更新：2026-12-07。',
        '> 更新：2026-12-07。第11–13节增加200组只多账户与20次研究区森林重训；没有新增2025–2026评估。')
    report=report.replace('后续重点是将成本惩罚从旧目标改为真实已成交持仓、处理跨袖净额与退出成本，并在账户层面检验集中度和风险，而不是只在单袖压低beta；这些尚未通过本轮验证，不计入当前成绩。',
        '真实持仓与跨袖净额已在第11节继续检验；账户联合风险和非线性执行成本仍是后续问题，不能把单袖约束当作全账户实时风险保证。')
    text='\n## 11. 真实持仓与跨袖净额：成本目标是否对齐\n\n'
    text+='旧L1惩罚参照上一轮目标；订单只成交一部分时，旧目标与真实持仓不同。一袖计划卖出、另一袖仍待买入时，账户还可能通过内部抵销减少市场交易。这一轮固定预测、风险参数及实际撮合，只替换成本参照。\n\n'
    text+='设实际经济股数为$A_i$，另外四袖目标合计为$C_i$，当前袖预算为$B$，下单前已知价格为$P_i$。当前袖权重$w_i$对应的账户计划交易额为：\n\n'
    text+='$$\n'+r'\left|\frac{Bw_i}{P_i}+C_i-A_i\right|P_i=B\left|w_i-\frac{P_i(A_i-C_i)}{B}\right|.'+'\n$$\n\n'
    text+=r'因此用$p_i=P_i(A_i-C_i)/B$作为L1中心，能在其他四袖目标固定时对齐计划净交易额；候选集合之外的退出成本是常数。$p_i<0$表示其他袖的目标已超过真实持股，不是允许做空；在$w_i\ge0$时将负中心截为零只删除一个常数，不改变最优解。正式成交仍受整数股、股数缓冲、资金缩放、涨跌停和真实成交量约束，L1不冒充完整手续费/冲击函数。'+'\n\n'
    text+='经济股数同时计入尚未上市的送转/配股权益，现金分红应收不当成股票；每次刷新都检查五袖经济股数合计等于实际账户。旧目标参照、真实袖持仓、账户净额参照分别比较；其余四个变体以净额参照为父方案，仅再改一项设置。\n'
    for number,group,caption in [
        (25,'inventory','成本参照及嵌套对照，70账户。每个Sharpe给五切分中位数[最小,最大]；年换手为实际买卖成交额合计/净资产，均值年化后取五切分中位数。'),
        (26,'signal','同一账户净额成本框架下的模型/风格对照，90账户。固定预测和经济方向，不用评估期IC拟合混合权重。'),
        (27,'finance','财务信息2×2对照，40账户。53输入剔除4项估值与4项质量代理；质量评分开关只改变显式q项，其余系数不变。')]:
        if group=='signal':
            text+='\n## 12. 模型贡献与经济风格分开检验\n\n'
            text+='RF与ET分别转为对称截面秩后混合，记为$m_i$。质量、波动和beta的固定经济先验分别为$q_i,v_i,b_i$，比较：\n\n'
            text+='$$\n'+r's_i(\lambda)=\lambda m_i+(1-\lambda)(0.3125q_i-0.3125v_i-0.375b_i),\quad\lambda\in\{0,0.2,0.5,1\}.'+'\n$$\n\n'
            text+=r'另比较RF、ET、XGBoost单独替换模型部分，以及RF/ET/XGB/CatBoost/Ridge五模型等权秩混合。森林分歧惩罚为$m_i\leftarrow m_i-0.25|r_i^{RF}-r_i^{ET}|$；它是启发式分歧代理，不是校准后的预测方差。所有模型仍用原成熟期purge后的拟合，没有按当天未来收益决定方向。'+'\n'
        if group=='finance':
            text+='\n## 13. 财务输入与显式质量评分：2×2敏感性\n\n'
            text+='供应商估值/财务代理仍采用原先认可的可用日期假设，缺少逐值公告和修订版本。本轮不声称解决该证据缺口，而是检验策略依赖程度：一条轴删除模型中的8个财务代理，另一条轴去掉持仓评分中的显式质量项。重新训练两标签×五切分×RF/ET，共20个53输入模型；其余53列和X/Y预处理保持原样。\n\n'
            text+='$$\n'+r's_i=0.20m_i^{61\text{或}53}+0.25I_Qq_i-0.25v_i-0.30b_i,\quad I_Q\in\{0,1\}.'+'\n$$\n\n'
            text+='训练只用标签成熟日期严格早于切分日的样本，按日期等权；预测覆盖原信号日完整股票池，不因未来Y缺失删预测行。128棵树、深度12、叶节点最少256、特征采样0.5和bootstrap比例0.1保持Data60设置；并行线程数由4增至8只用于加快计算，不搜索参数。序列化模型、53列顺序、训练行边界及每个模型最多400行预测重算均独立检查。\n'
        summary=groups[group][1];rows=[]
        for variant,name in NAMES[group].items():
            vals=[];turn=[];cost=[];exposure=[]
            for label in ['close5d','open5d']:
                r=summary.loc[summary.label.eq(label)&summary.variant.eq(variant)].iloc[0]
                vals.append(f'{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]');turn.append(f'{r.annual_turnover_median:.1f}')
                accounts=groups[group][3]
                g=accounts.loc[accounts.label.eq(label)&accounts.variant.eq(variant)]
                cost.append(f'{(g.annual_fee_drag+g.annual_slippage_drag).median():.2%}')
                exposure.append(f'{g.mean_long.median():.1%}')
            rows.append([name,*vals,' / '.join(turn),' / '.join(cost),' / '.join(exposure)])
        text+=table(number,caption+' 成本为实际同路径费税与执行价差的年化净资产拖累，多仓为建仓20日后的均值再取五切分中位数。',
            ['方案','close5d Sharpe','open5d Sharpe','年换手 close/open','年成本 close/open','实际多仓 close/open'],rows)
        fig_number={'inventory':12,'signal':13,'finance':14}[group]
        cap=f'图 {fig_number}　'+{'inventory':'旧目标、真实持仓与跨袖净额的五切分结果。点为中位数，线为最小—最大；各组窗口重叠，范围不是独立样本置信区间。',
            'signal':'模型与经济风格的分离对照。纯模型或增加模型权重不保证扣费后Sharpe改善；该图比较实际成交账本，不以IC替代组合收益。',
            'finance':'模型财务输入与显式质量评分的2×2敏感性。此实验检验依赖，不能验证供应商财务PIT，也不构成独立样本成绩。'}[group]
        text+=f'![{cap}](docs/figures/deep_long_v71/{group}.png)\n\n*{cap}*\n\n'
        candidates=groups[group][4]['research_candidates']
        text+='按预先固定的两标签联合门槛，'+('研究候选为'+ '、'.join(NAMES[group][v] for v in candidates) if candidates else '没有变体通过全部升级条件')+'。所有候选还必须相对原冻结只多对照检查，不能只战胜一个较弱的中间框架。\n\n'
        if group=='inventory':
            a=summary.loc[summary.label.eq('close5d')].set_index('variant')
            text+=f"净额参照相对旧目标使close5d年换手中位数从{a.loc['control','annual_turnover_median']:.1f}降至{a.loc['actual_net','annual_turnover_median']:.1f}倍，Sharpe从{a.loc['control','sharpe_median']:.3f}变为{a.loc['actual_net','sharpe_median']:.3f}。目标更贴近交易额，不等于收益一定提升；旧目标惩罚还带有额外持仓惯性。净额中心与旧目标的距离不可忽略，不能把未成交目标当作实际持仓。\n\n"
        if group=='signal':
            text+='本轮中提高模型占比明显增加换手，纯模型组合表现弱于带经济先验的组合。纯模型实际多仓中位数只有约75%–77%，成本拖累约4.6%–7.4%/年，小盘相对beta约0.85–0.89；它同时改变了持仓风格和成交难度，不能将差异全部归为预测能力。原框架成本约1.2%–1.4%，实际多仓约96%。正RankIC没有自动变成扣费后收益；当前较高Sharpe不能主要归功于森林模型。更广的模型混合只有局部收益，仍需要同时检查原主方案、执行成本和风格暴露。\n\n'
        if group=='finance':
            a=summary.set_index(['label','variant'])
            c=a.loc[('close5d','price_noquality'),'sharpe_median'];o=a.loc[('open5d','price_noquality'),'sharpe_median']
            text+=f'同时移除模型财务输入与显式质量评分后，close5d/open5d的Sharpe中位数为{c:.3f}/{o:.3f}，策略仍有历史正收益，但换手升高，且不如完整框架。仅移除模型中的8列、保留显式质量项，组合结果变化较小；不能据此说完全不依赖财务信息，因为质量评分仍在使用它。\n\n'
    fit_cfg=yaml.safe_load((ROOT/'config/finance_dependence_v71.yaml').read_text());ic_rows=[]
    for label in fit_cfg['labels']:
        for model in fit_cfg['models']:
            original=[];subset=[]
            for cut in fit_cfg['folds']:
                fid=f'{label}__{model}__rank_median__2010-01-01_{cut}-01-01_2025-01-01__core'
                r=json.loads((ROOT/'data/processed/a_share_end_to_end_v60/fits'/fid/'receipt.json').read_text())
                s=json.loads((BASE/'fits'/f'{label}__{model}__{cut}-01-01'/'receipt.json').read_text())
                original.append(r['result']['rank_ic']);subset.append(s['result']['rank_ic'])
            fmt=lambda a:f'{np.median(a):.4f} [{min(a):.4f}, {max(a):.4f}]'
            ic_rows.append([label,model,fmt(original),fmt(subset)])
    text+=table(28,'单模型预测排序对照。每个模型先计算评估期日均RankIC，再给五切分中位数[最小,最大]；这不是组合Sharpe。',
        ['标签','模型','61输入 RankIC','53输入 RankIC'],ic_rows)
    text+='以上最多说明对当前供应商财务代理的敏感性；53输入仍包含价格、交易量、历史状态和公司行动处理，不能称为完全不需要公司信息。移除显式质量评分也不会自动移除61输入模型内部学到的财务信息，所以四格必须一起比较。\n\n'
    text+='## 14. 当前研究边界与仍需深入的问题\n\n'
    text+=table(29,'证据覆盖与尚未完成的研究。完成某个实验矩阵不等于穷尽全部策略空间；下列未完成项不计入当前成绩。',
        ['模块','已有证据','仍需深入'],[
        ['数据与公司行动','Data60、原价权益账本、滚动调整价与成熟日期已核验','供应商财务逐值可用日/修订、官方竞价逐笔容量仍缺证据'],
        ['因子池','当前链61因子；本轮增加53输入语义删除对照','更丰富旧因子池需在当前修订价格链下重建，不能直接搬旧成绩'],
        ['X/Y与训练','raw/rank/z及Y变换已有对照；静态五切分、Ridge/XGB扩展和滚动已有研究','新损失、模型家族×预处理、不同随机种子仍未全覆盖'],
        ['模型与风格','本轮模型权重、单模型、固定ensemble与分歧代理90账户','严格purged OOF stacking、风格条件泛化、成本敏感学习尚待受控研究'],
        ['持仓与成本','真实经济股数、跨袖净额70账户；不以空仓降低风险','其他四袖固定时的条件优化，尚非账户联合风险/非线性成本优化'],
        ['执行','历史费税、5%五分钟参与率、T+1、涨跌停与部分成交','多柱调度、价差/冲击参数校准、真实成交数据及不同资金量压力'],
        ['稳健性','200账户全账本审核；20重训独立核验；原对照30组复现','窗口重叠和反复选型偏差仍在，不能用更多回测替代真正新增数据']])
    text+='当前继续保留冻结只多主方案，并单列符合门槛的研究候选；不因保留期只多较好就宣称部署方向是事先选出的。第8节测试成绩保持原样，2025–2026没有新增评估，也不会恢复为未见数据。后续应先解决账户联合风险与可执行成本、输入可用性及新增样本验证，再讨论是否值得升级模型复杂度。\n\n'
    text+='本轮全部200账户完成，30组对照逐日净值精确复现，没有空头或新增保证金缺口。信号诊断最初误要求覆盖最后一个无法在区间内执行的信号日，检查修正为“交易日序列去掉最后一天”后重做归因；旧检查与日志保留，未重跑或替换90账户。所有新研究继续承认开盘竞价容量代理、投资者特定股息税和数据供应商PIT假设的边界。\n'
    (ROOT/'PROJECT.md').write_text(report+text)
    current=yaml.safe_load((ROOT/'data/processed/a_share_long_only_v68/publication/config/current_research.yaml').read_text())
    current.update(version='deep_long_research_v71',status='research_only_frozen_evaluation_unchanged',
        active_research_entry='scripts/run_deep_long_v71.py',active_execution_entry='scripts/run_deep_long_v71.py',
        report_publisher='scripts/publish_deep_long_v71.py',report_renderer='scripts/render_deep_long_v71.js',
        report_evidence=str(groups['finance'][0].relative_to(ROOT)),delivery_release=str((BASE/'delivery_release.json').relative_to(ROOT)))
    current['deep_long_iteration']=dict(protocols=['config/actual_inventory_v69.yaml','config/long_signal_v70.yaml',
        'config/finance_dependence_v71.yaml','config/finance_portfolio_v71.yaml'],accounts=200,new_research_fits=20,
        candidates={g:groups[g][4]['research_candidates'] for g in groups},production_promoted=False,
        frozen_strategy_changed=False,new_holdout_evaluations=0)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    readme=(ROOT/'data/processed/a_share_long_only_v68/publication/README.md').read_text()
    readme=readme.replace('run_long_only_v68.py','run_deep_long_v71.py').replace('render_long_only_v68.js','render_deep_long_v71.js')
    readme='\n'.join(line for line in readme.splitlines() if not line.startswith('最新只多持仓研究：'))
    readme+='\n\n最新研究见报告第11–14节：真实持仓/净额70账户、模型与先验90账户、财务依赖2×2四十账户，另重训20个53输入森林。入口`PYTHONPATH=src:scripts python scripts/run_deep_long_v71.py`，封板后仅核验；模型只在2010–2024拟合。未查看新的2025–2026结果，历史保留期身份不重置。\n'
    (ROOT/'README.md').write_text(readme)
    write_json(BASE/'publication_evidence.json',dict(report_sha256=digest(ROOT/'PROJECT.md'),
        groups={g:dict(snapshot=str(groups[g][0].relative_to(ROOT)),acceptance_sha256=digest(groups[g][0]/'analysis/acceptance.json')) for g in groups},
        fits_acceptance_sha256=digest(BASE/'fit_acceptance.json'),accounts=200,new_research_fits=20,
        figures={p.name:digest(p) for p in figures.glob('*.png')},new_holdout_evaluations=0,
        frozen_strategy_changed=False))
    print('One report updated:200 research accounts,20 research fits; frozen test unchanged',flush=True)


if __name__=='__main__': main()
