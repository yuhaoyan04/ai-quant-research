"""Append descriptive attribution to the one report; frozen strategy stays unchanged."""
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
P=ROOT/'data/processed/a_share_posthoc_attribution_v67'
F=ROOT/'data/processed/a_share_final_holdout_v66'
FIG=ROOT/'docs/figures/posthoc_v67'


def table(n,caption,cols,rows):
    return f'\n\n**表 {n}　{caption}**\n\n| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n\n'


def main():
    accepted=json.loads((P/'acceptance.json').read_text());assert accepted['accounts']==24 and accepted['no_models_or_backtests_run']
    for n,sha in accepted['files'].items():assert digest(P/n)==sha
    score=json.loads((P/'score_acceptance.json').read_text())
    for n,sha in score['files'].items():assert digest(P/n)==sha
    f=pd.read_csv(P/'accounts.csv');ls=f.loc[f.label.eq('close5d')&f.direction.eq('long_short')].copy()
    historical=ls.loc[ls.era.eq('research')].sort_values('cut');test=ls.loc[ls.era.eq('reserved')].iloc[0]
    assert len(historical)==5
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False;FIG.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
    labels=[c[:4]+'–24' for c in historical.cut]+['保留期']
    combined=pd.concat([historical,pd.DataFrame([test])],ignore_index=True);x=np.arange(6)
    ax[0].bar(x-.18,combined.long_net_arithmetic_mean*100,width=.36,color='#2476a8',label='多头净贡献')
    ax[0].bar(x+.18,combined.short_net_arithmetic_mean*100,width=.36,color='#d47b24',label='空头净贡献')
    ax[0].set_title('变化集中在空头');ax[0].set_ylabel('年化日均收益贡献（%）');ax[0].legend(fontsize=9)
    ax[0].set_xticks(x,labels,rotation=30)
    d=pd.read_parquet(P/'accounts/long_short_close5d/daily.parquet');dates=pd.to_datetime(d.trade_date)
    ax[1].plot(dates,d.long_net_pnl.cumsum()/1e4,color='#2476a8',label='多头累计净损益')
    ax[1].plot(dates,d.short_net_pnl.cumsum()/1e4,color='#d47b24',label='空头累计净损益')
    ax[1].set_title('保留期实际损益，未重跑策略');ax[1].set_ylabel('累计损益（万元）');ax[1].legend(fontsize=9);ax[1].tick_params(axis='x',rotation=30)
    ax[2].bar(x-.18,combined.long_market_beta,width=.36,color='#2476a8',label='多头beta贡献')
    ax[2].bar(x+.18,combined.short_market_beta,width=.36,color='#d47b24',label='空头beta贡献')
    ax[2].set_title('名义配平保留了市场方向风险');ax[2].set_ylabel('事后市场beta贡献');ax[2].set_xticks(x,labels,rotation=30);ax[2].legend(fontsize=9)
    for a in ax:a.axhline(0,color='#777',lw=.8);a.grid(axis='y',alpha=.2)
    fig.savefig(FIG/'reversal.png',dpi=170);plt.close(fig)
    report=(F/'publication/PROJECT.md').read_text()
    report=report.replace('<!-- strategy-study: v66; final-fixed-evaluation -->','<!-- strategy-study: v67; fixed-evaluation plus posthoc-attribution -->')
    report=report.replace('最终验证见第8节。','最终验证见第8节，收益反转的事后归因见第9节；封板策略与成绩保持不变。')
    text='\n## 9. 为什么多空优势在保留期反转\n\n本节只读取已封板账本、预测和行情，不重训、不运行新回测、不根据保留期改参数。24组账户（两种标签、两种方向、五个研究切分及一个保留期）的多空损益逐日拆分后，均与总账户净值变化对齐，最大残差不足0.01元。\n\n'
    text+='### 9.1 主要变化发生在空头，成本水平基本延续\n\n'
    rows=[]
    for r in combined.itertuples():
        span=r.cut[:4]+'–2024' if r.era=='research' else '2025–2026保留期'
        rows.append([span,f'{r.long_net_arithmetic_mean:.2%}',f'{r.short_net_arithmetic_mean:.2%}',f'{r.volatility:.2%}',f'{r.sharpe:.3f}',f'{r.fee_drag+r.borrow_drag+r.slippage_drag:.2%}'])
    text+=table(20,'close5d多空账户的分腿核算。收益贡献和成本为平均日收益×252，统一除以前一日总账户净值；分腿贡献可相加，CAGR与Sharpe不可相加。成本加回仅核算同一实际路径，不代表另一条无摩擦策略。',
        ['窗口','多头净贡献','空头净贡献','组合年化波动','Sharpe','年化成本拖累'],rows)
    text+='多头贡献由研究期4.79%–6.46%变为保留期6.19%，变化较小；空头净贡献由10.39%–21.71%变为−0.93%。原先的主要利润来源变成了净拖累。\n\n空头的同路径、成本加回收益空间由研究期16.31%–27.22%降到4.78%。保留期空头核算为：\n\n'
    text+=r'''$$
\underbrace{4.78\%}_{\text{同路径空头成本加回贡献}}
-\underbrace{1.29\%}_{\text{空头交易费税}}
-\underbrace{3.33\%}_{\text{融券利息及逾期费}}
-\underbrace{1.09\%}_{\text{空头执行价差}}
=-0.93\%.
$$
'''
    text+='\n整体多空成本拖累研究期约6.41%–6.93%、保留期6.93%。因此，本次反转主要表现为成本前收益空间收缩；相近的成本负担开始吞掉空头收益，并非费率突然改变。这里的“成本前”仍保留真实成交数量、下单延迟和持仓路径，股息补偿已计入证券损益，不能再次扣除。\n\n'
    text+='### 9.2 名义多空配平没有消除市场风险\n\n多空收益相关性由研究期−0.35至−0.42减弱到−0.075；空头贡献序列的年化波动由10.63%–13.23%升至14.32%。多头贡献波动为5.80%，空头不再提供原有程度的波动抵消，组合波动升至15.04%，高于研究期9.84%–12.04%。\n\n多空金额接近并不保证beta接近零。保留期事后回归的贡献为：\n\n'
    text+=r'''$$
\beta_P=\underbrace{0.112}_{\text{多头收益贡献序列}}
+\underbrace{(-0.520)}_{\text{空头收益贡献序列}}
=-0.408.
$$
'''
    text+='\n把实际贡献代入组合公式，可以直接看到Sharpe如何下降：\n\n'
    text+=r'''$$
\sigma_P=\sqrt{(5.80\%)^2+(14.32\%)^2+2(-0.075)(5.80\%)(14.32\%)}\approx15.04\%,
\qquad \mathrm{Sharpe}_P=\frac{6.19\%-0.93\%}{15.04\%}\approx0.35.
$$
'''
    text+='\n当前组合优化约束主要作用于多头，空头采用另一个持仓规则，没有联合约束整个组合的市场与风格beta。实际名义仓位约39.0%多头、36.8%空头，却形成了明显的市场负暴露。RankX和Y减截面中位数也不会自动消除个股beta差异。\n\n'
    text+='![图 10 对比全部五个历史切分与保留期：左图为空头净贡献的变化，中图为同一保留期账本的累计现金损益拆分，右图为事后beta贡献。每条损益曲线均以整个账户计量，不能当作可独立运行的分腿策略净值。](docs/figures/posthoc_v67/reversal.png)\n\n*图 10　对比全部五个历史切分与保留期：左图为空头净贡献的变化，中图为同一保留期账本的累计现金损益拆分，右图为事后beta贡献。每条损益曲线均以整个账户计量，不能当作可独立运行的分腿策略净值。*\n\n'
    text+='最大回撤由净值机械定位在2025-05-28至2026-06-30。该段多头净赚383.63万元，空头净亏3295.28万元，合计净亏2911.64万元，形成27.31%回撤；同期沪深300价格指数上涨29.80%、中证1000上涨47.21%。后期回落时空头虽有恢复，已经产生的波动与回撤不会消失。\n\n这些数据支持市场和风格暴露放大风险的解释，但两个价格指数因子不足以解释全部收益下降：多空回归年化截距由研究期17.99%–25.88%降至5.79%。不能仅用“市场由跌转涨”解释全部变化，也不能把这个截距当作已证明的纯alpha。\n\n'
    text+='### 9.3 正RankIC与空头净亏损并不矛盾\n\n'
    pool=pd.read_csv(P/'score_pool_summary.csv');holding=pd.read_csv(P/'holdings_latest_rank.csv');rows=[]
    for label in ['close5d','open5d']:
        q=pool.loc[pool.label.eq(label)].set_index('pool');h=holding.loc[holding.label.eq(label)&holding.direction.eq('long_short')&holding.side.eq('short')]
        rows.append([label,f"{q.loc['all_signal','rank_ic']:.4f}",f"{q.loc['loan_candidate','rank_ic']:.4f}",f"{q.loc['loan_candidate','rows']:.0f}",f'{h.all_rank.mean():.1%} / {h.loan_rank.mean():.1%}'])
    text+=table(21,'预测排序诊断。融券候选池按前一日存量5%、流动性及已知交易状态重建，不代表真实券商可借库存。分位0表示最低分；实际持仓按最新前一日信号评价，并非原下单分位。五日标签为未扣交易成本的代理收益，不能直接复合成策略净值。',
        ['标签','全截面RankIC','融券候选池RankIC','日均候选数','实际空头全局/池内平均分位'],rows)
    text+='排序在候选池内仍为正，不能据此称模型完全失效；实际空头也确实偏低分，不能笼统归咎于“选不到低分股”。但相关系数不保证每个低分股票的绝对收益为负，也不保证低分组合扣除费用后有利可图。数量上限、成交约束、缓冲持有与个股权重进一步改变了预测排序对应的实际收益。以上诊断尚不能单独识别各环节的因果贡献。\n\n'
    text+='### 9.4 如何理解研究期的优势\n\n只多与多空不是同一套多头仓位再加空头：只多每袖200个目标、保留400名、10%调整缓冲；多空每袖原始50多/50空、保留倍数3、20%缓冲，空头还受借券和容量约束。只多的多头ADV门槛与多空多头也不相同。保留期只多平均仓位94.1%，多空多头约39.0%。资金分配影响收益规模，而Sharpe反转还取决于空头净收益及协方差，不能仅用“多头资金减半”解释。\n\n此前所谓验证表现来自反复用于选型的研究窗口，且五个窗口大量重叠；各窗口与保留期的模型训练截止日期也不同。高历史Sharpe包含选型偏差风险，不能当作同一固定模型的五次独立验证。已确认的事实是空头利润空间收缩、净贡献转负、风险抵消减弱；模型泛化、行业风格、持仓和可交易性各自影响多少，还需要新的受控研究设计。\n\n本次不以保留期重新挑选方案。后续应在研究区设计同一多头配权下的成对实验、联合beta/风格约束，以及券源约束下的分组和执行诊断；这些是待验证问题，不是已经证明能恢复Sharpe的改进。冻结的策略、数据、模型和第8节成绩保持不变。\n'
    (ROOT/'PROJECT.md').write_text(report+text)
    current=yaml.safe_load((F/'publication/config/current_research.yaml').read_text());current.update(version='frozen_evaluation_posthoc_attribution_v67',
        status='fixed_results_with_posthoc_explanation_no_strategy_change',report_publisher='scripts/publish_reversal_v67.py',
        report_evidence=str(P.relative_to(ROOT)),delivery_release=str((P/'delivery_release.json').relative_to(ROOT)),
        posthoc_protocol='config/posthoc_attribution_v67.yaml',posthoc_strategy_changes=False)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    readme=(F/'publication/README.md').read_text();readme=readme.replace('当前采用Data60','事后归因见报告第9节；归因只读取已封板账本，不重训或运行新回测。当前采用Data60')
    readme=readme.replace('node scripts/render_final_holdout_v66.js','node scripts/render_reversal_v67.js')
    (ROOT/'README.md').write_text(readme)
    write_json(P/'publication_evidence.json',dict(report_sha256=digest(ROOT/'PROJECT.md'),source_sha256=digest(__file__),
        ledger_attribution_sha256=digest(P/'acceptance.json'),score_attribution_sha256=digest(P/'score_acceptance.json'),
        figure_sha256=digest(FIG/'reversal.png'),no_new_backtests=True,no_strategy_change=True))
    print('One maintained report:24 saved-account attributions; no new fits or backtests',flush=True)


if __name__=='__main__':main()
