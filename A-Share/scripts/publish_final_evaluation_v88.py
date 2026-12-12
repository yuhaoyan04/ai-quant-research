"""One concise final report: locked strategy, complete outcomes and honest limits."""
import json,os,re,subprocess
from pathlib import Path
import numpy as np,pandas as pd,yaml
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.performance_attribution_v82 import hac_regression
from build_factors_v82 import save

B=ROOT/'data/processed/a_share_final_evaluation_v88'
P=ROOT/'data/processed/a_share_research_v87'


def table(headers,rows):return pd.DataFrame(rows,columns=headers).to_markdown(index=False,disable_numparse=True)


def replace_table(text,number,body):
    pattern=rf'(\*\*表 {number}　[^\n]*\n\n)\|[^\n]*\n(?:\|[^\n]*\n)+'
    out,n=re.subn(pattern,lambda m:m[1]+body+'\n',text);require(n==1,'Table replacement failed '+str(number));return out


def plots():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    dest=ROOT/'docs/figures/final_v88';dest.mkdir(parents=True,exist_ok=True)
    market_research=pd.read_parquet(ROOT/'data/processed/a_share_research_v82/benchmark_total_return/csi300_total_return.parquet')
    market_test=pd.read_parquet(B/'benchmark/csi300_total_return.parquet')
    for period,market in [('research',market_research.loc[market_research.trade_date.ge('2020-01-01')]),('evaluation',market_test)]:
        fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True);annual=[]
        for label,color in [('close5d','tab:blue'),('open5d','tab:orange')]:
            path=P/f'physical/accounts/overlap87__{label}__2020__control/nav.parquet' if period=='research' else B/f'physical/accounts/final88__{label}/nav.parquet'
            f=pd.read_parquet(path);nav=f.nav.to_numpy()/1e8;dates=pd.to_datetime(f.trade_date)
            axes[0].plot(dates,nav,label=label,color=color);axes[1].plot(dates,100*(nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1),color=color)
            for year,g in f.groupby(dates.dt.year):
                first=g.index.min();opening=1e8 if first==0 else f.nav.iloc[first-1]
                annual.append(dict(label=label,year=year,value=100*(g.nav.iloc[-1]/opening-1)))
        nav=np.cumprod(1+market.total_return.to_numpy());dates=pd.to_datetime(market.trade_date)
        axes[0].plot(dates,nav,label='CSI300 total return (index, before costs)',color='gray',alpha=.8)
        axes[1].plot(dates,100*(nav/np.maximum.accumulate(np.r_[1,nav])[1:]-1),color='gray',alpha=.8)
        axes[0].set_ylabel('NAV / initial capital');axes[1].set_ylabel('Drawdown (%)');axes[0].legend(fontsize=9)
        for ax in axes:ax.grid(alpha=.2)
        axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=6 if period=='research' else 3));axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.suptitle('Separate static model / cash initialization: '+period);fig.tight_layout();fig.savefig(dest/(period+'_nav.png'),dpi=150);plt.close(fig)
        if period=='research':
            fig,ax=plt.subplots(figsize=(12,3));a=pd.DataFrame(annual);years=sorted(a.year.unique())
            for j,label in enumerate(['close5d','open5d']):
                values=a.loc[a.label.eq(label)].set_index('year').value.reindex(years)
                ax.bar(np.arange(len(years))+(j-.5)*.35,values,.35,label=label)
            ax.set_xticks(range(len(years)),years);ax.set_ylabel('Calendar-year net return (%)');ax.axhline(0,color='gray',linewidth=.7);ax.legend();ax.grid(axis='y',alpha=.2)
            fig.tight_layout();fig.savefig(dest/'research_annual.png',dpi=150);plt.close(fig)


def main():
    for stage in ['fit','preparation','accounts','prediction_audit','analysis']:require(json.loads((B/f'{stage}_acceptance.json').read_text())['status']=='PASS','Missing '+stage)
    cfg=yaml.safe_load((ROOT/'config/final_evaluation_v88.yaml').read_text());decision=json.loads((B/'decision.json').read_text())
    f=pd.read_csv(B/'metrics.csv');annual=pd.read_csv(B/'annual_results.csv');ci=pd.read_csv(B/'uncertainty.csv');bm=json.loads((B/'benchmark_metrics.json').read_text())
    primary=f.loc[f.label.eq('close5d')].iloc[0];passed=decision['economic_gate_passed']
    conclusion='达到预先登记的经济门槛，可封存为研究原型；仍不等于实盘或独立alpha验证。' if passed else '未达到预先登记的经济门槛，不能据此确认有效策略；封存完整研究及未达标结论，不再调参重测这一段。'
    report=(P/'publication/PROJECT.md').read_text()
    report=re.sub(r'### 候选股票范围与分数到权重的映射\n[\s\S]*?(?=## 6\.)','去除模型与先验的重合、或保留25%/50%/75%重合，均未通过固定的跨切分门槛；最终保留全范围排名。[逐组配对证据](data/processed/a_share_research_v87/paired_fold_effects.csv)保留供复核。\n\n',report)
    intro='# A股横截面选股研究\n\n## 1. 研究目标与结论\n\n'
    intro+='用收盘后因子预测下一交易日起的五日收益，构建1亿元只多组合。2010–2024用于研究选型，2006–2009用于预热；2025-01-02至2026-11-25为本次固定策略时间外复核。该区间已被旧策略评估过；本次是新冻结策略的历史时间外复核，不是独立未见测试。\n\n'
    intro+=f'最终策略：279因子、RankX、截面中位数中心化Y、固定CatBoost、价值/低风险先验、五袖风险与换手优化。主标签close5d，对照open5d；测试期不重训、不选标签、不调整参数。主策略净Sharpe {primary.sharpe:.3f}、CAGR {primary.cagr:.2%}、最大回撤{primary.max_drawdown:.2%}。'+conclusion+'\n\n'
    report=intro+report[report.index('![图 1 '):]
    n_inputs=json.loads((B/'inputs/manifest.json').read_text())['rows']
    report=report.replace('| 中证基准 |',f'| 本次复核输入 | {n_inputs:,}行、459交易日，2025–2026-11-25 | 279列按原定义续算，状态筛选不读取未来Y |\n| 中证基准 |')
    report=report.replace('完整分钟复权由StrictMinuteView按新历史表读取，原始柱保持版本归档。','研究期分钟复权由StrictMinuteView读取；本次测试使用封存原始分钟窗口，并用续接历史的同日因果尺度重算端点，原始柱保留。')
    report=report.replace('研究日表到2024-12-31；预测矩阵到12-30','研究日表到2024-12-31；研究预测矩阵到12-30')
    report=report.replace('V82 CatBoost采用RMSE，本轮训练损失见表6','最终CatBoost采用RMSE，表6仅为研究期训练域与目标对照')
    # Keep only the final strategy in the research performance summary.
    summary=pd.read_csv(P/'paired_summary.csv');rows=[]
    for label in ['close5d','open5d']:
        r=summary.loc[summary.variant.eq('control')&summary.label.eq(label)].iloc[0]
        rows.append(['最终统一策略',label,f'{r.sharpe_median:.3f} [{r.sharpe_min:.3f}, {r.sharpe_max:.3f}]',f'{r.cagr_median:.2%}',f'{r.calmar_median:.3f}',f'{r.max_drawdown_max:.2%}',f'{r.annual_turnover_median:.1f}'])
    report=replace_table(report,9,table(['方案','标签','Sharpe中位数 [最小, 最大]','CAGR中位数','Calmar中位数','最坏回撤','年换手'],rows))
    attribution=[];market=pd.read_parquet(ROOT/'data/processed/a_share_research_v82/benchmark_total_return/csi300_total_return.parquet').set_index('trade_date').total_return
    market.index=pd.DatetimeIndex(market.index).as_unit('ns')
    for label in ['close5d','open5d']:
        n=pd.read_parquet(P/f'physical/accounts/overlap87__{label}__2020__control/nav.parquet')
        prior=pd.read_parquet(ROOT/f'data/processed/a_share_research_v82/physical/accounts/modular82__{label}__2020__prior_only/nav.parquet')
        require(n.trade_date.equals(prior.trade_date),'Research attribution calendar differs')
        x=market.reindex(pd.DatetimeIndex(n.trade_date).as_unit('ns')).to_numpy();r=hac_regression(n['return'],x,20);s=hac_regression(n['return'],np.column_stack([x,prior['return']]),20)
        attribution.append([label,f'{r["beta"][0]:.2f}',f'{r["alpha_annual_arithmetic"]:.2%}',f'{r["alpha_t_hac"]:.2f}',f'{s["alpha_annual_arithmetic"]:.2%}',f'{s["alpha_t_hac"]:.2f}'])
    report=replace_table(report,10,table(['最终策略标签','市场β','市场调整α','HAC t','再控制风格α','HAC t'],attribution))
    report=report.replace('分时点研究候选的2020切分收益归因','最终统一策略的2020切分收益归因')
    # Retain only the final strategy's registered research execution stresses.
    stress=json.loads((P/'stress_acceptance.json').read_text());s=pd.DataFrame([dict(x['result'],label=x['label'],scenario=x['scenario']) for x in stress['rows']])
    rows=[]
    for (label,scenario),g in s.groupby(['label','scenario']):rows.append([label,'参与率1%' if scenario=='capacity_one_percent' else '冲击系数1.0',f'{g.sharpe.median():.3f}',f'{g.max_drawdown.max():.2%}',f'{g.mean_gross.median():.1%}'])
    report=replace_table(report,11,table(['标签','研究期压力','Sharpe中位数','最坏回撤','暴露中位数'],rows))
    report=re.sub(r'统一主策略与分时点候选各20个压力情景均核对，.*?\n\n','研究期最终策略的20个执行压力情景已核对，不参与测试期选型；冲击加倍、容量收紧时继续维护部分成交及真实库存。\n\n',report)
    report=re.sub(r'分时点研究候选的2020–2024连续账户为.*?五切分中位数不等于连续五年业绩。','五切分测试窗口重叠，中位数是敏感性描述，不是五份独立验证。下图为2020切分的连续研究账户，不与新训练的测试账户拼接。',report)
    report=re.sub(r'V87仅对2020切分连续账户.*?影响。','研究期选择经历了反复对比，局部区块校正不能覆盖全部历史搜索；最终测试不承担再次选型任务。',report)
    report=report.replace('统一主策略及分时点研究候选执行压力','最终统一策略的研究期执行压力')
    report=report.replace('docs/figures/research_v87/final_nav.png','docs/figures/final_v88/research_nav.png').replace('docs/figures/research_v87/annual_returns.png','docs/figures/final_v88/research_annual.png')
    report=report.replace('展示V82、分时点参考及合格研究候选；未自动更换统一主策略','仅展示最终统一策略的两种标签及未扣费的全收益基准')
    # Remove the old closing statement that still says the reserved interval is closed.
    report=re.sub(r'全部登记案例、失败尝试、成熟日、哈希、预测与账本留存在本轮证据目录。.*?\n?$','',report)
    # Renumber the remaining figures/tables after dropping the obsolete mapping section.
    for old,new in [(9,8),(10,9),(11,10)]:report=report.replace(f'**表 {old}　',f'**表 {new}　')
    for old,new in [(5,4),(6,5)]:report=report.replace(f'![图 {old} ',f'![图 {new} ').replace(f'*图 {old}　',f'*图 {new}　')
    report+='\n## 7. 冻结策略的时间外复核与项目封存\n\n'
    fits=json.loads((B/'fit_acceptance.json').read_text())['models'];last=max(r['last_label_known'] for r in fits)
    report+='本轮先登记策略及门槛，再用2010–2024年已成熟标签各训练一次；最后训练标签可用日为'+last[:10]+'，严格早于2025-01-01。两账户各从1亿元现金启动，覆盖459个交易日，不按年度重置。测试数据末端由既有日线/分钟线交集固定，未按收益截断。\n\n'
    report+='**表 11　固定时间外区间结果；close5d为主策略，open5d仅为事先登记对照，指数未扣交易成本。**\n\n'
    rows=[]
    for r in f.itertuples():rows.append([r.label+'（主）' if r.label=='close5d' else r.label+'（对照）',f'{r.total_return:.2%}',f'{r.cagr:.2%}',f'{r.sharpe:.3f}',f'{r.calmar:.3f}',f'{r.max_drawdown:.2%}',f'{r.mean_gross:.1%}',f'{r.rank_ic_mean:.4f}'])
    rows.append(['沪深300全收益指数',f'{bm["total_return"]:.2%}',f'{bm["cagr"]:.2%}',f'{bm["sharpe"]:.3f}',f'{bm["calmar"]:.3f}',f'{bm["max_drawdown"]:.2%}','100%','—'])
    report+=table(['账户','区间收益','CAGR','Sharpe','Calmar','最大回撤','平均股票暴露','日RankIC'],rows)+'\n\n'
    report+='![图 6 冻结策略时间外净值与回撤。](docs/figures/final_v88/evaluation_nav.png)\n\n*图 6　2025-01-02至2026-11-25，真实库存与权益账本扣费后计值；指数为官方全收益、未扣交易成本。研究与测试使用不同静态训练截止日，分别从现金开始。*\n\n'
    report+='**表 12　同一测试账户的非重叠年度收益；2026年仅截至11月25日，未年化、未重置持仓。**\n\n'
    report+=table(['标签','年份','区间末日','年度/年内收益','该段最大回撤'],[[r.label,str(r.year),str(r.end)[:10],f'{r.total_return:.2%}',f'{r.maximum_drawdown:.2%}'] for r in annual.itertuples()])+'\n\n'
    u=ci.loc[ci.label.eq('close5d')].iloc[0]
    report+=f'主策略市场β为{primary.market_beta:.2f}，年化CAPM α点估计（无风险利率设0）{primary.alpha_annual:.2%}、HAC t={primary.alpha_hac_t:.2f}；20日循环区块、2000次重采样的α区间为[{u.alpha_annual_low:.2%}, {u.alpha_annual_high:.2%}]，区间包含0，尚不能确认稳定alpha。模型日ICIR为{primary.rank_ic_ir:.3f}（未年化），标签覆盖{primary.label_coverage:.2%}，缺失Y未填补。组合含风格先验，不能把全部收益归因于模型。\n\n'
    report+='封板门槛在看结果前固定：主策略净Sharpe≥1、CAGR>0、最大回撤≤20%、市场调整α>0、平均股票暴露≥90%，且账本审核通过。'+conclusion+' 不用对照标签挽救主标签，也不根据这次结果重设超参数。\n\n'
    report+='项目可展示的数据审计、时序隔离、279因子工程、多切分比较、组合优化及现金/股数/权益统一账本均已落地。求职表述应附上本表实际指标与适用区间；财务可用日期仍依赖供应商假设，竞价量和冲击参数未用真实订单校准，该区间已被旧策略评估过，不能宣称独立验证或实盘稳定盈利。\n\n'
    report+='[固定协议](config/final_evaluation_v88.yaml)、[模型与回测完整指标](data/processed/a_share_final_evaluation_v88/metrics.csv)、[逐年结果](data/processed/a_share_final_evaluation_v88/annual_results.csv)及封存清单共同构成复核入口；本地数据和模型不上传Git。\n'
    require(len(report.split('\n'))<=300 and len(report)<=19000,'Final report exceeds concise budget')
    plots();(ROOT/'PROJECT.md').write_text(report)
    recipe=dict(name='full_catboost',model='CatBoostRegressor',parameters=cfg['model_parameters'],factor_count=279,x='rank',target='median',
        training_start='2010-01-01',training_cutoff_exclusive='2025-01-01',training_policy='static',primary_label='close5d',secondary_label='open5d',
        signal=cfg['signal'],portfolio=cfg['portfolio'],execution=cfg['execution'],economic_gate_passed=passed,production_approved=False)
    (ROOT/'config/final_strategy_v88.yaml').write_text(yaml.safe_dump(recipe,sort_keys=False,allow_unicode=True));save(B/'final_strategy.json',recipe)
    current=yaml.safe_load((P/'publication/config/current_research.yaml').read_text())
    current.update(version='final_evaluation_v88',status=decision['final_status'],active_research_entry='scripts/verify_final_evaluation_v88.py',
        active_execution_entry=None,active_evaluation_entry='scripts/verify_final_evaluation_v88.py',active_evaluation_protocol='config/final_evaluation_v88.yaml',
        selected_strategy=recipe,delivery_release=str((B/'delivery_release.json').relative_to(ROOT)),report_evidence=str(B.relative_to(ROOT)),
        report_publisher='scripts/publish_final_evaluation_v88.py',report_renderer='scripts/render_final_evaluation_v88.js',protocol_resolution='config/final_strategy_v88.yaml',
        final_evaluation_daily=str((B/'daily').relative_to(ROOT)),final_evaluation_inputs=str((B/'inputs').relative_to(ROOT)),production_approved=False)
    current['holdout'].update(outcome_evaluation_enabled=False,model_fitting_enabled=False,model_selection_enabled=False,evaluation_completed=True,
        authorized_on='2026-12-11',historical_evaluation_previously_completed=True,previously_observed=True,pristine_independent_validation=False,
        final_first='2025-01-02',final_last='2026-11-25',new_evaluation_requires_new_protocol=True)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    readme='# A股横截面选股研究\n\n[研究报告](PROJECT.md) · [公式与图片阅读版](docs/PROJECT.html)\n\n'
    readme+='279因子、严格滞后标签、固定CatBoost、1亿元只多、五袖组合优化、分钟成交与实际权益账本。\n\n'
    readme+=f'固定时间外复核（2025-01-02至2026-11-25）：主策略净Sharpe {primary.sharpe:.3f}，CAGR {primary.cagr:.2%}，最大回撤{primary.max_drawdown:.2%}。'+conclusion+'\n\n'
    readme+='该区间此前已运行过旧策略评估，本次不称为独立未见验证。数据与模型不上传Git；不是实盘产品。\n\n只读封存校验（需要本地数据、模型及封存清单）：\n\n```bash\nPYTHONPATH=src:scripts .venv/bin/python scripts/run_current_research.py --phase audit\n```\n\n无数据代码测试：\n\n```bash\nPYTHONPATH=src:scripts PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q\n```\n'
    readme+='\n环境安装（建议Python3.12）：\n\n```bash\npython3.12 -m venv .venv\n.venv/bin/python -m pip install -e \".[dev,full-study]\"\n```\n\n无数据测试验证算法、时序和账本边界，不能代替真实数据上的净值复现。完整复核需要匹配版本的本地数据、模型及封存清单；数据来源与假设见主报告。\n\n核心模块：\n\n| 环节 | 入口 |\n|---|---|\n| 因子定义与公式 | [279因子目录](config/factor_catalog_v82.json) |\n| 数据续接与XY准备 | [prepare_final_evaluation_v88.py](scripts/prepare_final_evaluation_v88.py) |\n| 固定模型训练 | [fit_final_evaluation_v88.py](scripts/fit_final_evaluation_v88.py) |\n| 风险与换手优化 | [convex_risk_weights.py](src/quant_research/convex_risk_weights.py) |\n| 实际持股与权益账本 | [回测入口](scripts/run_final_evaluation_v88.py)、[独立审核](scripts/audit_authorized_final_v88.py) |\n| 最终版本校验 | [verify_final_evaluation_v88.py](scripts/verify_final_evaluation_v88.py) |\n\n上述训练与回测脚本用于复核已登记流程；当前默认入口仅做只读校验，任何新选型或新测试都应另建协议，不覆盖本次结论。\n'
    (ROOT/'README.md').write_text(readme)
    subprocess.run(['node','scripts/render_final_evaluation_v88.js',os.environ.get('QUANT_REPORT_NODE_MODULES','/tmp/quant-report-math/node_modules')],cwd=ROOT,check=True)
    save(B/'publication_acceptance.json',dict(status='PASS',source_sha256=sha256(__file__),report_sha256=sha256(ROOT/'PROJECT.md'),economic_gate_passed=passed,holdout_accessed=True))
    print('Published completed project',len(report.splitlines()),'lines; economic pass',passed,flush=True)


if __name__=='__main__':main()
