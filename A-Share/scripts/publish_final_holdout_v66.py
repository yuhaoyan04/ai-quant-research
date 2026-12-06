"""Maintain the single report from all four frozen, independently audited accounts."""
import json,re
from pathlib import Path
import numpy as np,pandas as pd,yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66';FIG=ROOT/'docs/figures/final_holdout_v66'
LABELS={'long_close5d':'只多·尾盘','long_short_close5d':'多空·尾盘','long_open5d':'只多·开盘','long_short_open5d':'多空·开盘'}


def table(number,caption,columns,rows):
    return '\n\n**表 '+str(number)+'　'+caption+'**\n\n| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n\n'


def draw(snapshot,accounts):
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False;FIG.mkdir(parents=True,exist_ok=True)
    b=pd.read_parquet(ROOT/'data/a_share_full/benchmark_indices.parquet',columns=['trade_date','close'],
        filters=[('instrument_id','=','sh.000300'),('trade_date','>=','2025-01-02'),('trade_date','<=','2026-11-25')]).sort_values('trade_date')
    fig,axes=plt.subplots(2,2,figsize=(13,7.3),layout='constrained',sharex=True)
    for j,clock in enumerate(['close5d','open5d']):
        for direction,color in [('long','#2476a8'),('long_short','#d47b24')]:
            account_id=f'{direction}_{clock}';n=pd.read_parquet(snapshot/'accounts'/account_id/'nav.parquet');d=pd.to_datetime(n.trade_date);v=n.nav/1e8
            axes[0,j].plot(d,v,label=LABELS[account_id],color=color,lw=1.7)
            axes[1,j].plot(d,(v/v.cummax()-1)*100,color=color,lw=1.3)
        axes[0,j].plot(pd.to_datetime(b.trade_date),b.close/b.close.iloc[0],label='沪深300价格指数',ls='--',color='#7a8590',lw=1.2)
        axes[0,j].set_title('尾盘14:50–14:55执行' if j==0 else '官方开盘价条件执行')
        axes[0,j].set_ylabel('净值（初始=1）');axes[1,j].set_ylabel('回撤（%）');axes[0,j].legend(loc='upper left',fontsize=9)
        for ax in axes[:,j]:
            ax.grid(alpha=.2);ax.axvline(pd.Timestamp('2026-01-01'),color='#aeb5bd',lw=.8,ls=':')
        axes[1,j].tick_params(axis='x',labelrotation=25)
    fig.savefig(FIG/'nav_drawdown.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.2),layout='constrained');ids=list(LABELS);x=np.arange(4);f=accounts.set_index('id').loc[ids]
    axes[0].bar(x-.17,f.full_mean_long*100,label='多头',width=.34,color='#2476a8')
    axes[0].bar(x+.17,f.full_mean_short*100,label='空头',width=.34,color='#d47b24')
    axes[0].set_ylabel('全区间平均仓位（%）');axes[0].legend()
    base=np.zeros(4)
    for col,label,color in [('fees','交易费税','#2476a8'),('borrow','融券利息与逾期费','#d47b24'),('slippage','估计执行价差','#86aaa1')]:
        value=f[col].to_numpy()/1e4;axes[1].bar(x,value,bottom=base,label=label,color=color);base+=value
    axes[1].set_ylabel('累计金额（万元）');axes[1].legend(fontsize=9)
    for ax in axes:
        ax.set_xticks(x,[LABELS[i] for i in ids],rotation=20);ax.grid(axis='y',alpha=.2)
    fig.savefig(FIG/'exposure_cost.png',dpi=170);plt.close(fig)


def main():
    snapshot=Path(json.loads((P/'active_snapshot.json').read_text())['path']);accept=json.loads((snapshot/'analysis/acceptance.json').read_text())
    assert accept['accounts']==4 and accept['no_selection_or_retuning']
    for name,sha in accept['files'].items():assert digest(snapshot/'analysis'/name)==sha
    f=pd.read_csv(snapshot/'analysis/accounts.csv');years=pd.read_csv(snapshot/'analysis/calendar_years.csv');a=f.set_index('id');draw(snapshot,f)
    long=a.loc['long_close5d'];ls=a.loc['long_short_close5d'];bench=pd.read_csv(snapshot/'analysis/benchmarks.csv')
    pct=lambda x:f'{x:.2%}'
    verdict=f"尾盘主方案：只多Sharpe {long.sharpe:.3f}，点估计{'达到' if long.sharpe>=1 else '未达到'}1的目标；多空Sharpe {ls.sharpe:.3f}，{'达到' if ls.sharpe>=2 else '未达到'}2的目标。只多净年化{pct(long.cagr)}、最大回撤{pct(long.max_drawdown)}；多空净年化{pct(ls.cagr)}、最大回撤{pct(ls.max_drawdown)}。开盘组作为事先指定的对照，不据此更换主方案。"
    original=(P/'preregistered/PROJECT.md').read_text()
    original=original.replace('<!-- strategy-study: v65 -->','<!-- strategy-study: v66; final-fixed-evaluation -->')
    original=re.sub(r'^> 更新：.*$', '> 更新：2026-12-06。策略先冻结，再一次性评估2025-01-02至2026-11-25；四组固定账户均完整展示，不按测试期表现选模型或调参数。研究期比较保留在第2–7节，最终验证见第8节。',original,flags=re.M)
    start=original.index('本轮重点从');end=original.index('![图 1',start)
    intro=verdict+'\n\n研究期多空Sharpe中位数2.22没有在保留期复现。四组Sharpe的区块区间均包含0，价格指数回归的alpha t值也均低于1.96，尚不足以证明稳定正alpha。尾盘多空另有2个保证金缺口日，不能认定全程满足融资条件。\n\n旧项目曾查看部分历史留出结果，因此本次是“历史保留期验证”，不能称为从未见过的独立样本检验。多空仍依赖借券供给与费率假设，不等于可直接实盘复制。\n'
    rows=[]
    for account_id in LABELS:
        r=a.loc[account_id];rows.append([LABELS[account_id],f'{r.sharpe:.3f}',pct(r.cagr),f'{r.calmar:.3f}',pct(r.max_drawdown),f'{pct(r.full_mean_long)} / {pct(r.full_mean_short)}'])
    intro+=table(1,'最终保留期结果：1亿元，包含建仓期、交易费税、执行价差和融券成本；下表全部方案在评估前确定。',
        ['方案','Sharpe','CAGR','Calmar','最大回撤','实际平均多/空仓位'],rows)
    intro+='\n以下研究期比较使用五个截止年2020–2024，各评估到2024年底。区间重叠且经过反复研究，最小/最大范围不代表独立样本置信区间。保留期结果未用于重选这些设置。\n\n'
    original=original[:start]+intro+original[end:]
    original=original.replace('2025之后的归档不进入本轮。','本节统计为训练与选型数据；2025之后单独进入第8节固定验证。')
    original=original.replace('期末按收盘估值，未使用2025价格清仓。','各研究账户在2024年末按当日收盘估值；最终保留期账户在2026-11-25按当日收盘估值，均不借下一天价格强制平仓。')
    original=original.replace('2025–2026没有新增查看、拟合或评估；旧项目曾看过其中部分结果，不能重新称为从未见过的独立验证。','上述结论来自研究期；随后按事先冻结协议评估2025–2026，结果见第8节。旧项目曾看过其中部分历史结果，不能重新称为从未见过的独立验证。')
    original=original.replace('## 7. 最终候选、曲线与审核结论','## 7. 研究期候选、曲线与审核结论')
    original=original[:original.index('活动设置见`config/current_research.yaml`')]
    text='\n## 8. 固定策略的保留期验证与封板\n\n'+verdict+'\n\n'
    text+='### 8.1 先固定方案，再打开保留期\n\n训练使用2010–2024年、标签成熟日期严格早于2025-01-01的Data60样本。分别为close5d与open5d新拟合RF、ExtraTrees，共4个模型；仍用61因子、当日缺失中位数/全缺失补零、RankX和Y减当日中位数，树参数与两种持仓规则均沿用研究期选型。测试期不重训、不搜索、不按年度重置账户。\n\n冻结档案共同截止2026-11-25，完整评估459个交易日。2025-01-02以空账户1亿元开始，当日收盘后产生第一份因子，最早1月3日成交；末日仍按真实持股、应收及债务估值，不假设全部清仓。信号日t对应t+1入场、t+6同一时钟退出，训练保守到t+7才承认标签成熟。五袖每隔5个交易日更新一袖，缓冲带允许继续持有，个股实际持有期不保证恰好5天。\n\n'
    text+='### 8.2 数据与权益核验\n\n新增2,510,575个日频证券日，处理120,221,078根冻结五分钟柱。61因子重算并与冻结2024全年逐值对照通过；6列收益标签独立逐行复算，买卖日期、成熟日、截面填补与RankX抽查均通过，缺失Y没有填补。\n\n补证228个参考价连接，包括回购股份摊薄、同日多次分红及公告排版差异；另按原文区分海通证券、中国重工的换股比例与新股上市时间，并核实一笔有偿配股的认购款和数量。复权链仍有658个不能充分证明的参考连接，保持断段，不把普通跳空抹平；实际账本只接受独立核对完整的真实权益，缺失已持有登记日资料时会阻断，而不是删掉股票。公告参考价与实际分红金额分开使用，分红与送转只记一次。换股股份的登记证书只证明“截至该日已登记”，因此锁定到明确上市日；两者之间没有会受影响的目标股分配事件。\n\n'
    text+='接入审计发现9家公司供应商空表遗漏，以及终止上市审核输入缺件，已补证并按原规则重算。失败尝试完整保留；数据、模型、预测分数及已完成只多净值的校验记录证明，未按试跑结果改参数或选版本。\n\n'
    text+='### 8.3 完整曲线与分年结果\n\n'
    text+='![图 8 固定保留期的净值与回撤，纵轴使用整个1亿元账户。灰线仅为沪深300价格指数，未包含股息，不是可直接等同的总收益基准。](docs/figures/final_holdout_v66/nav_drawdown.png)\n\n*图 8　固定保留期的净值与回撤，纵轴使用整个1亿元账户。灰线仅为沪深300价格指数，未包含股息，不是可直接等同的总收益基准。*\n'
    yr=[]
    for account_id in LABELS:
        for year in [2025,2026]:
            r=years.loc[years.id.eq(account_id)&years.year.eq(year)].iloc[0]
            yr.append([LABELS[account_id],str(year) if year==2025 else '2026截至11-25',pct(r.total_return),f'{r.sharpe:.3f}',pct(r.max_drawdown)])
    text+=table(17,'自然年诊断：收益为该段实际累计收益，2026未满一年；第二年沿用原账户和冻结模型。',['方案','时段','区间净收益','Sharpe','最大回撤'],yr)
    text+='### 8.4 仓位、成本与不确定性\n\n'
    cost=[]
    for account_id in LABELS:
        r=a.loc[account_id];cost.append([LABELS[account_id],f'{r.fees/1e4:.2f}',f'{r.borrow/1e4:.2f}',f'{r.slippage/1e4:.2f}',f'{r.short_dividends/1e4:.2f}',f'{int(r.margin_deficit_days)} / {int(r.unresolved_closed_shorts)}',f'{r.max_margin_deficit/1e4:.2f}'])
    text+=table(18,'累计金额和最大缺口均为万元。执行价差已体现在成交价；空头股息补偿已在权益账本扣除，均不得再次扣费。',['方案','交易费税','融券利息及逾期费','执行价差估计','空头股息补偿','保证金缺口日/未结退市空债','最大保证金缺口'],cost)
    text+='尾盘多空在2025-04-15、04-16出现日终保证金压力，最大31.59万元；账本未假设追加资金，也没有模拟券商盘后强平。因此该曲线是带资金压力的条件结果，财务恒等式通过并不等于融资约束全程满足，不能作为可直接部署的成绩。\n\n'
    text+='![图 9 四组账户的全区间实际仓位与累计成本；多空现金包含冻结卖空所得，不能把账面现金余额直接解释为空仓。](docs/figures/final_holdout_v66/exposure_cost.png)\n\n*图 9　四组账户的全区间实际仓位与累计成本；多空现金包含冻结卖空所得，不能把账面现金余额直接解释为空仓。*\n'
    ci=[]
    for account_id in LABELS:
        r=a.loc[account_id];ci.append([LABELS[account_id],f'[{r.sharpe_block95_low:.2f}, {r.sharpe_block95_high:.2f}]',pct(r.price_index_alpha_annual),f'{r.price_index_alpha_hac20_t:.2f}',f'{r.market_beta:.2f} / {r.small_large_beta:.2f}'])
    text+=table(19,'描述性不确定性：20日区块、1000次固定种子重采样；alpha为同期价格指数两因子回归截距×252，HAC20误差。不调整此前反复选型偏差，不能视为总收益基准下的实盘alpha证明。',['方案','Sharpe区块95%区间','回归年化alpha','HAC t值','市场/小盘差异beta'],ci)
    text+='融券仍按年化8%、ACT/360计息，另计毛股息补偿、配股与换股债务及逾期费用。新借上限采用前一交易日市场融券存量的5%，它并不是券商可借库存。开盘组按官方开盘价成交，容量以首五分钟成交量的5%代理；无法证明真实竞价容量。尾盘组保留真实五分钟量、5%参与率、涨跌停、T+1、部分成交、价差与冲击。只多没有加入投资者特定的股息税。\n\n'
    text+='### 8.5 封板结论\n\n'+verdict+'\n\n只多获得了正收益，但当前样本不足以证明稳定正alpha。多空研究期2.22的Sharpe没有延续，实际市场beta为−0.41、小盘相对beta为−0.32，存在明显风格暴露；融券、交易和执行成本也占用收益空间。森林全截面close5d RankIC均值仍为0.0975，预测排序的有效性没有自动转化为受约束组合的高Sharpe。这些是事后描述，不能把某一项直接解释为下降的唯一原因。\n\n本次没有按结果更换模型、标签、股票池或持仓参数。四个账户通过独立股数/现金/权益/融资算术审计，资金缺口与券源假设另行披露；失败接入尝试保留，未取截断净值作为成绩。未来若修改方案，本段数据应视为已经使用过的研究资料。当前结论封板，策略不作实盘批准。\n\n活动设置见`config/current_research.yaml`，冻结协议为`config/final_holdout_v66.yaml`；正式核验入口为`scripts/run_final_evaluation_v66.py --verify`。本地最终尾部数据、四模型、逐股账本与联合封板位于`data/processed/a_share_final_holdout_v66/`。\n'
    report=original+text;(ROOT/'PROJECT.md').write_text(report)
    current=yaml.safe_load((P/'preregistered/config/current_research.yaml').read_text())
    current.update(version='final_fixed_reserved_period_v66',status='historical_reserved_period_evaluated_no_retuning',
        active_evaluation_entry='scripts/run_final_evaluation_v66.py',active_evaluation_protocol='config/final_holdout_v66.yaml',
        evaluation_daily='data/processed/a_share_final_holdout_v66/daily_final',evaluation_inputs='data/processed/a_share_final_holdout_v66/final_evaluation',
        report_publisher='scripts/publish_final_holdout_v66.py',report_evidence=str(P.relative_to(ROOT)),delivery_release=str((P/'delivery_release.json').relative_to(ROOT)))
    current['holdout'].update(current_matrix_accessed=True,outcome_evaluation_enabled=False,evaluation_completed=True,
        final_first='2025-01-02',final_last='2026-11-25',model_selection_enabled=False,new_evaluation_requires_new_protocol=True)
    (ROOT/'config/current_research.yaml').write_text(yaml.safe_dump(current,sort_keys=False,allow_unicode=True))
    write_json(P/'publication_evidence.json',dict(report_sha256=digest(ROOT/'PROJECT.md'),source_sha256=digest(__file__),
        analysis_acceptance_sha256=digest(snapshot/'analysis/acceptance.json'),figures={p.name:digest(p) for p in FIG.glob('*.png')},holdout_accessed=True))
    print(verdict,flush=True)


if __name__=='__main__':main()
