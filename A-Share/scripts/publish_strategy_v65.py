"""Publish one report from complete audited matrices; no outcome recomputation."""
import json,re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json

OUT=ROOT/'data/processed/a_share_strategy_v65'
FIG=ROOT/'docs/figures/strategy_v65'


def snapshot(version):return Path(json.loads((ROOT/f'data/processed/a_share_strategy_v{version}/active_snapshot.json').read_text())['path'])


def checked(version):
    p=snapshot(version);a=json.loads((p/'analysis/acceptance.json').read_text())
    assert a['accounts']==(500 if version==63 else 70 if version==64 else 30) and not a['holdout_accessed']
    for name,sha in a['files'].items():assert digest(p/'analysis'/name)==sha
    stale=json.loads((p/'stale_inventory_review.json').read_text());assert stale['candidates']==0
    return p,pd.read_csv(p/'analysis/all_accounts.csv')


def span(g,col='sharpe',pct=False):
    a=g[col].to_numpy(float)*(100 if pct else 1)
    assert len(a)==5 and np.isfinite(a).all()
    suffix='%' if pct else ''
    return f'{np.median(a):.2f}{suffix} [{a.min():.2f}, {a.max():.2f}]'


def table(caption,head,rows):
    return '\n\n**表 @　'+caption+'**\n\n| '+' | '.join(head)+' |\n| '+' | '.join(['---']*len(head))+' |\n'+ '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)+'\n'


def figure(name,caption):return '\n\n![图 @ '+caption+'](docs/figures/strategy_v65/'+name+')\n\n*图 @　'+caption+'*\n'


def select(f,**kw):
    m=pd.Series(True,index=f.index)
    for k,v in kw.items():m&=f[k].eq(v)
    g=f.loc[m];assert len(g)==5,(kw,len(g));return g.sort_values('cut')


def draw(p63,f63,p64,f64,p65,f65):
    from matplotlib import font_manager
    font=Path('/tmp/quant-report-font.otf')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    FIG.mkdir(parents=True,exist_ok=True)
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(13,6.4),layout='constrained');ax.set_xlim(0,13);ax.set_ylim(0,6.4);ax.axis('off')
    cells=[(0.1,3.9,'① 免费源与真实权益','日线 / 五分钟 / 点时状态\n公告核实股息、送转、配股、换股'),
           (4.5,3.9,'② 复权预测链','61因子 → 当日RankX\n标签 t+1入场、t+6退出；按成熟日purge'),
           (8.9,3.9,'③ 收盘后生成信号','RF / ExtraTrees 静态训练\n模型排名混合；质量、风险评分'),
           (8.9,1.1,'④ 五袖生成目标','多头：低贝塔与风险/换手优化\n空头：森林评分、借券规模与保证金'),
           (4.5,1.1,'⑤ t+1实际执行','开盘 / 14:50–14:55；涨跌停、T+1\n真实分钟量、滑点、部分成交、历史税费'),
           (0.1,1.1,'⑥ 原价账本与每日净值','实际股数、现金、应收与锁定股\n借券利息、股息补偿；五袖逐股归因')]
    for x,y,title,body in cells:
        ax.add_patch(FancyBboxPatch((x,y),4,1.8,boxstyle='round,pad=.03',facecolor='#edf4f8',edgecolor='#5b8b9d'))
        ax.text(x+2,y+1.38,title,ha='center',va='center',fontsize=12,color='#174c6e',weight='bold')
        ax.text(x+2,y+.64,body,ha='center',va='center',fontsize=10,linespacing=1.6)
    for xy,xytext in [((4.4,4.8),(4.15,4.8)),((8.8,4.8),(8.55,4.8)),((10.9,3.0),(10.9,3.85)),
                      ((8.55,2.0),(8.85,2.0)),((4.15,2.0),(4.45,2.0))]:
        ax.annotate('',xy=xy,xytext=xytext,arrowprops=dict(arrowstyle='->',color='#44798c',lw=1.8))
    ax.annotate('',xy=(2.1,2.95),xytext=(2.1,3.85),arrowprops=dict(arrowstyle='->',color='#bb762a',lw=1.7,linestyle='--'))
    ax.text(2.3,3.38,'原价与权益条款独立入账',ha='left',va='center',fontsize=9,color='#965d1b')
    ax.text(6.5,.35,'复权价只用于因子与标签；回测不再叠加复权收益。实际成交和实际权益决定净值。',ha='center',fontsize=10,color='#526775')
    fig.savefig(FIG/'workflow.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    recipes=[('随机森林混合·等权','forest_rank','equal'),('低贝塔评分·等权','defensive_lowbeta','equal'),
             ('低贝塔评分·组合优化','defensive_lowbeta','minvar_turnover'),('低波评分·组合优化','defensive_lowvol','minvar_turnover')]
    for ax,label in zip(axes,['close5d','open5d']):
        for i,(name,signal,weights) in enumerate(recipes):
            g=select(f63,group='long_risk',signal=signal,weights=weights,label=label);v=g.sharpe
            ax.errorbar(np.median(v),i,xerr=[[np.median(v)-v.min()],[v.max()-np.median(v)]],fmt='o',capsize=3)
        ax.set_yticks(range(4),[r[0] for r in recipes]);ax.invert_yaxis();ax.set_title(label+' · 只多');ax.axvline(1,color='gray',ls='--',lw=.8);ax.grid(axis='x',alpha=.25);ax.set_xlabel('Sharpe中位数及五切分范围')
    fig.savefig(FIG/'long_pairs.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    variants=[('unbounded_control','无规模上限·配对控制'),('primary','前日存量5%'),('scale1pct','前日存量1%'),('lag2','两日前存量5%'),('rate12pct','前日5%·年息12%')]
    for ax,label in zip(axes,['close5d','open5d']):
        for i,(v,name) in enumerate(variants):
            g=select(f64,holding='proximal100',variant=v,label=label);s=g.sharpe
            ax.errorbar(np.median(s),i,xerr=[[np.median(s)-s.min()],[s.max()-np.median(s)]],fmt='o',capsize=3)
        ax.set_yticks(range(len(variants)),[a[1] for a in variants]);ax.invert_yaxis();ax.set_title(label+' · 多空条件情景');ax.axvline(2,color='gray',ls='--',lw=.8);ax.grid(axis='x',alpha=.25);ax.set_xlabel('Sharpe中位数及五切分范围')
    fig.savefig(FIG/'borrow_scale.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,label in enumerate(['close5d','open5d']):
        gl=select(f63,group='long_risk',signal='defensive_lowbeta',weights='minvar_turnover',label=label)
        gs=select(f64,holding='proximal100',variant='primary',label=label)
        ga=select(f65,variant='lowbeta_minvar',label=label)
        for p,g,name in [(p63,gl,'只多·低贝塔组合优化'),(p64,gs,'多空·森林/森林·存量5%'),(p65,ga,'多空·低贝塔优化/森林·存量5%')]:
            row=g.loc[g.cut.eq('2020-01-01')].iloc[0]
            n=pd.read_parquet(p/'accounts'/row['id']/'nav.parquet');v=n.nav/1e8
            axes[0,col].plot(pd.to_datetime(n.trade_date),v,label=name)
            axes[1,col].plot(pd.to_datetime(n.trade_date),v/v.cummax()-1,label=name)
        axes[0,col].set_title(label+' · 2020–2024');axes[0,col].legend(fontsize=8)
        axes[0,col].set_ylabel('净值 / 初始1亿元');axes[1,col].set_ylabel('回撤');axes[1,col].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        for ax in axes[:,col]:
            ax.grid(alpha=.2)
            ax.set_xlim(pd.Timestamp('2020-01-01'),pd.Timestamp('2024-12-31'))
    fig.savefig(FIG/'nav_drawdown.png',dpi=170);plt.close(fig)


def publish():
    p63,f63=checked(63);p64,f64=checked(64);p65,f65=checked(65);draw(p63,f63,p64,f64,p65,f65)
    parent=ROOT/'data/processed/a_share_full_rebuild_v60/publication/PROJECT.md'
    old=parent.read_text();foundation=old[old.index('## 2. 数据'):old.index('### 4.3 是否需要')]
    intro=r'''# A股截面选股：数据、风险约束与多空执行

<!-- strategy-study: v65 -->

> 更新：2026-12-06。Data60的61因子与958组已审核拟合保持固定；本轮重放500组持仓/融资账户，再补70组历史融券规模压力情景与30组多头侧风险配对。2025–2026继续隔离。

## 1. 研究内容与主要结论

用收盘后可得因子预测下一交易日起的五日收益，将模型分数转成1亿元股票组合。研究顺序是数据与时序核验、预测比较、持仓优化、扣除执行与权益成本后的收益检验。close5d和open5d分别训练、分别成交、每日统一按正式收盘记净值。

本轮重点从“预测排序”推进到“风险与交易约束下怎样持仓”。只多加入满额预算、市场风险约束和换手惩罚；多空增加原价借券账本、融券利息、股息补偿、配股和换股债务，再检验历史融券规模约束。结果是研究区间内的策略候选，不是实盘借券保证。
'''
    rows=[]
    for label in ['close5d','open5d']:
        for name,f,kw in [('只多·低贝塔组合优化',f63,dict(group='long_risk',signal='defensive_lowbeta',weights='minvar_turnover')),
                          ('多空·可借券条件情景',f63,dict(group='holding',signal='forest_rank',variant='proximal100',direction='long_short')),
                          ('多空·融券存量5%约束',f64,dict(holding='proximal100',variant='primary')),
                          ('多空·再优化多头侧风险',f65,dict(variant='lowbeta_minvar'))]:
            g=select(f,label=label,**kw)
            rows.append([name,label,span(g),span(g,'cagr',True),span(g,'calmar'),f'{g.mean_long.median():.1%} / {g.mean_short.median():.1%}'])
    text=intro+table('核心结果：五切分中位数[最小,最大]；所有收益扣费，仓位分别列多头/空头。',
                     ['方案','标签','Sharpe','CAGR','Calmar','平均多/空仓位'],rows)
    main_long=select(f63,group='long_risk',signal='defensive_lowbeta',weights='minvar_turnover',label='close5d')
    main_short=select(f63,group='holding',signal='forest_rank',variant='proximal100',direction='long_short',label='close5d')
    strict_short=select(f64,holding='proximal100',variant='primary',label='close5d')
    refined=select(f65,variant='lowbeta_minvar',label='close5d')
    text+=f'\n只多Sharpe中位数{main_long.sharpe.median():.2f}；可借券条件多空{main_short.sharpe.median():.2f}；加5%存量上限后{strict_short.sharpe.median():.2f}，再优化多头侧后{refined.sharpe.median():.2f}。最后一项'+('达到' if refined.sharpe.median()>=2 else '尚未达到')+'2，借券存量代理仍不能保证真实借券供应。\n'
    text+=r'''
五个截止年为2020、2021、2022、2023、2024，均测试至2024年底。区间重叠且经过反复研究，范围不是独立样本置信区间。只多并非每个切分都超过1；多空是否达到2必须连同融券压力结果和实际仓位判断。新一轮没有重训X/Y或查看留出期。

![图 @ 研究流程：原价权益账本与复权预测链分开，信号先于交易，实际成交决定净值。](docs/figures/strategy_v65/workflow.png)

*图 @　研究流程：原价权益账本与复权预测链分开，信号先于交易，实际成交决定净值。*

'''+foundation
    text+=r'''
扩展训练、5/8年滚动、1/3/6月重训及树深探索已在父版本完成。本轮使用相同静态拟合，隔离持仓层的贡献；这些实验没有证明更频繁重训能稳定提高净Sharpe。下文的新增持仓比较与本节预测比较共用Data60，不能把后续最佳组合的绩效归因于某个单独模型。

## 5. 持仓：在满额预算下控制风险与换手

### 5.1 信号、股票池与五袖

X使用RankX，Y减当日截面中位数；RF和ExtraTrees的预测先分别转为当日截面排名，再等权混合，记为$m_i$。排名统一到$[-1,1]$，并列用平均秩。质量$q_i$是盈利收益率、账面市值比、销售收益率、ROE代理、现金流/盈利代理五个RankX的均值；$v_i$是60日总波动、下行波动、残差波动RankX均值，$b_i$是历史市场贝塔的RankX。

只多评分对比：

$$
s_i^{base}=m_i,\quad s_i^{lowvol}=0.20m_i+0.25q_i-0.45v_i-0.10b_i,\quad s_i^{lowbeta}=0.20m_i+0.25q_i-0.25v_i-0.30b_i.
$$

新质量分量采用事先声明的经济正方向，旧方向基线仍只用训练期IC；均不使用测试收益决定当天符号。加入低波/低贝塔是风格配置，改善不全部来自预测模型的选股能力。

信号日剔除已知ST、停牌、退市和上市不足30日的新股；下单前再按已公开状态复查。日期级公告从下一交易日起使用。只多风险配对的持仓候选要求历史ADV不少于5000万元；多空空头限定同一ADV门槛及历史流动性前1000，并满足情景借券规模。多空长端保留状态合格的原候选池，未额外增加ADV门槛；两侧均受真实分钟成交量限制。资格判断不查看未来标签或成交量，缺Y股票仍可进入预测和回测。

目标已投99%，五个目标袖共享现金与净库存，每日刷新一袖。只多每袖候选前200，旧成员留到400，目标股数变化10%内不调；不是全账户最多200股。五日对应预测区间与刷新周期，不强制所有旧仓五日清仓再买回。未成交余量与退出请求持续维护，实际持仓可跨多个周期。

### 5.2 组合优化是否优于等权

在相同候选集合内，求满额多头权重，目标同时考虑排序得分、历史风险和目标换手：

$$
\min_w\ 10\cdot5\left[\sigma_m^2(\beta^\top w)^2+\sum_i\sigma_{\epsilon,i}^2w_i^2\right]-\alpha^\top w+0.0015\sum_i|w_i-w_i^{old}|,
\quad \sum_iw_i=1,\quad 0\leq w_i\leq0.03,\quad\beta^\top w\leq0.65.
$$

$\alpha_i=0.002\operatorname{Rank}(s_i)$是固定强度的排序效用，不冒充已校准的预期收益。$\beta$、残差波动和CSI300市场波动均截至信号日，历史窗60日。贝塔截到$[-1,3]$、残差波动截到$[0.005,0.15]$、市场波动截到$[0.003,0.04]$。若候选集合不能满足贝塔上限，只放宽到最小可行值加$10^{-5}$并记录，不能用空仓逃避满额约束。用单调对偶求解并检查预算、边界和KKT；不是搜索收益最高的权重参数。
'''
    rows=[]
    recipes=[('森林混合','forest_rank'),('质量/低波/低贝塔','defensive_prior'),('偏低波','defensive_lowvol'),('偏低贝塔','defensive_lowbeta'),('质量低风险','quality_lowrisk')]
    for name,signal in recipes:
        for w,title in [('equal','等权'),('minvar_turnover','组合优化')]:
            a=select(f63,group='long_risk',signal=signal,weights=w,label='close5d');b=select(f63,group='long_risk',signal=signal,weights=w,label='open5d')
            rows.append([name,title,span(a),span(b),f'{a.annual_turnover.median():.1f} / {b.annual_turnover.median():.1f}'])
    text+=table('只多配对：同候选池、同评分、同切分，仅替换权重；年换手按成交额/当日净值累计年化。',
                ['评分','权重','close5d Sharpe','open5d Sharpe','年换手 close / open'],rows)
    pairs=pd.read_csv(p63/'analysis/long_risk_pairs.csv')
    text+=f"\n全部六种评分×两标签×五切分的60组配对中，组合优化改善{int(pairs.delta_sharpe.gt(0).sum())}/60组，ΔSharpe中位数{pairs.delta_sharpe.median():.3f}。这比挑一个最高年份更有说服力，但仍是重复研究期内的选择。\n"
    text+=figure('long_pairs.png','只多持仓比较：点为五切分中位数，线为最小—最大。满额权重约束没有保证交易后必然满仓，实际仓位另行统计。')
    text+=r'''
### 5.3 多空持仓与借券规模

多空以森林混合评分选高分做多、低分做空，目标总名义仓位99%、两侧各一半。比较200名等权、100名等权和100名带换手惩罚的权重。100名方案原始每袖每侧50只，旧成员可留到150，20%股数缓冲；独立袖间可以净额抵销，实际持股数不是固定100只。

换手惩罚方案在每侧已选集合内最小化$\tfrac12\sum_i d_iw_i^2-a^\top w+0.25\|w-w^{old}\|_1$，满足非负、和为1、单股不超过$3/n$。$a$为该侧方向调整后的排名，$d_i=n\operatorname{clip}(\sigma_i/\operatorname{median}\sigma,0.5,2)^2$。

公开交易所数据补得2019-12-31至2024年底、2426个市场日期、3,114,177个股票日的融券余量。它是**已经借出的市场存量，不是券商可新借库存**。以此构造前日规模代理上限：

$$
Q^{cap}_{i,d}=\left\lfloor f\,RQ_{i,d-\ell}\prod_{d-\ell<e\leq d}(1+b_{i,e})\right\rfloor,\qquad (f,\ell)=(5\%,1).
$$

$RQ$用原始股数，不用金额/收盘价倒推；$b$只取已核实当日送转比例。1%规模、两日前数据、年息12%分别为单项压力情景。历史归档没有逐日公布时分秒，前日数据用于开盘还包含“竞价前已公布”的条件假设；两日滞后另作敏感性，不能把业务日期冒充发布时间。无上限控制组仍用相同权重分配和计划对冲算法，避免把算法变化误算为容量效应。

已知规模不足时，先按同一已知排名扩展空头候选，最多原每侧名数的三倍且不超过200；再对单股容量上限做水位分配。全账户净空头目标与新开空成交都受上限约束；计划多头名义额不超过已知可配置空头额。真实五分钟成交上限仍为5%，没有用事后成交量选择替代股票。部分成交后可能偏离中性，必须报告实际多空敞口。
'''
    rows=[]
    for label in ['close5d','open5d']:
        for group,variant,name in [('main','default','200名等权·8%'),('holding','compact100','100名等权·8%'),('holding','proximal100','100名换手惩罚·8%'),('borrow','rate0.12','200名等权·12%'),('borrow','rate0.16','200名等权·16%')]:
            g=select(f63,group=group,variant=variant,signal='forest_rank',label=label,direction='long_short')
            rows.append([name,label,span(g),span(g,'cagr',True),f'{g.mean_long.median():.1%}/{g.mean_short.median():.1%}'])
    text+=table('可借券条件下的多空比较：同样扣利息、股息、逾期费和交易成本，但没有券量上限；12%/16%与200名等权8%配对，不能与100名方案混作单项对照。',['持仓/年息','标签','Sharpe','CAGR','实际多/空仓位'],rows)
    text+='\n100名换手惩罚在尾盘口径达到较高Sharpe，但实际多头仓位低于空头，含净空头暴露，不能称为严格市场中性。下面单独加历史借券规模与计划对冲约束，不能把两个条件下的收益混为同一可部署成绩。\n'
    rows=[]
    for label in ['close5d','open5d']:
        for holding,name in [('equal200','200名等权'),('compact100','100名等权'),('proximal100','100名换手惩罚')]:
            g=select(f64,holding=holding,variant='primary',label=label)
            rows.append([name,label,span(g),span(g,'cagr',True),f'{g.mean_long.median():.1%}/{g.mean_short.median():.1%}',f'{g.annual_turnover.median():.1f}'])
    text+=table('5%前日融券存量情景的持仓比较；仍是条件模拟，不证明能借到股票。',['持仓','标签','Sharpe','CAGR','实际多/空仓位','年换手'],rows)
    text+=r'''
### 5.4 能否在不放宽借券限制下改进多空

保留森林空头评分、5%前日融券存量上限、年息8%和全部成交/权益成本，只更换多头侧。用三个配对分别分辨权重、评分及两者组合的影响；不是降低融资成本或放宽券量来达标。
'''
    rows=[]
    for label in ['close5d','open5d']:
        control=select(f64,holding='proximal100',variant='primary',label=label)
        rows.append(['森林评分+换手惩罚（控制）',label,span(control),span(control,'cagr',True),f'{control.mean_long.median():.1%}/{control.mean_short.median():.1%}'])
        for variant,name in [('forest_minvar','仅多头改满额风险优化'),('lowbeta_proximal','仅多头改低贝塔评分'),('lowbeta_minvar','多头低贝塔评分+风险优化')]:
            g=select(f65,variant=variant,label=label)
            rows.append([name,label,span(g),span(g,'cagr',True),f'{g.mean_long.median():.1%}/{g.mean_short.median():.1%}'])
    text+=table('多空的多头侧配对：空头保持不变，其他约束与版本64控制相同；不能把独立优化多头等同于控制最终多空组合的协方差。',['多头变化','标签','Sharpe','CAGR','实际多/空仓位'],rows)
    paired=pd.read_csv(p65/'analysis/paired_accounts.csv')
    text+=f'\n30组配对中改善{int(paired.delta_sharpe.gt(0).sum())}/30组，ΔSharpe中位数{paired.delta_sharpe.median():.3f}。完整正负结果一并保留；市场风险约束是否适合独立多头侧，要看它与空头的联合效果。\n'
    lo=select(f65,variant='lowbeta_minvar',label='close5d');pr=select(f65,variant='lowbeta_proximal',label='close5d')
    text+=f'\n低贝塔评分配换手惩罚的Sharpe中位数{pr.sharpe.median():.3f}略高于风险优化的{lo.sharpe.median():.3f}；后者年换手中位数{lo.annual_turnover.median():.2f}，低于前者{pr.annual_turnover.median():.2f}，因此作为较低换手的主候选。该选择来自研究期比较，不能把微小Sharpe差异视为显著结论。\n'
    text+=r'''
## 6. 回测：成交、借券与真实权益

### 6.1 交易与每日净值

尾盘14:45已知报价定量，14:50–14:55真实VWAP为执行基准，单窗口参与率5%；半价差取2bp和半个最小价位较大者，冲击系数0.5，历史60日波动和20日ADV均截至前日。对本次成交$q$、窗口已成交$u$，不利冲击为：

$$
I(q;u)=0.5\sigma_{past}\frac{2[(u+q)^{3/2}-u^{3/2}]}{3q}\sqrt{\frac P{\mathrm{ADV}_{past}}}.
$$

按积分计算，拆单不能凭空减冲击。开盘使用官方开盘价加不利成本，首五分钟量的5%仅代理竞价容量；真实竞价量及排队未观测。开盘先按已知价格上限预留资金，不用同一竞价未来卖出回款追加买单。涨跌停、停牌、T+1、整数手和部分成交继续约束实际订单。

历史卖出印花税2023-08-28从10bp降至5bp，过户费2022-04-29从0.2bp降至0.1bp，经手费按当时0.487/0.341bp等日程。净经纪佣金是固定合同假设2.313bp，与经手/监管费用合计后每次有成交的父单最低5元。税费按实际成交收取。

每日正式收盘汇总原价持股、现金、应收、锁定股和认购款；open账户分别计算旧仓隔夜和新仓日内损益。五袖逐股归因之和必须等于总净值变化；期末按收盘估值，未使用2025价格清仓。不能拿目标权重代替实际持仓，也不能在回测中再叠加复权收益。只多财务退市终值按既定保守规则处理，空头债务不会因摘牌自动归零。

### 6.2 融券利息、股息与其他权益成本

借券年息主情景8%，压力12%和16%；没有真实券商逐股历史报价，不能称为实测费率。正常利息采用ACT/360，按原价负债市值计算：

$$
F_{i,d}=|Q^{loan}_{i,d}|C^{raw}_{i,d}\frac{r_i\Delta d}{360}.
$$

开仓和还券当天均计费，非交易日用上一已知原价计息；每日扣留费用，比月结更保守。统一高精度计算后按分取整，逐股分配合计必须一致。例如1000股、20元、年息8%、三日正常费用13.33元。

登记日已借空$Q_R$股，除息日按毛股息补偿$|Q_R|D$，即使登记后已买回也不能免付；1000股每股0.30元补300元。除息价格下降与现金补偿各记一次，不能把复权收益加到原价账本后再重复扣/发红利。多头仍按实际到账日收现金，投资者特定股息税暂未建模。

负送转权益按实际比例增加应还股数，锁定至真实上市日；负零碎股保守向负无穷取整。配股空头按登记日原价与官方除权参考价的正差补偿，作为明确合同情景；多头按可用现金付认购款。借券最早开仓日不会被加仓重置，180日发出提前还券请求；超过六个日历月仍未归还，加收每日5bp的违约情景费，继续受涨跌停与成交量限制，不假设免费无限展期。

卖空所得隔离，不成为可自由追加做多的资金；自有现金另留100%空头市值保证金，2024-07-22起按私募120%保守执行，包括旧未了结仓位。此处比只约束新合约的交易所最低规则更严。发现保证金缺口的账户保留标记，不作为可直接部署的候选。

葛洲坝→中国能建和首商→王府井按真实公告转换借券债务。前者每股换4.4337股，2021-09-10登记、09-13注销锁定、09-17登记新股、09-28上市。上市前只以最后原价9.93/4.4337作不可交易的账面延续，1.96元发行价不是可成交价；上市后用实际行情。已持有后继股票可用于偿还转换债务，按比例释放冻结所得。四个原陈旧空头账户已全部重新回放，不能删除问题账户后发布成绩。
'''
    rows=[]
    for label in ['close5d','open5d']:
        for variant,name in [('unbounded_control','无规模上限配对控制'),('primary','前日5%'),('scale1pct','前日1%'),('lag2','两日前5%'),('rate12pct','前日5%+年息12%')]:
            g=select(f64,holding='proximal100',variant=variant,label=label)
            rows.append([name,label,span(g),span(g,'cagr',True),f'{g.mean_long.median():.1%}/{g.mean_short.median():.1%}',f'{g.annual_borrow_nav_cost.median():.2%}'])
    text+=table('森林/森林控制的融资与规模压力：正常利息、逾期费、股息补偿、交易费用和冲击全部已扣；年化融资费/净值不含另列股息补偿。',
                ['情景','标签','Sharpe','CAGR','实际多/空仓位','年化融资费/净值'],rows)
    text+='\n这张压力表保持森林/森林评分；新增低贝塔多头候选没有单独重跑12%/16%利率，不能据此保证它在更高借券费率下仍超过2。\n'
    text+=figure('borrow_scale.png','相同多空持仓算法的单项压力比较；无规模上限控制同样有利息和股息成本，不能称为无成本理想回测。')
    text+=r'''
## 7. 最终候选、曲线与审核结论

只多候选为RankX、Y减中位数、RF/ET排名混合加低贝塔评分、满额风险与换手约束、五袖缓冲持仓。多空候选以森林排名选空头，多头改为低贝塔评分与风险优化，保留100名原始候选、空头换手惩罚、已知融券规模水位分配与计划名义额对冲。两者共用原价权益账本、历史手续费和真实五分钟执行约束，使用同一资金口径。
'''
    rows=[]
    for cut in range(2020,2025):
        for label in ['close5d','open5d']:
            a=select(f63,group='long_risk',signal='defensive_lowbeta',weights='minvar_turnover',label=label);b=select(f65,variant='lowbeta_minvar',label=label)
            x=a.loc[a.cut.eq(f'{cut}-01-01')].iloc[0];y=b.loc[b.cut.eq(f'{cut}-01-01')].iloc[0]
            rows.append([str(cut)+'–2024',label,f'{x.sharpe:.3f}',f'{y.sharpe:.3f}',f'{x.cagr:.2%}/{y.cagr:.2%}',f'{x.max_drawdown:.2%}/{y.max_drawdown:.2%}'])
    text+=table('完整五切分结果；截止年改变了训练长度和评估区间，不能将重叠收益拼接成一条独立样本。',
                ['评估区间','标签','只多Sharpe','条件多空Sharpe','CAGR 多/多空','最大回撤 多/多空'],rows)
    text+=figure('nav_drawdown.png','展示最长2020–2024切分的净值和回撤，包含建仓及全部成本。方案经研究区间选择，曲线不代表独立留出验证；未拼接五条重叠曲线。')
    rows=[]
    for label in ['close5d','open5d']:
        g=select(f65,variant='lowbeta_minvar',label=label)
        rows.append([label,span(g,'market_beta'),span(g,'small_large_beta'),span(g,'annual_turnover'),
                     f'{int(g.margin_deficit_days.max())}',f'{g.short_dividends.median()/1e4:.2f}'])
    text+=table('多空候选的事后风险描述与执行负担；贝塔为同期价格指数回归，不是总收益基准超额证明，股息补偿金额为全区间累计中位数。',
                ['标签','市场贝塔','中小盘差异贝塔','年换手','最多保证金缺口日','空头股息补偿/万元'],rows)
    text+=r'''
数据与审核范围：Data60的61因子、六标签和时序边界保持封板；本轮复用这版958组已重训拟合中的所需预测。500个持仓/融资账户共7500个账本文件通过完整性审核，10个ExtraTrees只多控制与父版61逐日净值、现金、费用和换手完全一致；再对70个规模情景和30个多头侧配对逐笔检查借券上限、滞后日期与优化约束。三轮期末陈旧仓位候选均为0，失败试跑保留在原快照，不混进成绩表。

研究结论与边界：只多目标以五切分中位数衡量，不能要求每年都超过1。条件多空高Sharpe不能直接推导为实盘收益，因为交易所余量不等于可借库存，费率、权益补偿、召回期限与竞价容量仍含合同假设；实际仓位和风险暴露必须与Sharpe同看。所有参数候选在研究区间内比较，多重尝试会产生选择偏差。2025–2026没有新增查看、拟合或评估；旧项目曾看过其中部分结果，不能重新称为从未见过的独立验证。

活动设置见`config/current_research.yaml`；本轮协议为`config/strategy_optimization_v63.yaml`、`config/strategy_capacity_v64.yaml`、`config/strategy_long_leg_v65.yaml`。本地逐账户结果与验收在三个活动快照的`analysis/`中。报告是维护中的阅读入口，联合封板另存不可变副本；更换科学设置须创建新快照。
'''
    # Foundation retains its originally numbered captions. Renumber by reading
    # order; image alt text follows the immediately subsequent caption.
    ti=0;fi=0
    def tcap(m):
        nonlocal ti
        ti+=1;return '**表 '+str(ti)+'　'+m.group(1)+'**'
    text=re.sub(r'^\*\*表 (?:\d+|@)　(.*)\*\*$',tcap,text,flags=re.M)
    lines=text.splitlines()
    for i,line in enumerate(lines):
        if re.match(r'^\*图 (?:\d+|@)　',line):
            fi+=1;lines[i]=re.sub(r'^\*图 (?:\d+|@)　','*图 '+str(fi)+'　',line)
            for j in range(i-1,max(-1,i-5),-1):
                if lines[j].startswith('![图 '):lines[j]=re.sub(r'^!\[图 (?:\d+|@) ','![图 '+str(fi)+' ',lines[j]);break
    text='\n'.join(lines)+'\n';(ROOT/'PROJECT.md').write_text(text)
    evidence=dict(report_sha256=digest(ROOT/'PROJECT.md'),source_sha256=digest(__file__),
        account_acceptances={str(p.relative_to(ROOT)):digest(p/'analysis/acceptance.json') for p in [p63,p64,p65]},
        holdout_accessed=False,all_figures={str(p.relative_to(ROOT)):digest(p) for p in FIG.glob('*.png')})
    write_json(OUT/'publication_evidence.json',evidence)
    print('Published single strategy report',ti,'tables',fi,'figures')


if __name__=='__main__':publish()
