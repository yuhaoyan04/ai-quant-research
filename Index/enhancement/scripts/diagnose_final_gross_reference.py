"""Fixed gross reference-proxy vs official CSI1000 price/TR; no strategy outcome.

This descriptive input diagnostic is not a candidate, tuning target or additional
hard acceptance gate. The same reference-proxy series is compared to both indices.
"""
import argparse
import csv
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.dates as mdates

import build_final_quote_inputs as inputs
from index_paths import INDEX,ENHANCEMENT,REPLICATION
from index_build.sources import digest
from index_build.csi1000_history import schedule,load_event_inputs,open_target,report_outputs
from repair_csi1000_readiness import event_inventory,selected_snapshots
from study_retrospective_index import corrected_reviews

NAME='csi1000-final-gross-reference-diagnostic-20261211-v1'
OUTPUT=ENHANCEMENT/'analysis'/NAME
FIRST,LAST,ANCHOR='2025-01-02','2026-11-25','2024-12-31'
QUOTE=ENHANCEMENT/'data'/inputs.QUOTE_NAME
BASE=ENHANCEMENT/'data'/inputs.BASE_NAME
QUOTE_MF_SHA='af8bcd6bd8590232d0d2c934f4b2ee53294a7de8c3d4620f1d118957fcec31ef'
BASE_MF_SHA='ae2e221504aae7ea4b8cbbf89e5ff94c90d3185e13225b1c330343f2a52d4f16'
VARIANT='frozen_reference_proxy_gross'
MODEL_NAME='csi1000-final-model-inputs-20261211-v1'
RISK_NAME='csi1000-final-risk-inputs-20261211-v2'
MODEL_SHA='f264549f56bb04aa60ca88111774fab1eba13e04487ede64833f570a65aa787d'
RISK_SHA='74d7749008380e9733bf29d10da45c4145a7f91b9d6d38da583a63902f70f2bc'


def js(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def official_reference(path,first=FIRST,last=LAST):
    # Filter date/code BEFORE decoding numeric fields; no full history numeric read.
    with path.open() as stream:
        rows=[r for r in csv.DictReader(stream) if r['index_code']=='000852' and first<=r['trade_date']<=last]
    out=pd.DataFrame(rows)[['trade_date','price_daily_return','total_return_daily_return']]
    for c in ['price_daily_return','total_return_daily_return']:
        out[c]=pd.to_numeric(out[c],errors='raise')
    if out.trade_date.duplicated().any() or not np.isfinite(out.iloc[:,1:].to_numpy(float)).all():
        raise ValueError('Invalid official diagnostic returns')
    return out


def paired_outputs(proxy,official):
    if proxy.trade_date.tolist()!=official.trade_date.tolist():
        raise ValueError('Pair every identical session; never intersect away a missing date')
    frame=proxy.copy();frame['variant']=VARIANT
    frame['price_return']=frame.proxy_return;frame['total_return']=frame.proxy_return
    return report_outputs(frame,official)


def prepare():
    inputs.authorized()
    inputs.checked(ENHANCEMENT/'analysis'/inputs.QUOTE_NAME/'manifest.json',QUOTE_MF_SHA)
    inputs.checked(ENHANCEMENT/'analysis'/inputs.BASE_NAME/'manifest.json',BASE_MF_SHA)
    for name,sha in [(MODEL_NAME,MODEL_SHA),(RISK_NAME,RISK_SHA)]:inputs.checked(ENHANCEMENT/'analysis'/name/'manifest.json',sha)
    if OUTPUT.exists():raise FileExistsError('Immutable diagnostic destination exists')
    paths=[Path(__file__),Path(inputs.__file__),Path(__file__).parents[1]/'tests/test_final_gross_reference.py',
           inputs.FINAL/'protocol.json',inputs.FINAL/'authorization.json',inputs.FINAL/'calendar-addendum.json',
           QUOTE/'manifest.json',BASE/'manifest.json',BASE/'weekly_benchmark.parquet',inputs.INCEPTION/'index_daily.csv']
    for name,files in [(MODEL_NAME,['manifest.json','coverage.csv','fit_clock.csv','feature_quality.csv']),(RISK_NAME,['manifest.json','coverage.csv','source_clock.csv','protocol.json'])]:
        paths += [ENHANCEMENT/'analysis'/name/f for f in files]
    parent=json.loads((ENHANCEMENT/'analysis'/inputs.BASE_NAME/'protocol.json').read_text())
    pins=dict(parent['source_pins']);pins.update({str(p.relative_to(INDEX.parent)):digest(p) for p in paths})
    OUTPUT.mkdir(parents=True,exist_ok=False)
    js(OUTPUT/'protocol.json',dict(name=NAME,final_protocol_sha256=inputs.FINAL_SHA,
        calendar_addendum_sha256=inputs.CALENDAR_ADDENDUM_SHA,first=FIRST,last=LAST,anchor=ANCHOR,
        reference_variant='Exact v7 reference_proxy: base=1, existing reviewed/snapshot targets, dated capital, reference-return drift',
        comparison='One identical proxy series versus official000852price andH00852grossTR; not two separately reconstructed economic return series',
        official_returns_used_to_fit_weights=False,strategy_returns_opened=False,strategy_outcomes_computed=False,
        additional_hard_acceptance=False,annualization=252,rolling_sessions=63,source_pins=pins))
    write_note()
    print('PREPARED',digest(OUTPUT/'protocol.json'),flush=True)


def write_note():
    model=ENHANCEMENT/'analysis'/MODEL_NAME;risk=ENHANCEMENT/'analysis'/RISK_NAME
    m=pd.read_csv(model/'coverage.csv');r=pd.read_csv(risk/'coverage.csv',dtype={'trade_date':str});r=r.loc[r.trade_date.ge(FIRST)]
    text=f"""# 最终输入限制与官方gross参考诊断

本包只做固定gross reference_proxy对官方000852价格指数/H00852全收益指数的描述性诊断，不是新候选、不参与模型拟合、参数调整或接受选择，也不增加hard acceptance。未读取所选策略、被动账户或校准参考账户的绩效。

## 口径与初始化

沿用v7 reference_proxy：base置1，原snapshot/regular目标、同一dated capital和参考收益漂移。2024-12-31原收盘snapshot建立共同NAV=100锚，2025-01-02首个真实收益保留，不强置零；每个未来周频目标与已封板98个新篮子精确核对。gross无手续费、税、价差或冲击，不是基金实盘可获得净收益。

**一条代理、两种比较。** 本包的price_return和total_return都标识同一条reference_proxy收益，不代表分别复制了两种经济指数。官方价格指数保留除息价格变化；参考价代理去除已核除权除息落差，与官方grossTR更接近，但配股缴款、股份交付、现金到账/再投资并未逐户复原，不能等同真实股东全收益。对price的差额包含这一结构差异；TR差额也仍含调整股本/权重、事件与估值代理误差，不能用官方收益反拟合权重。

日频gross CSV和metrics分别保留full_test、2025、2026YTD，对price/TR逐日同日配对，无交集删日。年化TE为sqrt(252)×日差样本标准差；63日滚动只在测试期459天内起算，有397个完整窗，累计净值差单位为百分点。归一化仅为展示，本包不重置最终策略账户资金或持仓。

## 四个封板输入包与未解决项

| 输入 | 已核范围 | 数据不足与实盘限制 |
| --- | --- | --- |
| quote continuation | 旧19分区字节一致；追加2510774行/459会话；全量16424251行 | bj.920641在2026-01-09有1条calendar_gap_anchor、available01-12，NaN保留，不作真实0。参考估值不是逐户权益；available_date仅日粒度，无09:15可用证明。截止2026-11-25，最后报价可用日11-26，并非当前12-11。 |
| weekly benchmark | 旧257000行逐字段exact；新增98000行/98期；global2020周规则，Jan2只carry、Jan6首调仓 | 事后披露收盘权重不证明历史开盘可得。temporary台账仅2024两条，2025–26无记录不等于无临调；2026额外snapshot按原规则使用，不倒填过去。股本只asof<=prior，但仍是历史调整股本代理，非完整官方自由流通股本/实际权益。 |
| fixed annual HGB/score | 2020–24模型不重训，旧257000分数exact；2025/26各固定4年滚动拟合 | 新98期覆盖率{m.coverage.min():.1%}–{m.coverage.max():.1%}，累计{int((1000-m.eligible).sum())}个ineligible成员按旧信号回退，无整期<80%回退。末端五日标签右删失不填0、不筛掉当前X；2026年拟合可用已成熟2025标签，不是静态模型的完全未见样本。alpha0.0025仍为冻结打分尺度，不是校准预期收益。 |
| raw F/D risk v2 | 原257contexts exact、追加98；market+industry+size+momentum，不读value/PB；原legacy价格beta | 新全账户risk支持{int(r.securities.min())}–{int(r.securities.max())}证券，其中uncertain {int(r.uncertain.min())}–{int(r.uncertain.max())}、stale {int(r.stale.min())}–{int(r.stale.max())}，这是证券数而非实际持仓权重。残差方差/旧暴露保守延续不能证明未知退出经济回报。v1数值前缀失败已保留，v2仅BLAS单线程重现原运算后exact-gate，非金融参数变更。 |

四包manifest：quote `{QUOTE_MF_SHA}`；baseline `{BASE_MF_SHA}`；model `{MODEL_SHA}`；riskv2 `{RISK_SHA}`。本包protocol source_pins还绑定上述公开覆盖/时钟文件，可据原聚合复核，不泄露股票原始数据。

## 不能由输入通过推得的结论

日频容量/5%ADV与observed-volume是成交代理，缺少真实开盘订单簿、逐笔成交和逐户公司行动权益。篮外旧仓、锁仓和缺源估值carry仍可能存在；代理carry不是已证停牌或退出兑付。F/D尺度校准不改变相关结构、不保证未来TE，也不修复未知权益。官方gross参考不同于同执行被动，最终协议的主动绩效须以该被动为准，不能用更有利的参考替换。

开发期反复使用，且旧版部分2025–2026结果曾被看过；用户只授权冻结候选hgb_mean_fast20的一次历史验证，不能宣称本次是全新未见样本。这里的官方对比仅供解释数据/指数口径，不据其结果调参或增加候选。最终策略验收与结论由a7协议及calendar addendum独立决定。

## 公开复核

`diagnose_final_gross_reference.py --check`只读取本包公开CSV与清单，复算指标和共同锚NAV。完整重建需要私有报价/篮子及原股本档案；本包不得覆盖，prepare先冻结输入和源码，失败日志保留。
"""
    (OUTPUT/'NOTE.md').write_text(text)


def gross_proxy():
    calendar=pd.read_csv(BASE/'calendar.csv',dtype=str).trade_date
    days=pd.Index(calendar.loc[calendar.between(ANCHOR,LAST)])
    weights=pd.read_parquet(inputs.INCEPTION/'complete_weight_snapshots.parquet',filters=[('index_code','=','000852'),('weight_as_of','<=',LAST)])
    _,coverage,temporary=load_event_inputs(inputs.INCEPTION,REPLICATION/'data/benchmark_v1/csi1000_temporary_events.csv')
    events,_=event_inventory(inputs.INCEPTION,pd.Index(calendar),selected_snapshots(weights),REPLICATION/'data/official-csi-announcements-20261207')
    reviews=corrected_reviews(events,coverage,selected_snapshots(weights))
    updates=schedule(days,weights,reviews,temporary.loc[temporary.effective_date.between(ANCHOR,LAST)])
    capital=inputs.capital_values_cached(updates,OUTPUT);byupdate={u.day:u for u in updates}
    union=sorted(set().union(*(set(u.members) for u in updates)))
    sealed=pd.read_parquet(BASE/'test_weekly_benchmark.parquet');sealed_byday={d:g for d,g in sealed.groupby('trade_date')}
    receipt=json.loads((QUOTE/'manifest.json').read_text());years={r['year']:r for r in receipt['years']}
    fields=['trade_date','instrument_id','security_id','mark_close','pre_close','reference_proxy_return','price_treatment']
    book=None;last_close=pd.Series(dtype=float);previous=None;last_update=ANCHOR;rows=[];overlap=[];matched=0
    for year in [2024,2025,2026]:
        p=QUOTE/f'year={year}/data.parquet';inputs.checked(p,years[year]['sha256'])
        f=pd.read_parquet(p,columns=fields,filters=[('instrument_id','in',union)])
        f=inputs.with_aliases(f);f=f.loc[f.trade_date.between(ANCHOR,LAST)]
        markets={d:g.set_index('instrument_id',verify_integrity=True) for d,g in f.groupby('trade_date')}
        if previous:markets[previous[0]]=previous[1]
        for day in days[days.str[:4]==str(year)]:
            q=markets[day];u=byupdate.get(day)
            if u is not None:
                last_update=day;prior=markets[u.prior].mark_close.reindex(u.members)
                if not (np.isfinite(prior)&prior.gt(0)).all():raise ValueError('Missing initial/prior reference mark '+day)
                last_close=prior.where(prior.gt(0)).combine_first(last_close).reindex(u.members)
                book=open_target(u,book,last_close,capital.get(u.prior))
            inputs.valid_book(book)
            if day==ANCHOR:continue
            if day in sealed_byday:
                known=sealed_byday[day].set_index('instrument_id').benchmark_weight
                pd.testing.assert_series_equal(book,known.reindex(book.index),check_exact=True,check_names=False)
                matched+=1
            r=q.reference_proxy_return.reindex(book.index)
            if not (np.isfinite(r)&r.gt(-1)).all():raise ValueError('Unknown benchmark reference return '+day)
            base=pd.Series(1.0,index=book.index)
            closing=book*base*(1+r);value=closing.sum()
            rows.append(dict(trade_date=day,proxy_return=float(value/book.dot(base)-1),last_update=last_update,
                             update_type=u.source if u else 'drift',members=len(book)))
            book=closing/value;last_close=q.mark_close.reindex(book.index).combine_first(last_close)
            snap=weights.loc[weights.weight_as_of.eq(day),'instrument_id']
            if len(snap):overlap.append(dict(trade_date=day,overlap=len(book.index.intersection(snap)),snapshot_members=len(snap),same_period=True))
        last=days[days.str[:4]==str(year)][-1];previous=(last,markets[last]);print('GROSS INPUT',year,flush=True)
    assert matched==98
    pd.DataFrame(overlap).to_csv(OUTPUT/'same_period_overlap.csv',index=False)
    return pd.DataFrame(rows),matched


def metric_table(daily):
    metrics=[]
    for window,part in [('full_test',daily),('2025',daily.loc[daily.trade_date.str[:4].eq('2025')]),('2026_YTD',daily.loc[daily.trade_date.str[:4].eq('2026')])]:
        for basis in ['price','total']:
            error=part[f'{basis}_active'];proxy=part.proxy_return;official=part[f'official_{basis}_return']
            metrics.append(dict(window=window,basis=basis,sessions=len(part),annual_tracking_error=float(error.std(ddof=1)*np.sqrt(252)),
                mean_error_bp=float(error.mean()*1e4),mean_abs_daily_bp=float(error.abs().mean()*1e4),max_abs_daily_bp=float(error.abs().max()*1e4),
                worst_day=part.loc[error.abs().idxmax(),'trade_date'],cumulative_nav_gap_pp=float(((1+proxy).prod()-(1+official).prod())*100),
                relative_wealth_gap=float((1+proxy).prod()/(1+official).prod()-1)))
    return pd.DataFrame(metrics)


def figures(daily):
    x=pd.to_datetime([ANCHOR]+daily.trade_date.tolist())
    fig=Figure(figsize=(12,8),layout='constrained');FigureCanvasAgg(fig);ax,lower=fig.subplots(2,1,sharex=True)
    for label,col,color in [('Frozen gross reference proxy','total_nav','#08778e'),('Official H00852 grossTR','official_total_nav','#222222'),('Official000852 price','official_price_nav','#a86017')]:
        ax.plot(x,[100.]+daily[col].tolist(),label=label,color=color,lw=1.2)
    for basis,label,color in [('total','Proxy minus official grossTR','#08778e'),('price','Proxy minus official price','#a86017')]:
        lower.plot(pd.to_datetime(daily.trade_date),daily[f'{basis}_rolling63_te']*100,label=label,color=color,lw=1.)
    ax.set_ylabel('NAV / prior2024-12-31 close=100');lower.set_ylabel('63-session annual TE (%)')
    for a in [ax,lower]:a.grid(alpha=.2);a.legend(frameon=False);a.xaxis.set_major_locator(mdates.YearLocator());a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.suptitle('Descriptive gross index reference only / fixed method /2025–2026YTD')
    fig.savefig(OUTPUT/'gross_reference.png',dpi=160)


def build():
    inputs.authorized();plan=json.loads((OUTPUT/'protocol.json').read_text())
    if (OUTPUT/'attempt.json').exists():raise FileExistsError('Immutable diagnostic already attempted')
    for name,sha in plan['source_pins'].items():inputs.checked(INDEX.parent/name,sha)
    js(OUTPUT/'attempt.json',dict(source_code_sha256=digest(Path(__file__)),protocol_sha256=digest(OUTPUT/'protocol.json'),strategy_outcomes_computed=False))
    try:
        proxy,matched=gross_proxy();official=official_reference(inputs.INCEPTION/'index_daily.csv')
        assert len(proxy)==459
        daily,_=paired_outputs(proxy,official)
        for basis in ['price','total']:
            daily[f'{basis}_rolling63_te']=daily[f'{basis}_active'].rolling(63,min_periods=63).std(ddof=1)*np.sqrt(252)
        daily.to_csv(OUTPUT/'daily.csv',index=False);m=metric_table(daily);m.to_csv(OUTPUT/'metrics.csv',index=False)
        pd.concat([daily.assign(basis=b,abs_error=daily[f'{b}_active'].abs()).nlargest(10,'abs_error') for b in ['price','total']],ignore_index=True).to_csv(OUTPUT/'largest_errors.csv',index=False)
        figures(daily)
        js(OUTPUT/'summary.json',dict(strategy_outcomes_computed=False,official_returns_used_to_fit_weights=False,additional_hard_acceptance=False,
            anchor_date=ANCHOR,first_test=FIRST,last_test=LAST,sessions=459,sealed_input_baskets_exact=matched,
            maximum_63day_te={b:float(daily[f'{b}_rolling63_te'].max()) for b in ['price','total']},
            total_proxy_equals_price_proxy=True,reference_proxy_is_not_shareholder_total_return=True,
            first_test_return_kept=True,initial_navs_share_previous_close_anchor=True))
        js(OUTPUT/'manifest.json',dict(passed=True,kind='descriptive_gross_reference_diagnostic',
            final_protocol_sha256=inputs.FINAL_SHA,quote_manifest_sha256=QUOTE_MF_SHA,baseline_manifest_sha256=BASE_MF_SHA,
            strategy_outcomes_computed=False,additional_hard_acceptance=False,source_code_sha256=digest(Path(__file__)),
            files_sha256={p.name:digest(p) for p in OUTPUT.iterdir() if p.is_file() and p.name!='manifest.json'}))
        print('READY',digest(OUTPUT/'manifest.json'),flush=True)
    except Exception:(OUTPUT/'failure.log').write_text(traceback.format_exc());raise


def check():
    m=json.loads((OUTPUT/'manifest.json').read_text());assert m['passed'] and not m['strategy_outcomes_computed']
    for name,sha in m['files_sha256'].items():inputs.checked(OUTPUT/name,sha)
    d=pd.read_csv(OUTPUT/'daily.csv',dtype={'trade_date':str},float_precision='round_trip')
    assert len(d)==459 and d.trade_date.iloc[0]==FIRST and d.trade_date.iloc[-1]==LAST
    r=metric_table(d);saved=pd.read_csv(OUTPUT/'metrics.csv')
    pd.testing.assert_frame_equal(r,saved,check_exact=False,rtol=1e-12,atol=1e-12)
    for b in ['price','total']:
        np.testing.assert_allclose(d[f'{b}_nav'],100*(1+d.proxy_return).cumprod(),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(d[f'{b}_active'],d.proxy_return-d[f'official_{b}_return'],rtol=1e-12,atol=1e-12)
    print('PUBLIC ARITHMETIC CHECK PASS',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--build',action='store_true');g.add_argument('--check',action='store_true')
    a=p.parse_args();(prepare if a.prepare else build if a.build else check)()
