"""Posthoc comparison of executed CSI 1000 holdings using frozen replay receipts."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from index_paths import ENHANCEMENT

NAME='csi1000-holdings-comparison-20261210-v1'
REPLAY='csi1000-holdings-replay-20261210-v1'
ALPHA='csi1000-causal-alpha-20261210-v1'
RISK='fresh-adjusted-risk-20261210-v5'
BASE='csi1000-adjusted-baseline-20261210-v7'
ALLOCATION='csi1000-alpha-allocation-20261210-v3'
SUBSET='csi1000-weekly-subsets-20261210-v1'
ARMS=['old_exact','oldalpha_guarded','newalpha_guarded','causal_diffuse','causal_subset']
PAIRS=[('oldalpha_guarded','newalpha_guarded'),('oldalpha_guarded','causal_diffuse'),('causal_diffuse','causal_subset')]
LEGS=['rank_lowvol','rank_reversal','rank_momentum','legacy_blend','causal_blend','expected_alpha']
EPS=1e-5
PROTOCOL=dict(scope='Posthoc description of five frozen executed accounts, 2020–2024 development.',arms=ARMS,pairs=PAIRS,
    phase='Post-fill opening security weights vs drifted same-session benchmark_open_weight. Cash reconciled to post-trade ledger; cash and all outside holdings are included in active share.',
    windows='Equal decision averages over all 257 dates and common window 2021-01-01 to 2024-12-31. No warmup pruning in full window.',
    material_threshold='Count a holding, overweight or underweight only above 1e-5 in weight magnitude (0.1 bp NAV). Counts are separate from full precision weight and risk calculations.',
    concentration='Inside the current benchmark, normalize positive active weights above zero. Compute top ten share and effective number 1/sum(p^2).',
    risk='Fresh v5 lagged daily covariance root and specific variances: annual factor and specific variance in decimal return squared, TE=sqrt(252*(factor+specific daily variances)). Cash has zero equity exposure. Signed standardized legacy beta-style and max absolute industry active weight include all securities.',
    score_exposure='Use same-date 1,000 basket prior-close frozen ranks. Report sum(active*score) and average score weighted by positive in-basket active weight. Missing individual rank inputs contribute neutral zero, as in the frozen legacy blend. Outside scores unavailable; exposures are in-basket. expected_alpha is in units of five-session decimal return.',
    pairs_definition='Pearson correlation of actual security active weights over the current basket and union of nonzero held outside securities; cash excluded from correlation. Distance is half L1 over all securities plus absolute cash difference. Set overlap counts and Jaccard use material in-basket overweights.',
    selected_examples='On the fixed final decision 2024-12-30, choose eight current members by absolute postfill weight change from oldalpha_guarded to causal_diffuse. Break ties by ascending stable security_id. No selection on returns.',
    curve='Divide each frozen net wealth by same-calendar same-cost passive net wealth, both from initial capital 1bn. Curves use all daily sessions; bar summaries average decision days.',
    training=False,new_orders=False,optimization=False,selected_by_pnl=False,reserved_partitions_opened=0)


RETURN_PAIRS=[('old_exact','oldalpha_freshcost'),('old_exact','oldalpha_guarded'),
              ('oldalpha_guarded','newalpha_guarded'),('newalpha_guarded','causal_diffuse'),('causal_diffuse','causal_subset')]
RETURN_PROTOCOL=dict(scope='Posthoc descriptive comparisons of existing public original daily ledgers; no statistical test, new fit or new strategy.',
                     comparison=RETURN_PAIRS,windows=['full_2020_2024','common_2021_2024'],
                     units='252 * mean daily arithmetic net excess; TE = sqrt(252)*sample sd; IR = arithmetic excess / TE. Geometric excess annualizes the mean relative log return.',
                     decomposition='Gross observed = reported net return plus modeled fee fraction on that strategy path. Pair net arithmetic difference = gross difference minus fee difference; excluding fees here does not simulate a counterfactual no-fee account.',
                     turnover='Ongoing annual one-way turnover excludes only the original first funded day, not the first date of each reporting window.',
                     breaches='Decision count with any realized full-account outer TE, name, beta, industry or active-share breach under the original records.')


def return_tables(out,parents):
    arms_by_source={ALLOCATION:['old_exact','oldalpha_freshcost','oldalpha_guarded','newalpha_guarded'],
                    SUBSET:['causal_diffuse','causal_subset']}
    arms={};violations={};passive=None
    breach_cols=['whole_risk_breach','whole_name_breach','whole_beta_breach','whole_industry_breach','whole_share_breach']
    for name,needed in arms_by_source.items():
        directory=parents[name].parent; files=read(parents[name])['files_sha256']
        funds=pd.read_csv(match(directory/'daily.csv',files['daily.csv']),float_precision='round_trip')
        decisions=pd.read_csv(match(directory/'decisions.csv',files['decisions.csv']))
        benchmark=funds[funds.strategy.eq('passive_weekly')].set_index('trade_date',verify_integrity=True).net_return
        if passive is not None:pd.testing.assert_series_equal(passive,benchmark,check_exact=True)
        passive=benchmark
        for arm in needed:
            arms[arm]=funds[funds.strategy.eq(arm)].set_index('trade_date',verify_integrity=True)
            z=decisions[decisions.strategy.eq(arm)].set_index('trade_date',verify_integrity=True)[breach_cols]
            if z.isna().any().any() or not z.isin([True,False]).all().all():raise ValueError('Invalid breach flags')
            violations[arm]=z.any(axis=1)
    stages=[];comparisons=[]
    for window,start in [('full_2020_2024','2020-01-01'),('common_2021_2024','2021-01-01')]:
        for arm,all_days in arms.items():
            if not all_days.index.equals(passive.index):raise ValueError('Mismatched original daily calendar')
            g=all_days[all_days.index>=start];ref=passive.loc[g.index]
            excess=g.net_return-ref;te=float(excess.std(ddof=1)*np.sqrt(252));annual=float(excess.mean()*252)
            decisions=violations[arm].loc[lambda x:x.index>=start]
            stages.append(dict(window=window,strategy=arm,days=len(g),annual_arithmetic_net_excess=annual,
                tracking_error=te,information_ratio=annual/te,geometric_net_excess=float(np.expm1(252*(np.log1p(g.net_return)-np.log1p(ref)).mean())),
                annual_fee_fraction=252*g.cost_fraction.mean(),ongoing_annual_one_way_turnover=252*g.loc[g.index!=all_days.index[0],'turnover_one_way'].mean(),
                outer_breach_decisions=int(decisions.sum()),decision_count=len(decisions)))
        for first,second in RETURN_PAIRS:
            p=arms[first].loc[start:];q=arms[second].loc[start:]
            net=252*(q.net_return-p.net_return).mean()
            fee=252*(q.cost_fraction-p.cost_fraction).mean()
            gross=252*((q.net_return+q.cost_fraction)-(p.net_return+p.cost_fraction)).mean()
            if not np.isclose(net,gross-fee,atol=1e-13,rtol=0):raise ValueError('Pair P&L attribution failed')
            comparisons.append(dict(window=window,first=first,second=second,days=len(p),annual_net_difference=net,
                                    annual_observed_gross_difference=gross,annual_fee_difference=fee,annual_fee_contribution=-fee))
    pd.DataFrame(stages).to_csv(out/'return_stages.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'return_pairs.csv',index=False)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def match(path,expected):
    if digest(path)!=expected:raise ValueError(f'Hash mismatch at {path}')
    return path


def read(path):return json.loads(path.read_text())


def save(path,v):
    with path.open('x') as f:
        json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')


def prepare(out):
    out.mkdir(exist_ok=True,parents=True)
    extra=out/'return_protocol.json'
    if not extra.exists():save(extra,RETURN_PROTOCOL)
    elif read(extra)!=json.loads(json.dumps(RETURN_PROTOCOL)):raise ValueError('Different return protocol')
    p=out/'protocol.json'
    if not p.exists():save(p,PROTOCOL)
    elif read(p)!=json.loads(json.dumps(PROTOCOL)):raise ValueError('Different prespecified protocol')


def equity_metrics(w,b,cash):
    if not w.index.equals(b.index) or not np.isfinite(w).all() or not np.isfinite(b).all() or (w<0).any() or (b<0).any():
        raise ValueError('Invalid aligned weights')
    if abs(float(w.sum())+cash-1)>1e-10 or abs(float(b.sum())-1)>1e-10 or cash< -1e-10:
        raise ValueError('Unfunded account or invalid benchmark')
    active=w-b;inside=b>0
    pos=active[inside].clip(lower=0);den=float(pos.sum())
    return dict(held_names=int((w>EPS).sum()),inside_overweight_count=int((active[inside]>EPS).sum()),
                inside_underweight_count=int((active[inside]<-EPS).sum()),cash_weight=cash,outside_weight=float(w[~inside].sum()),
                active_share=float((active.abs().sum()+abs(cash))/2),inside_positive_active_weight=den,
                top10_positive_active_fraction=float(pos.nlargest(10).sum()/den) if den else np.nan,
                effective_positive_names=float(den**2/(pos@pos)) if den else np.nan)


def pair_metrics(w1,w2,b,c1,c2):
    idx=b.index.union(w1[w1>0].index).union(w2[w2>0].index)
    w1=w1.reindex(idx,fill_value=0);w2=w2.reindex(idx,fill_value=0);b=b.reindex(idx,fill_value=0)
    a1=w1-b;a2=w2-b
    first=(a1>EPS)&b.gt(0);second=(a2>EPS)&b.gt(0)
    both=int((first&second).sum());union=int((first|second).sum())
    return dict(active_weight_correlation=float(a1.corr(a2)) if a1.std()>0 and a2.std()>0 else np.nan,
                half_l1_including_cash=float(((w1-w2).abs().sum()+abs(c1-c2))/2),
                overweight_count_first=int(first.sum()),overweight_count_second=int(second.sum()),overweight_intersection=both,
                overweight_union=union,overweight_jaccard=both/union if union else np.nan,
                share_first_overweights_retained=both/first.sum() if first.any() else np.nan)


def risk_metrics(active,ctx):
    ix=pd.Index(ctx['ids']).get_indexer(active.index)
    if (ix<0).any():raise ValueError('Whole account outside risk universe')
    a=active.to_numpy()
    systematic=ctx['root'][:,ix]@a
    fv=float(252*systematic@systematic);sv=float(252*ctx['d'][ix]@(a*a))
    industries=ctx['h'][ix].T@a
    return dict(predicted_te=np.sqrt(fv+sv),annual_factor_variance=fv,annual_specific_variance=sv,
                factor_variance_share=fv/(fv+sv) if fv+sv else np.nan,
                max_abs_industry_active=float(np.max(np.abs(industries))),beta_style_active=float(ctx['beta_style'][ix]@a))


def window_averages(df,keys):
    values=[c for c in df.columns if c not in ['trade_date',*keys]]
    outputs=[]
    for window,start in [('full_2020_2024','2020-01-01'),('common_2021_2024','2021-01-01')]:
        group=df[df.trade_date>=start].groupby(keys,sort=False)
        means=group[values].mean()
        means.insert(0,'decisions',group.size())
        outputs.append(means.reset_index().assign(window=window))
    return pd.concat(outputs,ignore_index=True)


def check(out):
    man=read(out/'manifest.json')
    if man['protocol']!='frozen_actual_holdings_comparison_v1' or not man['validated'] or man['reserved_partitions_opened']!=0:
        raise ValueError('Invalid comparison receipt')
    for fname,h in man['public_files'].items():match(out/fname,h)
    if man['source_code_sha256']!=digest(Path(__file__)):raise ValueError('Comparison implementation changed')
    for name,path in man['public_source_manifests'].items():match(ENHANCEMENT/'analysis'/name/'manifest.json',path)
    for fname,summary,keys in [('decision_holdings.csv','holdings_windows.csv',['strategy']),('decision_pairs.csv','pair_windows.csv',['first','second'])]:
        data=pd.read_csv(out/fname);aggregate=pd.read_csv(out/summary)
        if data.duplicated(['trade_date',*keys]).any() or data.groupby(keys).size().ne(257).any():
            raise ValueError('Incomplete decision grid')
        pd.testing.assert_frame_equal(window_averages(data,keys),aggregate,check_dtype=False,atol=2e-12,rtol=1e-10)
    samples=pd.read_csv(out/'last_date_eight.csv')
    if len(samples)!=8 or samples.security_id.duplicated().any() or not samples.trade_date.eq('2024-12-30').all():
        raise ValueError('Invalid eight-example ledger')
    print('PASS',man['decision_accounts'],man['decision_pairs'],'decision rows; eight fixed-date examples')


def build(out):
    prepare(out)
    if any(p.name not in ['protocol.json','return_protocol.json'] for p in out.iterdir()):raise FileExistsError('Use a fresh comparison directory')
    analysis=ENHANCEMENT/'analysis';data=ENHANCEMENT/'data'
    parents={name:analysis/name/'manifest.json' for name in [REPLAY,ALPHA,RISK,BASE,ALLOCATION,SUBSET]}
    am=read(match(parents[ALPHA],'d3bc713688cf083451a1c45460e8d5f1e5adca9c92c22b29d9cbfbbae6149c81'))
    rm=read(match(parents[RISK],'78a509419820f9e782db76b5749ae2b88d42012cd9b38f8e0ff96303aae4779f'))
    replay=read(parents[REPLAY]);rf=replay['files_sha256']
    receipt=read(match(analysis/REPLAY/'audit.json',rf['audit.json']))
    if not (replay['validated'] and receipt['all_five_frozen_accounts_daily_exact'] and not receipt['holdout_accessed']):
        raise ValueError('Only a validated zero-order frozen replay is admissible')
    plans_path=match(data/REPLAY/'plans.parquet',receipt['private_files_sha256']['plans.parquet'])
    plan=pd.read_parquet(plans_path,columns=['trade_date','strategy','security_id','benchmark_open_weight','postfill_weight'])
    if set(plan.strategy)!=set(ARMS) or plan.duplicated(['trade_date','strategy','security_id']).any() or not plan.trade_date.between('2020-01-02','2024-12-30').all():
        raise ValueError('Unexpected frozen holdings support')
    daily=pd.read_csv(match(analysis/REPLAY/'daily.csv',rf['daily.csv']))
    daily=daily.set_index(['trade_date','strategy'],verify_integrity=True)
    alpha=pd.read_parquet(match(data/ALPHA/'scores.parquet',am['scores_sha256']),columns=['trade_date','signal_date','security_id',*LEGS])
    alpha_days={d:g.set_index('security_id',verify_integrity=True) for d,g in alpha.groupby('trade_date')}
    with match(data/RISK/'risk_contexts.pkl',rm['private_interfaces']['risk_contexts']['sha256']).open('rb') as f:
        risks=pickle.load(f)
    baskets_path=data/BASE/'weekly_benchmark.parquet'
    interface=read(match(analysis/BASE/'interface_validation.json',read(parents[BASE])['public_files_sha256']['interface_validation.json']))
    benchmark=pd.read_parquet(match(baskets_path,interface['private_interface_sha256']['weekly_benchmark.parquet']),
                              columns=['trade_date','security_id','instrument_id'])
    summaries=[];pair_rows=[];examples=None
    for day,part in plan.groupby('trade_date',sort=True):
        src=alpha_days[day];ctx=risks[day]
        if not src.signal_date.eq(ctx['risk_date']).all() or not ctx['signal_date']<ctx['risk_date']<day:
            raise ValueError('Alpha/risk timing mismatch')
        ref=part[part.strategy.eq(ARMS[0])].set_index('security_id').benchmark_open_weight
        ref=ref[ref>0]
        if len(ref)!=1000 or set(ref.index)!=set(src.index):
            raise ValueError('Opening benchmark and score universe differ')
        wallets={};cash={}
        for arm,g in part.groupby('strategy',sort=False):
            g=g.set_index('security_id')
            w=g.postfill_weight
            b=ref.reindex(w.index,fill_value=0)
            if not np.allclose(b,g.benchmark_open_weight,rtol=1e-13,atol=1e-15):raise ValueError('Benchmark differs by arm')
            l=daily.loc[(day,arm)];cash[arm]=float(l.post_trade_cash_cny/(l.post_trade_cash_cny+l.post_trade_stock_cny))
            wallets[arm]=w
            stats=equity_metrics(w,b,cash[arm])
            active=w-b;exposed=active[active.ne(0)]
            stats.update(risk_metrics(exposed,ctx))
            inside=active.reindex(src.index);positive=inside.clip(lower=0);den=positive.sum()
            for leg in LEGS:
                values=src[leg].fillna(0)
                stats['active_dot_'+leg]=float(inside@values)
                stats['positive_mean_'+leg]=float(positive@values/den) if den else np.nan
            summaries.append(dict(trade_date=day,strategy=arm,**stats))
        if set(wallets)!=set(ARMS):raise ValueError('Missing account')
        for first,second in PAIRS:
            pair_rows.append(dict(trade_date=day,first=first,second=second,
                                  **pair_metrics(wallets[first],wallets[second],ref,cash[first],cash[second])))
        if day=='2024-12-30':
            examples=benchmark[benchmark.trade_date.eq(day)].set_index('security_id',verify_integrity=True).join(ref.rename('benchmark_open_weight'))
            for arm in ARMS:
                examples[arm+'_actual_weight']=wallets[arm].reindex(examples.index)
                examples[arm+'_active_weight']=examples[arm+'_actual_weight']-examples.benchmark_open_weight
            examples=examples.join(src[['signal_date',*LEGS]]).reset_index()
            examples['absolute_difference']=abs(examples.causal_diffuse_actual_weight-examples.oldalpha_guarded_actual_weight)
            examples=examples.sort_values(['absolute_difference','security_id'],ascending=[False,True]).head(8)
    if examples is None:raise ValueError('Missing fixed final date')
    examples.to_csv(out/'last_date_eight.csv',index=False)
    decision=pd.DataFrame(summaries);pairs=pd.DataFrame(pair_rows)
    for frame,fname,summary,keys in [(decision,'decision_holdings.csv','holdings_windows.csv',['strategy']),
                                      (pairs,'decision_pairs.csv','pair_windows.csv',['first','second'])]:
        frame.to_csv(out/fname,index=False)
        window_averages(frame,keys).to_csv(out/summary,index=False)
    return_tables(out,parents)
    passive=[]
    for name in [ALLOCATION,SUBSET]:
        p=match(analysis/name/'daily.csv',read(parents[name])['files_sha256']['daily.csv'])
        frame=pd.read_csv(p,usecols=['trade_date','strategy','nav'])
        passive.append(frame[frame.strategy.eq('passive_weekly')].set_index('trade_date').nav)
    pd.testing.assert_series_equal(passive[0],passive[1],check_exact=True)
    nav=daily.nav.unstack().reindex(columns=ARMS)
    if not nav.index.equals(passive[0].index):raise ValueError('Relative wealth calendar differs')
    relative=nav.div(passive[0],axis=0)-1
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(10,8),layout='constrained')
    relative.mul(100).set_axis(pd.to_datetime(relative.index)).plot(ax=ax1,linewidth=1.2)
    ax1.set_ylabel('Net wealth relative to passive (%)');ax1.set_xlabel('')
    fields=['active_dot_rank_momentum','active_dot_rank_reversal','active_dot_rank_lowvol']
    style=decision.groupby('strategy')[fields].mean().reindex(ARMS)
    style.columns=['Momentum','Reversal','Low volatility'];style.plot.bar(ax=ax2,rot=15)
    ax2.set_ylabel('Mean in-basket active weight × prior score');ax2.set_xlabel('')
    fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    manifest=dict(protocol='frozen_actual_holdings_comparison_v1',validated=True,reserved_partitions_opened=0,
                  source_code_sha256=digest(Path(__file__)),public_source_manifests={k:digest(p) for k,p in parents.items()},
                  holdings_parquet_sha256=digest(plans_path),decision_accounts=len(decision),decision_pairs=len(pairs),
                  public_files={p.name:digest(p) for p in sorted(out.iterdir())})
    save(out/'manifest.json',manifest);check(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ENHANCEMENT/'analysis'/NAME)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.check:check(args.output)
    elif args.prepare:prepare(args.output)
    else:build(args.output)
