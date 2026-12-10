"""Read-only checks of frozen holdings replay and posthoc performance explanations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from audit_alpha_input_changes import check as check_alpha
from check_frozen_holdings_replay import check as check_replay
from compare_frozen_holdings import check as check_comparison


def main():
    analysis = ENHANCEMENT/'analysis'
    replay = analysis/'csi1000-holdings-replay-20261210-v1'
    comparison = analysis/'csi1000-holdings-comparison-20261210-v1'
    alpha = analysis/'csi1000-alpha-input-changes-20261210-v1'
    check_replay(replay)
    check_comparison(comparison)
    check_alpha(alpha)
    audit = json.loads((replay/'audit.json').read_text())
    cm = json.loads((comparison/'manifest.json').read_text())
    am = json.loads((alpha/'manifest.json').read_text())
    source = json.loads((analysis/'csi1000-causal-alpha-20261210-v1/manifest.json').read_text())
    if cm['holdings_parquet_sha256'] != audit['private_files_sha256']['plans.parquet']:
        raise ValueError('Actual holdings comparison is not bound to the audited replay')
    if am['private_scores_sha256'] != source['scores_sha256']:
        raise ValueError('Alpha diagnosis used a different private score source')
    # Recompute descriptive return tables independently from the original public daily accounts.
    frames=[];decisions=[]
    for name, arms in [('csi1000-alpha-allocation-20261210-v3',
                       ['old_exact','oldalpha_freshcost','oldalpha_guarded','newalpha_guarded']),
                       ('csi1000-weekly-subsets-20261210-v1',['causal_diffuse','causal_subset'])]:
        data=pd.read_csv(analysis/name/'daily.csv',float_precision='round_trip')
        frames.append(data.loc[data.strategy.isin(arms+['passive_weekly'])])
        dec=pd.read_csv(analysis/name/'decisions.csv')
        decisions.append(dec.loc[dec.strategy.isin(arms)])
    all_days=pd.concat(frames,ignore_index=True)
    a=all_days.loc[all_days.strategy.eq('passive_weekly')]
    if not a.groupby('trade_date').net_return.nunique().eq(1).all():
        raise ValueError('Passive accounts differ')
    all_days=all_days.drop_duplicates(['trade_date','strategy'])
    wide=all_days.pivot(index='trade_date',columns='strategy',values='net_return')
    fee=all_days.pivot(index='trade_date',columns='strategy',values='cost_fraction')
    dec=pd.concat(decisions,ignore_index=True)
    stages=pd.read_csv(comparison/'return_stages.csv')
    for row in stages.itertuples():
        lower='2020-01-01' if row.window=='full_2020_2024' else '2021-01-01'
        r=wide.loc[lower:,row.strategy];base=wide.loc[lower:,'passive_weekly']
        excess=r-base;te=excess.std(ddof=1)*np.sqrt(252)
        values={'annual_arithmetic_net_excess':excess.mean()*252,
                'tracking_error':te,'information_ratio':excess.mean()*252/te,
                'geometric_net_excess':np.expm1((np.log1p(r)-np.log1p(base)).mean()*252),
                'annual_fee_fraction':fee.loc[lower:,row.strategy].mean()*252}
        g=all_days.loc[all_days.strategy.eq(row.strategy)&all_days.trade_date.ge(lower)]
        values['ongoing_annual_one_way_turnover']=g.loc[g.trade_date.ne('2020-01-02'),'turnover_one_way'].mean()*252
        for key,value in values.items():
            if not np.isclose(getattr(row,key),value,atol=1e-12,rtol=1e-10):
                raise ValueError('Return-stage metric differs: '+key)
        d=dec.loc[dec.strategy.eq(row.strategy)&dec.trade_date.ge(lower)]
        flags=['whole_risk_breach','whole_share_breach','whole_name_breach','whole_industry_breach','whole_beta_breach']
        if row.outer_breach_decisions!=d[flags].any(axis=1).sum() or row.days!=len(r):
            raise ValueError('Calendar or constraint count differs')
    for row in pd.read_csv(comparison/'return_pairs.csv').itertuples():
        lower='2020-01-01' if row.window=='full_2020_2024' else '2021-01-01'
        net=252*(wide.loc[lower:,row.second]-wide.loc[lower:,row.first]).mean()
        cost=252*(fee.loc[lower:,row.second]-fee.loc[lower:,row.first]).mean()
        for actual,expected in [(row.annual_net_difference,net),(row.annual_fee_difference,cost),
                                (row.annual_observed_gross_difference,net+cost),
                                (row.annual_fee_contribution,-cost)]:
            if not np.isclose(actual,expected,atol=1e-12,rtol=1e-10):
                raise ValueError('Arithmetic P&L decomposition differs')
    print('Frozen actual holdings, alpha-input correction and return decompositions verified; no private payloads opened')


if __name__=='__main__':
    main()
