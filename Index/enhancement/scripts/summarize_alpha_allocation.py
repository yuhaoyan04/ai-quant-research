"""Retain paired incremental effects for the fixed signal/allocation experiment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.retrospective import paired_metrics
from index_build.sources import digest


def summarize(study, output):
    if output.exists():
        raise ValueError('Use a fresh incremental-evaluation directory')
    daily=pd.read_csv(study/'daily.csv')
    if daily.trade_date.max()>'2024-12-31':
        raise ValueError('Reserved strategy boundary crossed')
    output.mkdir(parents=True)
    frames=[]
    windows=[('all_development','2020-01-01','2024-12-31'),('common_post_warmup','2021-01-01','2024-12-31'),
             ('previously_viewed_diagnostics','2022-01-01','2024-12-31')]
    active=daily.loc[~daily.strategy.eq('passive_weekly')]
    for label,start,end in windows:
        result=paired_metrics(active,'old_exact',start=start,end=end,label=label)
        frames.append(result)
    pd.concat(frames,ignore_index=True).to_csv(output/'incremental_vs_old.csv',index=False)
    effects=[]
    pairs=[('signal_with_old_allocator','old_exact','newalpha_oldcost'),
           ('signal_with_fresh_risk','oldalpha_freshcost','newalpha_freshcost'),
           ('signal_with_guarded_allocator','oldalpha_guarded','newalpha_guarded'),
           ('fresh_risk_with_old_signal','old_exact','oldalpha_freshcost'),
           ('guarded_cost_with_old_signal','oldalpha_freshcost','oldalpha_guarded')]
    for label,start,end in windows:
        period=[]
        for effect,control,challenger in pairs:
            pair=daily.loc[daily.strategy.isin([control,challenger])]
            row=paired_metrics(pair,control,start=start,end=end,label=label)
            row=row.loc[row.strategy.eq(challenger)].copy()
            row['effect']=effect
            period.append(row)
        table=pd.concat(period,ignore_index=True)
        order=table.p_two_sided.sort_values().index
        p=table.loc[order,'p_two_sided'].to_numpy()
        table.loc[order,'holm_p_within_this_experiment']=np.minimum(1,np.maximum.accumulate(p*(len(p)-np.arange(len(p)))))
        effects.append(table)
    pd.concat(effects,ignore_index=True).to_csv(output/'paired_mechanism_effects.csv',index=False)
    document=dict(scope='same_calendar_incremental_development_comparisons',
        source_daily_sha256=digest(study/'daily.csv'),source_manifest_sha256=digest(study/'manifest.json'),
        windows=windows,multiple_comparison_family=5,bootstrap_block_sessions=20,bootstrap_draws=2000,
        previously_viewed_periods=True,holdout_accessed=False,
        interpretation='Paired net-return improvements over controls; no independent final-test evidence',
        files={p.name:digest(p) for p in sorted(output.iterdir()) if p.is_file()},
        source_code_sha256=digest(Path(__file__)))
    (output/'manifest.json').write_text(json.dumps(document,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    summarize(args.study,args.output)
