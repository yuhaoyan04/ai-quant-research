"""Check the public fixed-price release and same-window CSI1000 research outputs."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from verify_causal_adjustment_release import verify


def verify_baseline(root):
    manifest=json.loads((root/'manifest.json').read_text())
    summary=json.loads((root/'summary.json').read_text())
    for name,sha in manifest['public_files_sha256'].items():
        if digest(root/name)!=sha:
            raise ValueError(f'Changed baseline receipt {name}')
    for name,sha in summary['outputs_sha256'].items():
        if digest(root/name)!=sha:
            raise ValueError(f'Changed baseline output {name}')
    daily=pd.read_csv(root/'daily.csv')
    metrics=pd.read_csv(root/'metrics.csv')
    if daily.trade_date.max()>'2024-12-31' or daily.duplicated(['trade_date','variant']).any():
        raise ValueError('Daily research boundary or keys changed')
    for row in metrics.itertuples():
        data=daily.loc[daily.variant.eq(row.variant)]
        active=data[row.basis+'_active'].dropna()
        te=active.std(ddof=1)*np.sqrt(252)
        if len(active)!=row.returns or not np.isclose(te,row.annual_tracking_error,rtol=1e-9,atol=1e-12):
            raise ValueError('Same-window annual tracking error changed')
    for _,group in daily.groupby('variant'):
        initial=group.iloc[0]
        if not all(np.isclose(initial[k],100) for k in ['price_nav','total_nav','official_price_nav','official_total_nav']):
            raise ValueError('Initial close anchors differ')
    overlap=pd.read_csv(root/'same_period_overlap.csv')
    if not overlap.overlap.between(0,1000).all() or not overlap.same_period.all():
        raise ValueError('Invalid same-close membership comparison')
    return manifest


def main():
    adjusted=verify()
    root=ENHANCEMENT/'analysis/csi1000-adjusted-baseline-20261210-v7'
    baseline=verify_baseline(root)
    public=json.loads((ENHANCEMENT/'config/research-stage.json').read_text())['adjusted_quote_release']
    pinned=json.loads((ENHANCEMENT.parent/public['bundle']/'manifest.json').read_text())['files']['adjusted_panel_manifest.json']
    if baseline['panel_manifest']['sha256']!=pinned:
        raise ValueError('Baseline uses another adjustment version')
    from check_adjusted_weekly import check_ledger, check_metrics
    study=ENHANCEMENT/'analysis/csi1000-adjusted-weekly-20261210-v3'
    receipt=json.loads((study/'manifest.json').read_text())
    for name,sha in receipt['files_sha256'].items():
        if digest(study/name)!=sha:
            raise ValueError(f'Changed weekly output {name}')
    if receipt['upstream_baseline_manifest_sha256']!=digest(root/'manifest.json'):
        raise ValueError('Weekly baseline binding changed')
    summary=json.loads((study/'summary.json').read_text())
    if summary['protocol_sha256']!=digest(study/'protocol.json'):
        raise ValueError('Weekly experiment code or protocol changed')
    source_hash=digest(ENHANCEMENT/'scripts/study_adjusted_weekly.py')
    if not any(Path(name).name=='study_adjusted_weekly.py' and sha==source_hash for name,sha in summary['inputs_sha256'].items()):
        raise ValueError('Weekly source receipt mismatch')
    daily=pd.read_csv(study/'daily.csv')
    check_ledger(daily)
    check_metrics(daily,pd.read_csv(study/'metrics.csv'))
    print('Frozen adjustments, same-window index errors and funded weekly accounts verified')


if __name__=='__main__':
    main()
