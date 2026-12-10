"""Read-only verification of causal forecasts, risk diagnostics and funded allocations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.sources import digest
from index_paths import ENHANCEMENT
from check_alpha_allocation import check


def main():
    analysis=ENHANCEMENT/'analysis'
    study=analysis/'csi1000-alpha-allocation-20261210-v3'
    stage=json.loads((ENHANCEMENT/'config/research-stage.json').read_text())
    active=stage.get('latest_alpha_allocation_research')
    if active is not None and digest(study/'manifest.json')!=active['manifest_sha256']:
        raise ValueError('Latest allocation release binding changed')
    receipt=json.loads((study/'manifest.json').read_text())
    for name,expected in receipt['files_sha256'].items():
        if digest(study/name)!=expected:
            raise ValueError(f'Allocation evidence changed {name}')
    check(study,analysis/'csi1000-adjusted-weekly-20261210-v3',write=False)
    protocol=json.loads((study/'protocol.json').read_text())
    for key,folder in [('alpha','csi1000-causal-alpha-20261210-v1'),('risk','fresh-adjusted-risk-20261210-v5')]:
        root=analysis/folder
        if digest(root/'manifest.json')!=protocol[key+'_manifest_sha256']:
            raise ValueError(f'Changed upstream {key} release')
        manifest=json.loads((root/'manifest.json').read_text())
        private={Path(row['path']).name for row in manifest.get('private_interfaces',{}).values()}
        entries=manifest.get('files',manifest.get('files_sha256',{}))
        for name,sha in entries.items():
            if name in private:
                continue
            if digest(root/name)!=sha:
                raise ValueError(f'Changed upstream {key} output {name}')
    weights=pd.read_csv(analysis/'csi1000-causal-alpha-20261210-v1/causal_weights.csv')
    if not (weights.last_label_available_date.dropna()<weights.loc[weights.last_label_available_date.notna(),'trade_date']).all():
        raise ValueError('Immature label entered an alpha forecast')
    audit=json.loads((analysis/'csi1000-causal-alpha-20261210-v1-audit/audit.json').read_text())
    if not audit['passed'] or audit['manifest_sha256']!=protocol['alpha_manifest_sha256']:
        raise ValueError('Alpha audit binding changed')
    calibration=analysis/'price-only-adjusted-risk-calibration-20261210-v1'
    meta=json.loads((calibration/'manifest.json').read_text())
    for name,sha in meta['files_sha256'].items():
        if digest(calibration/name)!=sha:
            raise ValueError(f'Changed calibration output {name}')
    pairs=pd.read_csv(calibration/'paired_forecasts.csv')
    expected=pd.read_csv(calibration/'summary.csv').set_index(['book','model'])
    for key,rows in pairs.groupby(['book','model']):
        variance_ratio=rows.realized_variance/rows.forecast_variance
        actual=expected.loc[key]
        if (not np.isclose(actual.mean_qlike,(variance_ratio-np.log(variance_ratio)-1).mean())
                or not np.isclose(actual.forecast_to_realized,rows.forecast_variance.sum()/rows.realized_variance.sum())
                or len(rows)!=actual.windows):
            raise ValueError('Risk calibration metrics changed')
    mature=analysis/'mature-price-only-risk-calibration-20261210-v1'
    record=json.loads((mature/'manifest.json').read_text())
    for name,sha in record['files_sha256'].items():
        if digest(mature/name)!=sha:
            raise ValueError(f'Changed mature risk output {name}')
    scales=pd.read_csv(mature/'scales.csv')
    for row in scales.itertuples():
        history=pairs.loc[pairs.book.eq(row.book) & pairs.model.eq(row.model)
            & pairs.label_end.lt(row.trade_date)
            & pd.to_datetime(pairs.trade_date).ge(pd.Timestamp(row.trade_date)-pd.Timedelta(days=364))]
        n=len(history)
        factor=1. if n<13 else (26+n*history.realized_variance.sum()/history.forecast_variance.sum())/(26+n)
        if n!=row.mature_windows or not np.isclose(factor,row.variance_scale,rtol=1e-10):
            raise ValueError('Mature risk scaling used an invalid window or ratio')
    from check_rank_alpha_followup import check as check_rank
    check_rank(analysis/'csi1000-newrank-guarded-20261210-v2')
    print('Causal alpha maturity, paired risk diagnostics, old control and all six allocation cells verified')


if __name__=='__main__':
    main()
