"""A fully resolved gap ledger must stay readable and bind to its original cohort."""
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from audit_gap_benchmark_membership import run


def test_full_resolution_preserves_csv_schema(tmp_path):
    gaps = tmp_path/'gaps.csv'
    pd.DataFrame(columns=['instrument_id', 'trade_date']).to_csv(gaps, index=False)
    weights = tmp_path/'basket.parquet'
    pd.DataFrame(dict(index_code='000852', weight_as_of='2014-10-31',
                      instrument_id=[f'stock-{i}' for i in range(1000)],
                      normalized_benchmark_weight=0.001)).to_parquet(weights)
    output = tmp_path/'audit'
    run(gaps, weights, output)
    ledger = pd.read_csv(output/'membership_checks.csv')
    assert ledger.empty and 'status' in ledger.columns
    report = json.loads((output/'summary.json').read_text())
    assert report['gap_count'] == report['bracketed'] == report['before_first_snapshot'] == 0
    assert report['daily_membership_certified'] is False
