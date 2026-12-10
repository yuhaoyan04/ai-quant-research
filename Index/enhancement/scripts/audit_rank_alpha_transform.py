"""Privately verify the score transform; publish only anonymous per-date aggregates."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from index_build.sources import digest


def run(original,derived,study):
    a=pd.read_parquet(original/'scores.parquet');b=pd.read_parquet(derived/'scores.parquet')
    protocol=json.loads((study/'protocol.json').read_text());warm=set(protocol['signal_transform']['warmup_dates'])
    pd.testing.assert_frame_equal(a.drop(columns='expected_alpha'),b.drop(columns='expected_alpha'),check_exact=True)
    target=np.where(a.trade_date.astype(str).isin(warm),0.,.0025*a.causal_blend.to_numpy())
    if not np.array_equal(target,b.expected_alpha.to_numpy()):raise AssertionError('Transform identity failed')
    rows=[]
    for day,ix in a.groupby('trade_date').groups.items():
        x=a.loc[ix,'causal_blend'].to_numpy();y=b.loc[ix,'expected_alpha'].to_numpy()
        rows.append(dict(trade_date=str(day),warmup=str(day) in warm,rows=len(x),score_min=x.min(),score_max=x.max(),
            score_sum=x.sum(),score_sq_sum=np.square(x).sum(),alpha_min=y.min(),alpha_max=y.max(),alpha_sum=y.sum(),
            alpha_sq_sum=np.square(y).sum(),max_vector_identity_error=float(np.max(np.abs(y-target[ix])))))
    pd.DataFrame(rows).to_csv(study/'transform_audit.csv',index=False)
    report=dict(scope='Local private vector verification; public anonymous aggregates only',rows=len(a),dates=len(rows),
        all_other_columns_exact=True,max_vector_identity_error=0.,original_payload_sha256=digest(original/'scores.parquet'),
        derived_payload_sha256=digest(derived/'scores.parquet'),source_sha256=digest(Path(__file__)),
        aggregate_sha256=digest(study/'transform_audit.csv'))
    (study/'transform_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('original',type=Path);p.add_argument('derived',type=Path);p.add_argument('study',type=Path)
    a=p.parse_args();run(a.original,a.derived,a.study)
