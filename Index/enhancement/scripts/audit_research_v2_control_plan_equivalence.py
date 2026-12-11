"""Inventory exact-versus-derived control-plan differences; no performance metrics.

Original failed audit sources and economic outputs are never modified. Every
shared core column in all ten complete control partitions is inspected.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_research_v2_portfolios import ROOT,OLD,NAME,CONTROLS,CONTROL_PLAN_COLS,digest,read,put

OUT=ROOT/'analysis/csi1000-research-v2-control-plan-equivalence-20261211-v1'
NEW_PIN='aaf3c2a5520a61b1c56087720008c7b60608aa55e1a4b662acce76c819797a0a'
OLD_PIN='d270a748f0b0f078e086b2581fb4b0b3a2032c26b6054251e063c6cc0dcfb53a'


def prepare():
    OUT.mkdir(exist_ok=False,parents=True)
    put(OUT/'protocol.json',dict(source_sha256=digest(Path(__file__)),new_manifest_sha256=NEW_PIN,
        old_manifest_sha256=OLD_PIN,scope='Two controls, ten full2020–2024 core-plan partitions, no strategy return/IR computed.',
        original_tolerances_changed=False))


def run():
    protocol=read(OUT/'protocol.json');assert protocol['source_sha256']==digest(Path(__file__))
    summaries={}
    for package,pin in [(NAME,NEW_PIN),(OLD,OLD_PIN)]:
        pub=ROOT/'analysis'/package;assert digest(pub/'manifest.json')==pin
        mf=read(pub/'manifest.json');assert digest(pub/'summary.json')==mf['files_sha256']['summary.json']
        summaries[package]=read(pub/'summary.json')['private_parts_sha256']
    rows=[]
    for arm in CONTROLS:
        for year in range(2020,2025):
            part=f'plans/{arm}/{year}/data.parquet';frames=[]
            for package in [NAME,OLD]:
                p=ROOT/'data'/package/part;assert digest(p)==summaries[package][part]
                frames.append(pd.read_parquet(p,columns=CONTROL_PLAN_COLS).sort_values(['trade_date','security_id']).reset_index(drop=True))
            x,y=frames;pd.testing.assert_frame_equal(x[['trade_date','security_id']],y[['trade_date','security_id']],check_exact=True)
            for col in CONTROL_PLAN_COLS:
                a,b=x[col],y[col]
                numeric=pd.api.types.is_numeric_dtype(a) and not pd.api.types.is_bool_dtype(a)
                same=(a.eq(b)|(a.isna()&b.isna())).to_numpy()
                diff=np.abs(a.to_numpy(float)-b.to_numpy(float)) if numeric else np.zeros(len(a))
                rows.append(dict(strategy=arm,year=year,field=col,rows=len(a),different_rows=int((~same).sum()),
                    maximum_abs_difference=float(np.nanmax(diff,initial=0.)),numeric=bool(numeric),
                    within_predeclared_equation_tolerance=bool(np.allclose(a,b,rtol=0,atol=1e-12,equal_nan=True)) if numeric else bool(same.all())))
    result=pd.DataFrame(rows);result.to_csv(OUT/'columns.csv',index=False,mode='x')
    summary=dict(no_performance_metrics_computed=True,parts=10,
        differing_fields=sorted(result.loc[result.different_rows.gt(0),'field'].unique()),
        field_maxima={str(key):float(g.maximum_abs_difference.max()) for key,g in result.groupby('field') if g.different_rows.sum()},
        all_within_predeclared_equation_tolerance=bool(result.within_predeclared_equation_tolerance.all()),
        exact_target_weights=bool(result.loc[result.field.eq('target_weight'),'different_rows'].sum()==0),
        rows_by_control=result.groupby('strategy').rows.sum().div(len(CONTROL_PLAN_COLS)).astype(int).to_dict())
    put(OUT/'summary.json',summary)
    put(OUT/'manifest.json',dict(source_sha256=digest(Path(__file__)),source_manifests={NAME:NEW_PIN,OLD:OLD_PIN},
        files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--run',action='store_true');args=parser.parse_args()
    (prepare if args.prepare else run)()
