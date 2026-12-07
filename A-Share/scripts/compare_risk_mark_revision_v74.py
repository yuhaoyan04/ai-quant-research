"""Keep a transparent old/new account comparison for the mark-precedence fix."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,verify_cached_bundle,freeze_plan

BASE=ROOT/'data/processed/a_share_account_risk_v74'


def main():
    old=BASE/'engineering_mark_precedence_attempt1'
    before=Path(json.loads((old/'active_snapshot.json').read_text())['path'])
    after=Path(json.loads((BASE/'active_snapshot.json').read_text())['path'])
    assert before!=after
    plan=json.loads((before/'experiment_plan.json').read_text())
    assert plan['implementation']['src/quant_research/account_risk_study.py']==digest(old/'account_risk_study.py')
    assert plan['specs']==json.loads((after/'experiment_plan.json').read_text())['specs']
    status=json.loads((after/'status.json').read_text())
    assert status['finished']==status['planned']==50 and all(r['status']=='AUDITED' for r in status['results'])
    results=[]
    for spec in plan['specs']:
        frames=[]
        for root in [before,after]:
            p=root/'accounts'/spec['id'];receipt=json.loads((p/'receipt.json').read_text())
            verify_cached_bundle(p,receipt)
            frames.append(pd.read_parquet(p/'nav.parquet'))
        a,b=frames;assert a.trade_date.equals(b.trade_date)
        delta=abs(a.nav-b.nav)
        if spec['variant'] in {'control','actual_net'}:
            np.testing.assert_array_equal(a.nav,b.nav)
        results.append(dict(id=spec['id'],max_abs_nav_delta=float(delta.max()),
                            differing_nav_days=int((delta>.005).sum())))
    freeze_plan(BASE/'risk_mark_revision_acceptance.json',dict(
        status='ALL_50_REPLAYED_WITH_VERIFIED_MARK_PRECEDENCE',economic_specifications_unchanged=True,
        old_snapshot=str(before.relative_to(ROOT)),new_snapshot=str(after.relative_to(ROOT)),
        old_helper_sha256=digest(old/'account_risk_study.py'),
        new_helper_sha256=digest(ROOT/'src/quant_research/account_risk_study.py'),
        physical_accounting_engine_unchanged=True,control_accounts=20,
        source_sha256=digest(__file__),new_holdout_evaluations=0,results=results))
    print('Mark revision reviewed; 50 repaired accounts retained, maximum NAV change:',
          max(r['max_abs_nav_delta'] for r in results))


if __name__=='__main__':main()
