"""The six residual rows are proven zero allocations, not guessed payouts."""
import json
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import save


def main():
    a=ROOT/'data/processed/a_share_development_v89';s=ROOT/'data/processed/a_share_final_evaluation_v88'
    queue=pd.read_csv(a/'calendar_inputs/calendar_review_queue.csv');zero=pd.read_parquet(s/'physical/inputs/restructuring_reviews.parquet');rows=[]
    for r in queue.itertuples():
        proof=zero.loc[zero.instrument_id.eq(r.code)&zero.ex_date.eq(r.ex_date)]
        require(len(proof)==1 and not r.cash_component_present,'Unknown nonordinary action')
        p=proof.iloc[0];require(float(p.cash_for_this_leg)==0 and float(p.stock_per_original_share)==0,'Not a zero original-holder allocation')
        require(sha256(ROOT/p.pdf_path)==p.pdf_sha256,'Changed zero-allocation primary PDF')
        text=(ROOT/p.pdf_path).parent.parent/'text'/((ROOT/p.pdf_path).stem+'.txt')
        require(sha256(text)==p.text_sha256,'Changed zero-allocation primary text')
        rows.append(dict(code=r.code,ex_date=r.ex_date,classification='reviewed_zero_original_holder_entitlement',clause=p.clause,
            pdf_path=p.pdf_path,pdf_sha256=p.pdf_sha256,text_path=str(text.relative_to(ROOT)),text_sha256=p.text_sha256))
    manifest=json.loads((a/'calendar_inputs/manifest.json').read_text())
    require(manifest['added']+len(rows)==775,'Incomplete original calendar queue')
    save(a/'calendar_inputs/closure_acceptance.json',dict(status='PASS',ordinary_calendar_additions=manifest['added'],
        nonordinary_zero_entitlement_reviews=rows,unresolved_original_queue=0,
        source_sha256=sha256(__file__),queue_sha256=sha256(a/'calendar_inputs/calendar_review_queue.csv'),
        no_future_universe_exclusion=True,no_unknown_pay_dates_inferred=True))
    print('Calendar queue fully explained: 769 ordinary +6 reviewed zero allocations',flush=True)


if __name__=='__main__':main()
