"""Dated primary notices for mergers in the fixed evaluation period."""
import json
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    evidence=P/'sources/mergers/sources.json';proofs=json.loads(evidence.read_text())
    for r in proofs:
        assert digest(ROOT/r['pdf_path'])==r['pdf_sha256'] and digest(ROOT/r['text_path'])==r['text_sha256']
    events=[dict(event_id='haitong_guotai_20250304',source_id='sh.600837',target_id='sh.601211',record_date='2025-03-03',
        ex_date='2025-03-04',ratio='0.62',credit_date='2025-03-13',listing_date='2025-03-17',terms_notice_date='2025-02-28',
        listing_notice_date='2025-03-14',evidence='issuer1222676062_1222789432_record_cancel_ratio_listing'),
        dict(event_id='heavy_ship_20250905',source_id='sh.601989',target_id='sh.600150',record_date='2025-09-04',ex_date='2025-09-05',
        ratio='0.1339',credit_date='2025-09-11',listing_date='2025-09-16',terms_notice_date='2025-09-04',
        listing_notice_date='2025-09-12',evidence='issuer1224636691_1224653312_record_cancel_ratio_listing')]
    freeze_plan(P/'share_exchanges.json',dict(events=events,sources=proofs,holdout_accessed=True,policy=dict(
        election='automatic exchange; no assumed dissent cash option',fractional_shares='same conservative parent long floor / short awayfromzero',
        credit_dates='certificate-confirmed-by dates; exact intradepository posting day not observed. Locked through explicit listing date.',
        no_affected_target_distribution_between_possible_credit_and_listing=True,rights_or_borrow_contracts_not_broker_verified=True)))
    # Both targets already exist. Resumption issuance allocates shares to the
    # old SOURCE owners, not a second free bonus for all TARGET owners.
    freeze_plan(P/'merger_target_zero_allocations.json',dict(records=[dict(instrument_id='sh.601211',date='2025-03-17'),
        dict(instrument_id='sh.600150',date='2025-09-16')],proofs_sha256=digest(evidence),basis='No additional free shares to original target holders; merger source claim already recorded.',holdout_accessed=True))
    print('Two corporate exchanges pinned; exact ratio and listing dates proved')


if __name__=='__main__':main()
