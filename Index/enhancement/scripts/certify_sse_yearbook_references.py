"""Certify unchanged quote references using retrospective SSE tables and raw quotes.

The yearbook is later evidence of a quoted price, never contemporaneous trading
information or a shareholder distribution ratio.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import decode_json, write
from index_build.history_quality import resolve_uniform_sohu_schema
from index_build.sources import digest
from index_build.history_quote_controls import unchanged_bounded_quote_proof


def run(candidate, inventory, yearbook, quotes, output, pending_audit=None, quote_provider="sohu"):
    if output.exists():
        raise ValueError('Use a fresh retrospective yearbook certificate packet')
    for root in [inventory.parent, yearbook, quotes]:
        validate_files(root)
    history_sha = digest(candidate / 'history.parquet')
    if json.loads((inventory.parent / 'summary.json').read_text())['candidate_history_sha256'] != history_sha:
        raise ValueError('Inventory belongs to another candidate')
    summary = json.loads((yearbook / 'summary.json').read_text())
    if summary['inventory_sha256'] != digest(inventory):
        raise ValueError('Yearbook audit belongs to another inventory')
    for root, sha in summary['source_manifests'].items():
        if digest(Path(root) / 'manifest.json') != sha:
            raise ValueError('Yearbook source binding changed')
        validate_files(Path(root))
    decisions = pd.read_csv(yearbook / 'connection_decisions.csv')
    good = decisions.loc[decisions.status.eq('OFFICIAL_YEARBOOK_REFERENCE_MATCHES_NATIVE')]
    rows = pd.read_csv(yearbook / 'matched_primary_rows.csv', dtype={'printed_ex_price': str})
    targets = rows.merge(good[['instrument_id', 'trade_date']], validate='one_to_one')
    already_certified = 0
    if pending_audit is not None:
        validate_files(pending_audit)
        pending = pd.read_csv(pending_audit / 'unresolved_reference_rows.csv')
        pending_keys = pd.MultiIndex.from_frame(pending[['instrument_id', 'trade_date']])
        keep = pd.MultiIndex.from_frame(targets[['instrument_id', 'trade_date']]).isin(pending_keys)
        already_certified = int((~keep).sum())
        targets = targets.loc[keep]
    if targets.empty or not targets.trade_date.lt('2025-01-01').all():
        raise ValueError('Pre-2025 official source cohort required')
    needed = sorted(set(targets.trade_date) | set(targets.previous_actual_date))
    h = pd.read_parquet(candidate / 'history.parquet', columns=[
        'security_id', 'instrument_id', 'trade_date', 'open', 'high', 'low', 'close',
        'pre_close', 'pct_chg', 'reported_pre_close', 'reported_pct_chg', 'observed_trade', 'qfq_status'],
        filters=[('instrument_id', 'in', targets.instrument_id.tolist()),
                 ('trade_date', 'in', [pd.Timestamp(d) for d in needed])])
    h.trade_date = h.trade_date.dt.strftime('%Y-%m-%d')
    h = h.set_index(['instrument_id', 'trade_date'])
    output.mkdir(parents=True)
    repairs, evidence, reviews = [], [], []
    for r in targets.itertuples(index=False):
        try:
            native = h.loc[(r.instrument_id, r.trade_date)]
            previous = h.loc[(r.instrument_id, r.previous_actual_date)]
            if native.qfq_status != 'unconfirmed_action_break' or not native.observed_trade or not previous.observed_trade:
                raise ValueError('Wrong target or predecessor state')
            if native.pre_close != native.reported_pre_close or native.pct_chg != native.reported_pct_chg:
                raise ValueError('Raw quotations already changed')
            if previous.close != r.previous_actual_close:
                raise ValueError('Previous actual close differs from source inventory')
            if abs(float(r.printed_ex_price) - native.pre_close) > 1e-8:
                raise ValueError('Official reference differs from native quotation')
            proof=unchanged_bounded_quote_proof(quotes,r.instrument_id,r.previous_actual_date,r.trade_date,previous,native,quote_provider)
            quote_sha,schema=proof['quote_sha256'],proof['quote_schema']
            repairs.append(dict(security_id=native.security_id, instrument_id=r.instrument_id,
                trade_date=r.trade_date, previous_close=previous.close,
                old_pre_close=native.pre_close, new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg, new_pct_chg=native.pct_chg,
                kind='primary_document', proof_mode='retrospective_official_yearbook_and_independent_raw_quote',
                notice_date=None, source_publication_year=summary.get('source_publication_year', 2007),
                reference_basis='verified_reference_return_proxy',
                source_pdf_sha256=r.source_pdf_sha256, source_text_sha256=r.source_text_sha256,
                official_source_url=r.source_url, yearbook_audit_manifest_sha256=digest(yearbook / 'manifest.json'),
                quote_sha256=quote_sha, physical_entitlement_certified=False,
                contemporaneous_download_receipt_proved=False, formal_trading_admission=False,
                original_quoted_value_unchanged=True, holder_share_ratio_must_not_be_inferred_from_reference=True,
                validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information'))
            evidence.append(dict(instrument_id=r.instrument_id, trade_date=r.trade_date,
                pdf_page=r.pdf_page, source_line=r.source_line,
                intervening_complete_ordinary_events=r.intervening_complete_ordinary_events,
                quote_sha256=quote_sha, quote_schema=schema,
                actual_cash_or_share_terms_inferred=False))
            status, reason = 'RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED', None
        except (ValueError, KeyError, TypeError, OSError) as exc:
            status, reason = 'OFFICIAL_REFERENCE_REQUIRES_REVIEW', str(exc)
        reviews.append(dict(instrument_id=r.instrument_id, trade_date=r.trade_date, status=status, review_reason=reason))
    pd.DataFrame(repairs).to_parquet(output / 'additional_reference_repairs.parquet', index=False)
    pd.DataFrame(reviews).to_csv(output / 'connection_decisions.csv', index=False)
    write(output / 'reference_proxy_evidence.json', evidence)
    write(output / 'summary.json', dict(scope='retrospective_official_quote_reference_only',
        connections=len(targets), certified=len(repairs), statuses=pd.DataFrame(reviews).status.value_counts().to_dict(),
        candidate_history_sha256=history_sha, original_prices_changed=False,
        physical_entitlements_certified=False, formal_trading_admission=False,
        historical_publication_or_order_receipt_proved=False, new_fits=0, new_backtests=0,
        strategy_test_state='SEALED', source_code_sha256=digest(Path(__file__)),
        inventory_sha256=digest(inventory), source_manifests={str(p): digest(p / 'manifest.json') for p in [yearbook, quotes]}))
    metadata=json.loads((output/'summary.json').read_text())
    metadata.update(already_certified_connections_excluded=already_certified,
        pending_audit_manifest_sha256=digest(pending_audit/'manifest.json') if pending_audit else None,quote_provider=quote_provider)
    write(output/'summary.json',metadata)
    (output / 'source_code').mkdir()
    for path in [Path(__file__), Path(__import__('index_build.history_quality', fromlist=['x']).__file__), Path(__import__('index_build.history_quote_controls', fromlist=['x']).__file__)]:
        (output / 'source_code' / path.name).write_bytes(path.read_bytes())
    write(output / 'manifest.json', dict(files={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Retrospective SSE quotation certificates', len(repairs), '/', len(targets), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['candidate', 'inventory', 'yearbook', 'quotes', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--pending-audit',type=Path)
    p.add_argument('--quote-provider',choices=['sohu','eastmoney','sina'],default='sohu')
    a = p.parse_args()
    run(a.candidate, a.inventory, a.yearbook, a.quotes, a.output,a.pending_audit,a.quote_provider)
