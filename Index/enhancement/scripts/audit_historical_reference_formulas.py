"""Read all dated pre-2025 issuer pricing formulas, without selecting by fit."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import sys

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_pricing_clauses import published_reference_clauses
from index_build.history_cash_notices import distribution_calendar_evidence
from index_build.bounded_json import bounded_historical_rows
from index_build.sources import digest
from index_paths import WORKSPACE
from audit_distribution_reference_clauses import implementation_title


def run(fieldbook, cninfo, external, texts, output, inventory=None):
    if output.exists():
        raise ValueError('Use a fresh historical formula audit')
    for root in [fieldbook, cninfo, external, texts]:
        validate_files(root)
    targets = pd.read_csv(fieldbook / 'connection_decisions.csv', float_precision='round_trip')
    bounded_historical_rows('{"rows":[]}', ['rows'], targets.trade_date.min(), targets.trade_date.max())
    if inventory is None:
        targets = targets.loc[targets.status.eq('CROSS_CHECKED_ACTUAL_TERMS_QUOTED_REFERENCE_DIFFERS')]
    else:
        validate_files(inventory.parent)
        targets=pd.read_csv(inventory,float_precision='round_trip')
        if targets.duplicated(['instrument_id','trade_date']).any() or not targets.previous_actual_date.lt(targets.trade_date).all():
            raise ValueError('A unique current unknown-reference inventory is required')
        bounded_historical_rows('{"rows":[]}', ['rows'], targets.previous_actual_date.min(), targets.trade_date.max())
    sys.path.insert(0, str(WORKSPACE / 'A-Share/src'))
    from quant_research.differential_actions import ex_dates
    output.mkdir(parents=True)
    clauses, reviews, decisions = [], [], []
    archives = [(root, pd.read_csv(root / 'notices.csv'),
                 pd.read_csv(root / 'document_receipts.csv').set_index('article_code')) for root in [cninfo, external]]
    cache = {}
    for target in targets.itertuples(index=False):
        eligible = []
        for root, notices, receipts in archives:
            selected = notices.loc[notices.instrument_id.eq(target.instrument_id) & notices.notice_date.le(target.trade_date)]
            for n in selected.drop_duplicates('article_code').itertuples(index=False):
                if not implementation_title(n.title) or n.article_code not in receipts.index:
                    continue
                receipt = receipts.loc[n.article_code]
                if receipt.status != 'CAPTURED':
                    continue
                key = (str(root), n.article_code)
                if key not in cache:
                    pdf = root / 'pdf' / f'{n.article_code}.pdf'
                    path = texts / f'{n.article_code}.txt' if root == external else root / 'text' / f'{n.article_code}.txt'
                    if digest(pdf) != receipt.pdf_sha256:
                        raise ValueError('Issuer PDF changed')
                    cache[key] = (path.read_text(), str(path), digest(path), digest(pdf), receipt.pdf_url)
                body, path, text_sha, pdf_sha, url = cache[key]
                identity = bool(re.search(r'(?<!\d)' + target.instrument_id[3:] + r'(?!\d)', body.split('\f', 1)[0]))
                calendar = distribution_calendar_evidence(body)
                dates = ({calendar['fields']['ex_date']} if calendar['fields']['ex_date'] else set()) if calendar['source_date_candidates']['ex_date'] else ex_dates(body)
                dated = target.trade_date in dates
                parsed = published_reference_clauses(body) if identity and dated else []
                reviews.append(dict(instrument_id=target.instrument_id, trade_date=target.trade_date,
                    article_code=n.article_code, issuer_identity_verified=identity, current_ex_date_verified=dated,
                    complete_formulas=len(parsed), source_pdf_sha256=pdf_sha, source_text_sha256=text_sha,
                    native_price_used_to_select_formulas=False))
                for formula in parsed:
                    entry = dict(instrument_id=target.instrument_id, trade_date=target.trade_date,
                        article_code=n.article_code, notice_date=n.notice_date, title=n.title,
                        source_pdf_sha256=pdf_sha, source_text_sha256=text_sha, text_path=path, source_url=url,
                        source_reference_tick=str(((Decimal(str(target.previous_actual_close)) - Decimal(formula['cash_exact_decimal'])) /
                            (1 + Decimal(formula['bonus_exact_decimal']))).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)), **formula)
                    clauses.append(entry)
                    eligible.append(entry)
        # Source equations constrain one another before the native comparison.
        ticks = sorted({r['source_reference_tick'] for r in eligible})
        status = 'NO_UNAMBIGUOUS_COMPLETE_DATED_PRICING_FORMULA'
        if len(ticks) == 1:
            status = 'ALL_SOURCE_FORMULAS_EXPLAIN_NATIVE_REFERENCE_TICK' if Decimal(ticks[0]) == Decimal(str(target.quoted_pre_close)) else 'SOURCE_FORMULA_DIFFERS_FROM_NATIVE_REFERENCE'
        elif len(ticks) > 1:
            status = 'SOURCE_FORMULAS_CONFLICT_REQUIRE_VERSION_REVIEW'
        decisions.append(dict(instrument_id=target.instrument_id, trade_date=target.trade_date,
            status=status, source_reference_ticks=';'.join(ticks), complete_formulas=len(eligible),
            original_prices_changed=False, actual_holder_parameters_inferred=False))
    pd.DataFrame(clauses).to_csv(output / 'all_source_pricing_formulas.csv', index=False)
    pd.DataFrame(reviews).to_csv(output / 'source_scope_reviews.csv', index=False)
    d = pd.DataFrame(decisions)
    d.to_csv(output / 'connection_decisions.csv', index=False)
    source_files = [Path(__file__), Path(__import__('index_build.history_pricing_clauses', fromlist=['x']).__file__),
                    Path(__import__('index_build.history_cash_notices', fromlist=['x']).__file__)]
    (output / 'source_code').mkdir()
    for path in source_files:
        (output / 'source_code' / path.name).write_bytes(path.read_bytes())
    write(output / 'summary.json', dict(scope='pre2025_all_dated_pricing_formulas_reference_only', connections=len(d),
        statuses=d.status.value_counts().to_dict(), new_fits=0, new_backtests=0, strategy_test_state='SEALED',
        source_manifests={str(p): digest(p / 'manifest.json') for p in [fieldbook, cninfo, external, texts]},
        source_code_hashes={p.name:digest(p) for p in source_files}, source_equations_selected_without_native_price=True,
        current_unknown_inventory_sha256=digest(inventory) if inventory else None))
    write(output / 'manifest.json', dict(files={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Historical issuer pricing formulas', d.status.value_counts().to_dict(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['fieldbook', 'cninfo', 'external', 'texts', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--inventory',type=Path)
    args = p.parse_args()
    run(args.fieldbook, args.cninfo, args.external, args.texts, args.output,args.inventory)
