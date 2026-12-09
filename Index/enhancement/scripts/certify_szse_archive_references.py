"""Certify reported quote fields against the named Shenzhen exchange archive."""
import argparse
import json
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_quote_controls import unchanged_sina_ohlc_proof
from index_build.sources import digest

PAGE = 'https://www.szse.cn/market/trend/archive/index.html'
API = 'https://www.szse.cn/api/report/ShowReport/data'
CATALOG = '1815_stock'
MODE = 'retrospective_official_szse_daily_archive_and_independent_raw_quote'
COLS = {'jyrq': '交易日期', 'zqdm': '证券代码', 'qss': '前收', 'ks': '开盘',
        'zg': '最高', 'zd': '最低', 'ss': '今收', 'sdf': '涨跌幅<br>（%）'}
OHLC = {'open': 'ks', 'high': 'zg', 'low': 'zd', 'close': 'ss'}


def archive_row(payload, code, day):
    if not ('2006-01-01' <= day < '2025-01-01' and len(code) == 6 and code.isdigit()):
        raise ValueError('Expected historical date and exact security code')
    if len(payload) != 1 or payload[0].get('error'):
        raise ValueError('Archive query error')
    data = payload[0]['data']
    meta = payload[0]['metadata']
    if (meta['catalogid'] != CATALOG or meta['tabkey'] != 'tab1'
            or any(meta['cols'].get(key) != value for key, value in COLS.items())):
        raise ValueError('Archive report or named columns changed')
    if meta['recordcount'] != len(data) or len(data) > 1:
        raise ValueError('Ambiguous or incomplete one-day response')
    if not data:
        return None
    row = data[0]
    if row['zqdm'] != code or row['jyrq'] != day:
        raise ValueError('Wrong security or trading day')
    return row


def check_target(row, native):
    if row is None:
        raise ValueError('Missing official target price')
    if any(Decimal(row[field]) != Decimal(str(native[name])) for name, field in
           {**OHLC, 'pre_close': 'qss'}.items()):
        raise ValueError('Official OHLC or reference disagrees')
    pct = Decimal(row['sdf'])
    quantum = Decimal('0.01')
    computed = (100 * (Decimal(row['ss']) / Decimal(row['qss']) - 1)).quantize(quantum, ROUND_HALF_UP)
    if computed != pct or Decimal(str(native['pct_chg'])).quantize(quantum, ROUND_HALF_UP) != pct:
        raise ValueError('Official percentage disagrees at published precision')


def capture(url, path):
    with build_opener(ProxyHandler({})).open(Request(url, headers={'User-Agent': 'Mozilla/5.0',
                                                                  'Referer': PAGE}), timeout=25) as response:
        if response.status != 200 or response.url != url:
            raise ValueError('Unexpected exchange response')
        path.write_bytes(response.read())
    return dict(url=url, file=path.name, sha256=digest(path), http_status=200,
                captured_utc=datetime.now(timezone.utc).isoformat())


def run(candidate, canonical, quotes, issuer_sources, output):
    if output.exists():
        raise ValueError('Use a new immutable packet')
    validate_files(canonical)
    sha = digest(candidate / 'history.parquet')
    if sha != json.loads((canonical / 'summary.json').read_text())['candidate_history_sha256']:
        raise ValueError('Canonical inventory belongs to another history')
    inventory = canonical / 'remaining_unproved_connections.csv'
    targets = pd.read_csv(inventory).query('instrument_id.str.startswith("sz.")', engine='python')
    if targets.empty or targets.duplicated(['instrument_id', 'trade_date']).any():
        raise ValueError('Missing or duplicate inventory')
    raw = output / 'original'
    raw.mkdir(parents=True)
    page = capture(PAGE, raw / 'archive.html')
    if 'data-s-catalog-id="1815_stock"' not in (raw / 'archive.html').read_text():
        raise ValueError('Source page does not identify archive catalog')
    receipts, repairs, evidence, conflicts = [page], [], [], []
    validate_files(issuer_sources)
    for target in targets.itertuples():
        code, day = target.instrument_id, target.trade_date
        if not '2006-01-01' <= day < '2025-01-01':
            raise ValueError('Historical dates required')
        columns = ['security_id', 'trade_date', *OHLC, 'pre_close', 'pct_chg', 'reported_pre_close',
                   'reported_pct_chg', 'qfq_status', 'observed_trade', 'volume', 'amount']
        h = pd.read_parquet(candidate / 'history.parquet', columns=columns,
                            filters=[('instrument_id', '=', code), ('trade_date', '<=', pd.Timestamp(day)),
                                     ('trade_date', '>=', pd.Timestamp(day) - pd.Timedelta(days=365)),
                                     ('observed_trade', '=', True)]).sort_values('trade_date')
        if len(h) < 2 or h.trade_date.duplicated().any():
            raise ValueError('Missing or ambiguous actual quotes')
        previous, native = h.iloc[-2], h.iloc[-1]
        prev_day = previous.trade_date.strftime('%Y-%m-%d')
        if (native.trade_date != pd.Timestamp(day) or native.qfq_status != 'unconfirmed_action_break'
                or native.pre_close != native.reported_pre_close or native.pct_chg != native.reported_pct_chg):
            raise ValueError('Unresolved unchanged target required')
        proof = unchanged_sina_ohlc_proof(quotes, code, prev_day, day, previous, native)
        days = [prev_day, day]
        if (code, day) == ('sz.000616', '2007-11-14'):
            days.insert(0, '2007-11-08')  # Last day before the issuer's scheduled suspension.
        observations = {}
        predecessor_status = 'ARCHIVE_ROW_ABSENT'
        for date in days:
            params = dict(SHOWTYPE='JSON', CATALOGID=CATALOG, TABKEY='tab1',
                          txtDMorJC=code[3:], txtBeginDate=date, txtEndDate=date)
            url = API + '?' + urlencode(params)
            path = raw / f'{code}_{date}.json'
            receipt = capture(url, path)
            receipts.append(receipt)
            row = archive_row(json.loads(path.read_bytes()), code[3:], date)
            observations[date] = dict(row_present=row is not None, sha256=receipt['sha256'])
            if date == prev_day and row is not None:
                agrees = all(Decimal(row[field]) == Decimal(str(previous[name])) for name, field in OHLC.items())
                predecessor_status = 'AGREES' if agrees else 'CONFLICT_PRESERVED'
                observations[date]['archive_reported_fields'] = row
                observations[date]['native_ohlc'] = {field: float(previous[field]) for field in OHLC}
                if not agrees:
                    if (code, date, day) != ('sz.000616', '2007-11-09', '2007-11-14'):
                        raise ValueError('Unexpected predecessor mismatch requiring source review')
                    documents = pd.read_csv(issuer_sources / 'document_receipts.csv')
                    match = documents.loc[documents.article_code.eq('CNI35207628')]
                    if len(match) != 1 or match.iloc[0].status != 'CAPTURED':
                        raise ValueError('Missing issuer notice of delayed suspension')
                    doc = match.iloc[0]
                    original = issuer_sources / doc.document_path
                    txt = issuer_sources / 'text/CNI35207628.txt'
                    if digest(txt) != doc.text_sha256 or digest(original) != doc.document_sha256:
                        raise ValueError('Issuer source has changed')
                    compact = ''.join(txt.read_text().split())
                    if not all(x in compact for x in ('股票代码：000616', '股票于2007年11月9日停牌时间滞后')):
                        raise ValueError('Missing source identity or statement of delayed suspension')
                    conflicts.append(dict(instrument_id=code, trade_date=date, target_date=day,
                        official_archive_sha256=receipt['sha256'], issuer_original_sha256=doc.document_sha256,
                        official_open=row['ks'], official_high=row['zg'], official_low=row['zd'],
                        official_close=row['ss'], official_volume_10000_shares=row['cjgs'],
                        official_amount_10000_yuan=row['cjje'], native_open=previous.open, native_high=previous.high,
                        native_low=previous.low, native_close=previous.close, native_volume=previous.volume,
                        native_amount=previous.amount, status='UNRESOLVED_PREDECESSOR_BAR_CONFLICT',
                        previous_actual_bar_preserved=True, blocks_global_history_seal=True))
                    observations[date]['issuer_notice'] = dict(url=doc.document_url, sha256=doc.document_sha256,
                        text_sha256=doc.text_sha256, actual_volume_or_trade_cancellation_proved=False)
            if date == day:
                check_target(row, native)
        repairs.append(dict(security_id=native.security_id, instrument_id=code, trade_date=day,
            previous_actual_date=prev_day, previous_close=previous.close,
            old_pre_close=native.pre_close, new_pre_close=native.pre_close, old_pct_chg=native.pct_chg,
            new_pct_chg=native.pct_chg, kind='primary_document', proof_mode=MODE, notice_date=None,
            reference_basis='verified_reference_return_proxy', official_report_catalog_id=CATALOG,
            official_archive_url=url, official_archive_sha256=receipt['sha256'], official_source_page_sha256=page['sha256'],
            official_pre_close=float(row['qss']), official_close=float(row['ss']), official_pct_chg=float(row['sdf']),
            prior_source_conflict=predecessor_status == 'CONFLICT_PRESERVED',
            previous_quote_certified_by_official_archive=False, official_predecessor_comparison=predecessor_status, previous_actual_bar_preserved=True,
            target_ohlc_matches_official_and_independent=True, official_archive_missing_previous_row_not_zero_volume=True,
            quote_sha256=proof['quote_sha256'], physical_entitlement_certified=False,
            contemporaneous_download_receipt_proved=False, formal_trading_admission=False,
            original_quoted_value_unchanged=True, holder_share_ratio_must_not_be_inferred_from_reference=True,
            validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information'))
        evidence.append(dict(instrument_id=code, trade_date=day, archive_observations=observations,
                             quote_schema=proof['quote_schema'], previous_actual_bar_preserved=True))
    pd.DataFrame(repairs).to_parquet(output / 'additional_reference_repairs.parquet', index=False)
    pd.DataFrame([dict(instrument_id=r['instrument_id'], trade_date=r['trade_date'],
                       status='RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED')
                  for r in repairs]).to_csv(output / 'connection_decisions.csv', index=False)
    write(output / 'reference_proxy_evidence.json', evidence)
    write(output / 'document_receipts.json', receipts)
    write(output / 'unresolved_predecessor_bar_conflicts.json', conflicts)
    write(output / 'summary.json', dict(scope='retrospective_official_quote_reference_only',
        certified=len(repairs), connections=len(targets), candidate_history_sha256=sha, inventory_sha256=digest(inventory),
        source_manifests={str(p): digest(p / 'manifest.json') for p in (canonical, quotes, issuer_sources)},
        original_prices_changed=False, physical_entitlements_certified=False, formal_trading_admission=False,
        historical_publication_or_order_receipt_proved=False, quote_provider='sina', new_fits=0, new_backtests=0,
        official_report_catalog_id=CATALOG, unresolved_predecessor_bar_conflicts=len(conflicts), strategy_test_state='SEALED'))
    source = output / 'source_code'
    source.mkdir()
    for f in [Path(__file__), Path(__import__('index_build.history_quote_controls', fromlist=['x']).__file__)]:
        (source / f.name).write_bytes(f.read_bytes())
    write(output / 'manifest.json', dict(files={str(p.relative_to(output)): digest(p)
                                               for p in output.rglob('*') if p.is_file()}))
    validate_files(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('candidate', 'canonical', 'quotes', 'issuer_sources', 'output'):
        parser.add_argument('--' + arg.replace('_', '-'), required=True, type=Path)
    run(**vars(parser.parse_args()))
