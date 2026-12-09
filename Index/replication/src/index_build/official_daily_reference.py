"""Validate a dated SZSE archive receipt without inferring a shareholder allocation."""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from urllib.parse import parse_qs, urlsplit

MODE = 'retrospective_official_szse_daily_archive_and_independent_raw_quote'


def validate_archive_row(row):
    day = date.fromisoformat(row['trade_date'])
    previous = date.fromisoformat(row['previous_actual_date'])
    instrument = row['instrument_id']
    url = urlsplit(row['official_archive_url'])
    query = parse_qs(url.query)
    if (not previous < day < date(2025, 1, 1) or not re.fullmatch(r'sz\.\d{6}', instrument)
            or url.scheme != 'https' or url.netloc != 'www.szse.cn'
            or url.path != '/api/report/ShowReport/data'):
        raise ValueError('Invalid historical SZSE archive identity or dates')
    params = dict(CATALOGID='1815_stock', txtDMorJC=instrument[3:], TABKEY='tab1',
                  txtBeginDate=day.isoformat(), txtEndDate=day.isoformat())
    if row['official_report_catalog_id'] != params['CATALOGID'] or any(query.get(k) != [v] for k, v in params.items()):
        raise ValueError('Official archive query must bind the security, session and stock report')
    for key in ['official_archive_sha256', 'official_source_page_sha256', 'quote_sha256']:
        if not re.fullmatch('[a-f0-9]{64}', str(row[key])):
            raise ValueError('Invalid official archive or independent quote digest')
    for key in ['target_ohlc_matches_official_and_independent', 'previous_actual_bar_preserved',
                'original_quoted_value_unchanged', 'holder_share_ratio_must_not_be_inferred_from_reference']:
        if row[key] is not True:
            raise ValueError('Unverified target quote or incorrect entitlement scope')
    for key in ['previous_quote_certified_by_official_archive', 'physical_entitlement_certified',
                'formal_trading_admission', 'contemporaneous_download_receipt_proved']:
        if row[key] is not False:
            raise ValueError('Daily archive verifies only the target reference')
    state = row['official_predecessor_comparison']
    if state not in {'CONFLICT_PRESERVED', 'AGREES'} or row['prior_source_conflict'] is not (state == 'CONFLICT_PRESERVED'):
        raise ValueError('Predecessor source comparison missing or inconsistent')
    if row['validation_availability'] != 'retrospective_source_verifies_existing_quote_not_order_time_information':
        raise ValueError('Missing retrospective availability label')


def validate_archive_prices(row):
    price, close, pct, native_pct = (Decimal(str(row[k])) for k in
        ['official_pre_close', 'official_close', 'official_pct_chg', 'old_pct_chg'])
    display = lambda value: value.quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
    if (not all(v.is_finite() for v in (price, close, pct, native_pct)) or min(price, close) <= 0
            or price != Decimal(str(row['old_pre_close'])) or price != Decimal(str(row['new_pre_close']))
            or native_pct != Decimal(str(row['new_pct_chg'])) or display(native_pct) != pct
            or display((close / price - 1) * 100) != pct):
        raise ValueError('Official displayed percentage or target reference does not reconcile')
