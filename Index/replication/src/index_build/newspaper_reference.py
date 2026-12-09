"""Reconcile a reported daily percentage to a unique admissible cent price."""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from urllib.parse import urlsplit

MODE = 'retrospective_sse_supplied_newspaper_quote_table_and_independent_raw_quote'
CENT = Decimal('.01')


def unique_cent_matches(close, pct, tick):
    """Monotonicity means the two adjacent valid grid prices suffice."""
    close, pct, tick = (Decimal(str(n)) for n in (close, pct, tick))
    if not all(n.is_finite() and n == n.quantize(CENT) for n in (close,pct,tick)):
        return False
    if min(close, tick) <= 0:
        return False

    def displays(price):
        return ((close/price-1)*100).quantize(CENT, rounding=ROUND_HALF_UP) == pct

    return displays(tick) and not displays(tick+CENT) and (tick==CENT or not displays(tick-CENT))


def validate_printed_reference(row):
    day, issue = (date.fromisoformat(row[k]) for k in ('trade_date','source_issue_date'))
    if not day < issue < date(2025,1,1) or not re.fullmatch(r'sh\.\d{6}',row['instrument_id']):
        raise ValueError('Invalid source issue date or security')
    url = urlsplit(row['official_source_url'])
    if url.scheme != 'https' or url.netloc != 'epaper.cs.com.cn' or not url.path.startswith('/zgzqb/'):
        raise ValueError('Missing original newspaper source')
    if not all(re.fullmatch('[a-f0-9]{64}',str(row[k])) for k in ('source_pdf_sha256','source_text_sha256','quote_sha256')):
        raise ValueError('Missing newspaper original or independent quote digest')
    if (row['source_table_exchange_attribution_verified'] is not True or row['target_raw_quote_unchanged'] is not True
            or row['unique_reference_cent_count'] != 1
            or not unique_cent_matches(row['printed_close'],row['printed_pct'],row['derived_reference_tick'])):
        raise ValueError('Reported daily change does not identify exactly one reference cent')
    if (any(row[k] is not False for k in ['physical_entitlement_certified','contemporaneous_download_receipt_proved',
            'formal_trading_admission']) or row['validation_availability'] != 'retrospective_source_verifies_existing_quote_not_order_time_information'):
        raise ValueError('Newspaper quote cannot prove holder entitlement or order receipt')
