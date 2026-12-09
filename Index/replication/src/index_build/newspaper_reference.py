"""Reconcile a reported daily percentage to a unique admissible cent price."""
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
import re
from urllib.parse import urlsplit

MODE = 'retrospective_sse_supplied_newspaper_quote_table_and_independent_raw_quote'
BULLETIN_MODE = 'retrospective_sse_bulletin_reprint_percentage_and_independent_raw_quote'
ST_MARKET_MODE = 'retrospective_exchange_sourced_stcn_st_market_table_and_independent_raw_quote'
PRINT_MODES = (MODE, BULLETIN_MODE, ST_MARKET_MODE)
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
    host, prefix = ('epaper.stcn.com', '/paper/zqsb/') if row['proof_mode']==ST_MARKET_MODE else ('epaper.cs.com.cn','/zgzqb/')
    if url.scheme != 'https' or url.netloc != host or not url.path.startswith(prefix):
        raise ValueError('Missing original newspaper source')
    if not all(re.fullmatch('[a-f0-9]{64}',str(row[k])) for k in ('source_pdf_sha256','source_text_sha256','quote_sha256')):
        raise ValueError('Missing newspaper original or independent quote digest')
    if row['proof_mode'] == BULLETIN_MODE:
        bulletin = urlsplit(row['source_bulletin_original_url'])
        if (row['source_bulletin_explicit_change_not_deviation'] is not True
                or row['source_table_exchange_attribution_verified'] is not False
                or bulletin.scheme != 'https' or bulletin.netloc != 'epaper.cs.com.cn'
                or not re.fullmatch('[a-f0-9]{64}', str(row['source_bulletin_sha256']))):
            raise ValueError('Missing explicit exchange bulletin daily percentage and separate closing quote')
    elif row['proof_mode'] not in (MODE, ST_MARKET_MODE) or row['source_table_exchange_attribution_verified'] is not True:
        raise ValueError('Missing exchange attribution for this exact table')
    if row['proof_mode'] == ST_MARKET_MODE:
        if (row['source_table_trade_date'] != row['trade_date'] or row['second_paper_quote_verified'] is not True
                or row['newspaper_compiled_from_exchange_daily_data'] is not True
                or row['second_paper_st_section_exchange_attribution_verified'] is not False
                or urlsplit(row['second_paper_pdf_url']).netloc != 'epaper.cs.com.cn'
                or not all(re.fullmatch('[a-f0-9]{64}',str(row[k])) for k in ['second_paper_pdf_sha256','second_paper_text_sha256'])):
            raise ValueError('Missing independent ST quotation or incorrect exchange attribution')
    if (row['target_raw_quote_unchanged'] is not True
            or row['unique_reference_cent_count'] != 1
            or not unique_cent_matches(row['printed_close'],row['printed_pct'],row['derived_reference_tick'])):
        raise ValueError('Reported daily change does not identify exactly one reference cent')
    if (any(row[k] is not False for k in ['physical_entitlement_certified','contemporaneous_download_receipt_proved',
            'formal_trading_admission']) or row['validation_availability'] != 'retrospective_source_verifies_existing_quote_not_order_time_information'):
        raise ValueError('Newspaper quote cannot prove holder entitlement or order receipt')
