"""Verify an explicit SSE daily-bulletin percentage reprinted by China Securities Journal."""
import argparse
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import urljoin

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from certify_sse_supplied_newspaper_quotes import compact, unique_cent, MarketLinks, CENT, NUMBER
from index_build.history_quote_controls import unchanged_sina_ohlc_proof
from index_build.sources import digest


class BulletinText(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.in_body = self.in_paragraph = self.in_title = False
        self.lines = []
        self.title = ''
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == 'founder-content':
            self.in_body = True
        if tag == 'title':
            self.in_title = True
        if tag == 'p' and self.in_body:
            self.in_paragraph = True
            self.lines.append('')

    def handle_endtag(self, tag):
        if tag == 'title':
            self.in_title = False
        if tag == 'founder-content':
            self.in_body = False
        if tag == 'p':
            self.in_paragraph = False

    def handle_data(self, text):
        if self.in_title:
            self.title += text
        if self.in_body and self.in_paragraph:
            self.lines[-1] += text


def actual_bulletin_rate(html, code, day):
    doc = BulletinText(html)
    d = date.fromisoformat(day)
    if compact(re.sub(r"<br\s*/?>", "", doc.title, flags=re.IGNORECASE)) != f'上交所公开交易信息({d.year}年{d.month}月{d.day}日)':
        raise ValueError('Bulletin is not a reprint of the named SSE daily report')
    lines = [compact(line) for line in doc.lines if compact(line)]
    matched = [i for i, line in enumerate(lines) if re.fullmatch(r'[A-Za-z*\u4e00-\u9fff]+\(' + code + r'\)', line)]
    if len(matched) != 1:
        raise ValueError('Ambiguous or missing security block')
    i = matched[0]
    rate = re.fullmatch(r'涨跌幅:([+-]?\d+\.\d{2})%成交金额:\d+\.\d{2}万元', lines[i+1])
    if not rate or not lines[i+2].startswith('买入席位名称'):
        raise ValueError('Missing explicitly labeled change from the same security block')
    return lines[i].split('(')[0], rate[1], lines[i:i+2]


def run(candidate, canonical, quotes, market, bulletins, bulletin_print, output):
    if output.exists():
        raise ValueError('Use a fresh packet')
    for root in [canonical, market, bulletins]:
        validate_files(root)
    code, day = '600800', '2009-03-04'
    instrument = 'sh.' + code
    inventory = canonical / 'remaining_unproved_connections.csv'
    targets = pd.read_csv(inventory)
    history_sha = digest(candidate / 'history.parquet')
    if (json.loads((canonical / 'summary.json').read_text())['candidate_history_sha256'] != history_sha
            or len(targets.loc[targets.instrument_id.eq(instrument) & targets.trade_date.eq(day)]) != 1):
        raise ValueError('Unresolved identity or history mismatch')
    issue = date.fromisoformat(day) + timedelta(days=1)
    receipt = json.loads((bulletin_print / 'receipt.json').read_text())
    source = next(r for r in json.loads((bulletins / 'findings.json').read_text()) if r['instrument_id'] == instrument)
    html = bulletins / 'original' / f'{code}_{day}.html'
    index = bulletins / 'original' / f'{code}_{day}_index.html'
    matched = [u for title, u in source['identified_links'] if u == receipt['page_url']]
    base = 'https://epaper.cs.com.cn/zgzqb/'
    if (len(matched) != 1 or not matched[0].startswith(base + f'html/{issue:%Y-%m/%d}/') or
            not any(urljoin(source['index_url'], href) == matched[0] for href, _ in MarketLinks(index.read_bytes()).links)):
        raise ValueError('Wrong issue date or reprint page')
    if (digest(bulletin_print / 'bulletin.pdf') != receipt['sha256'] or not any(
            urljoin(matched[0], href) == receipt['url'] for href, _ in MarketLinks(html.read_bytes()).links)):
        raise ValueError('Bulletin facsimile missing')
    page_text = html.read_bytes().decode('utf-8')
    name, pct, lines = actual_bulletin_rate(page_text, code, day)
    originals = [r for r in json.loads((market / 'rows.json').read_text())
                 if r.get('rows') and r['code'] == code and r['day'] == day]
    if len(originals) != 1:
        raise ValueError('No unique separately printed closing quotation')
    rec = originals[0]
    stem = f'{code}_{day}_' + rec['page']
    pdf, layout = market / 'original' / (stem + '.pdf'), market / 'text' / (stem + '.txt')
    page = market / 'original' / (stem + '.html')
    if (not rec['pdf_url'].startswith(base + f'images/{issue:%Y-%m/%d}/') or rec['pdf_url'] == receipt['url']
            or digest(pdf) != rec['pdf_sha256'] or digest(layout) != rec['text_sha256']
            or subprocess.check_output(['pdftotext', '-layout', pdf, '-']) != layout.read_bytes()
            or not any(urljoin(rec['page_url'], href) == rec['pdf_url'] for href, _ in MarketLinks(page.read_bytes()).links)):
        raise ValueError('Separate newspaper market PDF is not source-bound')
    raw = compact(subprocess.check_output(['pdftotext', '-raw', pdf, '-']).decode())
    group = re.search('沪市ST股行情(.*?)沪市B股行情', raw, re.DOTALL)
    if not group or not re.search(r'代码简称收盘涨跌幅\(%\)最高最低', group[1]):
        raise ValueError('Missing named ST quotation columns')
    pattern = r'(?<!\d)' + code + r'\s+' + re.escape(name) + r'\s+' + r'\s+'.join([NUMBER] * 4)
    matches = re.findall(pattern, unicodedata.normalize('NFKC', layout.read_text()))
    if len(matches) != 1:
        raise ValueError('Missing unique independent close')
    close, printed_pct, high, low = map(compact, matches[0])
    if (group[1].count(code + name + close + printed_pct + high + low) != 1
            or Decimal(printed_pct) != Decimal(pct)):
        raise ValueError('Published sources disagree')
    tick = unique_cent(close, pct)
    columns = ['security_id', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'pct_chg',
               'reported_pre_close', 'reported_pct_chg', 'qfq_status', 'observed_trade']
    h = pd.read_parquet(candidate / 'history.parquet', columns=columns, filters=[
        ('trade_date', '<=', pd.Timestamp(day)), ('trade_date', '>=', pd.Timestamp(day) - pd.Timedelta(days=2000)),
        ('instrument_id', '=', instrument), ('observed_trade', '=', True)]).sort_values('trade_date')
    if len(h) < 2 or h.trade_date.duplicated().any():
        raise ValueError('Ambiguous or missing actual prices')
    previous, native = h.iloc[-2], h.iloc[-1]
    if (native.trade_date != pd.Timestamp(day) or native.qfq_status != 'unconfirmed_action_break'
            or native.reported_pre_close != native.pre_close or native.reported_pct_chg != native.pct_chg
            or [Decimal(str(native[k])) for k in ('close','high','low','pre_close')] != [Decimal(close),Decimal(high),Decimal(low),tick]
            or Decimal(str(native.pct_chg)).quantize(CENT, ROUND_HALF_UP) != Decimal(pct)):
        raise ValueError('Target prices disagree with independently bound publications')
    prev_day = previous.trade_date.strftime('%Y-%m-%d')
    proof = unchanged_sina_ohlc_proof(quotes, instrument, prev_day, day, previous, native)
    row = dict(instrument_id=instrument, security_id=native.security_id, trade_date=day, previous_actual_date=prev_day,
        previous_close=previous.close, old_pre_close=native.pre_close, new_pre_close=native.pre_close,
        old_pct_chg=native.pct_chg, new_pct_chg=native.pct_chg, kind='primary_document', notice_date=None,
        proof_mode='retrospective_sse_bulletin_reprint_percentage_and_independent_raw_quote',
        reference_basis='verified_reference_return_proxy', source_issue_date=str(issue), official_source_url=rec['pdf_url'],
        source_pdf_sha256=digest(pdf), source_text_sha256=digest(layout), source_bulletin_original_url=matched[0],
        source_bulletin_sha256=digest(html), source_bulletin_facsimile_sha256=receipt['sha256'],
        source_bulletin_facsimile_url=receipt['url'], source_bulletin_explicit_change_not_deviation=True,
        source_table_exchange_attribution_verified=False, separate_printed_close_verified=True, printed_close=close,
        printed_pct=pct, printed_high=high, printed_low=low, unique_reference_cent_count=1, derived_reference_tick=float(tick),
        quote_sha256=proof['quote_sha256'], target_raw_quote_unchanged=True, physical_entitlement_certified=False,
        contemporaneous_download_receipt_proved=False, formal_trading_admission=False, original_quoted_value_unchanged=True,
        holder_share_ratio_must_not_be_inferred_from_reference=True,
        validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information')
    output.mkdir(parents=True)
    pd.DataFrame([row]).to_parquet(output / 'additional_reference_repairs.parquet', index=False)
    pd.DataFrame([dict(instrument_id=instrument,trade_date=day,status='RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED')]).to_csv(output/'connection_decisions.csv',index=False)
    write(output/'reference_proxy_evidence.json',[dict(instrument_id=instrument,trade_date=day,source_security_lines=lines,
        independently_printed_close=close,printed_bulletin_change=pct,quote_schema=proof['quote_schema'])])
    write(output/'summary.json',dict(scope='retrospective_official_quote_reference_only',connections=1,certified=1,
        candidate_history_sha256=history_sha,inventory_sha256=digest(inventory),original_prices_changed=False,
        physical_entitlements_certified=False,formal_trading_admission=False,historical_publication_or_order_receipt_proved=False,
        source_manifests={str(p):digest(p/'manifest.json') for p in [canonical,market,bulletins,quotes]},
        quote_provider='sina',new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    (output/'source_code').mkdir()
    for f in (Path(__file__),Path(__file__).with_name('certify_sse_supplied_newspaper_quotes.py'),
              Path(__import__('index_build.history_quote_controls',fromlist=['x']).__file__)):
        (output/'source_code'/f.name).write_bytes(f.read_bytes())
    write(output/'manifest.json',dict(files={str(f.relative_to(output)):digest(f) for f in output.rglob('*') if f.is_file()}))
    validate_files(output)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','canonical','quotes','market','bulletins','bulletin-print','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    run(**vars(parser.parse_args()))
