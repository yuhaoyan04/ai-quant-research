"""Verify retrospective quote references from explicitly SSE-supplied newspaper tables."""
import argparse
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import urljoin

import pandas as pd
from html.parser import HTMLParser

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_quote_controls import unchanged_sina_ohlc_proof
from index_build.sources import digest

MODE = 'retrospective_sse_supplied_newspaper_quote_table_and_independent_raw_quote'
NOTE = '注:本表交易数据由上海证券交易所提供'
CENT = Decimal('.01')
NUMBER = r'([+-]?\s*\d+\.\s*\d{2})(?!\d)'


def compact(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def priced_row(layout, raw, code):
    source = compact(raw)
    section = re.search(r'沪市A股(?:行情)?(.*?)沪市ST股', source, re.DOTALL)
    if not section or NOTE not in section[1]:
        raise ValueError('No Shanghai A-share table with exchange attribution')
    body = section[1].split(NOTE, 1)[0]
    if not re.match(r'代码简称收盘(?:\(元\))?涨跌幅\(%\)最高(?:\(元\))?最低', body):
        raise ValueError('No typed close, percentage, high, low column order')
    row_re = r'(?<!\d)' + code + r'\s+([^\d\n]+?)\s+' + r'\s+'.join([NUMBER] * 4)
    rows = re.findall(row_re, unicodedata.normalize('NFKC', layout))
    selected = []
    for name, *prices in rows:
        fields = [compact(value) for value in prices]
        if body.count(code + compact(name) + ''.join(fields)) == 1:
            selected.append((compact(name), fields))
    if len(selected) != 1:
        raise ValueError('No unique complete printed row inside the attributed table')
    return selected[0]


def unique_cent(printed_close, printed_pct):
    if not (re.fullmatch(r'\d+\.\d{2}', printed_close) and re.fullmatch(r'[+-]?\d+\.\d{2}', printed_pct)):
        raise ValueError('Two printed fractional digits required')
    close, pct = Decimal(printed_close), Decimal(printed_pct)
    if close <= 0 or pct <= Decimal('-99.99'):
        raise ValueError('Reference cannot be bounded')
    lower = close / (1 + (pct + Decimal('.005')) / 100)
    upper = close / (1 + (pct - Decimal('.005')) / 100)
    first = max(1, int(100 * lower) - 1)
    last = int(100 * upper) + 1
    if last - first > 10000:
        raise ValueError('Percentage permits multiple reference ticks')
    ticks = [i * CENT for i in range(first, last + 1)
             if (100 * (close / (i * CENT) - 1)).quantize(CENT, ROUND_HALF_UP) == pct]
    if len(ticks) != 1:
        raise ValueError('Percentage does not identify exactly one reference tick')
    return ticks[0]


class MarketLinks(HTMLParser):
    def __init__(self, data):
        super().__init__()
        self.links = []
        self.href = None
        self.label = ''
        for encoding in ('utf-8', 'gb18030'):
            try:
                html = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError('Unknown newspaper HTML encoding')
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.href = dict(attrs).get('href')
            self.label = ''

    def handle_data(self, data):
        if self.href:
            self.label += data.strip()

    def handle_endtag(self, tag):
        if tag == 'a' and self.href:
            self.links.append((self.href, self.label))
            self.href = None


def printed_evidence(record, archive, issue_indexes, output):
    stem = '_'.join((record['code'], record['day'], record['page']))
    day = date.fromisoformat(record['day'])
    issue = day + timedelta(days=1)
    folder = issue.strftime('%Y-%m/%d')
    base = f'https://epaper.cs.com.cn/zgzqb/html/{folder}/'
    index_url = base + 'nbs.D110000zgzqb_A01.htm'
    page_url = base + 'nbs.D110000zgzqb_' + record['page'] + '.htm'
    pdf_url = record['pdf_url']
    if not (record['index_url'] == index_url and record['page_url'] == page_url and
            pdf_url.startswith(f'https://epaper.cs.com.cn/zgzqb/images/{folder}/{record["page"]}/')):
        raise ValueError('Issue or market page URL does not agree with archive identity')
    index = issue_indexes / 'original' / (f'{record["code"]}_{day}_index.html')
    page = archive / 'original' / (stem + '.html')
    pdf = archive / 'original' / (stem + '.pdf')
    layout = archive / 'text' / (stem + '.txt')
    if any(digest(path) != record[key] for path, key in
           [(index, 'index_sha256'), (pdf, 'pdf_sha256'), (layout, 'text_sha256')]):
        raise ValueError('Physical newspaper originals changed')
    links = MarketLinks(index.read_bytes()).links
    if not any(urljoin(index_url, href) == page_url and label == record['label'] for href, label in links):
        raise ValueError('Issue does not link the identified market page')
    if not any(urljoin(page_url, href) == pdf_url for href, _ in MarketLinks(page.read_bytes()).links):
        raise ValueError('Newspaper page does not link source PDF')
    converted = subprocess.check_output(['pdftotext', '-layout', pdf, '-'])
    if converted != layout.read_bytes():
        raise ValueError('Archived text does not reproduce from original')
    raw_bytes = subprocess.check_output(['pdftotext', '-raw', pdf, '-'])
    raw = output / 'source_text' / (stem + '.txt')
    raw.write_bytes(raw_bytes)
    name, fields = priced_row(converted.decode(), raw_bytes.decode(), record['code'])
    close, pct, high, low = fields
    tick = unique_cent(close, pct)
    return dict(source_issue_date=issue.isoformat(), official_source_url=pdf_url, source_market_page_url=page_url,
                source_pdf_sha256=digest(pdf), source_text_sha256=digest(layout), source_reading_order_sha256=digest(raw),
                source_table_exchange_attribution_verified=True, source_section='沪市A股', source_printed_name=name,
                printed_close=close, printed_pct=pct, printed_high=high, printed_low=low,
                unique_reference_cent_count=1, derived_reference_tick=float(tick))


def run(candidate, canonical, archive, issue_indexes, quotes, output):
    if output.exists():
        raise ValueError('Use a fresh immutable certificate packet')
    for root in [canonical, archive, issue_indexes]:
        validate_files(root)
    history = candidate / 'history.parquet'
    history_sha = digest(history)
    if json.loads((canonical / 'summary.json').read_text())['candidate_history_sha256'] != history_sha:
        raise ValueError('Canonical report belongs to another candidate')
    inventory = canonical / 'remaining_unproved_connections.csv'
    targets = pd.read_csv(inventory)
    if not targets.trade_date.lt('2025-01-01').all() or targets.duplicated(['instrument_id', 'trade_date']).any():
        raise ValueError('Unique retrospective inventory required')
    source_rows = json.loads((archive / 'rows.json').read_text())
    (output / 'source_text').mkdir(parents=True)
    repairs, reviews, ledger = [], [], []
    for r in targets.itertuples(index=False):
        key = dict(instrument_id=r.instrument_id, trade_date=r.trade_date)
        try:
            found = [v for v in source_rows if v.get('rows') and v['code'] == r.instrument_id[3:] and v['day'] == r.trade_date]
            if not r.instrument_id.startswith('sh.') or len(found) != 1:
                raise ValueError('No unique source page with target row')
            source = printed_evidence(found[0], archive, issue_indexes, output)
            cols = ['security_id', 'trade_date', 'open', 'high', 'low', 'close', 'pre_close', 'pct_chg',
                    'reported_pre_close', 'reported_pct_chg', 'qfq_status', 'observed_trade']
            d = pd.Timestamp(r.trade_date)
            h = pd.read_parquet(history, columns=cols, filters=[('instrument_id', '=', r.instrument_id),
                ('trade_date', '>=', d - pd.Timedelta(days=2000)), ('trade_date', '<=', d),
                ('observed_trade', '=', True)]).sort_values('trade_date')
            if len(h) < 2 or h.trade_date.duplicated().any():
                raise ValueError('Ambiguous or missing predecessor')
            previous, native = h.iloc[-2], h.iloc[-1]
            if (native.trade_date != d or native.qfq_status != 'unconfirmed_action_break' or
                    native.pre_close != native.reported_pre_close or native.pct_chg != native.reported_pct_chg):
                raise ValueError('Target is not an unchanged unresolved quote')
            for name in ('close', 'high', 'low'):
                if Decimal(str(native[name])) != Decimal(source['printed_' + name]):
                    raise ValueError('Native target disagrees with dated printed quote')
            if (source['derived_reference_tick'] != native.pre_close or
                    Decimal(str(native.pct_chg)).quantize(CENT, ROUND_HALF_UP) != Decimal(source['printed_pct'])):
                raise ValueError('Unique reference or reported percentage disagrees')
            prev_day = previous.trade_date.strftime('%Y-%m-%d')
            proof = unchanged_sina_ohlc_proof(quotes, r.instrument_id, prev_day, r.trade_date, previous, native)
            repairs.append(dict(**key, **source, security_id=native.security_id, previous_actual_date=prev_day,
                previous_close=previous.close, old_pre_close=native.pre_close, new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg, new_pct_chg=native.pct_chg, kind='primary_document', proof_mode=MODE,
                notice_date=None, reference_basis='verified_reference_return_proxy', quote_sha256=proof['quote_sha256'],
                physical_entitlement_certified=False, contemporaneous_download_receipt_proved=False,
                formal_trading_admission=False, target_raw_quote_unchanged=True, original_quoted_value_unchanged=True,
                holder_share_ratio_must_not_be_inferred_from_reference=True,
                validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information'))
            ledger.append(dict(**key, **source, quote_schema=proof['quote_schema']))
            reviews.append(dict(**key, status='RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED', reason=None))
        except ValueError as exc:
            reviews.append(dict(**key, status='SOURCE_REQUIRES_REVIEW', reason=str(exc)))
    pd.DataFrame(repairs).to_parquet(output / 'additional_reference_repairs.parquet', index=False)
    pd.DataFrame(reviews).to_csv(output / 'connection_decisions.csv', index=False)
    write(output / 'reference_proxy_evidence.json', ledger)
    write(output / 'summary.json', dict(scope='retrospective_official_quote_reference_only', connections=len(targets),
        certified=len(repairs), candidate_history_sha256=history_sha, inventory_sha256=digest(inventory),
        source_manifests={str(p): digest(p / 'manifest.json') for p in [archive, issue_indexes, quotes, canonical]},
        original_prices_changed=False, physical_entitlements_certified=False, formal_trading_admission=False,
        historical_publication_or_order_receipt_proved=False, quote_provider='sina', new_backtests=0, new_fits=0,
        strategy_test_state='SEALED'))
    (output / 'source_code').mkdir()
    for f in (Path(__file__), Path(__import__('index_build.history_quote_controls', fromlist=['x']).__file__)):
        (output / 'source_code' / f.name).write_bytes(f.read_bytes())
    write(output / 'manifest.json', dict(files={str(f.relative_to(output)): digest(f) for f in output.rglob('*') if f.is_file()}))
    validate_files(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate', 'canonical', 'archive', 'issue-indexes', 'quotes', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    run(**vars(parser.parse_args()))
