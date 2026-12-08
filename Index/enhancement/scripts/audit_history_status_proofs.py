"""Adjudicate exact missing sessions and retrospective BSE risk-warning metadata."""

import argparse
import json
from pathlib import Path
import re
from shutil import copy2
from urllib.request import Request, build_opener, ProxyHandler

import pandas as pd

from index_build.history_status import explicit_stock_dates
from index_build.sources import digest
from index_paths import ENHANCEMENT, WORKSPACE
from collect_full_history_evidence import write
from audit_full_history import validate_files


def audit(source, rows, output):
    if output.exists():
        raise ValueError('Use a new immutable status audit')
    validate_files(source)
    validate_files(rows)
    output.mkdir(parents=True)
    notices = pd.read_csv(source / 'notices.csv', dtype={'code': str, 'query_code': str})
    scan_path = ENHANCEMENT / 'config/history-scan-review-20261208.json'
    scan = json.loads(scan_path.read_text())
    copy2(scan_path, output / 'scan_review.json')
    texts = {}
    for row in notices.itertuples(index=False):
        pdf = source / 'pdf' / f'{row.article_code}.pdf'
        text = source / 'text' / f'{row.article_code}.txt'
        if digest(pdf) != row.pdf_sha256 or digest(text) != row.text_sha256:
            raise ValueError('Issuer evidence changed')
        content = text.read_text()
        if row.article_code == scan['article_code']:
            if digest(pdf) != scan['pdf_sha256'] or content.strip():
                raise ValueError('Visual transcription source mismatch')
            content = scan['transcription']
        compact = re.sub(r'\s+', '', content)
        if not re.search(r'证券代码[:：]?' + row.code, compact):
            raise ValueError(f'Issuer identity not present in PDF: {row.article_code}')
        texts[row.article_code] = content
    c = pd.read_parquet(WORKSPACE / 'A-Share/data/a_share_full/calendar.parquet')
    days = pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'), 'cal_date'])).sort_values()
    gaps = pd.read_csv(rows / 'internal_session_gaps.csv')
    intervals, ledger = [], []
    for gap in gaps.itertuples(index=False):
        missing = days[int(gap.prior_session) + 1:int(gap.session_id)]
        first = str(missing[0].date())
        group = notices.loc[notices.instrument_id.eq(gap.instrument_id) & notices.resume.eq(gap.trade_date)]
        starts = group.loc[[first in explicit_stock_dates(texts[r.article_code], '停牌') and r.notice_date <= first for r in group.itertuples(index=False)]]
        resumes = group.loc[[gap.trade_date in explicit_stock_dates(texts[r.article_code], '复牌') and r.notice_date < gap.trade_date for r in group.itertuples(index=False)]]
        if starts.empty or resumes.empty or len(missing) != int(gap.missing_sessions):
            raise ValueError(f'Unproved missing session interval: {gap.instrument_id} {gap.trade_date}')
        start, resume = starts.iloc[-1], resumes.iloc[0]
        proof = dict(security_id=gap.security_id, instrument_id=gap.instrument_id, historical_code=start.code,
            first_missing=first, resume=gap.trade_date, missing_sessions=len(missing),
            halt_article=start.article_code, halt_notice_date=start.notice_date, halt_pdf_url=start.pdf_url,
            halt_pdf_sha256=start.pdf_sha256, resume_article=resume.article_code,
            resume_notice_date=resume.notice_date, resume_pdf_url=resume.pdf_url, resume_pdf_sha256=resume.pdf_sha256,
            basis='issuer_original_pdf', evidence_verified=True,
            reconstruction_is_not_historical_receipt=True,
            scan_visually_reviewed=resume.article_code == scan['article_code'])
        intervals.append(proof)
        for day in missing:
            ledger.append(dict(security_id=gap.security_id, instrument_id=gap.instrument_id,
                trade_date=str(day.date()), evidence_id=f'{start.article_code}:{resume.article_code}',
                evidence_verified=True, observed_quote=False, execution_allowed=False))
    pd.DataFrame(intervals).to_csv(output / 'verified_halt_intervals.csv', index=False)
    pd.DataFrame(ledger).to_csv(output / 'verified_halt_days.csv', index=False)
    # A first-market-event assertion is stronger than an empty keyword search, but
    # is still retrospective reconstruction rather than a historical vendor receipt.
    url = 'https://www.stcn.com/article/detail/1767484.html'
    body = build_opener(ProxyHandler({})).open(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=25).read()
    text = body.decode('utf-8')
    if not all(x in text for x in ['北交所历史上首批风险警示股', '广道数字', '云创数据', '2025年5月6日']):
        raise ValueError('No explicit market-wide first-warning assertion')
    (output / 'first_warning_report.html').write_bytes(body)
    warnings = []
    for code, article in [('839680', 'AN202504291664660035'), ('835305', 'AN202504291664656236')]:
        notice = notices.loc[notices.article_code.eq(article)].iloc[0]
        compact = re.sub(r'\s+', '', texts[article])
        if notice.code != code or not re.search(r'(?:起始日|股票自|股票将于)[:：]?2025年5月6日', compact):
            raise ValueError('First warning date not proved by issuer')
        warnings.append(dict(historical_code=code, effective_date='2025-05-06', article_code=article,
            pdf_url=notice.pdf_url, pdf_sha256=notice.pdf_sha256, notice_date=notice.notice_date))
    scope = dict(classification='retrospectively_reconstructed_normal', start='2021-11-15', end_exclusive='2025-01-01',
        exchange='bj', first_warning_effective='2025-05-06', original_status_preserved=True,
        first_market_event_report_url=url, first_market_event_report_sha256=digest(output / 'first_warning_report.html'),
        first_market_event_report_published='2025-05-06',
        evidence_grade='first_hand_financial_press_market_wide_assertion_plus_two_original_issuer_notices',
        original_point_in_time_receipt_proved=False, formal_trading_admission=False, warning_notices=warnings)
    write(output / 'normal_status_scope.json', scope)
    write(output / 'summary.json', dict(verified_halt_intervals=len(intervals), verified_missing_sessions=len(ledger),
        unexplained_missing_sessions=int(gaps.missing_sessions.sum()) - len(ledger),
        observed_quotes_created=0, final_strategy_test_access_authorized=False,
        status_classification=scope['classification'], formal_trading_admission=False,
        new_fits=0, new_backtests=0, reserved_market_panels_decoded=0,
        issuer_evidence_manifest_sha256=digest(source / 'manifest.json'),
        implementation_sha256=digest(Path(__file__))))
    write(output / 'manifest.json', dict(files={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Verified halt days:', len(ledger), '; retrospective BSE normal-status scope documented', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['source', 'rows', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    audit(a.source, a.rows, a.output)
