"""Archive issuer halt/resumption and first BSE warning notices; no market API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from urllib.request import Request, build_opener, ProxyHandler

import pandas as pd

from index_build.sources import digest
from index_paths import WORKSPACE
from collect_full_history_evidence import capture, write


# Exchange crosswalk, independently rechecked against codes in issuer PDFs.
# https://www.bse.cn/code_mapping/200025792.html
CODES = {
    '920039': '831039', '920090': '430090', '920171': '832171',
    '920174': '835174', '920198': '430198', '920239': '836239',
    '920263': '836263', '920415': '834415', '920526': '831526',
    '920753': '871753', '920856': '831856', '920964': '830964',
}


def collect(audit, output):
    if output.exists():
        raise ValueError('Use a new immutable evidence directory')
    output.mkdir(parents=True)
    for name in ['queries', 'pdf', 'text']:
        (output / name).mkdir()
    gaps = pd.read_csv(audit / 'internal_session_gaps.csv')
    c = pd.read_parquet(WORKSPACE / 'A-Share/data/a_share_full/calendar.parquet')
    days = pd.DatetimeIndex(pd.to_datetime(c.loc[c.is_open.astype(str).eq('1'), 'cal_date'])).sort_values()
    jobs = []
    for row in gaps.itertuples(index=False):
        first = str(days[int(row.prior_session) + 1].date())
        code = CODES[row.instrument_id[3:]]
        start = str((pd.Timestamp(first) - pd.Timedelta(days=40)).date())
        jobs.append(dict(code=code, query_code=row.instrument_id[3:], instrument_id=row.instrument_id, first_missing=first,
                         resume=row.trade_date, begin=start, end=row.trade_date, kind='halt'))
    for code, query_code in [('839680', '920680'), ('835305', '920305')]:
        jobs.append(dict(code=code, query_code=query_code, instrument_id='', first_missing='', resume='',
                         begin='2025-04-25', end='2025-05-06', kind='risk_warning_metadata'))
    write(output / 'plan.json', dict(scope='issuer_event_metadata_only', jobs=jobs,
          crosswalk_url='https://www.bse.cn/code_mapping/200025792.html',
          no_strategy_fits=True, no_strategy_tests=True, no_quote_api=True))

    def one(job):
        params = dict(sr=-1, page_size=100, page_index=1, ann_type='A', client_source='web',
                      stock_list=job['query_code'], begin_time=job['begin'], end_time=job['end'])
        stem = f"{job['code']}_{job['end']}"
        try:
            obj, info = capture(output / 'queries' / f'{stem}.json',
                                'https://np-anotice-stock.eastmoney.com/api/security/ann', params)
            if obj.get('success') not in [True, 1]:
                raise ValueError('Unsuccessful announcement query')
            data = obj.get('data', {})
            if data.get('total_hits', 0) > 100:
                raise ValueError('Query requires pagination')
            records = []
            for notice in data.get('list', []):
                title = notice['title']
                selected = any(x in title for x in (['停牌', '复牌'] if job['kind'] == 'halt' else ['风险警示']))
                if not selected:
                    continue
                date = notice['notice_date'][:10]
                if not job['begin'] <= date <= job['end']:
                    raise ValueError('Announcement outside requested dates')
                codes = [str(v['stock_code']) for v in notice.get('codes', [])]
                if not set([job['code'], job['query_code']]).intersection(codes):
                    raise ValueError('Issuer code mismatch in announcement metadata')
                article = notice['art_code']
                url = f'https://pdf.dfcfw.com/pdf/H2_{article}_1.pdf'
                pdf = output / 'pdf' / f'{article}.pdf'
                if not pdf.exists():
                    body = build_opener(ProxyHandler({})).open(
                        Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=25).read()
                    if not body.startswith(b'%PDF'):
                        raise ValueError('Not an issuer PDF')
                    pdf.write_bytes(body)
                text = output / 'text' / f'{article}.txt'
                subprocess.run(['pdftotext', '-layout', str(pdf), str(text)], check=True, capture_output=True)
                records.append(dict(**job, notice_date=date, title=title, article_code=article,
                                    pdf_url=url, pdf_sha256=digest(pdf), text_sha256=digest(text),
                                    query_sha256=info['sha256'], admitted=False))
            return records, dict(**job, status='COLLECTED_NOT_ADJUDICATED', selected=len(records))
        except Exception as exc:
            return [], dict(**job, status='FAILED', error=type(exc).__name__ + ': ' + str(exc)[:180])

    notices, receipts = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for records, receipt in pool.map(one, jobs):
            notices.extend(records)
            receipts.append(receipt)
            print(receipt['code'], receipt['end'], receipt['status'], receipt.get('selected', 0), flush=True)
    pd.DataFrame(notices).to_csv(output / 'notices.csv', index=False)
    pd.DataFrame(receipts).to_csv(output / 'receipts.csv', index=False)
    write(output / 'manifest.json', dict(scope='issuer_metadata_only_no_admission',
          retrieved_at=datetime.now(timezone.utc).isoformat(), source_code_sha256=digest(Path(__file__)),
          new_fits=0, new_backtests=0, reserved_market_panels_decoded=0,
          files={str(p.relative_to(output)): digest(p) for p in output.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    collect(a.audit, a.output)
