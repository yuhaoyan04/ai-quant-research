"""Extract actual listing from a later issuer disclosure and reconcile the original rights result."""
import argparse
from datetime import date
from pathlib import Path
import json
import re
import subprocess
import unicodedata

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.bounded_json import authorized_quality_historical_rows
from index_build.sources import digest

URL = 'https://disc.static.szse.cn/download/disc/disk03/finalpage/2026-10-27/f3ba4b41-7194-4e09-822d-fa0c0ec9a0a2.PDF'
SHA = 'ae1ecfbee66777140b7bf8b8441380add27dc7ca446fc0daa7ff7d8a92b7ae81'


def actual_listing(paragraph, result, plan, published):
    normalized = ''.join(unicodedata.normalize('NFKC', paragraph).split()).replace(',', '')
    matches = re.findall(r'本次配股新增的股份数量为(\d+)股均为无限售条件流通股相关股份已于(\d{4})年(\d+)月(\d+)日上市流通', normalized)
    if len(matches) != 1:
        raise ValueError('Expected one explicit completed listing of unrestricted rights shares')
    issued, year, month, day = matches[0]
    listed = date(int(year), int(month), int(day)).isoformat()
    if (result['actual_subscribed_shares'] != [issued] or plan['expected_listing_dates'] != [listed]
            or not result['trade_date'] < listed <= published):
        raise ValueError('Rights result, listing plan and subsequent issuer confirmation disagree')
    return listed, int(issued)


def run(source, packet, authorization, output):
    if output.exists():
        raise ValueError('Use a new audit directory')
    auth = json.loads(authorization.read_text())
    published = URL.split('/')[-2]
    authorized_quality_historical_rows('{"rows":[]}', ['rows'], published, published, auth)
    validate_files(packet)
    if digest(source) != SHA:
        raise ValueError('Source differs from the exchange-hosted issuer original')
    pages = lambda n: subprocess.check_output(['pdftotext', '-layout', '-f', str(n), '-l', str(n), str(source), '-']).decode()
    header = ''.join(unicodedata.normalize('NFKC', pages(1)).split())
    if '证券代码:300176证券简称:鸿特科技公告编号:2026-071' not in header or '广东鸿特科技股份有限公司' not in header:
        raise ValueError('Issuer identity or notice number changed')
    facts = json.loads((packet/'source_role_packets.json').read_text())
    case = [x for x in facts if x['instrument_id']=='sz.300176' and x['trade_date']=='2026-08-21']
    result, = [x for x in case if x['source_role']=='RESULT']
    plan, = [x for x in case if x['source_role']=='LISTING_PLAN']
    listed, count = actual_listing(pages(6), result, plan, published)
    output.mkdir(parents=True)
    write(output/'summary.json', dict(instrument_id=result['instrument_id'], trade_date=result['trade_date'],
        confirmed_listing_date=listed, unrestricted_issued_shares=count, issuer_confirmation_publication_date=published,
        issuer_notice_number='2026-071', original_url=URL, original_sha256=SHA, listing_announcement=plan['article_code'],
        issue_result=result['article_code'], issuer_document_confirms_actual_listing=True, holder_subscription_proved=False,
        individual_account_credit_date_proved=False, physical_account_admission=False,
        stock_or_portfolio_returns_computed=0, new_fits=0, new_backtests=0, strategy_test_state='SEALED',
        authorization_sha256=digest(authorization), rights_source_manifest_sha256=digest(packet/'manifest.json')))
    write(output/'manifest.json', dict(source_code_sha256=digest(Path(__file__)), files={'summary.json':digest(output/'summary.json')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['source','packet','authorization','output']:
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    run(args.source,args.packet,args.authorization,args.output)
