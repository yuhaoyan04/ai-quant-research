"""Bind historical SSE daily reference fields to unchanged candidate and independent Sina OHLC."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import shutil
from pathlib import Path
import tempfile
from urllib.parse import urlencode

import pandas as pd
from urllib.request import ProxyHandler, Request, build_opener

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.history_quote_controls import unchanged_sina_ohlc_proof
from index_build.sources import digest

MODE = 'retrospective_sse_daily_archive_reference_and_independent_raw_quote'
CASES = {'600095':'2006-07-28', '600211':'2010-09-08', '600900':'2016-07-19', '603278':'2019-04-16'}
ISSUER = {
    '600095': ('remaining-cninfo-proofs-20261208-v3/pdf/CNI17786545.pdf', 'Issuer implementation notice states 2.93; distinct conflicting reference retained. SSE daily archive reports 3.52. Holder entitlements require separate evidence.'),
    '600900': ('remaining-action-window-originals-20261208-v3/pdf/AN201607140016572091.pdf', 'Issuer supplement wording uses ex-dividend day opening price. Direct daily reference is certified independently of the calculation convention.'),
    '603278': ('recovered-company-action-title-originals-20261208-v3/pdf/AN201904091317439363.pdf', 'Scanned legal opinion uses an illustrative input and rounded distribution terms. Only the observed daily quotation is certified.'),
}
SITE = 'https://www.sse.com.cn'
API = 'https://query.sse.com.cn/security/fund/queryNewAllQuatAbel.do'
PAGE = SITE + '/assortment/stock/list/info/turnover/index.shtml?COMPANY_CODE='
SCRIPT = '/xhtml/home/public/querySearch/searchKCB_hq.js'
PRICE = {'open':'openPrice','close':'closePrice','high':'maxHighPrice','low':'minLowPrice'}
CENT = Decimal('.01')


def url_for(code, day):
    return API + '?' + urlencode(dict(FUNDID=code, inMonth=day[:7].replace('-',''), inYear=day[:4], searchDate=day))


def read_daily(payload, code, day, bar):
    if (payload['FUNDID'] != code or payload['searchDate'] != day or payload['inMonth'] != day[:7].replace('-','')
            or payload['inYear'] != day[:4] or payload['actionErrors'] or payload['fieldErrors'] or not payload['result']):
        raise ValueError('Incorrect archive query identity or error')
    row = payload['result'][0]
    if row['id'] != code or row['openTxDate'] != day or row['closeTxDate'] != day:
        raise ValueError('Daily row identity does not match')
    for local, key in PRICE.items():
        if Decimal(str(row[key])) != Decimal(str(bar[local])):
            raise ValueError('Exchange and native OHLC differ')
    close, ref, change, pct = [Decimal(str(row[k])) for k in ('closePrice','last_close_price','changeData','change')]
    if ref <= 0 or ref.quantize(CENT) != ref or close-ref != change or (100*change/ref).quantize(CENT,ROUND_HALF_UP) != pct:
        raise ValueError('Explicit reference, change, closing price or percentage inconsistent')
    return row


def download(session, url, path):
    request = Request(url, headers={'Referer': SITE+'/'})
    with session.open(request,timeout=20) as response:
        if response.status != 200 or response.url != url:
            raise ValueError('Unexpected exchange source URL or HTTP status')
        path.write_bytes(response.read())
        return dict(url=url, final_url=response.url, sha256=digest(path), file=path.name, http_status=200)


def run(data, output):
    canonical = data/'independent-full-history-candidate-audit-20261209-v11/canonical_originals'
    quotes = data/'sina-compressed-quote-controls-20261208-v3'
    history = data/'full-history-candidate-20261209-v20/history.parquet'
    inventory = canonical/'remaining_unproved_connections.csv'
    validate_files(canonical)
    validate_files(quotes)
    history_sha = digest(history)
    if json.loads((canonical/'summary.json').read_text())['candidate_history_sha256'] != history_sha or output.exists():
        raise ValueError('History mismatch or existing output directory')
    targets = pd.read_csv(inventory)
    result, disclosures, receipts = [], [], []
    session = build_opener(ProxyHandler({}))
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        packet = Path(temp)/'packet'
        original = packet/'original'
        original.mkdir(parents=True)
        script = download(session, SITE+SCRIPT, original/'daily-query.js')
        receipts.append(script)
        js = (original/'daily-query.js').read_text()
        for marker in ['security/fund/queryNewAllQuatAbel.do','涨跌幅（%）','callBackData.result[0].change, 2',
                       'callBackData.result[0].closePrice, 2','期间振幅（%）']:
            if marker not in js:
                raise ValueError('Exchange page source does not document expected daily table schema')
        for code, day in CASES.items():
            instrument = 'sh.'+code
            if len(targets.loc[targets.instrument_id.eq(instrument) & targets.trade_date.eq(day)]) != 1:
                raise ValueError('Missing unique inventory row')
            page = download(session, PAGE+code, original/(code+'.html'))
            if SCRIPT.encode() not in (original/page['file']).read_bytes():
                raise ValueError('Archive UI and schema script not linked')
            receipts.append(page)
            cols = ['trade_date','security_id',*PRICE,'pre_close','pct_chg','reported_pre_close','reported_pct_chg','qfq_status']
            bars = pd.read_parquet(history, columns=cols, filters=[('instrument_id','=',instrument),('observed_trade','=',True),
                ('trade_date','<=',pd.Timestamp(day)),('trade_date','>=',pd.Timestamp(day)-pd.Timedelta(days=1800))]).sort_values('trade_date')
            if len(bars)<2 or bars.trade_date.duplicated().any() or bars.iloc[-1].trade_date != pd.Timestamp(day):
                raise ValueError('Missing native dated actual prices')
            previous,native = bars.iloc[-2],bars.iloc[-1]
            before = previous.trade_date.strftime('%Y-%m-%d')
            archives = {}
            for session_day, bar in ((before,previous),(day,native)):
                receipt = download(session, url_for(code,session_day),original/f'{code}_{session_day}.json')
                daily = read_daily(json.loads((original/receipt['file']).read_bytes()),code,session_day,bar)
                archives[session_day] = receipt
                receipts.append(receipt)
            if (native.qfq_status != 'unconfirmed_action_break' or native.reported_pre_close != native.pre_close
                    or native.reported_pct_chg != native.pct_chg or native.pre_close != daily['last_close_price']
                    or abs(Decimal(str(native.pct_chg))-Decimal(str(daily['change']))) > Decimal('.0051')):
                raise ValueError('Official daily fields differ from existing reported reference or percent')
            proof = unchanged_sina_ohlc_proof(quotes,instrument,before,day,previous,native)
            receipt = archives[day]
            has_conflict = code == '600095'
            result.append(dict(instrument_id=instrument,security_id=native.security_id,trade_date=day,previous_actual_date=before,
                previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
                old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,notice_date=None,kind='primary_document',proof_mode=MODE,
                reference_basis='verified_reference_return_proxy',official_archive_url=receipt['url'],official_archive_sha256=receipt['sha256'],
                official_source_page_sha256=page['sha256'],official_page_sha256=page['sha256'],official_source_page_url=page['url'],
                official_schema_script_sha256=script['sha256'],official_predecessor_archive_sha256=archives[before]['sha256'],
                official_pre_close=daily['last_close_price'],official_pct_chg=daily['change'],official_change=daily['changeData'],
                official_close=daily['closePrice'],official_security_id=daily['id'],official_trade_date=daily['closeTxDate'],
                quote_sha256=proof['quote_sha256'],target_raw_quote_unchanged=True,original_quoted_value_unchanged=True,
                issuer_reference_conflict_retained=has_conflict,issuer_conflicting_pre_close=2.93 if has_conflict else None,
                validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information',
                contemporaneous_download_receipt_proved=False,formal_trading_admission=False,physical_entitlement_certified=False,
                holder_share_ratio_must_not_be_inferred_from_reference=True))
            note = dict(instrument_id=instrument,trade_date=day,official_day=daily,quote_schema=proof['quote_schema'])
            if code in ISSUER:
                rel, limitation = ISSUER[code]
                doc = data/rel
                note.update(issuer_document=str(doc),issuer_document_sha256=digest(doc),issuer_document_limitation=limitation)
            disclosures.append(note)
        pd.DataFrame(result).to_parquet(packet/'additional_reference_repairs.parquet',index=False)
        pd.DataFrame([dict(instrument_id=r['instrument_id'],trade_date=r['trade_date'],
            status='RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED') for r in result]).to_csv(packet/'connection_decisions.csv',index=False)
        write(packet/'document_receipts.json',receipts)
        write(packet/'reference_proxy_evidence.json',disclosures)
        write(packet/'summary.json',dict(scope='retrospective_official_quote_reference_only',connections=len(result),certified=len(result),
            candidate_history_sha256=history_sha,inventory_sha256=digest(inventory),original_prices_changed=False,physical_entitlements_certified=False,
            formal_trading_admission=False,historical_publication_or_order_receipt_proved=False,quote_provider='sina',
            source_manifests={str(p):digest(p/'manifest.json') for p in [canonical,quotes]},new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
        (packet/'source_code').mkdir()
        (packet/'source_code'/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        write(packet/'manifest.json',{'files':{str(p.relative_to(packet)):digest(p) for p in packet.rglob('*') if p.is_file()}})
        validate_files(packet)
        shutil.copytree(packet,output)
        validate_files(output)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    run(**vars(p.parse_args()))
