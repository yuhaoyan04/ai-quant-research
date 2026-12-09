"""Audit two exchange-sourced newspaper ST price tables against separate original quotations."""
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

from audit_full_history import validate_files
from collect_full_history_evidence import write
from certify_sse_supplied_newspaper_quotes import CENT, MarketLinks, NUMBER, compact, unique_cent
from index_build.history_quote_controls import unchanged_sina_ohlc_proof
from index_build.sources import digest

MODE = 'retrospective_exchange_sourced_stcn_st_market_table_and_independent_raw_quote'
# Pixel rectangles at stated raster resolution, independently selected from the 2011 C06 facsimile.
REGIONS = {
    'footnote': (360, 95, 7265, 1350, 48, 'chi_sim+eng', 7),
    'session_date': (480, 5610, 727, 850, 130, 'chi_sim+eng', 7),
    'table_name': (480, 5115, 6071, 600, 92, 'chi_sim', 6),
    'close_header': (480, 6195, 6200, 75, 41, 'chi_sim', 7),
    'pct_header': (480, 6294, 6200, 85, 41, 'chi_sim', 7),
    'column_units': (480, 6184, 6191, 210, 95, 'chi_sim+eng', 6),
    'target_row': (480, 5895, 7360, 825, 32, 'chi_sim+eng', 7),
}
FOOT = '注:本版图表系本报信息部根据{}每日行情提供的基础数据统计制作'


def geometry_read(pdf, directory):
    readings = {}
    for name, (dpi, x, y, width, height, lang, psm) in REGIONS.items():
        dest = directory / name
        subprocess.run(['pdftoppm','-r',str(dpi),'-x',str(x),'-y',str(y),'-W',str(width),'-H',str(height),
                        '-png','-singlefile',pdf,dest],check=True,capture_output=True)
        raw = subprocess.check_output(['tesseract',str(dest)+'.png','stdout','-l',lang,'--psm',str(psm)],
                                      stderr=subprocess.DEVNULL)
        dest.with_suffix('.txt').write_bytes(raw)
        readings[name] = raw.decode().strip()
    return readings


def observed_ocr(fields, code, day):
    parsed = date.fromisoformat(day)
    expected = dict(footnote=FOOT.format('深沪证券交易所')+'。',table_name='上交所ST股',close_header='收盘',
                    pct_header='升跌',session_date=f'{parsed.year}.{parsed.month}.{parsed.day}星期二')
    if (any(compact(fields[k]) != v for k,v in expected.items()) or '%' not in compact(fields['column_units'])):
        raise ValueError('Printed scope, session or labeled quote columns were not verified')
    match = re.fullmatch(code + r'\s+ST\s*(秋林)\s+(\d+\.\d{2})\s+([+-]?\d+\.\d{2})\s+\d+\s+\d+\.\d{2}\s+\d+\.\d{2}', fields['target_row'])
    if not match:
        raise ValueError('Missing unique complete printed security row')
    return match[2], match[3]


def observed_text(raw, code, day):
    text = compact(raw)
    parsed = date.fromisoformat(day)
    marker = f'{parsed.year}·{parsed.month}·{parsed.day}星期三'
    if (marker not in text or FOOT.format('上交所') not in text
            or not re.search('权证数据来源:聚源数据。上交所ST股代码股票简称收盘\\(元/美元\\)升跌\\(%\\)',text)):
        raise ValueError('Daily stock table or explicit exchange source missing')
    block = text.split('上交所ST股',1)[1].split('深交所ST股',1)[0]
    normalized = unicodedata.normalize('NFKC',raw)
    pattern = r'(?m)^'+code+r'\s+\ue012ST\s*新太\s+'+NUMBER+r'\s+'+NUMBER+r'\s+\d+\s+\d+\.\s*\d{2}\s+\d+\.\s*\d{2}$'
    found = re.findall(pattern,normalized)
    if len(found)!=1:
        raise ValueError('Missing or duplicated raw security row')
    close,pct = map(compact,found[0])
    if block.count(code+'\ue012ST新太'+close+pct)!=1:
        raise ValueError('Price row falls outside ST table')
    return close,pct


def other_newspaper(market, code, day):
    records=[r for r in json.loads((market/'rows.json').read_text()) if r['code']==code and r['day']==day and r.get('rows')]
    if len(records)!=1:
        raise ValueError('Missing independent newspaper')
    rec=records[0]
    stem=f'{code}_{day}_'+rec['page']
    pdf=market/'original'/(stem+'.pdf')
    layout=market/'text'/(stem+'.txt')
    if (digest(pdf)!=rec['pdf_sha256'] or digest(layout)!=rec['text_sha256'] or
            subprocess.check_output(['pdftotext','-layout',pdf,'-'])!=layout.read_bytes()):
        raise ValueError('Separate newspaper original changed')
    raw=compact(subprocess.check_output(['pdftotext','-raw',pdf,'-']).decode())
    st=re.search(r'沪市ST股(?:行情)?(.*?)沪市B股',raw,re.DOTALL)
    if not st or not re.search(r'代码简称收盘(?:\(元\))?涨跌幅\(%\)最高(?:\(元\))?最低',st[1]):
        raise ValueError('Missing distinct ST field heading')
    name={'600728':'\ue012ST新太','600891':'ST秋林'}[code]
    found=re.findall(r'(?<!\d)'+code+r'\s+[^\d\n]+?\s+'+r'\s+'.join([NUMBER]*4),
                     unicodedata.normalize('NFKC',layout.read_text()))
    valid=[list(map(compact,values)) for values in found if st[1].count(code+name+''.join(map(compact,values)))==1]
    if len(valid)!=1:
        raise ValueError('Unverified independent newspaper quotation')
    return valid[0],rec


def run(candidate, canonical, sources, market, quotes, output):
    if output.exists():
        raise ValueError('Use new immutable directory')
    for p in (canonical,sources,market):
        validate_files(p)
    history=candidate/'history.parquet'
    sha=digest(history)
    if json.loads((canonical/'summary.json').read_text())['candidate_history_sha256']!=sha:
        raise ValueError('Mismatched canonical audit')
    inventory=canonical/'remaining_unproved_connections.csv'
    targets=pd.read_csv(inventory)
    output.mkdir(parents=True)
    repairs=[]
    ledger=[]
    for doc in json.loads((sources/'source_selection.json').read_text()):
        code,day=doc['code'],doc['trade_date']
        if (code,day) not in {('600891','2011-03-01'),('600728','2010-06-09')}:
            raise ValueError('Unsupported print layout')
        instrument='sh.'+code
        if len(targets.loc[targets.instrument_id.eq(instrument)&targets.trade_date.eq(day)])!=1:
            raise ValueError('Target not unresolved')
        issue=date.fromisoformat(day)+timedelta(days=1)
        prefix='https://epaper.stcn.com/paper/zqsb/'
        idx_url=prefix+f'html/{issue:%Y-%m/%d}/node_2.htm'
        pdf_url=doc['url']
        if (not pdf_url.startswith(prefix+f'page/1/{issue}/{doc["printed_page"]}/') or not any(
                urljoin(idx_url,href)==pdf_url for href,_ in MarketLinks((sources/(code+'.html')).read_bytes()).links)):
            raise ValueError('Wrong edition or source domain')
        pdf=sources/doc['file']
        extraction=output/code
        extraction.mkdir()
        if code=='600891':
            fields=geometry_read(pdf,extraction)
            close,pct=observed_ocr(fields,code,day)
            method='pinned_facsimile_geometry_rendering_and_ocr'
            source_text=extraction/'target_row.txt'
        else:
            source_text=extraction/'source.txt'
            source_text.write_bytes(subprocess.check_output(['pdftotext','-raw',pdf,'-']))
            close,pct=observed_text(source_text.read_text(),code,day)
            method='embedded_text_named_st_quote_fields'
        tick=unique_cent(close,pct)
        check,second=other_newspaper(market,code,day)
        if check[:2]!=[close,pct]:
            raise ValueError('Two published tables disagree on closing price or percentage')
        d=pd.Timestamp(day)
        cols=['security_id','trade_date','open','high','low','close','pre_close','pct_chg','reported_pre_close',
              'reported_pct_chg','qfq_status','observed_trade']
        h=pd.read_parquet(history,columns=cols,filters=[('instrument_id','=',instrument),('observed_trade','=',True),
            ('trade_date','>=',d-pd.Timedelta(days=2000)),('trade_date','<=',d)]).sort_values('trade_date')
        if len(h)<2 or h.trade_date.duplicated().any():
            raise ValueError('Missing unique predecessor')
        previous,native=h.iloc[-2],h.iloc[-1]
        if (native.trade_date!=d or native.qfq_status!='unconfirmed_action_break' or native.pre_close!=native.reported_pre_close
                or native.pct_chg!=native.reported_pct_chg or Decimal(str(native.pre_close))!=tick or
                [Decimal(str(native[k])) for k in ['close','high','low']]!=[Decimal(v) for v in [close,*check[2:]]] or
                Decimal(str(native.pct_chg)).quantize(CENT,ROUND_HALF_UP)!=Decimal(pct)):
            raise ValueError('Native quote disagrees with external original')
        prev_day=previous.trade_date.strftime('%Y-%m-%d')
        proof=unchanged_sina_ohlc_proof(quotes,instrument,prev_day,day,previous,native)
        row=dict(instrument_id=instrument,security_id=native.security_id,trade_date=day,previous_actual_date=prev_day,
            previous_close=previous.close,old_pre_close=native.pre_close,new_pre_close=native.pre_close,
            old_pct_chg=native.pct_chg,new_pct_chg=native.pct_chg,kind='primary_document',proof_mode=MODE,notice_date=None,
            reference_basis='verified_reference_return_proxy',source_issue_date=str(issue),source_table_trade_date=day,
            official_source_url=pdf_url,source_pdf_sha256=digest(pdf),source_text_sha256=digest(source_text),
            source_table_exchange_attribution_verified=True,source_market_page_url=idx_url,
            newspaper_compiled_from_exchange_daily_data=True,second_paper_quote_verified=True,
            second_paper_st_section_exchange_attribution_verified=False,second_paper_pdf_url=second['pdf_url'],
            second_paper_pdf_sha256=second['pdf_sha256'],second_paper_text_sha256=second['text_sha256'],
            source_extraction_method=method,printed_close=close,printed_pct=pct,unique_reference_cent_count=1,
            derived_reference_tick=float(tick),quote_sha256=proof['quote_sha256'],target_raw_quote_unchanged=True,
            physical_entitlement_certified=False,contemporaneous_download_receipt_proved=False,formal_trading_admission=False,
            original_quoted_value_unchanged=True,holder_share_ratio_must_not_be_inferred_from_reference=True,
            validation_availability='retrospective_source_verifies_existing_quote_not_order_time_information')
        repairs.append(row)
        ledger.append(dict(instrument_id=instrument,trade_date=day,quote_schema=proof['quote_schema'],
            external_close=close,external_pct=pct,method=method,print_source_geometry=REGIONS if code=='600891' else None))
    pd.DataFrame(repairs).to_parquet(output/'additional_reference_repairs.parquet',index=False)
    pd.DataFrame([dict(instrument_id=r['instrument_id'],trade_date=r['trade_date'],
        status='RETROSPECTIVE_OFFICIAL_REFERENCE_CERTIFIED_NATIVE_PRICES_UNCHANGED') for r in repairs]).to_csv(output/'connection_decisions.csv',index=False)
    write(output/'reference_proxy_evidence.json',ledger)
    write(output/'summary.json',dict(scope='retrospective_official_quote_reference_only',connections=len(repairs),
        certified=len(repairs),candidate_history_sha256=sha,inventory_sha256=digest(inventory),original_prices_changed=False,
        physical_entitlements_certified=False,formal_trading_admission=False,historical_publication_or_order_receipt_proved=False,
        source_manifests={str(p):digest(p/'manifest.json') for p in [canonical,sources,market,quotes]},quote_provider='sina',
        new_backtests=0,new_fits=0,strategy_test_state='SEALED'))
    (output/'source_code').mkdir()
    for p in [Path(__file__),Path(__file__).with_name('certify_sse_supplied_newspaper_quotes.py'),
              Path(__import__('index_build.history_quote_controls',fromlist=['x']).__file__)]:
        (output/'source_code'/p.name).write_bytes(p.read_bytes())
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    validate_files(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('candidate','canonical','sources','market','quotes','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(**vars(parser.parse_args()))
