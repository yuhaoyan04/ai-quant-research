"""Attach complete issuer exclusions to the five reviewed reorganization events."""
import argparse
from datetime import date
import json
from pathlib import Path
from shutil import copy2
import unicodedata

import pandas as pd

from audit_full_history import validate_files
from collect_full_history_evidence import write
from index_build.sources import digest


def original_matches(content, case):
    text=''.join(unicodedata.normalize('NFKC', content).split()).replace(',','')
    when=date.fromisoformat(case['trade_date'])
    calendar_day=f'{when.year}年{when.month}月{when.day}日'
    return (case['published']<=case['trade_date']<'2025-01-01'
            and calendar_day in case['event_clause'] and case['event_clause'] in text
            and case['allocation_clause'] in text)


def run(base, census, rules, output):
    if output.exists():
        raise ValueError('Use a fresh evidence directory')
    validate_files(base)
    validate_files(census)
    sources=pd.read_csv(census/'notice_census.csv',dtype=str)
    ledger=pd.read_csv(base/'event_decisions.csv',dtype=str,keep_default_na=False)
    decisions=[]
    for case in json.loads(rules.read_text()):
        key=(ledger.instrument_id==case['instrument_id']) & (ledger.trade_date==case['trade_date'])
        source=sources.loc[(sources.instrument_id==case['instrument_id']) & (sources.trade_date==case['trade_date'])
                           & (sources.article_code==case['article'])].drop_duplicates(['pdf','txt'])
        if not key.sum()==len(source)==1:
            raise ValueError('Expected one event and one source file pair')
        source=source.iloc[0]
        if (source.notice_date!=case['published'] or source.pdf_url!=case['source_url']
                or digest(Path(source.pdf))!=case['pdf_sha256'] or digest(Path(source.txt))!=case['text_sha256']
                or not original_matches(Path(source.txt).read_text(),case)):
            raise ValueError('Original share allocation or event scope changed')
        if ledger.loc[key,'status'].item()!='CONFLICTING_OR_MISSING_ACTUAL_HOLDER_TERMS':
            raise ValueError('Refusing to overwrite another holder decision')
        ledger.loc[key,'status']='EXPLICIT_NO_ORIGINAL_HOLDER_STOCK_ALLOCATION'
        ledger.loc[key,'unambiguous_actual_bonus']='0'
        ledger.loc[key,'holder_ratio_per_existing_share']='0'
        ledger.loc[key,'holder_scope']='Original shareholders excluded from this entire capital reserve conversion'
        ledger.loc[key,'reorganization_exclusion_source_article']=case['article']
        ledger.loc[key,'reorganization_exclusion_source_sha256']=case['pdf_sha256']
        decisions.append({k:case[k] for k in ['instrument_id','trade_date','published','article','source_url','pdf_sha256','text_sha256']})
    output.mkdir(parents=True)
    for path in base.glob('*.csv'):
        if path.name!='event_decisions.csv':
            copy2(path,output/path.name)
    ledger.to_csv(output/'event_decisions.csv',index=False)
    pd.DataFrame(decisions).to_csv(output/'issuer_exclusion_receipts.csv',index=False)
    write(output/'summary.json',dict(events=len(ledger),exclusions=len(decisions),status_counts=ledger.status.value_counts().to_dict(),
        base_manifest_sha256=digest(base/'manifest.json'),census_manifest_sha256=digest(census/'manifest.json'),
        rule_sha256=digest(rules),cash_inferred=False,full_historical_wealth_certified=False,
        new_fits=0,new_backtests=0,strategy_test_state='SEALED'))
    write(output/'manifest.json',dict(source_code_sha256=digest(Path(__file__)),
        files={path.name:digest(path) for path in output.iterdir()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['base','census','rules','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    run(**vars(parser.parse_args()))
