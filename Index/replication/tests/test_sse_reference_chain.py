import json
import pandas as pd
import pytest

from audit_sse_yearbook_references import run
from index_build.sources import digest


@pytest.mark.parametrize('mutation,accepted',[
    ('none',True),('broken_intermediate',False),('wrong_terminal',False),('issuer_conflict',False),('later_cash',False),
])
def test_every_stage_must_chain_and_later_actions_or_issuer_conflicts_stay_open(tmp_path,mutation,accepted):
    source=tmp_path/'source';book=tmp_path/'book';primary=tmp_path/'primary'
    for root in [source,book,primary]:root.mkdir()
    (source/'pdf').mkdir();(source/'text').mkdir()
    pdf=source/'pdf/sse-2008.pdf';pdf.write_bytes(b'%PDF-synthetic-source-fixture')
    text=source/'text/sse-2008.txt'
    body=('上海证券交易所统计年鉴 2008 卷\n上市公司送股\nEx-Price\n'
          '600466 示例公司 2007.01.17 2007.01.18 2007.01.19 6.28 4.97 0.26\n'
          '600466 示例公司 2007.01.19 2007.01.22 2007.01.23 4.97 4.55 0.09\n')
    if mutation=='broken_intermediate':body=body.replace('6.28 4.97','6.28 4.98')
    text.write_text(body)
    pd.DataFrame([dict(source_id='sse-2008',status='CAPTURED',statistical_year=2007,
        pdf_sha256=digest(pdf),text_sha256=digest(text),url='https://www.sse.com.cn/synthetic.pdf')]).to_csv(source/'document_receipts.csv',index=False)
    inventory=tmp_path/'inventory.csv'
    pd.DataFrame([dict(instrument_id='sh.600466',previous_actual_date='2007-01-10',trade_date='2007-01-23',
        previous_actual_close=6.28,quoted_pre_close=4.56 if mutation=='wrong_terminal' else 4.55)]).to_csv(inventory,index=False)
    events=[dict(instrument_id='sh.600001',ex_date='2007-01-01',complete_dated_fields=False,status='UNPROVED')]
    if mutation=='later_cash':events.append(dict(instrument_id='sh.600466',ex_date='2007-01-23',complete_dated_fields=True,status='ORDINARY'))
    pd.DataFrame(events).to_json(book/'event_fields.jsonl',orient='records',lines=True)
    pd.DataFrame([dict(instrument_id='sh.600001',ex_date='2007-01-01',source_kind='cninfo',registration_date='2006-12-29',leg_type='现金分红')]).to_json(book/'source_observations.jsonl',orient='records',lines=True)
    status='DATED_PRIMARY_LEVEL_DIFFERS_FROM_NATIVE_REQUIRES_REVIEW' if mutation=='issuer_conflict' else 'NO_UNAMBIGUOUS_DATED_SCALAR_LEVEL'
    pd.DataFrame([dict(instrument_id='sh.600466',trade_date='2007-01-23',status=status)]).to_csv(primary/'connection_decisions.csv',index=False)
    for root in [source,book,primary]:
        (root/'manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file()})))
    output=tmp_path/'audit';run(source,inventory,book,primary,output,'sse-2008')
    result=pd.read_csv(output/'connection_decisions.csv').iloc[0]
    assert (result.status=='OFFICIAL_YEARBOOK_REFERENCE_MATCHES_NATIVE')==accepted
