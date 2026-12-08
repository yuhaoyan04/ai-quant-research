"""Expand bounded quote controls while preserving every prior response version."""
import argparse
from pathlib import Path
from shutil import copy2,copytree
import pandas as pd
from collect_full_history_evidence import capture,decode_json,write
from index_build.history_quality import resolve_uniform_sohu_schema
from index_build.sources import digest


def run(base,cases,output):
    if output.exists():raise ValueError('Use a fresh bounded quote-control archive')
    f=pd.read_csv(cases)
    if f.instrument_id.duplicated().any() or not f.trade_date.lt('2025-01-01').all():raise ValueError('Unique pre-2025 code/date pairs required')
    output.mkdir(parents=True);copytree(base/'quotes',output/'quotes');(output/'expanded').mkdir();(output/'prior_quotes').mkdir()
    rows=[]
    for case in f.itertuples(index=False):
        old=base/'quotes'/f'{case.instrument_id}.json'
        if not old.is_file():raise ValueError('Missing archived response to expand')
        start=(pd.Timestamp(case.trade_date)-pd.Timedelta(days=30)).strftime('%Y%m%d')
        if start<'20060101':raise ValueError('Historical quote bound predates policy')
        params=dict(code='cn_'+case.instrument_id[3:],start=start,end=case.trade_date.replace('-',''),stat=1,order='D',period='d',rt='json')
        new=output/'expanded'/old.name
        current,receipt=capture(new,'https://q.stock.sohu.com/hisHq',params)
        previous=decode_json(old.read_bytes());old_rows={r[0]:r for r in previous[0]['hq']};new_rows={r[0]:r for r in current[0]['hq']}
        if not set(old_rows)<=set(new_rows) or any(old_rows[d]!=new_rows[d] for d in old_rows):raise ValueError('Expanded source changed or omitted an original dated row')
        dates=sorted(new_rows)
        if not pd.to_datetime(start).strftime('%Y-%m-%d')<=min(dates)<=max(dates)<=case.trade_date:raise ValueError('Expanded quote boundary violated')
        frame,schema=resolve_uniform_sohu_schema(current,min(dates),max(dates))
        if schema['anchors']<2:raise ValueError('Additional history did not establish enough schema controls')
        for p in [old,old.with_suffix('.receipt.json')]:copy2(p,output/'prior_quotes'/p.name)
        for p in [new,new.with_suffix('.receipt.json')]:copy2(p,output/'quotes'/p.name)
        rows.append(dict(instrument_id=case.instrument_id,trade_date=case.trade_date,old_rows=len(old_rows),new_rows=len(new_rows),
            all_original_rows_identical=True,schema_control_anchors=schema['anchors'],original_sha256=digest(old),expanded_sha256=receipt['sha256']))
    pd.DataFrame(rows).to_csv(output/'expanded_quote_controls.csv',index=False)
    write(output/'summary.json',dict(scope='pre2025_bounded_quote_controls_only',expanded_codes=len(rows),original_versions_preserved=True,
        native_quotes_not_used_to_choose_schema=True,parent_source_manifest_sha256=digest(base/'manifest.json'),
        case_inventory_sha256=digest(cases),source_code_sha256=digest(Path(__file__)),new_fits=0,new_backtests=0))
    write(output/'manifest.json',dict(files={str(p.relative_to(output)):digest(p) for p in output.rglob('*') if p.is_file()}))
    print('Expanded historical quote controls',len(rows),'codes; all prior dated rows identical',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['base','cases','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();run(a.base,a.cases,a.output)
