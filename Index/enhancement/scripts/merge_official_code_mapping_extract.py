"""Merge factual code pairs from an archived official BSE page search extract."""
import argparse
import json
from pathlib import Path
import re
import pandas as pd
from collect_full_history_evidence import write
from index_build.sources import digest


def run(prior,cached,output):
    if (output/'manifest.json').exists():raise ValueError('Code mapping version already frozen')
    text=json.loads(cached.read_text())
    if not isinstance(text,str) or 'https://www.bse.cn/' not in text:raise ValueError('Official cached page extract required')
    rows=re.findall(r'\d+\s+\|\s+([^|\n]+)\|\s+\d{4}/\d{1,2}/\d{1,2}\s+\|\s+(\d{6})\s+\|\s+(920\d{3})',text)
    f=pd.DataFrame([dict(name=name.strip(),old_code=old,new_code=new,source_url='https://www.bse.cn/service/code_mapping.html',
        source_receipt_sha256=digest(cached)) for name,old,new in rows])
    if f.empty:raise ValueError('No factual mapping rows')
    previous=pd.read_csv(prior,dtype=str);f=pd.concat([previous,f],ignore_index=True)
    if f.groupby('new_code').old_code.nunique().gt(1).any() or f.groupby('old_code').new_code.nunique().gt(1).any():
        raise ValueError('Conflicting official code pairs')
    f=f.drop_duplicates(['old_code','new_code'],keep='last').sort_values('new_code');output.mkdir(parents=True,exist_ok=True)
    f.to_csv(output/'verified_code_pairs.csv',index=False)
    write(output/'summary.json',dict(code_pairs=len(f),prior_code_pairs=len(previous),new_pairs=len(f)-len(previous),
        basis='official_exchange_factual_table_cached_search_extract',not_original_http_response=True,
        prior_sha256=digest(prior),cached_extract_sha256=digest(cached),source_code_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Verified official BSE pairs',len(f),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['prior','cached','output']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();run(a.prior,a.cached,a.output)
