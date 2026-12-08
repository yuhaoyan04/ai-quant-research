"""Find dated explicit issuer reference levels without inventing shareholder entitlements."""

import argparse
import json
from pathlib import Path
import re

import pandas as pd

from index_build.sources import digest
from index_paths import WORKSPACE
from build_clean_features import write


PATTERN=re.compile(r'(?:除权(?:除息|[（(]息[）)])?|开盘)参考(?:价格|价)[^\d。；;]{0,18}?(?:为|是|＝|=)(?:人民币)?[\s：:]*(\d+\.\d+)\s*元')


def catalog(audit,output):
    if output.exists():raise ValueError('Use a new immutable evidence directory')
    output.mkdir(parents=True);corpus=WORKSPACE/'A-Share/data/processed/a_share_actions_v52';rows=[]
    remaining=pd.read_csv(audit/'unresolved_reference_rows.csv')
    for target in remaining.loc[~remaining.instrument_id.str.startswith('bj.')].itertuples(index=False):
        query=corpus/'queries'/f'{target.instrument_id[3:]}_{target.trade_date}.json'
        if not query.exists():continue
        for notice in json.loads(query.read_text()).get('notices',[]):
            if notice['notice_date']>target.trade_date:continue
            article=notice['article_code'];text=corpus/'text'/f'{article}.txt';pdf=corpus/'pdf'/f'{article}.pdf';meta=pdf.with_suffix('.json')
            if not all(p.exists() for p in [text,pdf,meta]):continue
            info=json.loads(meta.read_text())
            if not info.get('ok') or digest(pdf)!=info.get('sha256'):continue
            raw=text.read_text();compact=re.sub(r'\s+','',raw)
            if target.instrument_id[3:] not in compact:continue
            # Only explicit reference statements, never the nearest printed price.
            matches=list(PATTERN.finditer(compact))
            for match in matches:
                value=float(match.group(1))
                if abs(value-target.pre_close)>1e-8:continue
                rows.append(dict(instrument_id=target.instrument_id,trade_date=target.trade_date,
                    previous_close=target.previous_close,published_reference=target.pre_close,explicit_reference=value,
                    article_code=article,title=notice['title'],notice_date=notice['notice_date'],pdf_url=info['url'],
                    pdf_sha256=info['sha256'],text_sha256=digest(text),snippet=match.group(0),
                    reorganization=('重整' in raw),holder_entitlement_proved=False,
                    action_not_synthesized=True,applied_to_history=False))
    f=pd.DataFrame(rows).drop_duplicates(['instrument_id','trade_date','article_code','snippet'])
    f.to_csv(output/'explicit_primary_reference_levels.csv',index=False)
    write(output/'summary.json',dict(scope='issuer_reference_levels_separate_from_economic_entitlements',
        security_dates=int(f[['instrument_id','trade_date']].drop_duplicates().shape[0]),documents=int(f.article_code.nunique()),
        applied_repairs=0,holder_entitlement_proved=False,holdout_accessed=False,new_backtests=0,
        implementation_sha256=digest(Path(__file__))))
    write(output/'manifest.json',dict(files={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    print('Explicit issuer reference levels:',f[['instrument_id','trade_date']].drop_duplicates().shape[0],'; no economic distributions synthesized')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();catalog(a.audit,a.output)
