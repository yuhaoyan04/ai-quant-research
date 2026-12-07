"""Validate provider intervals and keep rule-inferred dates distinct from original CSI lists."""

from html import unescape
import json
from pathlib import Path
import re

import pandas as pd

from .sources import digest


def intervals(payload,instrument,*,allowed_indices=frozenset({'000852','399852'})):
    text=payload.decode('gb18030',errors='replace')
    titles=re.findall(r'<title>(.*?)</title>',text,flags=re.S|re.I)
    code=instrument.split('.')[-1]
    if not titles or f'({code})' not in unescape(titles[0]):
        raise ValueError('Provider page does not identify the requested security')
    result=[]
    for row in re.findall(r'<tr\b[^>]*>(.*?)</tr>',text,flags=re.S|re.I):
        cells=[unescape(re.sub(r'<[^>]+>','',v)).strip() for v in re.findall(r'<td\b[^>]*>(.*?)</td>',row,flags=re.S|re.I)]
        if len(cells)!=4 or cells[1] not in allowed_indices:continue
        start,end=cells[2],cells[3]
        if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',start) or (end and not re.fullmatch(r'\d{4}-\d{2}-\d{2}',end)):
            raise ValueError('Invalid provider interval dates')
        if end and start>=end:raise ValueError('Inverted membership interval')
        result.append((start,end))
    return sorted(set(result))


def compact(content):
    return re.sub(r'\s+','',unescape(re.sub('<[^>]+>','',content)))


def validated_reviews(archive,weights,provider,launch_notice,*,allow_exclusion_inference=False):
    records=json.loads((provider/'provider_records.json').read_text())
    coverage=pd.read_csv(archive/'replication/official_regular_review_coverage.csv',dtype=str)
    coverage=coverage.loc[coverage.index_code.eq('000852')].head(2)
    evidence_root=archive/'source/regular-rebalances'
    evidence_manifest=json.loads((evidence_root/'manifest.json').read_text())['source_files']
    launch=json.loads(launch_notice.read_text())['data']
    if (str(launch['id'])!='2998' or launch['publishDate']!='2014-09-18'
            or '扣除中证800指数样本股' not in compact(launch['content'])):
        raise ValueError('The original methodology does not establish the exclusion rule')
    checks,reviews=[],{}
    snapshots={day:set(f.instrument_id) for day,f in weights.groupby('weight_as_of')}
    for row in coverage.itertuples(index=False):
        primary=evidence_root/f'{row.notice_id}.json'
        if digest(primary)!=evidence_manifest[primary.name]['sha256']:
            raise ValueError('Original effective-date evidence changed')
        notice=json.loads(primary.read_text())['data']
        year,month,day=map(int,row.effective_date.split('-'))
        if (notice['publishDate']!=row.announcement_date or not row.announcement_date<row.effective_date
                or f'{year}年{month}月{day}日' not in compact(notice['content'])):
            raise ValueError('The published review date is not corroborated')
        before,after=snapshots[row.prior_snapshot_date],snapshots[row.post_effective_snapshot_date]
        if len(before)!=1000 or len(after)!=1000:raise ValueError('Incomplete early snapshots')
        complete=True
        for action,changed in [('add',after-before),('remove',before-after)]:
            for sid in sorted(changed):
                record=records.get(sid,{})
                path=provider/'source'/f'{sid}.html'
                matched,inferred,dates=False,False,[]
                if path.is_file() and digest(path)==record.get('source_sha256'):
                    dates=intervals(path.read_bytes(),sid)
                    matched=any(v[0 if action=='add' else 1]==row.effective_date for v in dates)
                    if not matched and action=='remove' and allow_exclusion_inference:
                        other=intervals(path.read_bytes(),sid,allowed_indices={'000905','399905'})
                        # Preserve the conflicting raw exit date; infer exclusion only from an exact
                        # CSI 500 entry on the published review date and the original methodology.
                        inferred=(any(v[0]==row.effective_date for v in other)
                                  and any(v[0]<row.effective_date<v[1] for v in dates if v[1]))
                accepted=matched or inferred
                complete &= accepted
                checks.append(dict(effective_date=row.effective_date,action=action,instrument_id=sid,
                    exact_provider_date=matched,rule_inferred_date=inferred,accepted=accepted,
                    raw_intervals=json.dumps(dates),source_url=record.get('source_url',''),
                    source_sha256=record.get('source_sha256',''),
                    evidence_status='rule_inferred' if inferred else ('provider_interval' if matched else 'unresolved'),
                    original_official_annex=False,launch_notice_sha256=digest(launch_notice),
                    effective_notice_sha256=digest(primary)))
        if complete:reviews[row.effective_date]=pd.Index(sorted(after))
    return reviews,pd.DataFrame(checks)
