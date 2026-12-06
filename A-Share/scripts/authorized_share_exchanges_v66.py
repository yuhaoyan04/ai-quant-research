"""Bounded explicit evaluation loader; historical default loader stays closed."""
from datetime import date
import json
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.holdout_authorization import evaluation_scope
from quant_research.share_exchanges import ShareExchange


def load_exchanges(path):
    evaluation_scope(ROOT/'config/final_holdout_v66.yaml','2025-01-02','2026-11-25')
    obj=json.loads(Path(path).read_text())
    if obj.get('holdout_accessed') is not True:raise ValueError('Expected authorized reserved-period registry')
    rows=[]
    for row in obj['events']:
        fields={k:row[k] for k in ShareExchange.__dataclass_fields__}
        for k in ['record_date','ex_date','credit_date','listing_date','terms_notice_date','listing_notice_date']:
            fields[k]=date.fromisoformat(fields[k])
        event=ShareExchange(**fields)
        if not date(2025,1,2)<=event.ex_date<=date(2026,11,25):raise ValueError('Exchange outside explicit evaluation boundary')
        rows.append(event)
    if len({e.event_id for e in rows})!=len(rows):raise ValueError('Duplicate exchange identity')
    return tuple(rows)
