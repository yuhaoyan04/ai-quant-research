"""Check raw-price markers and canonical identity on every historical row."""
import json
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256


def main():
    base=ROOT/'data/processed/a_share_data_integrity_v75';data=ROOT/'data/processed/a_share_audited_research_v60'
    frame=pd.read_parquet(data/'history.parquet',columns=['adjustflag','canonical_security_day','trade_date'])
    raw=pd.to_numeric(frame.adjustflag,errors='coerce').eq(3)
    require(raw.all(),'Already-adjusted or unknown source prices must not be adjusted twice')
    require(frame.canonical_security_day.eq(True).all(),'Noncanonical historical security days')
    require(frame.trade_date.lt('2025-01-01').all(),'Raw-source conventions crossed research boundary')
    out=dict(status='PASS',rows=len(frame),all_prices_unadjusted_flag3=True,all_keys_canonical=True,
        first=str(frame.trade_date.min().date()),last=str(frame.trade_date.max().date()),
        source_sha256=sha256(__file__),holdout_rows_decoded=0)
    (base/'raw_source_conventions.json').write_text(json.dumps(out,indent=2)+'\n');print(out)


if __name__=='__main__':main()
