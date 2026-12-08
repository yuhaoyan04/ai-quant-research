"""Boundary, dated-evidence, override and public negative-control contracts."""
import json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256,verify_release
from quant_research.strict_minute_view import StrictMinuteView
from quant_research.data_audit_v75 import validate_minute_frame,compare

BASE=ROOT/'data/processed/a_share_data_integrity_v75'
DATA=ROOT/'data/processed/a_share_audited_research_v60'


def main():
    proof=pd.read_parquet(DATA/'dated_action_proofs.parquet')
    events=proof.assign(ex_date=proof.effective_dates.str.split(',')).explode('ex_date')
    require((events.ex_date>events.previous_date).all() and (events.ex_date<=events.trade_date).all(),'Dated action outside its observed connection')
    require(events.trade_date.lt('2025-01-01').all(),'Action proof crossed research boundary')
    override=[]
    columns=['security_id','instrument_id','trade_date','timestamp','open','high','low','close','shares','amount','quote_valid','trades_valid']
    for name in ['restored_raw_bars.parquet','bse_raw_bars.parquet']:
        f=pd.read_parquet(DATA/name,columns=columns,filters=[('trade_date','<',pd.Timestamp('2025-01-01'))])
        stats=validate_minute_frame(f);require(stats['duplicates']==0 and stats['off_grid']==0,'Ambiguous override data')
        override.append(dict(path=name,**stats))
    # Use varied real source days; the reader checks raw parent/override hashes.
    view=StrictMinuteView(DATA,ROOT);checks=[]
    candidates=proof.iloc[np.linspace(0,len(proof)-1,12).astype(int)][['instrument_id','trade_date']]
    for row in candidates.itertuples():
        f=view.day(row.instrument_id,row.trade_date)
        require(not f.duplicated(['security_id','timestamp']).any(),'Ambiguous effective minute day')
        for price in ['open','high','low','close']:
            valid=f.quote_valid.to_numpy(bool)
            compare(f.loc[valid,'qfq_'+price],f.loc[valid,price]*f.loc[valid,'qfq_multiplier'],'effective same-day minute scale',atol=1e-12,rtol=1e-12)
        require(not ((f.trades_valid)&~(f.shares.gt(0)&f.amount.gt(0))).any(),'Zero-trade effective bar is tradable')
        checks.append(dict(instrument_id=row.instrument_id,trade_date=str(row.trade_date),bars=len(f)))
    denied=False
    try:view.day('sh.600000','2025-01-02')
    except ValueError:denied=True
    require(denied,'Effective reader allowed reserved-period observations')
    # Force an artifact failure under -O; the historical verifier must not print success.
    with tempfile.TemporaryDirectory(prefix='a-share-integrity-negative-') as temp:
        folder=Path(temp);(folder/'config').mkdir();(folder/'config/current_research.yaml').write_text('{}')
        release=folder/'release';release.mkdir();(release/'delivery_release.json').write_text(json.dumps({'files':{'missing.parquet':'0'*64},'publication':{}}))
        program=f'from pathlib import Path;import seal_account_risk_v74 as m;m.ROOT=Path({str(folder)!r});m.BASE=m.ROOT/"release";m.verify()'
        result=subprocess.run([sys.executable,'-O','-c',program],cwd=ROOT,text=True,capture_output=True)
        require(result.returncode!=0 and 'Missing artifact' in result.stderr and 'Verified' not in result.stdout,'Historical -O verifier falsely accepted missing data')
    from demo_data_contract_v75 import run as demo
    with tempfile.TemporaryDirectory(prefix='a-share-public-data-demo-') as temp:
        good=demo(Path(temp)/'good');caught=False
        try:demo(Path(temp)/'corrupt',corrupt_label=True)
        except ValueError as error:caught='synthetic close5d' in str(error)
        require(caught,'Synthetic bad-label injection passed')
    expected=json.loads((BASE/'daily_matrix_acceptance.json').read_text())
    require(expected['source_sha256']==sha256(ROOT/'scripts/audit_data_foundation_v75.py'),'Daily audit code drift')
    require(expected['helper_sha256']==sha256(ROOT/'src/quant_research/data_audit_v75.py'),'Numerical audit code drift')
    gaps=[]
    for year in range(2010,2025):
        record=json.loads((BASE/f'years/{year}.json').read_text());require(record['status']=='PASS' and len(record['factors'])==61,'Incomplete annual factor audit')
        f=pd.read_parquet(DATA/f'daily/year={year}/data.parquet',columns=['is_st','observed_trade','qfq_status','close5d','open5d'])
        for label in ['close5d','open5d']:
            for status,g in f.groupby(['is_st','observed_trade','qfq_status'],dropna=False):
                gaps.append(dict(year=year,label=label,is_st=None if pd.isna(status[0]) else int(status[0]),observed_trade=bool(status[1]),qfq_status=str(status[2]),rows=len(g),missing=int(g[label].isna().sum())))
    pd.DataFrame(gaps).to_csv(BASE/'label_missingness_by_state.csv',index=False)
    out=dict(status='PASS_ARITHMETIC_AND_FAILURE_DETECTION_WITH_EXPLICIT_ASSUMPTIONS',dated_events_checked=len(events),
        overrides=override,same_day_minute_scale_cases=checks,optimized_mode_missing_artifact_rejected=True,
        reserved_minute_request_rejected=True,synthetic_corrupt_label_rejected=True,synthetic_rows=good['rows'],
        reader_dependencies={name:view._expected[name] for name in view._verified},
        new_model_fits=0,new_backtests=0,holdout_rows_decoded=0,
        financial_pit='ASSUMPTION',unknown_actions='OPEN_EXPLICIT_SEGMENT_BREAKS',execution_capacity='OUT_OF_SCOPE',
        source_sha256=sha256(__file__),strict_minute_reader_sha256=sha256(ROOT/'src/quant_research/strict_minute_view.py'))
    (BASE/'contract_acceptance.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('Data contracts passed; assumptions remain explicit.',flush=True)


if __name__=='__main__':main()
