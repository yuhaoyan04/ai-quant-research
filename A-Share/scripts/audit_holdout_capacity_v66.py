"""Independent old-source share ceilings in addition to complete v63 cash audits."""
from datetime import date
from decimal import Decimal,ROUND_FLOOR
import json
import pandas as pd
from pathlib import Path
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from audit_holdout_accounting_v66 import audit as account_audit,load_raw_context
from build_entitlement_registry_v56 import load_registry

SOURCE=None


def load_market():
    global SOURCE
    if SOURCE is not None:return SOURCE
    f=pd.read_parquet(ROOT/'data/processed/a_share_final_holdout_v66/borrow_market/stock_days.parquet',columns=['trade_date','instrument_id','borrow_shares'])
    assert str(f.trade_date.max())<'2026-11-26'
    values={(pd.Timestamp(r.trade_date).date(),r.instrument_id):int(r.borrow_shares) for r in f.itertuples()}
    # Market dates include both exchanges on all sessions, including2019-12-31.
    days=sorted({pd.Timestamp(d).date() for d in f.trade_date});SOURCE=(values,days);return SOURCE


def audit(path):
    path=Path(path)
    existing=path/'physical_accounting_acceptance.json'
    base=json.loads(existing.read_text()) if existing.exists() else {}
    if base.get('receipt_sha256')!=digest(path/'receipt.json') or base.get('source_sha256')!=digest(ROOT/'scripts/audit_holdout_accounting_v66.py'):
        base=account_audit(path)
    receipt=json.loads((path/'receipt.json').read_text());spec=receipt['spec']
    values,days=load_market();index={d:i for i,d in enumerate(days)}
    # Independently load the frozen actual distribution terms.
    terms=load_registry(path.parent.parent/'inputs/distributions_working.parquet')
    by_sid={}
    for e in terms:by_sid.setdefault(e.security_id,[]).append(e)
    fills=pd.read_parquet(path/'fills.parquet');claims=pd.read_parquet(path/'claims.parquet')
    owed={} if claims.empty else {(d,s):sum(-int(r.stock_claim) for r in g.itertuples() if r.stock_claim<0)
          for (d,s),g in claims.groupby(['trade_date','security_id'])}
    checks=0
    if not fills.empty:
        for r in fills.loc[fills.kind.eq('short_open')].itertuples():
            day=r.trade_date;lag=int(spec['borrow_lag']);i=index[day]
            assert i>=lag
            source=days[i-lag];assert source<day
            raw=values.get((source,r.instrument_id),0)
            scale=Decimal(1);by_ex={}
            for e in by_sid.get(r.security_id,()):
                if source<e.ex_date<=day:
                    by_ex[e.ex_date]=by_ex.get(e.ex_date,Decimal(0))+e.stock_per_share
            for ex,b in by_ex.items():scale*=1+b
            maximum=(int((Decimal(raw)*Decimal(str(spec['borrow_fraction']))*scale).to_integral_value(rounding=ROUND_FLOOR))
                     if spec['capacity_enabled'] else 10**12)
            prior=max(0,-int(r.old_shares))+owed.get((day,r.security_id),0)
            assert r.borrow_market_date==source and r.observed_market_borrow_shares==raw
            assert r.borrow_known_cap==maximum and r.borrow_prior_quantity==prior,(day,r.security_id,'cap/prior')
            assert Decimal(r.borrow_unit_scale)==scale and bool(r.borrow_scale_enabled)==spec['capacity_enabled']
            assert not r.broker_inventory_verified
            assert r.shares+prior<=maximum,(day,r.security_id,'new loan exceeds lagged market scale')
            checks+=1
    result=dict(base,source_sha256=digest(__file__),base_accounting_source_sha256=base['source_sha256'],
        borrow_capacity_checks=checks,lagged_scale_checked=True,broker_inventory_verified=False,
        scale_is_outstanding_not_available_inventory=True)
    write_json(path/'physical_accounting_acceptance.json',result);return result
