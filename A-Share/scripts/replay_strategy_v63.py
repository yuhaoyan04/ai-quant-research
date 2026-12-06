"""Fresh account namespace: unchanged Data60 fits, full loan terms, both mergers."""
from dataclasses import replace
from datetime import date
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,shutil
from pathlib import Path
import replay_strategy_v62 as parent
from contract_short_account_v63 import ContractShortAccount
from quant_research.short_entitlements import BorrowableExchange
from quant_research.share_exchanges import load_exchanges
from quant_research.research_review import digest,freeze_plan
from quant_research.ingest import ROOT
from fit_rich_factor_study import write_json
from strategy_signals_v63 import predictions_for,portfolio_weights

BASE=ROOT/'data/processed/a_share_strategy_v63'
physical=parent.physical
ORIGINAL_BAR=physical.observed_bar;ORIGINAL_BAND=physical.band
IPO=('sh.601868',date(2021,9,28))


def observed_bar(row,*args,**kwargs):
    bar=ORIGINAL_BAR(row,*args,**kwargs)
    if row is not None and (row.instrument_id,row.trade_date)==IPO and bar is not None:
        return replace(bar,limits_known=True,lower_limit=None,upper_limit=None)
    return bar


def band(row,*args,**kwargs):
    if (row.instrument_id,row.trade_date)==IPO:return None,None
    return ORIGINAL_BAND(row,*args,**kwargs)


def setup():
    # Original setup writes only a separate technical namespace. No v62 artifact
    # is rewritten, and no account can run until the final snapshot is pinned.
    parent.BASE=BASE/'setup_only'
    d=parent.BASE/'source_evidence';d.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data/processed/a_share_strategy_v62/source_evidence/sources.json'
    target=d/'sources.json'
    if not target.exists():shutil.copy2(source,target)
    assert digest(target)==digest(source)
    parent.setup();prepared=physical.P;previous=json.loads((prepared/'snapshot.json').read_text())
    sources={name:prepared/'inputs'/name for name in previous['files']}
    sources['share_exchanges.json']=BASE/'share_exchanges.json'
    sources['exchange_valuation.json']=BASE/'exchange_valuation.json'
    files={name:digest(p) for name,p in sources.items()}
    impl=dict(previous['implementation_sha256'])
    for name in ('scripts/replay_strategy_v63.py','scripts/strategy_signals_v63.py','scripts/contract_short_account_v63.py',
                 'src/quant_research/convex_risk_weights.py','scripts/audit_strategy_account_v63.py',
                 'scripts/run_strategy_study_v63.py','config/strategy_optimization_v63.yaml'):
        impl[name]=digest(ROOT/name)
    lineage=dict(previous['lineage'],parent_signed_snapshot_sha256=digest(prepared/'snapshot.json'),
                 merger_proofs_sha256=digest(BASE/'merger_proofs/sources.json'),
                 price_index_risk_source_sha256=digest(ROOT/'data/a_share_full/benchmark_indices.parquet'))
    key=hashlib.sha256(json.dumps(dict(files=files,implementation=impl,lineage=lineage),sort_keys=True).encode()).hexdigest()[:16]
    physical.P=BASE/f'snapshot_{key}';(physical.P/'inputs').mkdir(parents=True,exist_ok=True)
    for name,path in sources.items():
        dest=physical.P/'inputs'/name
        if not dest.exists():shutil.copy2(path,dest)
        assert digest(dest)==files[name]
    obj=json.loads(sources['share_exchanges.json'].read_text())
    for row in obj['sources']:
        assert digest(ROOT/row['pdf_path'])==row['pdf_sha256'] and digest(ROOT/row['text_path'])==row['text_sha256']
    exchanges=tuple(BorrowableExchange(**e.__dict__) for e in load_exchanges(sources['share_exchanges.json']))
    valuation=json.loads(sources['exchange_valuation.json'].read_text());assert not valuation['holdout_accessed']
    references=dict(physical.CTX['exchange_references'])
    for e in exchanges:
        if e.event_id in valuation['events']:
            v=valuation['events'][e.event_id]
            assert date.fromisoformat(v['known_on'])<e.ex_date and e.terms_notice_date<e.ex_date
            references[e.ex_date,e.target_id]=float(v['price'])
    physical.CTX.update(share_exchanges=exchanges,exchange_references=references)
    # The first A quote is an IPO reference boundary, not a second stock/cash
    # distribution on top of the already-recorded merger consideration.
    opening=physical.CTX['markets']['close'][IPO[1]][IPO[0]]
    assert opening.first_trade_date==IPO[1] and opening.qfq_status=='unconfirmed_action_break'
    physical.CTX['physical_zero']=set(physical.CTX['physical_zero'])|{(IPO[1],opening.security_id)}
    physical.PhysicalAccount=ContractShortAccount;physical.predictions_for=predictions_for
    physical.portfolio_weights=portfolio_weights;physical.observed_bar=observed_bar;physical.band=band
    freeze_plan(physical.P/'snapshot.json',dict(files=files,implementation_sha256=impl,lineage=lineage,
        holdout_accessed=False,status='WORKING_CONTRACT_AND_RISK_STUDY_NOT_DEPLOYMENT_APPROVAL',
        base_engine_sha256=digest(ROOT/'scripts/replay_strategy_engine_v62.py'),
        registry_historical_locates_proved=False,prelisting_prices_are_nontradeable_causal_carry_marks=True))
    write_json(BASE/'active_snapshot.json',dict(path=str(physical.P),provisional=True))
    print('Contract + long-risk snapshot',physical.P,flush=True)


def verify_execution_inputs():
    s=json.loads((physical.P/'snapshot.json').read_text());expected=dict(s['implementation_sha256'])
    old=json.loads((ROOT/'data/processed/a_share_audited_research_v49/release.json').read_text())['files']
    for name in ('config/intraday_backtest.yaml','data/a_share_full/delisting_notices_research_v2/listing_notices.csv'):expected[name]=old[name]
    for release,base in ((parent.fits.DATA/'release.json',ROOT),(parent.fits.P/'data_release.json',parent.fits.P),(parent.fits.P/'statistics_release.json',parent.fits.P)):
        for name,sha in json.loads(release.read_text())['files'].items():expected[str((base/name).relative_to(ROOT))]=sha
    expected['data/a_share_full/benchmark_indices.parquet']=s['lineage']['price_index_risk_source_sha256']
    for name,sha in s['files'].items():assert digest(physical.P/'inputs'/name)==sha
    registry=json.loads((physical.P/'inputs/share_exchanges.json').read_text())
    for proof in registry['sources']:
        expected[proof['pdf_path']]=proof['pdf_sha256'];expected[proof['text_path']]=proof['text_sha256']
    manifest=ROOT/'data/processed/a_share_strategy_v62/source_evidence/sources.json'
    expected[str(manifest.relative_to(ROOT))]=digest(manifest)
    for row in json.loads(manifest.read_text()):expected[row['file']]=row['sha256']
    for name in ('share_exchanges.json','exchange_valuation.json','merger_proofs/sources.json'):
        expected[str((BASE/name).relative_to(ROOT))]=digest(BASE/name)
    def check(pair):
        name,sha=pair;assert digest(ROOT/name)==sha,name
    with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(check,expected.items()))
    result=dict(files=expected,snapshot_sha256=digest(physical.P/'snapshot.json'),holdout_accessed=False)
    freeze_plan(physical.P/'execution_input_dependencies.json',result);return result
