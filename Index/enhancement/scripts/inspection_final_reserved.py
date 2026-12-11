"""Hash-only final input lock. No funded strategy returns are estimated here."""
import json
from pathlib import Path

from final_reserved_inputs import (DATA,ANALYSIS,OUT,PRIVATE,PLAN,PLAN_PIN,PANEL,BASE,MODEL,RISK,FAST,SLOW,
    CARRY,read_json,digest)


def collect():
    if digest(PLAN)!=PLAN_PIN:raise ValueError('Incorrect final protocol')
    sources=read_json(PLAN)['source_bindings']
    index=ANALYSIS.parent.parent
    files={}
    def bind(p,expected=None):
        sha=digest(p)
        if expected is not None and sha!=expected:raise ValueError(f'Final input hash mismatch: {p}')
        files[str(p.resolve())]=sha
        return sha
    bind(PLAN,PLAN_PIN)
    addendum=PLAN.with_name('calendar-addendum.json');bind(addendum,'fbc11930250a3e809ffca5548e19bda97c9f33df18f1038d683da63900fbb537')
    assert read_json(addendum)['protocol_sha256']==PLAN_PIN and read_json(addendum)['correct_continuation_count']==98
    for key,sha in sources.items():bind(index/key,sha)
    packages={}
    for package in [PANEL,BASE,MODEL,RISK]:
        pub=ANALYSIS/package
        packages[package]=bind(pub/'manifest.json')
        m=read_json(pub/'manifest.json')
        # Match named private interfaces to either the public manifest or its named,
        # hash-bound private_manifest copy. No unsigned local path is accepted.
        for f,h in m.get('files_sha256',{}).items():bind(pub/f,h)
    for name in [FAST,SLOW,*sorted(set(x[0] for x in CARRY.values()))]:
        pub=ANALYSIS/name;packages[name]=bind(pub/'manifest.json')
    for pkg,filename in [(FAST,'source_daily_proxy.csv'),(SLOW,'reference_windows.csv')]:
        mf=read_json(ANALYSIS/pkg/'manifest.json');bind(ANALYSIS/pkg/filename,mf['files_sha256'][filename])
    bind(DATA/FAST/'reference_books.parquet',read_json(ANALYSIS/FAST/'manifest.json')['private_files_sha256']['reference_books.parquet'])
    def attest(package,filename):
        public=ANALYSIS/package;manifest=read_json(public/'manifest.json');p=DATA/package/filename
        h=digest(p)
        def digests(obj):
            if isinstance(obj,dict):
                for x in obj.values():yield from digests(x)
            elif isinstance(obj,list):
                for x in obj:yield from digests(x)
            elif isinstance(obj,str) and len(obj)==64:yield obj
        valid=set(digests(manifest))
        for f,sha in manifest.get('files_sha256',{}).items():
            if f.endswith('.json'):
                valid.update(digests(read_json(public/f)))
        if h not in valid:raise ValueError(f'Unbound private input: {p}')
        bind(p,h)
    for pkg,f in [(BASE,'weekly_benchmark.parquet'),(BASE,'calendar.csv'),(BASE,'test_calendar.csv'),
                  (MODEL,'scores.parquet'),(RISK,'risk_contexts.pkl')]:attest(pkg,f)
    for yr in range(2019,2027):attest(PANEL,f'year={yr}/data.parquet')
    bind(OUT/'opening_state.json');bind(OUT/'development_replay.json')
    bind(PRIVATE/'opening_state.parquet',read_json(OUT/'opening_state.json')['private_state_sha256'])
    bind(OUT/'opening_state_certified.json')
    bind(PRIVATE/'replayed_opening_state.parquet',read_json(OUT/'opening_state_certified.json')['private_state_sha256'])
    if not read_json(OUT/'development_replay.json')['passed']:raise ValueError('Development replay incomplete')
    for name in ['study_final_reserved.py','final_reserved_clock.py','final_reserved_inputs.py','final_reserved_account.py',
                 'inspection_final_reserved.py','verify_final_reserved_development.py','build_fast_shape_risk.py',
                 'build_shape_risk_scales.py','study_adjusted_weekly.py','guarded_impact_optimizer.py','consensus_impact_optimizer.py',
                 'research_csi1000_optimizer.py']:
        bind(Path(__file__).with_name(name))
    from index_build import execution_costs
    bind(Path(execution_costs.__file__))
    import sys
    from importlib.metadata import version
    from threadpoolctl import threadpool_info
    pools=[{'api':x['internal_api'],'version':x['version'],'threads':x['num_threads']} for x in threadpool_info() if x['user_api']=='blas']
    pools.sort(key=lambda p:(p['api'],p['version'],p['threads']))
    if not pools or any(p['threads']!=1 for p in pools):
        raise ValueError('Final evaluation requires single-threaded BLAS for reproducible financial arithmetic')
    runtime=dict(python=sys.version,packages={x:version(x) for x in ['numpy','pandas','scipy','clarabel','pyarrow','threadpoolctl']},blas=pools)
    return dict(runtime=runtime,protocol_sha256=PLAN_PIN,candidate='hgb_mean_fast20',financial_runs_before_attempt=0,
                official_comparator_in_strategy=False,public_manifest_sha256=packages,files_sha256=files)
