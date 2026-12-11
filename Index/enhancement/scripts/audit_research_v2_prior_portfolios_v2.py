"""Prior supplement: retain exact economic controls and independently check derived bo.

Original prior-audit source/protocol remain untouched and were never executed.
Only the extra derived-column bitwise requirement is corrected, using the same
documented sum-order diagnosis and unchanged1e-14 independent bo equation.
"""
import argparse
import traceback
from pathlib import Path
from threadpoolctl import threadpool_limits
import audit_research_v2_prior_portfolios as prior
import audit_research_v2_portfolios_v3 as repair

ORIGINAL=prior.OUT
OUT=prior.ROOT/'analysis/csi1000-research-v2-prior-portfolios-audit-20261211-v2'
PRIOR_SOURCE_PIN='a3aabd3d2b4c80519bb6dbcd2c25861821f49e4dff643244839a6508a2b33ea4'
REPAIR_SOURCE_PIN='4cba56ad01e7a829b5ad364a00294ffec65403c476711ccc8d1846932b6abbed'
ORIGINAL_PATHS=prior.source_paths()


def paths():
    return ORIGINAL_PATHS+[Path(repair.__file__),prior.ROOT/'tests/test_audit_research_v2_portfolios_v3.py',
        Path(repair.__file__).with_name('audit_research_v2_control_plan_equivalence.py'),
        Path(__file__),prior.ROOT/'tests/test_audit_research_v2_prior_portfolios_v2.py']


def install():
    assert prior.digest(Path(prior.__file__))==PRIOR_SOURCE_PIN
    assert prior.digest(Path(repair.__file__))==REPAIR_SOURCE_PIN
    prior.OUT=OUT
    prior.source_paths=paths
    prior.CONTROL_PLAN_COLS=repair.CORE_CONTROL_COLS


def prepare():
    repair.equivalence()
    original=prior.read(ORIGINAL/'protocol.json')
    assert not (ORIGINAL/'attempt.json').exists()
    OUT.mkdir(exist_ok=False,parents=True)
    p=dict(original)
    p.update(derived_control_repair_only=True,numeric_tolerances_changed=False,financial_rules_changed=False,
        original_prior_audit_was_not_run=True,original_prior_protocol_sha256=prior.digest(ORIGINAL/'protocol.json'),
        control_equivalence_manifest_sha256=repair.EQUIV_PIN,
        exact_control_columns=repair.CORE_CONTROL_COLS,control_derived_normalization_tolerance=1e-14,
        correction='Only derived benchmark_open_weight is not required bitwise equal to old reporting implementation. Frozen check_plan recomputes it at original1e-14. Exact targets/current/postfill/fills/cash and full daily ledger remain.',
        source_pins={str(f.relative_to(prior.INDEX)):prior.digest(f) for f in paths()})
    prior.put(OUT/'protocol.json',p)
    print('PREPARED prior reporting-only audit v2; no prior performance loaded')


def check():
    prior.check();repair.equivalence()
    p=prior.read(OUT/'protocol.json')
    assert prior.digest(ORIGINAL/'protocol.json')==p['original_prior_protocol_sha256']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','run','check']:g.add_argument('--'+mode,action='store_true')
    a=p.parse_args();install()
    if a.prepare:prepare()
    elif a.check:check()
    else:
        try:
            repair.equivalence()
            with threadpool_limits(limits=1):prior.run()
        except BaseException:
            if OUT.exists() and not (OUT/'failure.log').exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
