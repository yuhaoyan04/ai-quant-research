"""Minimal control-reporting repair; no economic inputs or tolerances change.

Keep all25 economic/core control columns and the full daily ledger bitwise exact.
benchmark_open_weight is a derived normalized diagnostic, not an execution input;
the frozen check_plan still recomputes it with its original1e-14 equation bound.
"""
import argparse
import traceback
from pathlib import Path
from threadpoolctl import threadpool_limits
import audit_research_v2_portfolios as base
import audit_research_v2_portfolios_v2 as clock

OUT=base.ROOT/'analysis/csi1000-research-v2-portfolios-audit-20261211-v3'
EQUIV=base.ROOT/'analysis/csi1000-research-v2-control-plan-equivalence-20261211-v1'
EQUIV_PIN='518da31cf66c434e719348f95020714f338a944312a4f1541cbedfb1ae0a25cd'
CLOCK_SOURCE_PIN='3881a51f97d0921d8c50f56f1443513b49a31871a5b9dd232f8645e469b934b5'
CORE_CONTROL_COLS=[col for col in base.CONTROL_PLAN_COLS if col!='benchmark_open_weight']


def paths():
    return clock.paths()+[Path(__file__),base.ROOT/'tests/test_audit_research_v2_portfolios_v3.py',
        Path(base.__file__).with_name('audit_research_v2_control_plan_equivalence.py')]


def equivalence():
    assert base.digest(EQUIV/'manifest.json')==EQUIV_PIN
    mf=base.read(EQUIV/'manifest.json')
    for name,pin in mf['files_sha256'].items():assert base.digest(EQUIV/name)==pin,name
    s=base.read(EQUIV/'summary.json')
    assert s['parts']==10 and s['exact_target_weights'] and s['differing_fields']==['benchmark_open_weight']
    assert s['all_within_predeclared_equation_tolerance']
    return s


def install():
    assert base.digest(Path(clock.__file__))==CLOCK_SOURCE_PIN
    clock.install()
    base.OUT=OUT
    base.source_paths=paths
    base.CONTROL_PLAN_COLS=CORE_CONTROL_COLS


def prepare():
    summary=equivalence()
    assert base.digest(base.PUB/'manifest.json')==clock.STUDY_PIN
    original=base.read(clock.OUT/'protocol.json')
    assert (clock.OUT/'failure.log').exists()
    OUT.mkdir(parents=True,exist_ok=False)
    spec=dict(original)
    spec.update(source_pins={str(p.relative_to(base.INDEX)):base.digest(p) for p in paths()},
        exact_control_columns=CORE_CONTROL_COLS,control_derived_normalization_tolerance=1e-14,
        derived_control_repair_only=True,numeric_tolerances_changed=False,financial_rules_changed=False,
        control_equivalence_manifest_sha256=EQUIV_PIN,control_equivalence_summary=summary,
        v2_failed_audit_sha256={name:base.digest(clock.OUT/name) for name in ['protocol.json','attempt.json','failure.log']},
        correction_control='Remove only benchmark_open_weight from EXTRA bitwise report-column check. Exact targets/current/postfill/fills/cash and full20column daily ledger remain. Frozen per-group normalization equation at1e-14 remains unchanged.',
        economic_replays_added=0)
    base.put(OUT/'protocol.json',spec)
    print('PREPARED reporting-only v3; original two failed audits preserved')


def check():
    base.check();equivalence()
    p=base.read(OUT/'protocol.json')
    for name,pin in p['v2_failed_audit_sha256'].items():assert base.digest(clock.OUT/name)==pin
    for name,pin in p['original_failure_sha256'].items():assert base.digest(clock.INITIAL/name)==pin
    assert base.digest(base.PUB/'manifest.json')==clock.STUDY_PIN


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','run','check']:g.add_argument('--'+mode,action='store_true')
    a=p.parse_args();install()
    if a.prepare:prepare()
    elif a.check:check()
    else:
        try:
            equivalence()
            assert base.digest(base.PUB/'manifest.json')==clock.STUDY_PIN
            with threadpool_limits(limits=1):base.run()
        except BaseException:
            if OUT.exists() and not (OUT/'failure.log').exists():
                with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
