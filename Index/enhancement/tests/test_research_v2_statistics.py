import numpy as np
import pandas as pd
import summarize_research_v2 as s


def test_paired_identical_accounts_have_no_increment():
    days = np.arange(120)
    p = np.sin(days)*.01
    old = p+.001+.0001*np.cos(days)
    data = pd.DataFrame({s.PASSIVE:p,s.OLD:old,**{a:old.copy() for a in s.NEW}})
    rows = s.compare_all(data,20,draws=150,seed=852)
    assert len(rows) == 20
    for r in rows:
        if r['reference'] == s.OLD:
            assert r['delta_active_ir'] == r['geometric_net_increment'] == 0
            assert r['delta_ir_centered_one_sided_p'] == r['net_centered_one_sided_p'] == 1
            assert r['holm20_net'] == 1
    assert sum('original_holm16_net' in r for r in rows) == 16


def test_ir_zero_and_reproducibility():
    assert s.ir(np.zeros(120)) == 0
    rng = np.random.default_rng(852); p = rng.normal(0,.01,100)
    data = pd.DataFrame({s.PASSIVE:p,s.OLD:p+rng.normal(.0001,.0002,100),
                         **{a:p+rng.normal(.0001,.0005,100) for a in s.NEW}})
    assert s.compare_all(data,20,100,852) == s.compare_all(data,20,100,852)
