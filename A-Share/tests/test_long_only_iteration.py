from pathlib import Path
import pandas as pd
import pytest
import yaml
from quant_research.long_only_iteration import planned_specs, paired_gate


def config():
    return yaml.safe_load((Path(__file__).parents[1] / 'config/long_only_iteration_v68.yaml').read_text())


def frame(cfg):
    return pd.DataFrame([dict(s, sharpe=1., cagr=.1, max_drawdown=.15, mean_long=.95, audited=True)
                         for s in planned_specs(cfg)])


def test_ablation_changes_only_one_declared_portfolio_setting():
    cfg = config()
    specs = planned_specs(cfg)
    assert len(specs) == 50 and len({s['id'] for s in specs}) == 50
    for s in specs:
        assert s['direction'] == 'long' and s['start'] < '2025-01-01'
        changes = [k for k, v in cfg['fixed'].items() if s[k] != v]
        assert len(changes) == (0 if s['variant'] == 'control' else 1)


def test_rejects_holdout_and_unplanned_fitting():
    for key, value in [('holdout_accessed', True), ('new_fitting_enabled', True), ('folds', [2025])]:
        cfg = config(); cfg[key] = value
        with pytest.raises(ValueError):
            planned_specs(cfg)


def test_research_gate_requires_both_labels_and_no_cash_avoidance():
    cfg = config(); f = frame(cfg)
    f.loc[f.variant.eq('turnover_2x'), 'sharpe'] += .1
    rows = paired_gate(f, cfg)
    assert all(r['passed'] for r in rows if r['variant'] == 'turnover_2x')
    f.loc[f.variant.eq('turnover_2x') & f.label.eq('open5d'), 'mean_long'] = .5
    assert not all(r['passed'] for r in paired_gate(f, cfg) if r['variant'] == 'turnover_2x')


def test_gate_rejects_missing_failures_and_single_lucky_fold():
    cfg = config(); f = frame(cfg)
    with pytest.raises(ValueError): paired_gate(f.iloc[1:], cfg)
    f.loc[f.variant.eq('compact_100') & f.cut.eq('2024-01-01'), 'sharpe'] = 4.
    assert not any(r['passed'] for r in paired_gate(f, cfg))
    f.loc[0, 'audited'] = False
    with pytest.raises(ValueError): paired_gate(f, cfg)


def test_no_short_budget_never_requires_a_short_optimizer():
    from research_long_only_v68 import portfolio_weights
    assert portfolio_weights([], {}, {}, 'minvar_turnover', -1, {}, 0).size == 0


def test_completed_entry_only_verifies_without_replaying_or_publishing(tmp_path, monkeypatch):
    import run_long_only_v68 as entry
    (tmp_path/'config').mkdir()
    (tmp_path/'config/long_only_iteration_v68.yaml').write_text('{}')
    release=tmp_path/'data/processed/a_share_long_only_v68/delivery_release.json'
    release.parent.mkdir(parents=True)
    release.write_text('{}')
    calls=[]
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    monkeypatch.setattr(entry,'require_sealed_research_policy',lambda config: None)
    monkeypatch.setattr(entry.sys,'argv',['run_long_only_v68.py','--phase','all'])
    monkeypatch.setattr(entry.subprocess,'run',lambda args,**kwargs:calls.append(args))
    entry.main()
    assert len(calls)==1 and calls[0][-1]=='--verify'
    assert calls[0][-2].endswith('seal_long_only_v68.py')
