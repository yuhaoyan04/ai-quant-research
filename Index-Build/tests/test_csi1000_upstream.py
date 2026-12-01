import pandas as pd

from index_build.csi1000_upstream import CSI500, RULES, apply_changes, impose_csi500
from index_build.replication import Rule


def test_later_csi500_notice_changes_state_from_its_effective_day():
    empty = pd.Index([], dtype=str)
    before = apply_changes((empty, empty), (pd.Index(['old']), pd.Index(['new'])))
    after = apply_changes(before, (pd.Index(['new']), pd.Index(['old'])))

    assert before[0].tolist() == ['new']
    assert before[1].tolist() == ['old']
    assert after[0].tolist() == ['old']
    assert after[1].tolist() == ['new']


def test_fill_csi500_only_after_respecting_published_changes(monkeypatch):
    monkeypatch.setitem(RULES, CSI500, Rule('sample', 3, .8, .9, 2, 4))
    universe = pd.DataFrame(index=['a', 'b', 'c', 'd', 'e'])
    modeled = pd.Index(['b', 'c', 'a'])
    result = impose_csi500(universe, modeled, pd.Index(['e']), pd.Index(['b']))

    assert result.tolist() == ['e', 'c', 'a']
