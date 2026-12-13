"""Publication checks guard against broken cleanup and misleading result tables."""
import importlib.util
from pathlib import Path
import shutil
import sys
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('research_bundle', PROJECT / 'research.py')
research = importlib.util.module_from_spec(spec)
spec.loader.exec_module(research)


def test_published_bundle_is_complete_and_recomputes_all_accounts():
    result = research.check()
    assert result['status'] == 'PASS'
    assert result['accounts'] == 22 and result['nav_rows'] == 10098
    assert result['factor_count'] == 279


def test_local_import_removed_by_cleanup_is_rejected(tmp_path, monkeypatch):
    package = tmp_path / 'src/quant_research'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    (package / 'example.py').write_text('from quant_research.deleted import function\n')
    monkeypatch.setattr(research, 'ROOT', tmp_path)
    with pytest.raises(ValueError, match='Missing local import'): research.check_code()


@pytest.mark.parametrize('corruption', ['metric', 'missing_account', 'duplicate_nav', 'factor'])
def test_result_or_recipe_corruption_is_rejected(tmp_path, monkeypatch, corruption):
    for name in ['config/strategy.yaml', 'config/final_factor_columns_v82.yaml',
                 'docs/results/factor_group_metrics.csv', 'docs/results/factor_group_nav.csv']:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROJECT / name, target)
    metric = tmp_path / 'docs/results/factor_group_metrics.csv'
    curve = tmp_path / 'docs/results/factor_group_nav.csv'
    if corruption in ['metric', 'missing_account']:
        table = pd.read_csv(metric)
        if corruption == 'metric': table.loc[0, 'sharpe'] += .1
        else: table = table.iloc[1:]
        table.to_csv(metric, index=False)
    elif corruption == 'duplicate_nav':
        table = pd.read_csv(curve)
        pd.concat([table, table.iloc[:1]]).to_csv(curve, index=False)
    else:
        path = tmp_path / 'config/strategy.yaml'
        path.write_text(path.read_text().replace('volatility_60d,', 'nonexistent_factor,'))
    monkeypatch.setattr(research, 'ROOT', tmp_path)
    with pytest.raises(ValueError): research.check_results()
