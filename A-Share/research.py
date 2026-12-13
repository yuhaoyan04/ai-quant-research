"""Offline entry for checking the final research bundle and running its tests."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
for directory in [ROOT / 'src', ROOT / 'scripts']:
    sys.path.insert(0, str(directory))


def check_code():
    """Validate local import closure without importing data-dependent runners."""
    modules = {}
    for path in (ROOT / 'src').rglob('*.py'):
        name = '.'.join(path.relative_to(ROOT / 'src').with_suffix('').parts)
        modules[name.removesuffix('.__init__')] = path
    modules.update({path.stem: path for path in (ROOT / 'scripts').glob('*.py')})
    external = {'numpy', 'pandas', 'pyarrow', 'yaml', 'requests', 'scipy', 'sklearn',
                'threadpoolctl', 'joblib', 'matplotlib', 'osqp', 'clarabel', 'catboost',
                'xgboost', 'akshare', 'baostock', 'dateutil', 'pytdxdata', 'tushare', 'pytest'}
    for name, path in modules.items():
        tree = ast.parse(path.read_text(), filename=str(path))
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                required = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                required = [importlib.util.resolve_name('.' * node.level + module, package)
                            if node.level else module]
            else:
                continue
            for target in required:
                if target.startswith('quant_research'):
                    if target not in modules:
                        raise ValueError(f'Missing local import {target} in {path.relative_to(ROOT)}')
                elif target.split('.')[0] not in sys.stdlib_module_names | external and target not in modules:
                    raise ValueError(f'Unresolved import {target} in {path.relative_to(ROOT)}')
    return len(modules)


def check_links():
    checked = 0
    for path in [ROOT / 'README.md', ROOT / 'PROJECT.md']:
        for target in re.findall(r'\]\(([^)]+)\)', path.read_text()):
            target = target.strip('<>').split('#', 1)[0]
            if not target or '://' in target or target.startswith('mailto:'):
                continue
            if not (path.parent / target).is_file():
                raise ValueError(f'Broken link {target} in {path.name}')
            checked += 1
    return checked


def check_results():
    import numpy as np
    import pandas as pd
    import yaml
    from quant_research.account_audit_v89 import metrics as performance

    config = yaml.safe_load((ROOT / 'config/strategy.yaml').read_text())
    if config['capital_cny'] != 100_000_000 or config['pristine_independent_test']:
        raise ValueError('Final research scope differs from the reported development study')
    columns = yaml.safe_load((ROOT / 'config/final_factor_columns_v82.yaml').read_text())['factor_columns']
    if len(columns) != 279 or not set(config['signal']['factors']) <= set(columns):
        raise ValueError('Signal/factor catalogue mismatch')
    metrics = pd.read_csv(ROOT / config['results']['metrics'])
    nav = pd.read_csv(ROOT / config['results']['nav'], parse_dates=['date'])
    expected = {(label, group) for label in ['close5d', 'open5d'] for group in range(11)}
    if len(metrics) != 22 or set(zip(metrics.label, metrics.group)) != expected:
        raise ValueError('Expected all 22 final account summaries')
    if nav.duplicated(['label', 'group', 'date']).any() or not np.isfinite(nav.nav).all():
        raise ValueError('Duplicate/nonfinite aggregate NAV')
    for row in metrics.itertuples():
        series = nav[(nav.label == row.label) & (nav.group == row.group)].sort_values('date')
        if len(series) != 459 or series.date.iloc[0].date().isoformat() != config['period']['start'] or series.date.iloc[-1].date().isoformat() != config['period']['end']:
            raise ValueError('Account date grid differs from the fixed evaluation period')
        fresh = performance(series.nav.to_numpy(float), series.date, initial=1.)
        for key in ['sharpe', 'cagr', 'max_drawdown', 'calmar']:
            if not np.isclose(fresh[key], getattr(row, key), atol=1e-10, rtol=0):
                raise ValueError(f'{row.label}/G{row.group}: {key} differs from daily NAV')
        if row.fees < 0 or row.slippage < 0:
            raise ValueError('Negative simulated execution cost')
    main = metrics.loc[metrics.group.eq(0)]
    if set(main.label) != {'close5d', 'open5d'} or not (main.beta_relaxed_days == 0).all():
        raise ValueError('Main strategy controls differ from the final result')
    return dict(accounts=len(metrics), nav_rows=len(nav), factor_count=len(columns),
                capital_cny=config['capital_cny'], classification=config['status'])


def check():
    return dict(status='PASS', code_modules=check_code(), valid_document_links=check_links(),
                **check_results())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'test'])
    args = parser.parse_args()
    if args.command == 'check':
        print(json.dumps(check(), ensure_ascii=False, indent=2))
    else:
        import os
        env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
        subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
