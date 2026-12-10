"""Read-only public fixed-order replay audit; never open private holdings or orders."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from check_adjusted_weekly import same,digest


def check(study):
    manifest=json.loads((study/'manifest.json').read_text());audit=json.loads((study/'audit.json').read_text());protocol=json.loads((study/'protocol.json').read_text())
    assert manifest['validated'] and audit['passed'] and audit['holdout_accessed'] is False
    assert protocol['optimization'] is False and protocol['training'] is False
    for name,pin in manifest['files_sha256'].items():assert digest(study/name)==pin
    for recorded,pin in audit['source_pins'].items():
        old=Path(recorded)
        if '/data/' in str(old):continue
        if old.suffix=='.py':local=Path(__file__).resolve().parents[2]/str(old).split('/Index/',1)[1]
        else:local=study.parent/old.parent.name/old.name
        if not local.is_file():raise FileNotFoundError(local)
        assert digest(local)==pin
    old_summary=json.loads((study.parent/'csi1000-alpha-allocation-20261210-v3/summary.json').read_text())
    subset_summary=json.loads((study.parent/'csi1000-weekly-subsets-20261210-v1/summary.json').read_text())
    old_target_pin=next(v for k,v in audit['source_pins'].items() if k.endswith('/csi1000-alpha-allocation-20261210-v3/targets.parquet'))
    subset_plan_pin=next(v for k,v in audit['source_pins'].items() if k.endswith('/csi1000-weekly-subsets-20261210-v1/plans.parquet'))
    assert old_target_pin==old_summary['private_targets_sha256'] and subset_plan_pin==subset_summary['private_plan_sha256']
    assert set(audit['private_files_sha256'])=={'plans.parquet','daily_stock_pnl.parquet'}
    d=pd.read_csv(study/'daily.csv');arms=protocol['arms'];assert set(d.strategy)==set(arms)
    old=pd.read_csv(study.parent/'csi1000-alpha-allocation-20261210-v3/daily.csv')
    subset=pd.read_csv(study.parent/'csi1000-weekly-subsets-20261210-v1/daily.csv')
    expected=pd.concat([old.loc[old.strategy.isin(arms[:3])],subset.loc[subset.strategy.isin(arms[3:])]],ignore_index=True)
    keys=['trade_date','strategy']
    pd.testing.assert_frame_equal(d[expected.columns].sort_values(keys).reset_index(drop=True),expected.sort_values(keys).reset_index(drop=True),check_exact=True)
    assert not d.duplicated(keys).any() and d.trade_date.max()<='2024-12-31'
    for _,g in d.groupby('strategy'):
        g=g.sort_values('trade_date');prev=np.r_[1e9,g.nav.to_numpy()[:-1]]
        same(g.prior_stock_cny+g.prior_cash_cny,prev,'Prior NAV')
        same(g.prior_stock_cny.iloc[1:],g.close_stock_cny.iloc[:-1],'Stock continuity')
        same(g.prior_cash_cny.iloc[1:],g.post_trade_cash_cny.iloc[:-1],'Cash continuity')
        same(g.opening_stock_cny+g.buy_cny-g.sell_cny,g.post_trade_stock_cny,'Stock conservation')
        same(g.prior_cash_cny+g.sell_cny-g.buy_cny-g.fees_cny,g.post_trade_cash_cny,'Cash conservation')
        same(g.close_stock_cny+g.post_trade_cash_cny,g.nav,'Close NAV')
        same(g.opening_stock_cny-g.prior_stock_cny,g.overnight_pnl_cny,'Overnight P&L')
        same(g.close_stock_cny-g.post_trade_stock_cny,g.intraday_pnl_cny,'Intraday P&L')
        same(prev+g.overnight_pnl_cny+g.intraday_pnl_cny-g.fees_cny,g.nav,'Net P&L')
        same(g.net_return,g.nav/prev-1,'Return',atol=2e-14)
        same(g.cost_fraction,g.fees_cny/prev,'Fee fraction',atol=2e-14)
        assert g.fees_cny.ge(0).all() and g.post_trade_cash_cny.ge(0).all()
        same(g.loc[(g.buy_cny+g.sell_cny).eq(0),'fees_cny'],0,'No fill no fee')
    assert audit['max_fee_decomposition_error_cny']<=.01 and audit['max_stock_pnl_reconciliation_error_cny']<=.01
    report=dict(passed=True,public_only=True,private_payloads_opened=0,all_five_accounts_exact=True,rows=len(d),days=d.trade_date.nunique(),
        scope='Public account and frozen-source audit; stock-level attribution reconciliation attested by separately pinned producer',
        training=False,optimization=False,holdout_accessed=False,checker_sha256=digest(Path(__file__)))
    print(json.dumps(report,indent=2));return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);check(p.parse_args().study)
