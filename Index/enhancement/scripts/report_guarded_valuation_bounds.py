"""Public-only conservative zero-mark exposure bounds; never certify claim values."""
import argparse,json
from pathlib import Path
import pandas as pd
from index_build.sources import digest


def run(study,output):
    output.mkdir(exist_ok=False,parents=True);data=pd.read_csv(study/'daily.csv');rows=[]
    for arm,g in data.loc[data.strategy.str.endswith('guarded')].groupby('strategy'):
        g=g.copy();g['missing_cny']=g.missing_held_return_weight*(g.prior_stock_cny+g.prior_cash_cny)
        g['zero_mark_loss_weight']=g.missing_cny/g.nav
        last=g.iloc[-1];outside=g.loc[g.outside_weight.idxmax()];missing=g.loc[g.zero_mark_loss_weight.idxmax()]
        rows.append(dict(strategy=arm,terminal_outside_weight=last.outside_weight,terminal_outside_cny=last.outside_weight*last.nav,
            peak_outside_weight=outside.outside_weight,peak_outside_date=outside.trade_date,
            terminal_missing_zero_loss_weight=last.zero_mark_loss_weight,terminal_missing_zero_loss_cny=last.missing_cny,
            peak_missing_zero_loss_weight=missing.zero_mark_loss_weight,peak_missing_zero_loss_date=missing.trade_date,
            peak_missing_zero_loss_cny=missing.missing_cny))
    pd.DataFrame(rows).to_csv(output/'bounds.csv',index=False)
    report=dict(scope='conservative exposure bounds, not an economic valuation or loss forecast',
        outside='Includes still-quoted former constituents permitted to remain but not be increased; not all are unresolved claims.',
        missing='Zero all held positions with missing return comparisons; carry policy leaves this CNY exposure unchanged that day.',
        bounds_overlap_and_must_not_be_added=True,execution_admitted=False,economic_claim_values_certified=False,
        daily_sha256=digest(study/'daily.csv'),parent_manifest_sha256=digest(study/'manifest.json'),
        source_sha256=digest(Path(__file__)),bounds_sha256=digest(output/'bounds.csv'))
    (output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();run(a.study,a.output)
