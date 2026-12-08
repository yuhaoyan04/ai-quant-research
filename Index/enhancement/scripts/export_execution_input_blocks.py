"""List known target-day execution input blocks without reading portfolio performance."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Use a new output file')
    audit=pd.read_csv(a.inputs/'market_quote_audit.csv');days=audit.loc[audit.unavailable_execution_inputs.gt(0),'trade_date'].tolist()
    context=pd.read_parquet(a.inputs/'contexts.parquet',columns=['trade_date','security_id'],filters=[('trade_date','in',days)])
    quotes=pd.read_parquet(a.inputs/'market.parquet',columns=['trade_date','security_id','qfq_status','trade_status','prior_adv','prior_volatility'],
                           filters=[('trade_date','in',days)])
    quotes=quotes.merge(context,on=['trade_date','security_id'],validate='one_to_one')
    valid=quotes.prior_adv.gt(0)&np.isfinite(quotes.prior_volatility)&quotes.prior_volatility.ge(0)
    if quotes.trade_date.max()>'2024-12-31':raise ValueError('Test outcomes forbidden')
    quotes.loc[~valid].to_csv(a.output,index=False)


if __name__=='__main__':main()
