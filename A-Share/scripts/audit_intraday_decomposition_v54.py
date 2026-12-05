"""Full daily overnight/open-to-close check, independent of label builder."""
import numpy as np
import pandas as pd
from build_audited_data_v48 import P
from quant_research.research_review import digest
from fit_rich_factor_study import write_json


def run():
    f=pd.read_parquet(P/'history.parquet',columns=['security_id','trade_date','session_id','observed_trade','open','close','qfq_log_scale','qfq_segment_start_session'])
    f=f.loc[f.trade_date.ge('2010-01-01')].sort_values(['security_id','trade_date']).reset_index(drop=True)
    prior=f.shift()
    same=(f.security_id.eq(prior.security_id) & f.session_id.sub(prior.session_id).eq(1)
          & f.qfq_segment_start_session.notna() & f.qfq_segment_start_session.eq(prior.qfq_segment_start_session))
    ratio=np.exp(f.qfq_log_scale-prior.qfq_log_scale)
    good=(same & f.observed_trade & prior.observed_trade.fillna(False).astype(bool)
          & f.open.gt(0) & prior.close.gt(0) & np.isfinite(ratio))
    expected_overnight=(f.open/prior.close*ratio-1).where(good)
    expected_intraday=(f.close/f.open-1).where(f.observed_trade & f.open.gt(0) & f.close.gt(0))
    labels=pd.concat([pd.read_parquet(P/f'daily/year={y}/data.parquet',columns=['security_id','trade_date','close_to_open','open_to_close']) for y in range(2010,2025)],ignore_index=True)
    labels=f[['security_id','trade_date']].merge(labels,on=['security_id','trade_date'],validate='one_to_one')
    np.testing.assert_allclose(labels.close_to_open,expected_overnight,atol=1e-12,rtol=0,equal_nan=True)
    np.testing.assert_allclose(labels.open_to_close,expected_intraday,atol=1e-12,rtol=0,equal_nan=True)
    total=(f.close/prior.close*ratio-1).where(good)
    np.testing.assert_allclose((1+labels.close_to_open)*(1+labels.open_to_close)-1,total,atol=1e-12,rtol=0,equal_nan=True)
    write_json(P/'decomposition_acceptance.json',dict(passed=True,rows=len(f),overnight_valid=int(good.sum()),definition='Old inventory earns prior official close to open; post-fill inventory earns intraday mark-to-close. Fill-price offsets and fees enter account PnL once.',holdout_accessed=False,source_sha256=digest(__file__)))
    print('Daily overnight/intraday decomposition verified',len(f),flush=True)


if __name__=='__main__':
    run()
