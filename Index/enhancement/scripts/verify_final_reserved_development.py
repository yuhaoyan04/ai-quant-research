"""Replay the four original funded accounts on frozen development targets only."""
import numpy as np
import pandas as pd

from final_reserved_inputs import DATA,ANALYSIS,OUT,PRIVATE,CARRY,DEV_END,Market,digest,read_json,put
from final_reserved_account import Account,step


def verify():
    original=DATA/'csi1000-adjusted-baseline-20261210-v7/weekly_benchmark.parquet'
    bm=pd.read_parquet(original,columns=['trade_date','security_id','benchmark_weight'])
    ids=pd.Index(sorted(bm.security_id.unique()))
    bs={str(day)[:10]:g.set_index('security_id').benchmark_weight.sort_index() for day,g in bm.groupby('trade_date')}
    market=Market(DATA/'causal-adjusted-quotes-20261210-v1',ids,range(2019,2025))
    plans={};expected={};decisions={}
    for arm,(pkg,oldarm) in CARRY.items():
        pub=ANALYSIS/pkg
        hashes=read_json(pub/'summary.json')['private_parts_sha256']
        fs=[]
        for year in range(2020,2025):
            f=f'plans/{oldarm}/{year}/data.parquet';p=DATA/pkg/f
            assert digest(p)==hashes[f]
            fs.append(pd.read_parquet(p,columns=['trade_date','security_id','target_weight']))
        plans[arm]={date:g.set_index('security_id').target_weight for date,g in pd.concat(fs).groupby('trade_date')}
        daily=pd.read_csv(pub/'daily.csv',float_precision='round_trip')
        expected[arm]=daily[daily.strategy.eq(oldarm)].set_index('trade_date')
        dec=pd.read_csv(pub/'decisions.csv')
        decisions[arm]=dec[dec.strategy.eq(oldarm)].set_index('trade_date').status
    accounts={a:Account(a,np.zeros(len(ids)),1e9) for a in CARRY}
    maxerr={a:{} for a in CARRY};exact={a:{} for a in CARRY}
    seed=pd.read_parquet(PRIVATE/'opening_state.parquet')
    sessions=market.calendar[(market.calendar>='2020-01-01')&(market.calendar<=DEV_END)]
    assert len(sessions)==1212 and len(bs)==257
    for day in sessions:
        op=market.opening(day)
        if day in bs:
            b=bs[day];stamp=market.calendar[market.calendar.get_loc(day)-1];ex=market.execution(stamp,op[4])
        for a,ac in accounts.items():
            args=None
            if day in bs:
                w=plans[a][day].reindex(ids).fillna(0).to_numpy()
                args=(w,decisions[a].loc[day],{},None,ex,None,1,1,stamp)
            row,*_=step(ac,ids,day,op,b,args)
            ref=expected[a].loc[day]
            for col,val in row.items():
                if col in ('trade_date','strategy'):continue
                diff=abs(val-ref[col])
                maxerr[a][col]=max(diff,maxerr[a].get(col,0.))
                exact[a][col]=exact[a].get(col,0)+int(val==ref[col])
                assert diff<=(1e-4 if col.endswith('_cny') or col=='nav' else 1e-12),(a,day,col,diff)
    for a,ac in accounts.items():
        s=seed.loc[seed.strategy.eq(a)].set_index('security_id')
        assert np.max(np.abs(s.stock_cny.reindex(ids).fillna(0).to_numpy()-ac.holdings))<1e-4
        assert abs(s.cash_cny.iat[0]-ac.cash)<1e-4
    result=dict(passed=True,sessions=1212,decisions=257,accounts=4,max_abs_error=maxerr,
        bitwise_equal_session_counts=exact,source_basket_sha256=digest(original),economic_holdout_started=False)
    if (OUT/'development_replay.json').exists():
        assert read_json(OUT/'development_replay.json')==result
    else:put(OUT/'development_replay.json',result)
    for arm in CARRY:
        assert all(n==1212 for n in exact[arm].values()),'Full-precision frozen ledger differs'
    exact_state=pd.concat([pd.DataFrame({'strategy':arm,'security_id':ids,'stock_cny':ac.holdings,'cash_cny':ac.cash})
        for arm,ac in accounts.items()],ignore_index=True)
    path=PRIVATE/'replayed_opening_state.parquet'
    if path.exists():pd.testing.assert_frame_equal(pd.read_parquet(path),exact_state,check_exact=True)
    else:exact_state.to_parquet(path,index=False,compression='zstd')
    receipt=dict(passed=True,private_state_sha256=digest(path),development_replay_sha256=digest(OUT/'development_replay.json'),
        separate_final_two_session_reconstruction_sha256=digest(OUT/'opening_state.json'),
        stock_cash_source='Full 1212-session four-account target replay; every float in every old daily row exact.')
    if (OUT/'opening_state_certified.json').exists():assert read_json(OUT/'opening_state_certified.json')==receipt
    else:put(OUT/'opening_state_certified.json',receipt)
