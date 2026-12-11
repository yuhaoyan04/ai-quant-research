"""Common-security terminal recovery sensitivity, not a strategy or acceptance gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from index_paths import ENHANCEMENT as ROOT

NAME='csi1000-research-v2-terminal-recovery-20261211-v1'
OUT=ROOT/'analysis'/NAME;PRIVATE=ROOT/'data'/NAME
STUDY=ROOT/'analysis/csi1000-research-v2-portfolios-20261211-v1'
BOOKS=ROOT/'data'/STUDY.name
CONFIG=ROOT/'analysis/csi1000-research-v2-protocol-20261211-v1'
PANEL=ROOT/'data/causal-adjusted-quotes-20261210-v1'
OLD,PASSIVE='hgb_mean_fast20','passive_weekly'


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def put(p,v):
    with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')


def common_ratio_bounds(known_n,known_r,unknown_n,unknown_r):
    """Exact box extrema via separable linear-fractional root certificates.

    One recovery vector multiplies both accounts. Strictly positive known_r
    rules out undefined denominator states. Pairwise extrema need not coincide
    across different pairs; each witness extends to one common global world.
    """
    a,b=np.asarray(unknown_n,float),np.asarray(unknown_r,float)
    if (a.ndim!=1 or a.shape!=b.shape or not np.isfinite(np.r_[known_n,known_r,a,b]).all()
        or known_n<0 or known_r<=0 or (a<0).any() or (b<0).any()):raise ValueError('Finite nonnegative marks and positive known reference required')
    scale=max(float(known_n+a.sum()),float(known_r+b.sum()),1.)
    kn,kr=known_n/scale,known_r/scale;x,y=a/scale,b/scale
    upper=float((kn+x.sum())/kr);results={}
    for label,minimum in [('minimum',True),('maximum',False)]:
        lo,hi=0.,upper
        for _ in range(100):
            q=(lo+hi)/2;v=x-q*y
            f=kn-q*kr+float(np.minimum(v,0).sum() if minimum else np.maximum(v,0).sum())
            if f>0:lo=q
            else:hi=q
        root=(lo+hi)/2
        recovery=((x-root*y)<0 if minimum else (x-root*y)>0).astype(float)
        ratio=float((known_n+a@recovery)/(known_r+b@recovery))
        if abs(ratio-root)>1e-11*max(1.,root):raise ArithmeticError('Fractional root/witness mismatch')
        results[label]=ratio
        results[label+'_witness_root_error']=abs(ratio-root)
        results[label+'_recovery']=recovery
    base=float((known_n+a.sum())/(known_r+b.sum()))
    assert results['minimum']<=base+1e-12 and base<=results['maximum']+1e-12
    results['base']=base
    return results


def annualized_relative(ratio,initial_ratio,sessions):
    if initial_ratio<=0 or sessions<=0 or ratio<0:raise ValueError('Invalid normalization')
    return float(np.expm1(252/sessions*np.log(ratio/initial_ratio))) if ratio>0 else -1.


def prepare():
    if OUT.exists() or PRIVATE.exists():raise FileExistsError('Fresh diagnostic destination required')
    registry=read(CONFIG/'registry.json');add=read(CONFIG/'calibration-addendum.json')
    arms=registry['economic_replay']['controls']+registry['economic_replay']['new_accounts']+add['extra_signals']
    assert len(set(arms))==12 and OLD in arms and PASSIVE in arms
    OUT.mkdir(parents=True);PRIVATE.mkdir(parents=True)
    sources=[Path(__file__),ROOT/'tests/test_terminal_common_recovery.py',CONFIG/'registry.json',CONFIG/'calibration-addendum.json']
    put(OUT/'protocol.json',dict(purpose='Terminal valuation sensitivity only; not a strategy, selection rule or acceptance criterion',
      arms=arms,terminal='2024-12-31',last_postfill='2024-12-30',quote_years_read=[2024],reserved_data_accessed=False,
      source_pins={str(p):digest(p) for p in sources},
      reconstruction='Dec30 postfill weight*NAV, Dec30 raw close/open where original execution marking mask is valid, then Dec31(1+reference_proxy_return); missing return preserves original carry mark, never modifies base',
      uncertain_or_unexecutable_assets='Global per-security terminal classification: absent/invalid reference_proxy_return(<=-1 or nonfinite), or not observed_trade, or not executable under date-model execution_eligible+validreference+knownST+positive open/close. Classified once for all accounts. A true observable price can still belong to the execution/information stress set.',
      category_overlap='No-valid-reference/no-observed-trade/execution-ineligible weights overlap and must not be added as unique assets. Union and overlapping weights/counts separately retained.',
      known='Cash plus all marked assets outside the declared unknown set',
      common_recovery='One same-security r_i in[0,1] shared by every account. Pairwise extrema separately optimized; no claim all extrema jointly attainable.',
      extrema='Fmin(q)=knownN-q*knownRef+sum(min(0,uN-q*uRef)); Fmax with max. Fixed100-step bisection and shared vertex witness.',
      pairs='Each nonpassive account versus passive and oldmean; oldmean-self identity retained as consistency control',
      annualization='(terminal_ratio/initial_NAV_ratio)^(252/full_common_return_sessions)-1',
      limitation='No change to orders, fees, raw data, published NAV, gates or timing of earlier cashflows. r_i is a terminal mark haircut, not an estimate of actual delisting recovery or settlement time.'))


def marking(q,ids):
    g=q.reindex(ids);r=g.reference_proxy_return.to_numpy(float);op=g.open.to_numpy(float);cl=g.close.to_numpy(float)
    ok=g.execution_eligible.eq(True).fillna(False).to_numpy(bool)&g.is_st.notna().to_numpy()&np.isfinite(r)&(op>0)&(cl>0)
    intra=np.divide(cl,op,out=np.ones(len(g)),where=ok)
    return intra,1+np.nan_to_num(r,nan=0.)


def terminal_status(q,ids):
    """Information/execution stress status, not a claim that observed prices are false."""
    t=q.reindex(ids);ref=t.reference_proxy_return.to_numpy(float)
    reference=np.isfinite(ref)&(ref>-1)
    tradable=t.execution_eligible.eq(True).fillna(False).to_numpy(bool)&reference&t.is_st.notna().to_numpy()&(t.open.to_numpy()>0)&(t.close.to_numpy()>0)
    observed=t.observed_trade.eq(True).fillna(False).to_numpy(bool)
    categories=dict(no_valid_reference=~reference,no_observed_trade=~observed,execution_ineligible=~tradable)
    union=np.logical_or.reduce(list(categories.values()))
    overlap=np.sum(np.asarray(list(categories.values()),int),axis=0)>1
    return union,categories,overlap


def run():
    protocol=read(OUT/'protocol.json')
    for p,h in protocol['source_pins'].items():assert digest(p)==h,p
    if list(PRIVATE.iterdir()):raise FileExistsError('Refuse to overwrite a diagnostic')
    # Do not inspect any worker or partial economic output before the final manifest.
    mf=read(STUDY/'manifest.json');assert mf['passed'] and mf['development_only']
    for f,h in mf['files_sha256'].items():assert digest(STUDY/f)==h,f
    summary=read(STUDY/'summary.json');arms=protocol['arms'];assert summary['arms']==arms
    quote_manifest=read(PANEL/'manifest.json');assert digest(PANEL/'manifest.json')=='23da6adfcc5e1d41458c0a63fe21807c4b9f6da1170d2ab52db40604c366c42d'
    qp=PANEL/'year=2024/data.parquet';assert digest(qp)==next(x['sha256'] for x in quote_manifest['years'] if x['year']==2024)
    q=pd.read_parquet(qp,columns=['trade_date','security_id','reference_proxy_return','execution_eligible','observed_trade','is_st','open','close'],
      filters=[('trade_date','>=',pd.Timestamp('2024-12-30'))])
    q.trade_date=q.trade_date.astype(str);assert set(q.trade_date)=={'2024-12-30','2024-12-31'}
    quote={d:g.set_index('security_id',verify_integrity=True) for d,g in q.groupby('trade_date')}
    daily=pd.read_csv(STUDY/'daily.csv',float_precision='round_trip');assert set(daily.strategy)==set(arms)
    terminal=[];account=[];source_parts={};initial={};sessions={}
    for arm in arms:
        ledger=daily.loc[daily.strategy.eq(arm)].sort_values('trade_date');assert len(ledger)==1212
        assert ledger.trade_date.iloc[-1]=='2024-12-31'
        initial[arm]=float(ledger.prior_stock_cny.iloc[0]+ledger.prior_cash_cny.iloc[0]);sessions[arm]=len(ledger)
        rel=f'plans/{arm}/2024/data.parquet';path=BOOKS/rel
        assert digest(path)==summary['private_parts_sha256'][rel];source_parts[rel]=digest(path)
        g=pd.read_parquet(path,filters=[('trade_date','=','2024-12-30')]).set_index('security_id',verify_integrity=True)
        assert g.postfill_nav_cny.nunique()==g.postfill_cash_cny.nunique()==1
        ids=g.index;values=g.postfill_weight.to_numpy()*float(g.postfill_nav_cny.iat[0])
        intra,_=marking(quote['2024-12-30'],ids);_,gross=marking(quote['2024-12-31'],ids)
        values=values*intra*gross;cash=float(g.postfill_cash_cny.iat[0]);last=ledger.iloc[-1]
        if (values<0).any() or cash<0:raise ValueError('Long-only terminal assets required')
        stock_error=abs(values.sum()-last.close_stock_cny);nav_error=abs(values.sum()+cash-last.nav)
        cash_error=abs(cash-last.post_trade_cash_cny)
        assert max(stock_error,nav_error,cash_error)<=1e-4,(arm,stock_error,nav_error,cash_error)
        assert last.buy_cny==last.sell_cny==last.fees_cny==0
        unknown,categories,overlap=terminal_status(quote['2024-12-31'],ids)
        terminal.append(pd.DataFrame(dict(strategy=arm,security_id=ids,value_cny=values,unknown=unknown)))
        u=float(values[unknown].sum());nav=float(values.sum()+cash)
        detail={}
        for label,mask in categories.items():
            detail[label+'_weight']=float(values[mask].sum()/nav);detail[label+'_positive_assets']=int(((values>0)&mask).sum())
        account.append(dict(strategy=arm,base_mark_nav_cny=nav,uncertain_or_unexecutable_value_cny=u,uncertain_or_unexecutable_weight=u/nav,
          uncertain_or_unexecutable_positive_assets=int(((values>0)&unknown).sum()),overlapping_category_weight=float(values[overlap].sum()/nav),overlapping_category_positive_assets=int(((values>0)&overlap).sum()),
          known_value_including_cash_cny=nav-u,cash_cny=cash,**detail,
          reconstructed_NAV_error_cny=float(nav_error),reconstructed_stock_error_cny=float(stock_error),reconstructed_cash_error_cny=float(cash_error)))
    positions=pd.concat(terminal,ignore_index=True)
    # The same security must have the same terminal status in every account.
    assert positions.groupby('security_id').unknown.nunique().max()==1
    positions.to_parquet(PRIVATE/'terminal_positions.parquet',index=False,compression='zstd')
    frame=positions.pivot(index='security_id',columns='strategy',values='value_cny').fillna(0.)
    unknown=positions.groupby('security_id').unknown.first().reindex(frame.index)
    assets=frame.loc[unknown];accounts=pd.DataFrame(account).set_index('strategy');bounds=[]
    for arm in [a for a in arms if a!=PASSIVE]:
        for reference in [PASSIVE,OLD]:
            n=accounts.loc[arm];r=accounts.loc[reference]
            a=assets[arm].to_numpy();b=assets[reference].to_numpy()
            result=common_ratio_bounds(n.known_value_including_cash_cny,r.known_value_including_cash_cny,a,b)
            normal=initial[arm]/initial[reference];assert sessions[arm]==sessions[reference]
            bounds.append(dict(candidate=arm,reference=reference,identity_control=arm==reference,sessions=sessions[arm],
              initial_NAV_ratio=normal,base_terminal_ratio=result['base'],minimum_terminal_ratio=result['minimum'],maximum_terminal_ratio=result['maximum'],
              base_annualized_relative=annualized_relative(result['base'],normal,sessions[arm]),
              minimum_annualized_relative=annualized_relative(result['minimum'],normal,sessions[arm]),maximum_annualized_relative=annualized_relative(result['maximum'],normal,sessions[arm]),
              shared_positive_uncertain_securities=int(((a>0)&(b>0)).sum()),uncertain_union_securities=int(((a>0)|(b>0)).sum()),
              shared_recovery_disagreement=0.,minimum_witness_root_error=result['minimum_witness_root_error'],maximum_witness_root_error=result['maximum_witness_root_error']))
    accounts.reset_index().to_csv(OUT/'accounts.csv',index=False,mode='x');pd.DataFrame(bounds).to_csv(OUT/'bounds.csv',index=False,mode='x')
    put(OUT/'receipt.json',dict(passed=True,study_manifest_sha256=digest(STUDY/'manifest.json'),source_sha256=digest(Path(__file__)),
      public_private_positions_exposed=False,new_strategy=False,new_selection_or_acceptance_rule=False,official_NAV_changed=False,
      source_parts_sha256=source_parts,quote_partition_sha256=digest(qp),accounts=len(arms),pairwise_bounds=len(bounds),
      maximum_NAV_reconstruction_error_cny=float(accounts.reconstructed_NAV_error_cny.max()),same_security_status_consistent=True,
      recovery_box=[0.,1.],recovery_shared_by_security=True,all_pairwise_extrema_jointly_claimed=False))
    put(OUT/'manifest.json',dict(passed=True,source_sha256=digest(Path(__file__)),study_manifest_sha256=digest(STUDY/'manifest.json'),
      private_files_sha256={'terminal_positions.parquet':digest(PRIVATE/'terminal_positions.parquet')},files_sha256={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for flag in ['prepare','run','check']:g.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if a.prepare:prepare()
    elif a.run:
        try:run()
        except BaseException:
            import traceback
            with (OUT/'failure.log').open('x') as f:f.write(traceback.format_exc())
            raise
    else:
        m=read(OUT/'manifest.json');assert m['passed'] and m['source_sha256']==digest(Path(__file__))
        for f,h in m['files_sha256'].items():assert digest(OUT/f)==h
        assert digest(STUDY/'manifest.json')==m['study_manifest_sha256'];print('PASS terminal common-recovery sensitivity')
