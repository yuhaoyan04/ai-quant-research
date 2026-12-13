"""Costed, long-only factor-group accounts using the unchanged physical ledger.

Only signal scores differ from the reference. No evaluation Y is loaded by the
prediction path; failed attempts and their numerical retries are both retained.
"""
from __future__ import annotations
import argparse,json,multiprocessing,shutil,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from numpy.lib.format import open_memmap
from threadpoolctl import threadpool_limits
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from quant_research.research_review import freeze_plan
from quant_research.factor_group_signals_v107 import weight_matrix,score_groups
from quant_research.dated_cost_solver_v102 import solve as scaled_solve
from quant_research.dated_cost_weights_v100 import solve as native_solve
from quant_research.intraday_backtest import load_settings
from build_factors_v82 import save
import replay_dated_costs_v100 as dated

B=ROOT/'data/processed/a_share_factor_group_execution_v107'
STAGE=B/'development'
S=ROOT/'data/processed/a_share_final_evaluation_v88'
F=ROOT/'data/processed/a_share_research_v82'
PARENT=ROOT/'data/processed/a_share_reader_report_v106/delivery_release.json'
CONFIG=ROOT/'config/factor_group_execution_v107.yaml'
SCORES=None
MEMBERS=None
METADATA=None


def specifications():
    recipe=json.loads((ROOT/'data/processed/a_share_strategy_development_v101/candidate_recipe.json').read_text())
    membership=pd.read_csv(F/'factor_decile_membership.csv')
    jobs=[]
    for label in ['close5d','open5d']:
        template=dict(recipe['raw_receipt_specs'][label])
        template.pop('original_failed_id',None)
        for group in [0,*range(1,11)]:
            count=4 if group==0 else int((membership.label.eq(label)&membership.bin.eq(group)).sum())
            job=dict(template,id=f'factor107__{label}__G{group:02d}',name=f'factor_group_{group:02d}',
                comparison_group=group,signal_family='price_volume_rule' if group==0 else 'frozen_factor_group',
                model='price_volume_rule' if group==0 else 'signed_equal_factor_rank',borrow_rate=0.,
                input_factors=count,model_input_factors=count,
                numerical_solver='native' if label=='close5d' else 'scaled')
            jobs.append(job)
    return jobs


def prepare():
    global MEMBERS,METADATA
    B.mkdir(parents=True,exist_ok=True);STAGE.mkdir(exist_ok=True)
    parent=json.loads(PARENT.read_text())
    membership=F/'factor_decile_membership.csv'
    training_plan=F/'factor_decile_plan.json'
    require(sha256(membership)==parent['files'][str(membership.relative_to(ROOT))],'Frozen membership changed')
    require(sha256(training_plan)==parent['files'][str(training_plan.relative_to(ROOT))],'Frozen training rule changed')
    require(json.loads(training_plan.read_text())['fit_end_exclusive']=='2020-01-01','Training membership cutoff changed')
    MEMBERS=pd.read_csv(membership);METADATA=json.loads((S/'inputs/manifest.json').read_text())
    rank_path=S/'inputs/rank.npy';keys_path=S/'inputs/keys.parquet'
    for path in [rank_path,keys_path]:require(sha256(path)==parent['files'][str(path.relative_to(ROOT))],'Frozen feature input changed')
    names=METADATA['factor_columns'];rank=np.load(rank_path,mmap_mode='r')
    require(rank.shape==(METADATA['rows'],len(names)),'Full factor shape mismatch')
    score_path=B/'scores.npy';receipt=B/'scores_acceptance.json'
    if receipt.exists():
        require(sha256(score_path)==json.loads(receipt.read_text())['sha256'],'Prepared group scores changed')
    else:
        weights=np.column_stack([weight_matrix(MEMBERS,names,label) for label in ['close5d','open5d']])
        scores=open_memmap(score_path,mode='w+',dtype='float64',shape=(len(rank),20))
        with threadpool_limits(limits=4):
            for first in range(0,len(rank),50000):
                end=min(first+50000,len(rank));scores[first:end]=score_groups(rank[first:end],weights)
        scores.flush();del scores
        np.save(B/'group_weights.npy',weights)
        save(receipt,dict(status='PASS',sha256=sha256(score_path),rows=len(rank),columns=20,
            feature_sha256=sha256(rank_path),membership_sha256=sha256(membership),
            training_end_exclusive='2020-01-01',evaluation_y_loaded=False,
            source_sha256=sha256(ROOT/'src/quant_research/factor_group_signals_v107.py')))
    sources=[Path(__file__),CONFIG,PARENT,membership,training_plan,S/'market.parquet',S/'inputs/manifest.json',
        rank_path,keys_path,B/'scores.npy',B/'scores_acceptance.json',B/'group_weights.npy',
        ROOT/'src/quant_research/factor_group_signals_v107.py',ROOT/'scripts/replay_dated_costs_v100.py',
        ROOT/'scripts/replay_conditional_domain_v91.py',ROOT/'scripts/bind_development_v90.py',
        ROOT/'scripts/run_development_v89.py',ROOT/'scripts/replay_final_evaluation_engine_v88.py',
        ROOT/'src/quant_research/dated_cost_weights_v100.py',ROOT/'src/quant_research/dated_cost_solver_v102.py',
        ROOT/'src/quant_research/intraday_backtest.py',ROOT/'src/quant_research/account_audit_v89.py',
        ROOT/'config/final_evaluation_fees_v88.yaml',ROOT/'data/processed/a_share_strategy_development_v101/candidate_recipe.json']
    files={str(p.relative_to(ROOT)):sha256(p) for p in sources}
    plan=dict(specs=specifications(),files=files,classification='observed_development',
        parent_sha256=sha256(PARENT),only_signal_changes=True,independent_test=False,
        evaluation_y_used=False,no_parameter_search=True,no_winner_selection=True,
        numerical_retry='alternate native/scaled objective with original attempts retained',
        hooks=dict(predictions='run_factor_group_execution_v107.predictions',weights='replay_dated_costs_v100.weights'),
        protocol_sha256=sha256(CONFIG))
    freeze_plan(B/'plan.json',plan)
    freeze_plan(STAGE/'plan.json',dict(specs=plan['specs'],implementation_and_forecast_files=files,
        parent_plan_sha256=sha256(B/'plan.json'),mode='development',no_evaluation_label_mask=True))
    domain=B/'development_domain.npy'
    if not domain.exists():shutil.copyfile(dated.D/'development_domain.npy',domain)
    require(sha256(domain)==sha256(dated.D/'development_domain.npy'),'Unused binding domain differs')
    print('Registered',len(plan['specs']),'same-period physical accounts; no evaluation labels loaded',flush=True)


def predictions(spec):
    if spec['comparison_group']==0:return dated.predictions(spec)
    group=int(spec['comparison_group']);column=(0 if spec['label']=='close5d' else 10)+group-1
    out={}
    for day,sl in dated.logic.physical.CTX['slices'].items():
        if str(day)<spec['cut']:continue
        values=np.asarray(SCORES[sl,column],float)
        ids=dated.replay.KEYS.security_id.iloc[sl].to_numpy()
        require(len(ids)==len(values) and np.isfinite(values).all(),'Group score/key alignment')
        order=np.lexsort((ids,-values));out[day]=[(str(ids[i]),float(values[i])) for i in order]
    return out


def write_trace(path,value):
    if path.name=='receipt.json':
        value['factor_group_protocol_sha256']=sha256(B/'plan.json')
        value['factor_group_membership_sha256']=sha256(F/'factor_decile_membership.csv')
        value['factor_group_replay_source_sha256']=sha256(Path(__file__))
        value['evaluation_y_used']=False
    dated._write_trace_before_receipt(path,value)


def initialize():
    global SCORES
    dated.replay.B=B;dated.replay.MODE='development';dated.replay.STAGE=STAGE
    dated.replay.setup('development',STAGE)
    SCORES=np.load(B/'scores.npy',mmap_mode='r')
    dated.logic.physical.predictions_for=predictions
    dated.logic.physical.portfolio_weights=dated.weights
    dated.FEE_SCHEDULE=load_settings(ROOT/'config/final_evaluation_fees_v88.yaml',slippage='vwap_with_impact').fees
    dated.ORIGINAL_WRITER=dated.logic.physical.write_json
    dated.logic.physical.write_json=write_trace


def one_attempt(spec):
    started=time.time()
    dated.solve=native_solve if spec['numerical_solver']=='native' else scaled_solve
    result=dated.one(spec)
    folder=STAGE/'physical/accounts'/spec['id']
    nav=pd.read_parquet(folder/'nav.parquet')
    events=pd.read_parquet(folder/'events.parquet')
    submitted=events.loc[events.kind.isin(['long_buy','long_sell'])&events.requested.gt(0)]
    require((submitted.filled>=0).all() and (submitted.filled<=submitted.requested).all(),'Invalid partial-fill quantities')
    clock='open' if spec['label']=='open5d' else 'close'
    quotes=np.array([dated.logic.physical.CTX['markets'][clock][r.trade_date][r.security_id].decision_quote for r in submitted.itertuples()],float)
    require(np.isfinite(quotes).all() and (quotes>0).all(),'Missing known order quote')
    requested=float(quotes@submitted.requested.to_numpy());filled=float(quotes@submitted.filled.to_numpy())
    fills=pd.read_parquet(folder/'fills.parquet')
    result.update(group=spec['comparison_group'],folder=str(folder.relative_to(ROOT)),
        elapsed_seconds=time.time()-started,total_return=float(nav.nav.iloc[-1]/1e8-1),
        requested_order_count=int(nav.orders.sum()),filled_order_count=int(nav.fills.sum()))
    result.update(submitted_order_events=len(submitted),partial_order_events=int(((submitted.filled>0)&(submitted.filled<submitted.requested)).sum()),
        unfilled_order_events=int(submitted.filled.eq(0).sum()),requested_notional_at_known_quotes=requested,
        filled_notional_at_known_quotes=filled,fill_notional_ratio=filled/requested if requested>0 else None,
        commission_total=float(fills.commission.sum()),stamp_total=float(fills.stamp.sum()),transfer_total=float(fills.transfer.sum()),
        handling_in_commission=float(fills.handling.sum()),regulatory_in_commission=float(fills.regulatory.sum()))
    if spec['comparison_group']==0:
        original=json.loads((ROOT/'data/processed/a_share_strategy_development_v101/candidate_recipe.json').read_text())
        # Locate the previously sealed reference from the existing metrics index.
        metrics=pd.read_csv(ROOT/'data/processed/a_share_strategy_development_v101/all_trial_metrics.csv')
        row=metrics.loc[metrics.group.eq(original['group'])&metrics.stage.eq('development')&metrics.label.eq(spec['label'])].iloc[0]
        reference=pd.read_parquet(ROOT/row.folder/'nav.parquet')
        columns=['nav','cash','return','fees','slippage','overnight_pnl','intraday_pnl','corporate_action_pnl']
        error=float(np.max(abs(nav[columns].to_numpy()-reference[columns].to_numpy())))
        require(error==0.,'Same-signal reference failed exact replay: '+str(error))
        result['reference_maximum_error']=error
    save(folder/'group_acceptance.json',result)
    return result


def one(spec):
    try:return one_attempt(spec)
    except Exception as exc:
        message=f'{type(exc).__name__}: {exc}'
        save(STAGE/'failed_attempts'/f'{spec["id"]}.json',dict(spec=spec,error=message,traceback=traceback.format_exc()))
        if not any(token in message for token in ['Dated-cost','KKT','certificate','SolverError']):raise
        retry=dict(spec,id=spec['id']+'__numerical_retry',original_failed_id=spec['id'],
            numerical_solver='scaled' if spec['numerical_solver']=='native' else 'native')
        print('Retain numerical attempt and retry same economic objective:',spec['id'],flush=True)
        return one_attempt(retry)


def main(workers,scope):
    require(__debug__,'Physical ledger assertions must remain enabled')
    prepare();initialize()
    jobs=specifications()
    if scope=='controls':jobs=[s for s in jobs if s['comparison_group']==0]
    elif scope=='groups':jobs=[s for s in jobs if s['comparison_group']>0]
    rows=[];failures=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(one,s):s for s in jobs}
        for future in as_completed(futures):
            s=futures[future]
            try:
                row=future.result();rows.append(row)
                print('ACCOUNT AUDITED',len(rows),'/',len(jobs),s['label'],'G'+str(s['comparison_group']),
                    'Sharpe',row['sharpe'],'gross',row['mean_gross'],'seconds',row['elapsed_seconds'],flush=True)
            except Exception as exc:
                failures.append(dict(id=s['id'],error=repr(exc)));print('ACCOUNT RETAINED FOR REVIEW',failures[-1],flush=True)
            save(STAGE/f'progress_{scope}.json',dict(rows=rows,failures=failures,planned=len(jobs)))
    pd.DataFrame(rows).to_csv(STAGE/f'metrics_{scope}.csv',index=False)
    save(STAGE/f'acceptance_{scope}.json',dict(status='PASS' if not failures else 'REQUIRES_REVIEW',
        rows=rows,failures=failures,planned=len(jobs),checked=len(rows),no_parameter_search=True))
    require(not failures,'Incomplete accounts preserved; no partial result publication')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=6);p.add_argument('--scope',choices=['controls','groups','all'],default='all')
    args=p.parse_args();main(args.workers,args.scope)
