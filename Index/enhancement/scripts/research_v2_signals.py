"""Development-only return-unit signal tools. Training requires an exact registry pin.

This module performs no I/O, fitting or strategy evaluation on import. Fixed v1
artifacts are inputs only; the caller owns new private outputs and provenance.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

BASE_COLUMNS=[f'x{i:02d}' for i in range(1,19)]
HGB_PARAMETERS=dict(loss='squared_error',learning_rate=.05,max_iter=100,max_leaf_nodes=15,
    min_samples_leaf=200,l2_regularization=10,max_bins=63,early_stopping=False,random_state=42)
CANDIDATES={
    'N0':dict(features='base',target='raw_matched_price',learner='hgb'),
    'N1':dict(features='base',target='raw',learner='hgb'),
    'N2':dict(features='base',target='price_residual',learner='hgb'),
    'N3':dict(features='base',target='price_residual_risk',learner='hgb'),
    'N4':dict(features='rich',target='price_residual',learner='hgb'),
    'N5':dict(features='rich',target='price_residual',learner='ridge'),
    'N6':dict(features='rich',target='price_residual',learner='oof_simplex'),
}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def development_only(frame):
    if not frame.trade_date.between('2016-01-01','2024-12-31').all():
        raise ValueError('This module accepts 2016–2024 development rows only')
    if frame.duplicated(['trade_date','security_id']).any():raise ValueError('Duplicate security/date')
    if not frame.feature_date.lt(frame.trade_date).all():raise ValueError('Feature clock violation')


def date_weights(dates):
    s=pd.Series(np.asarray(dates));counts=s.groupby(s,sort=False).transform('size')
    return (len(s)/(s.nunique()*counts)).to_numpy(float)


def training_mask(frame,fit_date,minimum_years=2):
    development_only(frame);year=int(fit_date[:4]);first=max(2016,year-4)
    if year-first<minimum_years:raise ValueError('At least two complete training years required')
    known=frame.label_known.fillna('')
    return (frame.trade_date.ge(f'{first}-01-01')&frame.trade_date.lt(fit_date)&
      frame.is_train_anchor&frame.x_eligible&np.isfinite(frame.target)&known.ne('')&known.lt(fit_date))


def market_proxy(full_quotes):
    """Contemporaneous full-source mean, BEFORE any feature-universe selection."""
    q=full_quotes
    if not q.trade_date.between('2015-01-01','2024-12-31').all():raise ValueError('Quote scope')
    dates=pd.Index(sorted(q.trade_date.unique()));following=dict(zip(dates[:-1],dates[1:]))
    timely=q.available_date.le(q.trade_date.map(following).fillna(''))
    valid=timely&np.isfinite(q.reference_proxy_return)
    market=q.loc[valid].groupby('trade_date').reference_proxy_return.mean().reindex(dates)
    return market,timely


def price_context(features,full_quotes):
    """Past-only beta/vol and feature-date ranks, with no label dependency."""
    development_only(features);market,timely=market_proxy(full_quotes)
    dates=market.index;ids=pd.Index(sorted(features.security_id.unique()))
    # Population market already fixed: removing old delistings here cannot alter it.
    q=full_quotes.loc[full_quotes.security_id.isin(ids)].copy();gate=timely.loc[q.index]
    def grid(column):
        return q.assign(v=q[column].where(gate)).pivot(index='trade_date',columns='security_id',values='v').reindex(index=dates,columns=ids)
    ret=grid('reference_proxy_return');segment=grid('adjustment_segment')
    same=segment.eq(segment.shift(60));vol=ret.rolling(60,min_periods=60).std().where(same)
    variance=market.rolling(60,min_periods=60).var()
    beta=ret.rolling(60,min_periods=60).cov(market).div(variance.where(variance>1e-12),axis=0).where(same)
    di=dates.get_indexer(features.feature_date);si=ids.get_indexer(features.security_id)
    assert (di>=0).all() and (si>=0).all()
    c=features[['trade_date','feature_date','security_id']].copy()
    c['lag_volatility_60d']=vol.to_numpy()[di,si];c['beta_raw_60d']=beta.to_numpy()[di,si]
    c['price_context_eligible']=np.isfinite(c.beta_raw_60d)&np.isfinite(c.lag_volatility_60d)&c.lag_volatility_60d.gt(0)
    c['price_context_date']=c.feature_date;c['beta_rank']=np.nan
    eligible=features.x_eligible.to_numpy(bool)&c.price_context_eligible.to_numpy(bool)
    sample=c.loc[eligible,'beta_raw_60d'];groups=sample.groupby(c.loc[eligible,'trade_date'])
    ranks=2*(groups.rank(method='average')-1)/(groups.transform('count')-1)-1
    c.loc[eligible,'beta_rank']=ranks.fillna(0)
    return c


def target_values(mature_training,kind):
    """OLS projection is fitted only within each supplied mature train date."""
    q=mature_training;raw=q.target.astype(float)
    if kind=='raw':return raw.copy()
    if kind not in {'raw_matched_price','price_residual','price_residual_risk'}:raise ValueError('Unregistered target')
    gate=q.price_context_eligible&np.isfinite(q.beta_rank)&np.isfinite(q.x07)&np.isfinite(q.x14)
    if kind=='raw_matched_price':return raw.where(gate)
    y=pd.Series(np.nan,index=q.index,dtype=float)
    for _,g in q.loc[gate].groupby('trade_date',sort=True):
        z=np.column_stack([np.ones(len(g)),g.beta_rank,g.x07,g.x14])
        u=g.target.to_numpy(float);y.loc[g.index]=u-z@np.linalg.lstsq(z,u,rcond=None)[0]
    if kind=='price_residual_risk':y/=np.sqrt(5.)*q.lag_volatility_60d
    return y


def return_units(prediction,frame,target_kind):
    p=np.asarray(prediction,float).copy()
    if target_kind=='price_residual_risk':p*=np.sqrt(5.)*frame.lag_volatility_60d.to_numpy(float)
    return p


def basket_alpha(prediction,eligible):
    """Native return predictions, without another center/rank/SD transform."""
    p=np.asarray(prediction,float);ok=np.asarray(eligible,bool)&np.isfinite(p)
    if (np.asarray(eligible,bool)&~np.isfinite(p)).any():raise FloatingPointError('Eligible model prediction is nonfinite')
    out=np.zeros(len(p));out[ok]=p[ok]
    return out,~ok


def registry_gate(path,expected_sha256):
    if not expected_sha256 or digest(path)!=expected_sha256:raise PermissionError('Root-locked registry SHA required')
    registry=json.loads(Path(path).read_text())
    if registry.get('training_authorized') is not True:raise PermissionError('Training not registered')
    if registry.get('scope_last')!='2024-12-31' or registry.get('scope_first')!='2016-01-01':raise ValueError('Development scope')
    if registry.get('hgb_parameters')!=HGB_PARAMETERS:raise ValueError('Fixed HGB parameters changed')
    if registry.get('ridge_alpha_per_row')!=.001:raise ValueError('Fixed Ridge penalty changed')
    if registry.get('candidates')!=CANDIDATES:raise ValueError('Finite seven-mechanism batch changed')
    sets=registry.get('feature_sets',{});base=sets.get('base',BASE_COLUMNS)
    if base!=BASE_COLUMNS:raise ValueError('The 18-feature control definition changed')
    rich=sets.get('rich')
    if not rich or len(rich)!=len(set(rich)):raise ValueError('Explicit unique rich feature columns required')
    return registry


@dataclass
class AnnualSignal:
    model: object
    candidate: str
    columns: list
    target_kind: str
    fit_date: str
    training_first: str
    training_last: str
    last_label_known: str
    training_rows: int
    registry_sha256: str


def fit_annual(frame,candidate,year,registry_path,registry_sha256):
    """Callable only after root registration; no automatic search or outer-Y reads."""
    registry=registry_gate(registry_path,registry_sha256)
    if candidate not in CANDIDATES or candidate in {'N1','N6'}:raise ValueError('N1 uses frozen predictions; N6 uses the separate OOF simplex')
    if not 2018<=year<=2024:raise ValueError('Only early OOF2018/19 and outer2020–24')
    fit_date=f'{year}-01-01';spec=CANDIDATES[candidate]
    columns=list(registry['feature_sets'].get(spec['features'],BASE_COLUMNS))
    q=frame.loc[training_mask(frame,fit_date)].copy()
    q['fit_target']=target_values(q,spec['target'])
    usable=np.isfinite(q.fit_target)&np.isfinite(q[columns]).all(axis=1)
    q=q.loc[usable].copy()
    if q.empty:raise ValueError('No mature training observations; do not invent labels')
    if spec['target']!='raw' and not q.price_context_date.eq(q.feature_date).all():raise ValueError('Price context clock')
    weights=date_weights(q.trade_date)
    if spec['learner']=='hgb':
        from sklearn.ensemble import HistGradientBoostingRegressor
        model=HistGradientBoostingRegressor(**HGB_PARAMETERS)
    else:
        from sklearn.linear_model import Ridge
        model=Ridge(alpha=len(q)*.001,fit_intercept=True,solver='cholesky')
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):model.fit(q[columns].to_numpy(float),q.fit_target.to_numpy(float),sample_weight=weights)
    return AnnualSignal(model,candidate,columns,spec['target'],fit_date,q.trade_date.min(),q.trade_date.max(),q.label_known.max(),len(q),registry_sha256)


def predict_annual(fitted,frame):
    development_only(frame)
    year=fitted.fit_date[:4]
    if not frame.trade_date.str.startswith(year).all():raise ValueError('Prediction must be in the fitted forward year')
    if not frame.trade_date.ge(fitted.fit_date).all() or not fitted.last_label_known<fitted.fit_date:raise ValueError('Annual fit clock')
    ok=frame.x_eligible.to_numpy(bool)&np.isfinite(frame[fitted.columns]).all(axis=1).to_numpy()
    if fitted.target_kind!='raw':ok&=frame.price_context_eligible.to_numpy(bool)
    raw=np.full(len(frame),np.nan)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        if ok.any():raw[ok]=fitted.model.predict(frame.loc[ok,fitted.columns].to_numpy(float))
    if not np.isfinite(raw[ok]).all():raise FloatingPointError('Eligible model produced nonfinite values')
    restored=return_units(raw,frame,fitted.target_kind)
    if not np.isfinite(restored[ok]).all():raise FloatingPointError('Return-unit restoration is nonfinite')
    out=frame[['trade_date','feature_date','security_id']].copy()
    out['raw_prediction_return']=restored;out['prediction_eligible']=ok;out['fallback_zero']=~ok
    out['model_fit_date']=fitted.fit_date;out['training_label_known_max']=fitted.last_label_known
    out['training_first']=fitted.training_first;out['candidate']=fitted.candidate
    out['target_units']='clipped_centered_open5d_simple_return' if fitted.target_kind in {'raw','raw_matched_price'} else 'price_style_residual_of_clipped_centered_open5d_simple_return'
    return out


def simplex_from_oof(oof,mature_labels,fit_date,registry_path,registry_sha256):
    """One scalar, no intercept/grid. OOF columns p_hgb/p_ridge are return units."""
    registry_gate(registry_path,registry_sha256);development_only(mature_labels)
    keys=['trade_date','security_id'];first=max(2018,int(fit_date[:4])-4)
    q=oof.loc[oof.trade_date.ge(f'{first}-01-01')&oof.trade_date.lt(fit_date)].copy()
    if not q.model_fit_date.eq(q.trade_date.str[:4]+'-01-01').all():raise ValueError('Not annual forward OOF')
    if not q.training_label_known_max.lt(q.model_fit_date).all():raise ValueError('OOF training label leak')
    labels=mature_labels.loc[training_mask(mature_labels,fit_date)].copy()
    labels['ensemble_target']=target_values(labels,'price_residual')
    q=q.merge(labels[keys+['ensemble_target','label_known']],on=keys,how='inner',validate='one_to_one')
    good=np.isfinite(q[['p_hgb','p_ridge','ensemble_target']]).all(axis=1)&q.label_known.lt(fit_date)
    q=q.loc[good]
    if q.empty:raise ValueError('No strictly mature forward OOF; cannot fit the registered blender')
    v=date_weights(q.trade_date);d=(q.p_hgb-q.p_ridge).to_numpy();y=(q.ensemble_target-q.p_ridge).to_numpy()
    denominator=float(v@(d*d));w=float(np.clip((v@(d*y))/denominator,0.,1.)) if denominator>0 else .5
    return dict(hgb_weight=w,ridge_weight=1-w,rows=len(q),dates=q.trade_date.nunique(),first=q.trade_date.min(),
      last=q.trade_date.max(),label_known_max=q.label_known.max(),fit_date=fit_date,denominator=denominator)


def mathematical_diagnostic(frame):
    """Ex-ante residual momentum/reversal/liquidity; diagnostic only, no new arm."""
    def rank(x):
        s=pd.Series(x);r=s.rank(pct=True);return (2*(r-r.mean())).fillna(0).to_numpy()
    output=pd.Series(np.nan,index=frame.index)
    for _,g in frame.loc[frame.x_eligible&frame.price_context_eligible].groupby('trade_date',sort=True):
        z=np.column_stack([np.ones(len(g)),g.beta_rank,g.x07,g.x14])
        momentum=g.x04.fillna(0).to_numpy();reversal=g.x01.fillna(0).to_numpy()
        rm=momentum-z@np.linalg.lstsq(z,momentum,rcond=None)[0]
        rr=reversal-z@np.linalg.lstsq(z,reversal,rcond=None)[0]
        liquidity=(g.x14-g.x16).fillna(0).to_numpy()/2
        output.loc[g.index]=(rank(rm)+rank(rr)+rank(liquidity))/3
    return output
