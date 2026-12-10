"""Frozen mature-label risk levels for the prespecified old-signal factorial.

--check reads this self-contained public aggregate package only, never quote partitions.
"""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
NAME='mature-oldsignal-risk-scale-20261210-v1'
SOURCE=ROOT/'analysis/price-only-adjusted-risk-calibration-20261210-v1'
RISK=ROOT/'analysis/fresh-adjusted-risk-20261210-v5'
QUOTES=ROOT/'data/causal-adjusted-quotes-20261210-v1'
PRIOR,MINIMUM,LOOKBACK=26,13,364


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def next_sessions(calendar):
    calendar=pd.Index(calendar,dtype='object')
    if not calendar.is_unique or not calendar.is_monotonic_increasing:raise ValueError('Unique ascending calendar required')
    if len(calendar)<2 or calendar.min()<'2019-01-01' or calendar.max()>'2024-12-31':raise ValueError('Calendar crosses declared development boundary')
    return dict(zip(calendar[:-1],calendar[1:]))


def prepare_reference(frame,calendar):
    q=frame.loc[frame.book.eq('active')&frame.model.eq('fresh'),['trade_date','label_end','book','model','forecast_variance','realized_variance']].copy()
    if q.trade_date.duplicated().any():raise ValueError('Duplicate active/fresh reference window')
    if not (np.isfinite(q[['forecast_variance','realized_variance']]).all(axis=None) and q[['forecast_variance','realized_variance']].gt(0).all(axis=None)):raise ValueError('Positive reference variances required')
    if not q.trade_date.between('2020-01-01','2024-12-31').all() or not q.label_end.between('2020-01-01','2024-12-31').all():raise ValueError('Reference boundary crossed')
    if not q.label_end.ge(q.trade_date).all():raise ValueError('Inverted forward label')
    q['label_available_date']=q.label_end.map(next_sessions(calendar))
    return q.sort_values('trade_date').reset_index(drop=True)


def strict_scale(reference,trade_date,risk_date):
    cutoff=str((pd.Timestamp(trade_date)-pd.Timedelta(days=LOOKBACK)).date())
    eligible=reference.loc[reference.trade_date.ge(cutoff)&reference.trade_date.lt(trade_date)&
        reference.label_end.lt(risk_date)&reference.label_available_date.notna()&reference.label_available_date.lt(trade_date)]
    n=len(eligible);vf=float(eligible.forecast_variance.sum());vr=float(eligible.realized_variance.sum())
    ratio=vr/vf if n else 1.
    k=(PRIOR+n*ratio)/(PRIOR+n) if n>=MINIMUM else 1.
    if not np.isfinite(k) or k<=0:raise ValueError('Nonpositive variance scale')
    last_end='' if not n else str(eligible.label_end.max())
    available='' if not n else str(eligible.label_available_date.max())
    return dict(trade_date=trade_date,risk_date=risk_date,k=k,n=n,train_n=n,warmup=n<MINIMUM,
                last_label_end=last_end,last_available_date=available,label_available_max=available,
                sumVr=vr,sumVf=vf,realsum=vr,forecastsum=vf,pooled_variance_ratio=ratio)


def build_scales(reference,decisions):
    return pd.DataFrame([strict_scale(reference,row.trade_date,row.risk_date) for row in decisions.itertuples(index=False)])


def scale_risk_arrays(root,d,k):
    """Only covariance level changes; caller retains original beta/industry arrays."""
    if not np.isfinite(k) or k<=0:raise ValueError('Positive finite variance multiplier required')
    if k==1.:return root,d  # Preserve exact original arrays for controls/warmup.
    return np.asarray(root)*np.sqrt(k),np.asarray(d)*k


def check(public):
    m=json.loads((public/'manifest.json').read_text())
    for name,sha in m['public_files_sha256'].items():assert digest(public/name)==sha,name
    p=json.loads((public/'protocol.json').read_text())
    calendar=pd.read_csv(public/'calendar_2019_2024.csv',dtype=str).trade_date
    successor=next_sessions(calendar);positions={d:i for i,d in enumerate(calendar)}
    source=pd.read_csv(public/'source_paired_forecasts.csv',float_precision='round_trip')
    reference=pd.read_csv(public/'reference_windows.csv',keep_default_na=False,float_precision='round_trip')
    original=source.loc[source.book.eq('active')&source.model.eq('fresh'),['trade_date','label_end','book','model','forecast_variance','realized_variance']].sort_values('trade_date').reset_index(drop=True)
    pd.testing.assert_frame_equal(reference[original.columns].reset_index(drop=True),original,check_exact=True)
    assert reference.book.eq('active').all() and reference.model.eq('fresh').all()
    assert reference.label_available_date.eq(reference.label_end.map(successor).fillna('')).all()
    assert all(positions[r.label_end]-positions[r.trade_date]==19 for r in reference.itertuples())
    coverage=pd.read_csv(public/'base_risk_coverage.csv');scales=pd.read_csv(public/'risk_scale.csv',keep_default_na=False,float_precision='round_trip')
    assert len(scales)==257 and scales.trade_date.tolist()==coverage.trade_date.tolist()
    assert scales.risk_date.tolist()==coverage.risk_date.tolist()
    for row in scales.itertuples(index=False):
        assert calendar.iloc[positions[row.trade_date]-1]==row.risk_date
        cutoff=str((pd.Timestamp(row.trade_date)-pd.Timedelta(days=LOOKBACK)).date())
        # Independent explicit-row implementation, not the generator's pandas mask.
        eligible=[r for r in reference.itertuples(index=False) if cutoff<=r.trade_date<row.trade_date and r.label_end<row.risk_date and r.label_available_date and r.label_available_date<row.trade_date]
        n=len(eligible);vf=math.fsum(r.forecast_variance for r in eligible);vr=math.fsum(r.realized_variance for r in eligible)
        ratio=vr/vf if n else 1.;k=(26+n*ratio)/(26+n) if n>=13 else 1.
        assert row.n==row.train_n==n and bool(row.warmup)==(n<13)
        np.testing.assert_allclose([row.k,row.sumVr,row.sumVf,row.pooled_variance_ratio],[k,vr,vf,ratio],rtol=1e-12,atol=1e-18)
        assert row.realsum==row.sumVr and row.forecastsum==row.sumVf
        assert row.last_label_end==('' if not n else max(r.label_end for r in eligible))
        assert row.last_available_date==row.label_available_max==('' if not n else max(r.label_available_date for r in eligible))
        if n:assert row.last_available_date<row.trade_date and row.last_label_end<row.risk_date
    assert digest(public/'source_paired_forecasts.csv')==p['input_sha256']['paired_forecasts']
    assert digest(public/'base_risk_coverage.csv')==p['input_sha256']['base_coverage']
    print(json.dumps(dict(passed=True,mode='public-only independent scale arithmetic and strict clock verification',private_inputs_opened=0,decisions=len(scales),source_book='active',source_model='fresh',covariance_or_strategy_replayed=False,holdout_accessed=False),indent=2))


def build(public):
    if public.exists():raise FileExistsError('Choose a fresh immutable package directory')
    public.mkdir(parents=True)
    cm=json.loads((SOURCE/'manifest.json').read_text());rm=json.loads((RISK/'manifest.json').read_text())
    paired=SOURCE/'paired_forecasts.csv';coverage=RISK/'coverage.csv'
    assert digest(paired)==cm['files_sha256']['paired_forecasts.csv']
    assert digest(coverage)==rm['files_sha256']['coverage.csv']
    assert cm['upstream_risk_manifest_sha256']==digest(RISK/'manifest.json')
    protocol=dict(scope='Prespecified scalar risk-level calibration for the old-signal 2x2 experiment',
        training_reference_book='Previously frozen blend_optimized target minus matched passive_weekly target; constant signed active weights over each next 20-session reference-return window. Not a new candidate actual executed account.',
        source_book='active',source_model='fresh',reference_horizon_sessions=20,reference_window_includes_decision_session=True,variance_units='daily return variance, both forecast and realized; no extra factor of 20 or 252',lookback_calendar_days=364,
        minimum_mature_windows=13,prior_windows_toward_one=26,formula='k=(26+n*sum(realized_variance)/sum(raw_forecast_variance))/(26+n); if n<13 k=1',
        no_scale_clipping=True,parameter_search=False,
        strict_clock='label_available_date=next known development exchange session after label_end; require label_available_date<trade_date AND label_end<risk_date. label_available_date==risk_date is allowed.',
        reference_start_filter='Reference trade_date >= current trade_date minus 364 calendar days; current/future starts excluded.',
        calendar_source='Only trade_date columns from frozen quote partitions year=2019 through year=2024; never read 2025/2026 partitions or the unbounded inception calendar.',
        application='root_scaled=sqrt(k)*root_v5; d_scaled=k*d_v5; beta/industry/alpha/constraints unchanged. k=1 returns original arrays directly.',
        covariance_meaning='Equivalent F_scaled=k*F_v5 and D_scaled=k*D_v5; covariance level changes uniformly. Correlations and factor structure do not improve or change.',
        transfer_limitation='A scalar learned on one frozen reference book is only a testable transfer approximation for each whole executed candidate account. It is not calibrated from that candidate own live P&L and is not a realized-TE guarantee.',
        source_book_limitation='Reference target construction belongs to the earlier conditional legacy allocator; source risk audit pins those targets. The current scaling does not purify any upstream reference-book assumption.',
        overlapping_reference_windows=True,window_count_not_independent_sample_size=True,
        baseline_strategy='oldalpha_guarded',baseline_expected_active_sharpe=0.9573123012200625,
        baseline_reproduction_required_from_runner=True,baseline_strategy_replayed_here=False,
        base_risk_manifest_sha256=digest(RISK/'manifest.json'),base_risk_payload_sha256=rm['private_interfaces']['risk_contexts']['sha256'],
        source_calibration_manifest_sha256=digest(SOURCE/'manifest.json'),source_reference_target_sha256=next(v for k,v in cm['source_sha256'].items() if k.endswith('/targets.parquet')),
        source_fixed_book_descriptor=cm['fixed_active_book'],holdout_accessed=False,reserved_partitions_opened=0,
        models_trained=0,strategies_replayed=0,input_sha256=dict(paired_forecasts=digest(paired),base_coverage=digest(coverage)),source_sha256=digest(Path(__file__)))
    write(public/'protocol.json',protocol)
    quote_manifest=json.loads((QUOTES/'manifest.json').read_text());calendar=[];calendar_pins={}
    by_year={r['year']:r for r in quote_manifest['years']}
    for year in range(2019,2025):
        path=QUOTES/f'year={year}/data.parquet';sha=digest(path)
        assert sha==by_year[year]['sha256']
        dates=pd.read_parquet(path,columns=['trade_date']).trade_date.drop_duplicates().sort_values()
        assert dates.dt.year.eq(year).all() and len(dates)==by_year[year]['sessions']
        calendar.extend(dates.dt.strftime('%Y-%m-%d').tolist());calendar_pins[str(year)]=sha
    next_sessions(calendar)
    pd.DataFrame({'trade_date':calendar}).to_csv(public/'calendar_2019_2024.csv',index=False)
    shutil.copyfile(paired,public/'source_paired_forecasts.csv');shutil.copyfile(coverage,public/'base_risk_coverage.csv')
    shutil.copyfile(SOURCE/'manifest.json',public/'source_calibration_manifest.json');shutil.copyfile(RISK/'manifest.json',public/'base_risk_manifest.json')
    reference=prepare_reference(pd.read_csv(paired,float_precision='round_trip'),calendar)
    reference.to_csv(public/'reference_windows.csv',index=False)
    decisions=pd.read_csv(coverage,usecols=['trade_date','risk_date'])
    assert len(decisions)==257 and decisions.trade_date.max()<='2024-12-31'
    scales=build_scales(reference,decisions);scales.to_csv(public/'risk_scale.csv',index=False)
    write(public/'calendar_provenance.json',dict(quote_manifest_sha256=digest(QUOTES/'manifest.json'),partition_years=list(range(2019,2025)),partition_sha256=calendar_pins,sessions=len(calendar),first=calendar[0],last=calendar[-1],read_columns=['trade_date'],reserved_partitions_opened=0))
    matured=scales.loc[~scales.warmup]
    write(public/'summary.json',dict(scope=protocol['scope'],holdout_accessed=False,decisions=len(scales),reference_windows=len(reference),warmup_decisions=int(scales.warmup.sum()),first_scaled_decision=matured.trade_date.min(),
        min_k=float(scales.k.min()),max_k=float(scales.k.max()),mean_k=float(scales.k.mean()),maximum_train_n=int(scales.n.max()),
        maximum_used_label_end=scales.last_label_end.max(),maximum_used_available_date=scales.last_available_date.max(),
        source_book='active',source_model='fresh',reference_is_constant_fixed_book_not_actual_candidate=True,correlation_structure_changed=False,baseline_reproduction_performed_here=False))
    write(public/'manifest.json',dict(protocol='mature_oldsignal_risk_scale_v1',holdout_accessed=False,source_book='active',source_model='fresh',risk_scale_sha256=digest(public/'risk_scale.csv'),
        source_sha256=digest(Path(__file__)),test_source_sha256=digest(ROOT/'tests/test_mature_oldsignal_risk_scale.py'),files_sha256={'risk_scale.csv':digest(public/'risk_scale.csv')},public_files_sha256={p.name:digest(p) for p in public.iterdir() if p.is_file()}))
    check(public)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'analysis'/NAME);p.add_argument('--check',action='store_true');a=p.parse_args()
    check(a.output) if a.check else build(a.output)
