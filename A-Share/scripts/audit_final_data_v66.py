"""Independent endpoint arithmetic, imputation, and fit-maturity checks; no NAV."""
import json
import numpy as np,pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest,freeze_plan
from quant_research.close1d_preprocessing import impute_screened_day,transform_day
from fit_rich_factor_study import write_json
P=ROOT/'data/processed/a_share_final_holdout_v66'


def main():
    release=json.loads((P/'daily_final/manifest.json').read_text());assert release['historical_2024_all61_reproduced']
    names=json.loads((P/'final_evaluation/inputs/manifest.json').read_text())['factor_columns']
    f=pd.concat([pd.read_parquet(P/f'daily_final/year={y}/data.parquet') for y in [2025,2026]],ignore_index=True)
    assert not f.duplicated(['security_id','trade_date']).any()
    w=pd.read_parquet(P/'windows/raw_windows.parquet',filters=[('clock','=','close')])
    f=f.merge(w[['security_id','trade_date','close','shares','amount','quote_valid','trades_valid']],
        on=['security_id','trade_date'],validate='one_to_one',how='left',suffixes=('','_tail'))
    good=f.quote_valid.fillna(False)&f.trades_valid.fillna(False)&f.shares.gt(0)&f.amount_tail.gt(0)
    f['tail_close']=f.close_tail.where(good);f['tail_vwap']=(f.amount_tail/f.shares).where(good)
    f=f.set_index(['security_id','trade_date']);labels=pd.read_parquet(P/'final_evaluation/labels.parquet')
    days=pd.read_parquet(ROOT/'data/a_share_full/calendar.parquet')
    cal=pd.DatetimeIndex(pd.to_datetime(days.loc[days.is_open.astype(str).eq('1'),'cal_date'])).sort_values()
    cal=cal[cal<pd.Timestamp('2026-11-26')];idx=cal.get_indexer(labels.trade_date);assert (idx>=0).all()
    def shifted(offset):
        q=idx+offset;out=np.full(len(q),np.datetime64('NaT','ns'));ok=(q>=0)&(q<len(cal));out[ok]=cal.to_numpy()[q[ok]];return out
    def at(offset):
        k=pd.MultiIndex.from_arrays([labels.security_id,shifted(offset)],names=f.index.names)
        return f.reindex(k).reset_index(drop=True)
    entry=at(1);signal=at(0);checks=[]
    np.testing.assert_array_equal(labels.entry_date.to_numpy(),shifted(1))
    for horizon in [1,5]:
        end=at(horizon+1);known=shifted(horizon+2)
        np.testing.assert_array_equal(labels[f'exit{horizon}d_date'].to_numpy(),shifted(horizon+1))
        np.testing.assert_array_equal(labels[f'label{horizon}d_known_date'].to_numpy(),known)
        valid=signal.observed_trade.fillna(False).to_numpy(bool)&entry.observed_trade.fillna(False).to_numpy(bool)&end.observed_trade.fillna(False).to_numpy(bool)
        valid&=entry.qfq_segment_start_session.notna().to_numpy()&entry.qfq_segment_start_session.eq(end.qfq_segment_start_session).to_numpy()&~pd.isna(known)
        for label,column in [('open','open'),('close','tail_close'),('vwap','tail_vwap')]:
            a=entry[column].to_numpy(float);b=end[column].to_numpy(float)
            logscale=end.qfq_log_scale.to_numpy(float)-entry.qfq_log_scale.to_numpy(float)
            ok=valid&np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)&np.isfinite(logscale)
            expected=np.full(len(a),np.nan);expected[ok]=b[ok]/a[ok]*np.exp(logscale[ok])-1
            actual=labels[f'{label}{horizon}d'].to_numpy(float)
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-10,equal_nan=True)
            checks.append(dict(label=f'{label}{horizon}d',finite=int(ok.sum()),missing=int((~ok).sum())))
    keys=pd.read_parquet(P/'final_evaluation/inputs/keys.parquet');raw=np.load(P/'final_evaluation/inputs/raw.npy',mmap_mode='r');rank=np.load(P/'final_evaluation/inputs/rank.npy',mmap_mode='r')
    assert not keys.duplicated(['security_id','trade_date']).any()
    assert (keys.available_date>keys.trade_date).all() and keys.trade_date.min()>=pd.Timestamp('2025-01-01')
    assert np.isfinite(rank).all() and np.isfinite(raw).all() and (np.abs(rank)<=1).all()
    sampled=sorted(keys.trade_date.unique())[::20]
    for day in sampled:
        ix=np.flatnonzero(keys.trade_date.eq(day));k=pd.MultiIndex.from_frame(keys.iloc[ix][['security_id','trade_date']]);x=f.reindex(k)[names].to_numpy(float,copy=True)
        impute_screened_day(x);r,_=transform_day(x)
        np.testing.assert_array_equal(raw[ix],x.astype('float32'));np.testing.assert_array_equal(rank[ix],r.astype('float32'))
    fits=[]
    for file in (P/'fits').glob('*/receipt.json'):
        r=json.loads(file.read_text());assert r['last_label_known']<'2025-01-01'
        assert not r['holdout_labels_used'] and not r['holdout_observations_used'];fits.append(str(file.relative_to(P)))
    assert len(fits)==4
    freeze_plan(P/'final_evaluation/data_acceptance.json',dict(status='PASSED',rows=len(labels),input_rows=len(keys),
        full_six_label_recomputations=checks,imputation_rank_days_recomputed=len(sampled),all_four_train_maturity_passed=True,
        historical2024_all61_reproduced=True,unconfirmed_reference_links=release['new_unconfirmed_links'],
        unknown_links_break_segments=True,unknown_targets_never_filled=True,holdout_accessed=True,
        source_sha256=digest(__file__),daily_manifest_sha256=digest(P/'daily_final/manifest.json'),
        input_manifest_sha256=digest(P/'final_evaluation/inputs/manifest.json')))
    print('All six heldout labels, lag dates and sampled preprocessing accepted',flush=True)


if __name__=='__main__':main()
