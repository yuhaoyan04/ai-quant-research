from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'enhancement/scripts'))
from read_research_quotes import read_development_quotes, proxy_moves


def test_halted_valuation_and_ex_date_use_the_declared_reference():
    rows = pd.DataFrame({'instrument_id':['test']*4,'trade_date':pd.date_range('2020-02-10',periods=4),
        'mark_close':[10,10,9.18,9.25], 'observed_trade':[True,False,True,True],
        'close':[10,None,9.18,9.25], 'pre_close':[9.9,10,9,None]})
    returns = proxy_moves(rows).reference_proxy_return
    assert returns[0] == pytest.approx(10/9.9 - 1) and pd.isna(returns[3])
    assert returns[1] == 0 and returns[2] == pytest.approx(.02)


def test_reserved_boundary_precedes_any_file_access(tmp_path):
    with pytest.raises(ValueError):
        read_development_quotes('test','2024-12-31','2025-01-01',tmp_path/'missing')


def test_causal_scale_survives_new_year_and_reanchors_after_gap():
    from build_causal_adjusted_quotes import adjust_year
    previous = pd.DataFrame(columns=['mark_close','session','adjustment_segment','adjustment_scale','adjusted_mark_close'])

    def quotes(dates, ids, marks, refs, active):
        x = pd.DataFrame(dict(trade_date=pd.to_datetime(dates), instrument_id=ids, security_id=ids, mark_close=marks,
                              pre_close=refs, observed_trade=active, execution_eligible=active))
        for column in ['open','high','low','close']:
            x[column] = marks
        return x

    prior, state, count = adjust_year(quotes(['2023-12-28','2023-12-29'], ['a','a'],
                                             [10.,5.], [None,5.], [True,False]), previous, 0)
    assert pd.isna(prior.iloc[0].reference_proxy_return)
    assert prior.iloc[1].adjustment_scale == 2
    assert prior.iloc[1].adjusted_mark_close == 10
    assert pd.isna(prior.iloc[1].adjusted_close)
    # One other security trades in the session skipped by a.
    rows = quotes(['2024-01-02','2024-01-03','2024-01-04'], ['a','b','a'],
                  [5.5,6.,5.7], [5.,None,5.5], [True,True,True])
    result, _, _ = adjust_year(rows, state, count)
    a = result[result.instrument_id.eq('a')].reset_index(drop=True)
    assert a.loc[0,'adjusted_close'] == 11.
    assert a.loc[0,'reference_proxy_return'] == pytest.approx(.1)
    assert a.loc[1,'adjustment_segment'] == 2
    assert pd.isna(a.loc[1,'reference_proxy_return'])
    assert a.loc[1,'adjusted_close'] == 5.7


def test_unknown_nontrade_comparison_cannot_bridge():
    rows = pd.DataFrame(dict(instrument_id=['x']*3,trade_date=pd.date_range('2020-01-01', periods=3),
                             mark_close=[5.,5.,4.], observed_trade=[True,False,False],
                             close=[5.,5.,4.], pre_close=[5.,None,None]))
    returns = proxy_moves(rows).reference_proxy_return
    assert returns[:2].tolist() == [0.,0.]
    assert pd.isna(returns.iloc[2])


def test_verified_renaming_carries_same_halted_mark_despite_stale_symbol_reference():
    from build_causal_adjusted_quotes import adjust_year
    previous = pd.DataFrame(columns=['mark_close','session','adjustment_segment','adjustment_scale','adjusted_mark_close'])
    x = pd.DataFrame(dict(security_id=['stable']*3, instrument_id=['old','new','new'],
                          trade_date=pd.date_range('2020-01-01',periods=3), mark_close=[14.73,14.73,16.2],
                          pre_close=[14.73,4.5,14.73], observed_trade=[True,False,True],
                          execution_eligible=[True,False,True]))
    for field in ['open','high','low','close']:
        x[field] = x.mark_close
    result, _, _ = adjust_year(x, previous, 0)
    assert result.adjustment_segment.tolist() == [1,1,1]
    assert result.reference_proxy_return.iloc[1] == 0
    assert result.adjusted_mark_close.tolist() == [14.73,14.73,16.2]


def test_subrange_keeps_first_daily_return_and_rejects_rewritten_manifest(tmp_path, monkeypatch):
    import json
    import read_research_quotes as reader
    from index_build.sources import digest

    def save(path, value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))
        return digest(path)

    monkeypatch.setattr(reader,'INDEX',tmp_path)
    monkeypatch.setattr(reader,'STAGE',tmp_path/'stage.json')
    panel = tmp_path/'parent'
    adjusted = tmp_path/'adjusted'
    panel_hash = save(panel/'manifest.json',{'test':'parent'})
    release = tmp_path/'parent_evidence'
    summary_hash = save(release/'summary.json',{'panel_manifest_sha256':panel_hash})
    parent_hash = save(release/'manifest.json',{'files':{'summary.json':summary_hash}})
    path = adjusted/'year=2010/data.parquet'
    path.parent.mkdir(parents=True)
    x = pd.DataFrame(dict(instrument_id=['x','x'],trade_date=pd.to_datetime(['2010-01-04','2010-01-05']),
                          reference_proxy_return=[.1,.2]))
    x.to_parquet(path,index=False)
    years = [dict(year=y,sha256=digest(path) if y==2010 else 'unused') for y in range(2006,2025)]
    manifest = dict(protocol='causal_reference_adjustment_v1',parent_manifest_sha256=panel_hash,
                    output_columns=list(x),years=years)
    save(adjusted/'manifest.json',manifest)
    evidence = tmp_path/'adjusted_evidence'
    pinned = save(evidence/'adjusted_panel_manifest.json',manifest)
    release_hash = save(evidence/'manifest.json',{'files':{'adjusted_panel_manifest.json':pinned}})
    save(reader.STAGE,dict(research_quote_release=dict(bundle=release.name,manifest_sha256=parent_hash),
                          adjusted_quote_release=dict(bundle=evidence.name,manifest_sha256=release_hash)))
    out = reader.read_development_quotes('x','2010-01-05','2010-01-05',panel,adjusted)
    assert out.reference_proxy_return.tolist() == [.2]
    x['reference_proxy_return'] = 100.
    x.to_parquet(path,index=False)
    years[4]['sha256'] = digest(path)
    save(adjusted/'manifest.json',manifest)
    with pytest.raises(ValueError,match='frozen public release'):
        reader.read_development_quotes('x','2010-01-05','2010-01-05',panel,adjusted)
