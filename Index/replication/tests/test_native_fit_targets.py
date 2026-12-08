import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from index_build.sources import digest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'enhancement/scripts'))
import fit_open_aligned_models as module


class RecordingModel:
    seen=[]
    def __init__(self,**kwargs):pass
    def fit(self,x,y,sample_weight):
        type(self).seen.append(np.array(y));return self
    def predict(self,x):return x[:,0]


@pytest.mark.parametrize('target',['open','close'])
def test_every_annual_fit_preserves_selected_label_and_export_names(tmp_path,monkeypatch,target):
    features=tmp_path/'features';inputs=tmp_path/'inputs';features.mkdir();inputs.mkdir()
    coverage=[];context=[]
    for year in range(2017,2025):
        f=pd.DataFrame({'security_id':['sh.600000','sh.600001'],'trade_date':[f'{year}-01-10']*2,
            'available_date':[f'{year}-01-11']*2,'entry_date':[f'{year}-01-12']*2,
            'label_known_date':[f'{year}-01-20']*2,'rank_label':[-1.,1.],'rank_close_label':[.25,-.25]})
        for name in module.FEATURES:f[name]=[-.5,.5]
        f.to_parquet(features/f'{year}.parquet',index=False)
        if year>=2020:
            day=f'{year}-01-14';coverage.append(dict(trade_date=day,signal_date=f'{year}-01-10',minimum_feature_coverage=1.))
            context.append(pd.DataFrame(dict(trade_date=day,security_id=f.security_id,
                instrument_id=f.security_id,benchmark_weight=[.5,.5],industry=['A','A'],raw_beta=[1.,1.])))
    pd.DataFrame(columns=['security_id','trade_date']).to_csv(features/'price_link_events.csv',index=False)
    pd.DataFrame({'trade_date':['2017-01-10']}).to_csv(features/'price_calendar.csv',index=False)
    pd.DataFrame({'year':[2017],'feature_rows':[2]}).to_csv(features/'label_audit.csv',index=False)
    pd.DataFrame(coverage).to_csv(inputs/'coverage.csv',index=False)
    pd.concat(context,ignore_index=True).to_parquet(inputs/'contexts.parquet',index=False)
    common=dict(holdout_accessed=False,source_release_sha256='source',raw_source_manifest_sha256='raw')
    for folder,extra in [(features,dict(feature_value_source='native_v60')),(inputs,dict(last='2024-12-31'))]:
        obj={**common,**extra,'files':{p.name:digest(p) for p in folder.iterdir()}}
        (folder/'manifest.json').write_text(json.dumps(obj))
    (tmp_path/'release.json').write_text(json.dumps(dict(research_inputs_sealed=True,holdout_accessed=False,
        strategy_outcomes_read=False,source_release_sha256='source',component_manifests={
            'features':digest(features/'manifest.json'),'portfolio':digest(inputs/'manifest.json')})))
    spec=tmp_path/'spec.json';spec.write_text(json.dumps(dict(open_aligned_models=dict(features=module.FEATURES,
        ridge_penalty_per_unit_weight=.01,hgb={}))))
    RecordingModel.seen=[];monkeypatch.setattr(module,'Ridge',RecordingModel)
    monkeypatch.setattr(module,'HistGradientBoostingRegressor',RecordingModel)
    output=tmp_path/'output';module.fit(features,inputs,output,spec,target)
    expected=[-1.,1.] if target=='open' else [.25,-.25]
    assert len(RecordingModel.seen)==10
    for y in RecordingModel.seen:np.testing.assert_allclose(y,np.tile(expected,len(y)//2))
    m=json.loads((output/'manifest.json').read_text());assert m['label_target']==target
    columns=pd.read_parquet(output/'contexts.parquet').columns
    assert f'aim_{target}_ridge_static' in columns and f'aim_{target}_hgb_rolling' in columns
