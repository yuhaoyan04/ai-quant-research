import json
from datetime import date
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import strategy_signals_v62 as signals


def environment(tmp_path,monkeypatch):
    first=date(2020,1,2);second=date(2020,1,3)
    c=dict(keys=pd.DataFrame({'security_id':['A','B','C','D','E']*2}))
    monkeypatch.setattr(signals,'P',tmp_path)
    monkeypatch.setattr(signals,'context',lambda:c)
    monkeypatch.setattr(signals,'CTX',{'slices':{first:slice(0,5),second:slice(5,10)}})
    folders=[]
    for name in ('rf','extratrees'):
        task=('close5d',name,'rank','median','2010-01-01','2020-01-01','2025-01-01','core')
        p=tmp_path/'fits'/signals.task_id(task);p.mkdir(parents=True)
        (p/'receipt.json').write_text(json.dumps(dict(task=task,first=0,last=10)))
        np.save(p/'prediction.npy',np.array([2,1,3,4,5,8,7,6,5,4],float))
        folders.append(p)
    spec=dict(label='close5d',cut='2020-01-01',signal='forest_rank')
    return first,second,spec,folders


def test_future_forecasts_cannot_change_a_past_signal_and_all_names_survive(tmp_path,monkeypatch):
    first,second,spec,folders=environment(tmp_path,monkeypatch)
    before=signals.predictions_for(spec)
    for p in folders:
        a=np.load(p/'prediction.npy');a[5:]=np.arange(5)*100
        np.save(p/'prediction.npy',a)
    after=signals.predictions_for(spec)
    assert before[first]==after[first] and before[second]!=after[second]
    assert {s for s,_ in after[first]}=={'A','B','C','D','E'}


def test_mislabeled_training_cutoff_is_rejected_before_scoring(tmp_path,monkeypatch):
    first,second,spec,folders=environment(tmp_path,monkeypatch)
    p=folders[0]/'receipt.json';r=json.loads(p.read_text());r['task'][5]='2021-01-01';p.write_text(json.dumps(r))
    with pytest.raises(AssertionError):signals.predictions_for(spec)
