import hashlib,json
from pathlib import Path
import pandas as pd,pytest
import os,subprocess,sys
from quant_research.strict_minute_view import StrictMinuteView


def fixture(root):
    base=root/'data/processed/a_share_research_20060104_20261125_v1/five_minute';base.mkdir(parents=True)
    data=root/'daily';data.mkdir();day=pd.Timestamp('2024-01-02')
    f=pd.DataFrame(dict(security_id=['sh.600000'],instrument_id=['sh.600000'],trade_date=[day],timestamp=[day+pd.Timedelta(hours=14,minutes=55)],
        open=[10.],high=[11.],low=[9.],close=[10.],shares=[100.],amount=[1000.],quote_valid=[True],trades_valid=[True]))
    f.to_parquet(base/'part.parquet',index=False);f.iloc[:0].to_parquet(data/'restored_raw_bars.parquet',index=False)
    pd.DataFrame(dict(instrument_id=['sh.600000'],trade_date=[day],bar_partition=[0])).to_parquet(base/'security_days.parquet',index=False)
    pd.DataFrame(dict(instrument_id=['sh.600000'],trade_date=[day],qfq_multiplier=[1.5],qfq_segment_start_session=[0])).to_parquet(data/'history.parquet',index=False)
    (base/'manifest.json').write_text(json.dumps({'bar_partitions':{'0':{'path':'part.parquet','sha256':hashlib.sha256((base/'part.parquet').read_bytes()).hexdigest()}}}))
    files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
    release=root/'release.json';release.write_text(json.dumps({'files':files}));return base,data,release


def test_strict_reader_adjusts_same_day_and_rejects_reserved_date(tmp_path):
    _,data,release=fixture(tmp_path);view=StrictMinuteView(data,tmp_path,release=release)
    f=view.day('sh.600000','2024-01-02');assert f.qfq_close.iloc[0]==15 and f.trades_valid.iloc[0]
    with pytest.raises(ValueError,match='boundary'):view.day('sh.600000','2025-01-02')


def test_raw_partition_tampering_cannot_hide_behind_legacy_assert(tmp_path):
    base,data,release=fixture(tmp_path);view=StrictMinuteView(data,tmp_path,release=release)
    p=base/'part.parquet';f=pd.read_parquet(p);f.loc[0,'close']=99.;f.to_parquet(p,index=False)
    with pytest.raises(ValueError,match='checksum'):view.day('sh.600000','2024-01-02')


def test_indirect_manifest_and_selection_checksums_are_closed(tmp_path):
    base,data,release=fixture(tmp_path);record=json.loads(release.read_text())
    manifest_key=str((base/'manifest.json').relative_to(tmp_path));index_key=str((base/'security_days.parquet').relative_to(tmp_path))
    manifest_sha=record['files'].pop(manifest_key);index_sha=record['files'].pop(index_key)
    folder=tmp_path/'data/processed/a_share_full_rebuild_v60';(folder/'minute_audit').mkdir(parents=True)
    scan=folder/'minute_audit/summary.json';scan.write_text(json.dumps({'parent_manifest_sha256':manifest_sha}))
    quality=folder/'minute_quality_release.json';quality.write_text(json.dumps({'source_scan_sha256':hashlib.sha256(scan.read_bytes()).hexdigest()}))
    selection=folder/'minute_selection_acceptance.json';selection.write_text(json.dumps({'active_index_sha256':index_sha}))
    for p in [quality,selection]:record['files'][str(p.relative_to(tmp_path))]=hashlib.sha256(p.read_bytes()).hexdigest()
    release.write_text(json.dumps(record));view=StrictMinuteView(data,tmp_path,release=release)
    assert view._expected[manifest_key]==manifest_sha and view._expected[index_key]==index_sha
    p=base/'security_days.parquet';f=pd.read_parquet(p);f.loc[0,'bar_partition']=99;f.to_parquet(p,index=False)
    with pytest.raises(ValueError,match='checksum'):view.day('sh.600000','2024-01-02')


def test_tampered_raw_partition_is_rejected_under_python_optimization(tmp_path):
    base,data,release=fixture(tmp_path)
    p=base/'part.parquet';f=pd.read_parquet(p);f.loc[0,'close']=99.;f.to_parquet(p,index=False)
    code=f'from quant_research.strict_minute_view import StrictMinuteView;StrictMinuteView({str(data)!r},{str(tmp_path)!r},release={str(release)!r}).day("sh.600000","2024-01-02")'
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    result=subprocess.run([sys.executable,'-O','-c',code],capture_output=True,text=True,env=env)
    assert result.returncode!=0 and 'checksum mismatch' in result.stderr
