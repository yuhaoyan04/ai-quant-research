"""Research-only effective minute reader with checks active under python -O.

Immutable source files are checked on first use and whenever size/mtime changes.
This reader's lifecycle assumes versioned sources are not concurrently rewritten.
"""
import json
from pathlib import Path
import pandas as pd
import yaml
from .full_market_minute_view import FullMarketMinuteView
from .strict_integrity import require,sha256


class StrictMinuteView(FullMarketMinuteView):
    def __init__(self,root,workspace,*,release=None):
        self.workspace=Path(workspace).resolve();self.root=Path(root).resolve();self._verified={}
        if release is None:
            current=self.workspace/'config/current_research.yaml'
            active=yaml.safe_load(current.read_text()).get('delivery_release') if current.exists() else None
            candidate=self.workspace/active if active else None
            release=candidate if candidate is not None and candidate.is_file() else self.workspace/'data/processed/a_share_account_risk_v74/delivery_release.json'
        release=Path(release)
        self._expected=json.loads(release.read_text())['files']
        base=self.workspace/'data/processed/a_share_research_20060104_20261125_v1/five_minute'
        # Historical deliveries pin these links indirectly: quality -> scan ->
        # raw manifest, and selection acceptance -> active stock-day index.
        manifest_key=str((base/'manifest.json').relative_to(self.workspace))
        index_key=str((base/'security_days.parquet').relative_to(self.workspace))
        if manifest_key not in self._expected or index_key not in self._expected:
            quality=self.workspace/'data/processed/a_share_full_rebuild_v60/minute_quality_release.json'
            selection=self.workspace/'data/processed/a_share_full_rebuild_v60/minute_selection_acceptance.json'
            self._verify(quality);self._verify(selection)
            q=json.loads(quality.read_text());s=json.loads(selection.read_text())
            scan=self.workspace/'data/processed/a_share_full_rebuild_v60/minute_audit/summary.json'
            scan_key=str(scan.relative_to(self.workspace))
            self._expected[scan_key]=q['source_scan_sha256'];self._verify(scan)
            self._expected[manifest_key]=json.loads(scan.read_text())['parent_manifest_sha256']
            self._expected[index_key]=s['active_index_sha256']
        self._verify(base/'manifest.json');self._verify(base/'security_days.parquet')
        self._verify(self.root/'history.parquet');self._verify(self.root/'restored_raw_bars.parquet')
        if (self.root/'bse_raw_bars.parquet').exists():self._verify(self.root/'bse_raw_bars.parquet')
        super().__init__(self.root,self.workspace)
        for item in self.parent['bar_partitions'].values():
            key=str((self.base/item['path']).relative_to(self.workspace))
            if key in self._expected:require(self._expected[key]==item['sha256'],'Contradictory raw minute checksums')
            self._expected[key]=item['sha256']

    def _verify(self,path):
        path=Path(path);relative=str(path.relative_to(self.workspace))
        require(relative in self._expected,'Minute input has no pinned checksum: '+relative)
        stat=path.stat();token=(stat.st_size,stat.st_mtime_ns)
        if self._verified.get(relative)!=token:
            require(sha256(path)==self._expected[relative],'Minute input checksum mismatch: '+relative)
            self._verified[relative]=token

    def day(self,instrument,day):
        day=pd.Timestamp(day)
        require(pd.Timestamp('2006-01-01')<=day<pd.Timestamp('2025-01-01'),'Research-only minute date boundary')
        self._verify(self.base/'manifest.json');self._verify(self.base/'security_days.parquet')
        self._verify(self.root/'history.parquet');self._verify(self.root/'restored_raw_bars.parquet')
        if instrument.startswith('bj.') and (self.root/'bse_raw_bars.parquet').exists():
            self._verify(self.root/'bse_raw_bars.parquet')
        else:
            restored=pd.read_parquet(self.root/'restored_raw_bars.parquet',columns=['instrument_id'],filters=[('instrument_id','=',instrument),('trade_date','=',day)])
            if restored.empty:
                index=pd.read_parquet(self.base/'security_days.parquet',columns=['bar_partition'],filters=[('instrument_id','=',instrument),('trade_date','=',day)])
                require(len(index)==1,'Minute day is missing or ambiguous')
                self._verify(self.base/self.parent['bar_partitions'][str(int(index.bar_partition.iloc[0]))]['path'])
        return super().day(instrument,day)
