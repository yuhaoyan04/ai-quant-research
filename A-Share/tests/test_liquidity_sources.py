import importlib
import json
from datetime import date
from pathlib import Path
import sys
import pandas as pd
from types import SimpleNamespace
import pyarrow as pa
import pyarrow.parquet as pq
from quant_research.experiment_registry import sha256_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_liquidity_filter_uses_repaired_run_source(tmp_path, monkeypatch):
    r = importlib.import_module("run_close1d_research_replay")
    file = tmp_path / "daily/year=2020/data.parquet"
    file.parent.mkdir(parents=True)
    frame = pd.DataFrame(
        {
            "security_id": ["a", "b"],
            "trade_date": [date(2020, 1, 2)] * 2,
            "amount_mean_20d": [200e6, 50e6],
        }
    )
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), file)
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "partitions": {
                    "daily/year=2020/data.parquet": {"sha256": sha256_file(file)}
                }
            }
        )
    )
    monkeypatch.setattr(r, "DAILY", tmp_path)
    result = r.read_liquidity([date(2020, 1, 2)], {100000000})
    assert result[100000000][date(2020, 1, 2)] == frozenset({"a"})
