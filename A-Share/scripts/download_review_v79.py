"""Match the incremental BaoStock lake against its acquisition journal and Parquet footers."""
import json

import pyarrow.parquet as pq

from quant_research.ingest import Lake, ROOT
from quant_research.strict_integrity import require


def audit():
    lake = Lake(ROOT / "data/a_share_full/source_lake")
    journal = [json.loads(s) for s in (lake.manifests / "ingestion.jsonl").read_text().splitlines()]
    files = {}
    for record in journal:
        require(record["source"] and record["request"] and record["pulled_at_utc"], "Incomplete acquisition provenance")
        if record["status"] == "ok":
            files[lake.table_path(record["table"], record["key"])] = record
        else:
            require(record["status"] == "empty" and record["rows"] == 0, "Unexpected download status")
    physical = set(lake.curated.glob("*/*/data.parquet"))
    require(physical == set(files), "Unreceipted or missing partitions")
    for path, record in files.items():
        parquet = pq.ParquetFile(path)
        require(parquet.metadata.num_rows == record["rows"] and parquet.schema_arrow.names == record["columns"],
                f"Partition footer differs from receipt: {path}")
    return dict(journal_entries=len(journal), partitions=len(physical),
                tables=len({r["table"] for r in journal}), footer_rows=sum(r["rows"] for r in files.values()))


if __name__ == "__main__":
    print(json.dumps(audit()))
