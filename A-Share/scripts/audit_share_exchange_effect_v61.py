"""Prove that the extra event leaves non-owning accounts numerically unchanged."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest, freeze_plan

P=ROOT/"data/processed/a_share_full_rebuild_v60"


def main():
    old=ROOT/"data/processed/a_share_physical_replays_v60/snapshot_73578088e0888e01"
    new=Path(json.loads((ROOT/"data/processed/a_share_physical_replays_v61/active_snapshot.json").read_text())["path"])
    a=json.loads((old/"snapshot.json").read_text());b=json.loads((new/"snapshot.json").read_text())
    assert a["lineage"]==b["lineage"]
    assert a["files"]=={k:v for k,v in b["files"].items() if k!="share_exchanges.json"}
    prior=json.loads((old/"all_matrix_status.json").read_text())
    current=json.loads((new/"all_matrix_status.json").read_text())
    assert prior["finished"]==current["finished"]==638
    base={r["id"]:r for r in prior["results"]};rows=[]
    for r in current["results"]:
        assert r["status"]=="ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE"
        previous=base[r["id"]];mergers=int(r["accounting_audit"]["share_exchanges_checked"])
        deltas={"delta_"+k:r["result"][k]-previous["result"][k] for k in ("sharpe","cagr","calmar","fees","slippage")}
        if not mergers:
            for value in deltas.values():assert abs(value)<1e-7,(r["id"],deltas)
            columns=["trade_date","nav","cash","return"]
            x=pd.read_parquet(old/"accounts"/r["id"]/"nav.parquet",columns=columns)
            y=pd.read_parquet(new/"accounts"/r["id"]/"nav.parquet",columns=columns)
            assert x.trade_date.equals(y.trade_date)
            np.testing.assert_allclose(x[["nav","cash","return"]],y[["nav","cash","return"]],rtol=0,atol=1e-6)
        rows.append(dict(account=r["id"],share_exchanges=mergers,**deltas))
    table=pd.DataFrame(rows);table.to_csv(P/"share_exchange_effect_v61.csv",index=False)
    freeze_plan(P/"share_exchange_effect_v61.json",dict(status="EXCHANGE_EFFECT_ISOLATED_WITH_UNCHANGED_PRICE_XY_AND_ORDINARY_INPUTS",
        accounts=len(rows),exchange_accounts=int(table.share_exchanges.gt(0).sum()),
        unchanged_nonowner_accounts=int(table.share_exchanges.eq(0).sum()),
        table_sha256=digest(P/"share_exchange_effect_v61.csv"),old_snapshot_sha256=digest(old/"snapshot.json"),
        new_snapshot_sha256=digest(new/"snapshot.json"),source_sha256=digest(__file__),holdout_accessed=False))
    print("Merger effect isolated",int(table.share_exchanges.gt(0).sum()),"affected accounts",flush=True)


if __name__=="__main__":main()
