"""Independent sampled signal arithmetic, full-pool ordering and source maturity checks."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from quant_research.strict_integrity import require, sha256
from quant_research.research_review import freeze_plan
import research_iteration_v83 as study


def main():
    study.PLAN = json.loads((study.B / "plan.json").read_text())
    freeze_plan(study.B / "signal_audit_plan.json", dict(source_sha256=sha256(__file__),
        production_source_sha256=sha256(study.__file__), plan_sha256=sha256(study.B / "plan.json"),
        sample="First, middle and final forecast dates in each of ten cut/label pairs; every registered signal recipe.",
        scope="Independent Rank/MAD arithmetic, stable-ID ordering, full prediction pool; all 40 forecast receipt maturity clocks.",
        holdout_accessed=False))
    import research_end_to_end_v51 as research
    import replay_end_to_end_v51 as execution
    import strategy_signals_v63 as features
    research.P = study.P; research.CTX.clear(); c = research.context()
    full_slices = {pd.Timestamp(c["dates"][s.start]).date(): s for s in c["slices"]}
    checks = []; receipts = set()
    for spec in study.PLAN["specs"]:
        days = sorted(d for d in full_slices if str(d) >= spec["cut"])
        sample = [days[0], days[len(days)//2], days[-1]]
        execution.CTX["slices"] = {d: full_slices[d] for d in sample}
        actual = study.predictions(spec)
        for day in sample:
            s = full_slices[day]; rank = np.asarray(c["x"]["rank"][s], float)
            col = lambda n: rank[:, c["names"].index(n)]
            q = np.mean([col(n) for n in ["earnings_yield_ttm", "book_to_price_mrq", "sales_yield_ttm", "roe_proxy", "net_cashflow_to_earnings_proxy"]], axis=0)
            v = np.mean([col(n) for n in ["volatility_60d", "downside_volatility_60d", "market_residual_vol_60d"]], axis=0)
            components = []
            for family, weight in spec["model_mix"].items():
                t = study.forecast_task(spec["label"], spec["cut"], family)
                folder = study.PARENT / "fits" / study.identifier(t)
                r = json.loads((folder / "receipt.json").read_text())
                require(r["task"] == t and pd.Timestamp(r["last_known"]) < pd.Timestamp(spec["cut"]), "Immature source labels")
                require(r["first"] <= s.start < s.stop <= r["last"], "Bad source alignment")
                receipts.add(str(folder))
                x = np.asarray(np.load(folder / "prediction.npy", mmap_mode="r")[s.start-r["first"]:s.stop-r["first"]], float)
                if spec["output_transform"] == "rank":
                    z = 2 * (rankdata(x, method="average")-1)/max(1, len(x)-1)-1
                else:
                    median = np.median(x); scale = 1.4826 * np.median(abs(x-median))
                    if scale <= 1e-15: scale = (np.quantile(x, .75)-np.quantile(x, .25))/1.349
                    z = np.clip((x-median)/scale, -3, 3)/3 if scale > 1e-15 else np.zeros_like(x)
                components.append(weight*z)
            m = sum(components); amount = spec["model_weight"]; style = (1-amount)/.8
            reference = amount*m + (.25*style)*q - (.25*style)*v - (.3*style)*col("market_beta_60d")
            ids = c["keys"].security_id.iloc[s].to_numpy(); ix = np.lexsort((ids, -reference))
            actual_ids = np.array([x[0] for x in actual[day]])
            require(np.array_equal(ids[ix], actual_ids), "Signal ordering/full-pool membership differs")
            error = float(np.max(abs(reference[ix]-np.array([x[1] for x in actual[day]]))))
            require(error < 2e-15, "Independent signal arithmetic differs")
            checks.append(dict(id=spec["id"], signal_date=str(day), rows=len(ix), maximum_error=error))
    require(len(receipts) == 40 and len(checks) == 360, "Incomplete signal/reference inventory")
    study.save(study.B / "signal_audit_acceptance.json", dict(status="PASS", checks=len(checks),
        rows_checked=sum(x["rows"] for x in checks), max_error=max(x["maximum_error"] for x in checks),
        source_forecasts=40, rows=checks, source_sha256=sha256(__file__), holdout_accessed=False))
    print("Independent signals accepted", len(checks), "cross-sections", flush=True)


if __name__ == "__main__": main()
