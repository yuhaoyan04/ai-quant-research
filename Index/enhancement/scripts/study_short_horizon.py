"""Apply short-horizon ranks to capped monthly and partially adjusted weekly tilts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT
from research_csi1000_optimizer import evaluate, prepare_day
from sweep_index_enhancement import PANEL, SIGNALS, benchmark, fit_alphas, load_market, research_replay, select, signal_rows


CATALOG = {
    "B0": (None, "linear"), "F1": ("mix", "original"), "ridge5_month": ("ridge", "linear"),
    "ridge5_week": ("ridge", "partial"), "ridge5_neutral_week": ("ridge_neutral", "partial"),
    "ic5_week": ("ic", "partial"), "reversal_week": ("reversal", "partial"),
    "monthly_low_risk": ("low_risk_neutral", "neutral"),
}
MONTHLY = {"B0", "F1", "ridge5_month", "monthly_low_risk"}


def weekly_risk_dates(sessions, monthly):
    trading = sessions[sessions >= min(monthly)]
    groups = pd.to_datetime(trading).to_period("W-SUN")
    return set(pd.Series(trading).groupby(groups).first()) - monthly


def dated_weekly_rosters(monthly, prices, sessions, matrices, extra):
    """Carry the previous observed month-end basket forward using prior closes."""
    updates = dict(iter(monthly.groupby("risk_date", sort=True)))
    complete, f = [], {}
    for i in range(sessions.get_loc(min(updates)),len(sessions)):
        day = sessions[i]
        if day in updates:
            source = updates[day]
            w = source["benchmark_weight"].to_numpy()
            last = day
            complete.append(source)
            f[day] = matrices[day]
        elif day in extra:
            complete.append(source.assign(risk_date=day,weight_as_of=sessions[i-1],benchmark_weight=w))
            f[day] = matrices[last]
        gross, *_ = prepare_day(prices[day], source["security_id"])
        w = w*gross
        w = w/w.sum()
    return pd.concat(complete,ignore_index=True), f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", choices=["000852", "000300"], default="000852")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--cost", type=float, nargs="+", default=[10, 20])
    args = parser.parse_args()
    if args.index == "000300" and not args.freeze:
        parser.error("CSI 300 is reserved for the frozen transfer test")
    cfg = json.loads((PROJECT/"config/research-v1.json").read_text())
    roster, covar, names, ref = benchmark(args.index)
    if args.freeze:
        roster = roster.loc[roster["risk_date"].ge("2024-01-01")]
    monthly = set(roster["risk_date"])
    stored = pd.Index(pd.read_csv(PANEL/"calendar.csv", dtype=str)["trade_date"])
    extra = weekly_risk_dates(stored, monthly)
    anchors = [stored[stored.get_loc(d)-1] for d in extra]
    f, p, sessions = load_market(roster, anchors)
    roster, covar = dated_weekly_rosters(roster, p, sessions, covar, extra)
    entries, labels = signal_rows(roster, f, p, sessions, covar, names, sample_until="2024-01-01", horizon_days=5)
    frozen = json.loads(args.freeze.read_text()) if args.freeze else None
    fit = ({k: np.array(v) if k in ("ridge", "ic") else v for k, v in frozen["fit"].items()}
           if frozen else fit_alphas(labels))
    champion = frozen["selected_on_2024"] if frozen else None
    schedule = {k: monthly if k in MONTHLY else monthly|extra for k in CATALOG}
    group = ["B0","F1",champion] if champion else list(CATALOG)
    args.output.mkdir(parents=True)
    for cost in args.cost:
        chosen = group if champion is None or cost==10 else ["B0","F1",champion]
        daily, audit, book = research_replay(entries, p, sessions, ref, cfg, chosen, fit, cost,
                                            schedule=schedule, catalog=CATALOG)
        m = evaluate(daily)
        if args.index == "000300":
            m["benchmark"] = m["benchmark"].replace({"H00852":"H00300"})
        if champion is None:
            champion = select(m)
            (args.output/"selection.json").write_text(json.dumps({"selected_on_2024":champion,
                "fit":{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in fit.items()},
                "features":list(SIGNALS),"label_horizon":5,"index":args.index},indent=2)+"\n")
        out = args.output/f"cost-{cost:g}"
        out.mkdir()
        daily.to_csv(out/"daily.csv", index=False)
        audit.to_csv(out/"rebalance.csv", index=False)
        book.to_parquet(out/"weights.parquet", index=False)
        m.to_csv(out/"metrics.csv", index=False)
        print(f"{args.index} {cost:g} bp candidate {champion}", flush=True)
        print(m.query("strategy in ['F1', @champion] and benchmark=='B0'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
