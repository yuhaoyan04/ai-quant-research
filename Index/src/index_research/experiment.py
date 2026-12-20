"""Predeclared fee-only development comparison using frozen causal inputs.

The default is development-only; explicit evaluation mode runs the single frozen main strategy on the authorized historical test interval. Paths are local data
contracts, not bundled provider data. The legacy risk scalar is carried as a
previously known estimate, not recalibrated to a new book's realized returns.
"""

import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from .datasets import valuation_factors
from .ingestion import digest
from .research import ResearchAccount, solve_research, liquidate_ended
from .statistics import metrics, bootstrap
from .reconcile import security_end_dates


ARMS = [
    "passive_fee_only",
    "frozen_targets_fee_only",
    "hgb_mean_fee_only",
    "prior_fee_only",
]


def run(
    inputs,
    quotes,
    master,
    output,
    score_override=None,
    candidate_id=None,
    evaluation=False,
):
    inputs, quotes, output = map(Path, [inputs, quotes, output])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "daily.csv").exists():
        raise FileExistsError("Use a fresh versioned experiment directory")
    spec = dict(
        protocol="fee_only_research_v2",
        arms=ARMS,
        development=["2020-01-02", "2024-12-31"],
        compare_windows=["2020-2022", "2023-2024"],
        capital=1e9,
        commission_bp=3.0,
        costs="dated exchange fees and sell stamp duty only",
        ideal_fills=True,
        price_policy="cached end-normalized reference factor; unknown returns explicitly carry last known mark",
        delisting_policy="liquidate at first session on/after documented out-date using last valid mark; historical simulation assumption",
        forbidden_execution_inputs=[
            "ADV",
            "volume capacity",
            "price limit",
            "halt gate",
            "spread",
            "impact",
        ],
        risk_cap=0.0064,
        active_share=0.04,
        name_active=0.004,
        industry_active=0.016,
        beta_active=0.04,
        one_way_turnover_limit=0.15,
        selection="finite comparison, development only; no untouched holdout claim",
        legacy_risk_scalar="fixed causal scalar from old book; no new-book feedback fitting",
    )
    arms = [ARMS[0], ARMS[2]] if evaluation else ARMS
    years = range(2020, 2027) if evaluation else range(2020, 2025)
    if evaluation:
        from .holdout import check_attempt

        check_attempt(output)
        if score_override or candidate_id:
            raise ValueError("Evaluation cannot select a different score or candidate")
        spec.update(
            protocol="fee_only_frozen_hgb_evaluation_v1",
            arms=arms,
            evaluation=["2025-01-02", "2026-11-25"],
            initialization="Continuous 2020-2024 replay, not a new cash start in 2025",
            selection="Single retained HGB; no test-based reselection; previously seen historical interval",
            pristine_independent_holdout=False,
            new_model_fits=0,
        )
    if candidate_id is not None:
        spec["candidate_id"] = candidate_id
        spec["score_override"] = str(score_override)
    (output / "spec.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2) + "\n"
    )
    planroot = inputs / "csi1000-consensus-portfolios-20261211-v1/plans/hgb_mean_fast20"
    plans = pd.concat(
        [
            pd.read_parquet(
                (
                    inputs / "csi1000-final-reserved-20261211-v1/plans/hgb_mean_fast20"
                    if y >= 2025
                    else planroot
                )
                / str(y)
                / "data.parquet",
                columns=[
                    "trade_date",
                    "security_id",
                    "benchmark_weight",
                    "target_weight",
                    "risk_multiplier",
                    "signal_date",
                ],
            )
            for y in years
        ],
        ignore_index=True,
    )
    plans.trade_date = plans.trade_date.astype(str)
    plan = {
        d: g.set_index("security_id", verify_integrity=True)
        for d, g in plans.groupby("trade_date")
    }
    scorepath = (
        Path(score_override)
        if score_override
        else inputs / "csi1000-alpha-shapes-20261211-v1/scores.parquet"
    )
    riskpath = inputs / "fresh-adjusted-risk-20261210-v5/risk_contexts.pkl"
    if evaluation:
        scorepath = inputs / "csi1000-final-model-inputs-20261211-v1/scores.parquet"
    scores = pd.read_parquet(scorepath)
    scores.trade_date = scores.trade_date.astype(str)
    score = {
        d: g.set_index("security_id", verify_integrity=True)
        for d, g in scores.groupby("trade_date")
    }
    # Trusted local artifact; never unpickle downloaded third-party objects.
    with open(riskpath, "rb") as f:
        risk = pickle.load(f)
    evaluation_riskpath = None
    if evaluation:
        evaluation_riskpath = (
            inputs / "csi1000-final-risk-inputs-20261211-v2/risk_contexts.pkl"
        )
        with evaluation_riskpath.open("rb") as f:
            risk.update({d: r for d, r in pickle.load(f).items() if d >= "2025"})
    ids = pd.Index(sorted(plans.security_id.unique()))
    columns = [
        "trade_date",
        "security_id",
        "instrument_id",
        "open",
        "close",
        "mark_close",
        "reference_proxy_return",
        "trade_status",
    ]
    days = {}
    initial = pd.Series(dtype=float)
    initial_code = pd.Series(dtype=str)
    for year in range(2019, 2027 if evaluation else 2025):
        q = pd.read_parquet(quotes / f"year={year}/data.parquet", columns=columns)
        q = q.loc[q.security_id.isin(ids)].copy()
        q.trade_date = q.trade_date.astype(str)
        if year == 2019:
            last = (
                q.sort_values("trade_date")
                .drop_duplicates("security_id", keep="last")
                .set_index("security_id")
            )
            initial = last.mark_close
            initial_code = last.instrument_id
        else:
            for day, g in q.groupby("trade_date", sort=True):
                days[day] = g
    calendar = sorted(days)
    if evaluation and (calendar[0], calendar[-1]) != ("2020-01-02", "2026-11-25"):
        raise ValueError("Authorized fixed calendar changed")
    last_marks = initial.reindex(ids).to_numpy(float)
    masterframe = pd.read_csv(master)
    stable_lifecycle = "security_id" in masterframe
    out_dates = (
        security_end_dates(masterframe)
        if stable_lifecycle
        else pd.to_datetime(
            masterframe.set_index("instrument_id").delisting_date, errors="coerce"
        )
    )
    last_codes = initial_code.reindex(ids)
    accounts = {a: ResearchAccount(a, np.zeros(len(ids)), 1e9) for a in arms}
    rows = []
    decisions = []
    delist_trades = 0
    state_trades = {
        a: {"suspended_cny": 0.0, "unknown_state_cny": 0.0, "carried_mark_cny": 0.0}
        for a in arms
    }
    for day in calendar:
        if evaluation and day == "2025-01-02":
            from .holdout import check_warmup

            check_warmup(pd.DataFrame(rows), output)

        frame = days[day]
        aligned = frame.set_index("security_id").reindex(ids)
        over, intra, missing = valuation_factors(frame, ids)
        # Opening valuation cannot use this afternoon's closing mark to decide
        # whether a target has a known price. Today's close updates state later.
        open_known = aligned.open.gt(0).fillna(False).to_numpy(bool)
        no_mark = (~np.isfinite(last_marks) | (last_marks <= 0)) & ~open_known
        # Stable IDs survive code changes (e.g. 000043 -> 001914). The old
        # ticker's termination is NOT the ongoing company's economic delisting.
        last_codes = aligned.instrument_id.combine_first(last_codes)
        ending = (
            pd.Series(ids, index=ids).map(out_dates)
            if stable_lifecycle
            else last_codes.map(out_dates)
        )
        ended = (
            ending.notna().to_numpy()
            & ending.le(pd.Timestamp(day)).fillna(False).to_numpy()
        )
        targets = {a: None for a in arms}
        if day in plan:
            p = plan[day]
            b = p.benchmark_weight.reindex(ids, fill_value=0).to_numpy(float)
            if b[ended].sum() > 1e-10:
                raise ValueError(f"Delisted stock still in benchmark {day}")
            if not p.signal_date.astype(str).lt(day).all():
                raise ValueError("Noncausal plan")
            targets[ARMS[0]] = b.copy()
            targets[ARMS[1]] = p.target_weight.reindex(ids, fill_value=0).to_numpy(
                float
            )
            if b[no_mark].sum() > 1e-10:
                raise ValueError(
                    "Cannot acquire a stock without a known positive valuation"
                )
            sc = score[day]
            r = risk[day]
            k = float(p.risk_multiplier.iloc[0])
            if not (
                str(r["risk_date"]) < day and sc.signal_date.astype(str).lt(day).all()
            ):
                raise ValueError("Noncausal risk/scores")
            if evaluation:
                for head in ["hgb_cardinal", "hgb_blend_cubic"]:
                    if (
                        not sc["source_model_fit_date_" + head]
                        .astype(str)
                        .eq(day[:4] + "-01-01")
                        .all()
                    ):
                        raise ValueError("Unexpected frozen annual model clock")
            fits = sc.source_model_fit_date.dropna().astype(str)
            if not fits.le(day).all():
                raise ValueError("Future model")
            for name in [ARMS[2]] if evaluation else ARMS[2:]:
                account = accounts[name]
                current = account.holdings / (account.holdings.sum() + account.cash)
                take = (b > 0) | (current > 1e-12)
                local = ids[take]
                index = r["ids"].get_indexer(local)
                if (index < 0).any():
                    raise ValueError("Missing risk stock")
                alpha = (
                    (
                        0.5 * (sc.alpha_hgb_cardinal + sc.alpha_hgb_blend_cubic)
                        if name == ARMS[2]
                        else 0.0025 * sc.legacy_blend
                    )
                    .reindex(local, fill_value=0)
                    .to_numpy(float)
                )
                w, proof = solve_research(
                    b[take],
                    current[take],
                    alpha,
                    r["h"][index],
                    r["beta_style"][index],
                    r["root"][:, index] * np.sqrt(k),
                    r["d"][index] * k,
                    day,
                )
                if w is None:
                    raise ArithmeticError(f"Optimization failed {day} {name}: {proof}")
                target = np.zeros(len(ids))
                target[take] = w
                targets[name] = target
                decisions.append(
                    dict(
                        trade_date=day,
                        strategy=name,
                        risk_multiplier=k,
                        signal_date=str(sc.signal_date.iloc[0]),
                        risk_date=str(r["risk_date"]),
                        **proof,
                    )
                )
        for name, account in accounts.items():
            if account.holdings[no_mark].sum() > 1e-4:
                raise ValueError("Held stock has no known positive mark")
            t = targets[name]
            if account.holdings[ended].sum() > 1e-5:
                delist_trades += 1
            t = liquidate_ended(t, account.holdings, account.cash, over, ended)
            if t is not None:
                if t[no_mark].sum() > 1e-10:
                    raise ValueError("Target without positive valuation")
                opening = account.holdings * over
                opening_nav = opening.sum() + account.cash
                approximate_notional = np.abs(t * opening_nav - opening)
                status = pd.to_numeric(aligned.trade_status, errors="coerce")
                for key, mask in [
                    ("suspended_cny", status.eq(0).fillna(False).to_numpy(bool)),
                    ("unknown_state_cny", status.isna().to_numpy()),
                    ("carried_mark_cny", missing),
                ]:
                    state_trades[name][key] += float(approximate_notional[mask].sum())
            rows.append(account.step(day, over, intra, t, carried=missing))
        positive = aligned.mark_close.gt(0).fillna(False).to_numpy(bool)
        last_marks[positive] = aligned.mark_close.to_numpy(float)[positive]
        if len(rows) % (len(arms) * 50) == 0:
            print(f"{day}: {len(rows)//len(arms)}/{len(calendar)} days", flush=True)
    daily = pd.DataFrame(rows)
    daily.to_csv(output / "daily.csv", index=False)
    if evaluation:
        for year in (2025, 2026):
            if not daily.trade_date.str.startswith(str(year)).any():
                raise ValueError("Incomplete authorized evaluation calendar")
        daily.loc[daily.trade_date.ge("2025")].to_csv(
            output / "evaluation_daily.csv", index=False
        )

    pd.DataFrame(decisions).to_csv(output / "decisions.csv", index=False)
    results = []
    inference = []
    windows = [
        ("development", "2020", "2025"),
        ("early_development", "2020", "2023"),
        ("later_development", "2023", "2025"),
    ]
    if evaluation:
        windows = [
            ("historical_evaluation", "2025", "2027"),
            ("year2025", "2025", "2026"),
            ("year2026_ytd", "2026", "2027"),
        ]
    for label, start, end in windows:
        q = daily.loc[daily.trade_date.ge(start) & daily.trade_date.lt(end)]
        passive = q.loc[q.strategy.eq(ARMS[0])].reset_index(drop=True)
        for name in [ARMS[2]] if evaluation else ARMS[1:]:
            s = q.loc[q.strategy.eq(name)].reset_index(drop=True)
            results.append(dict(strategy=name, window=label, **metrics(s, passive)))
            if label in ["development", "historical_evaluation"]:
                for block in [20, 60] if evaluation else [20]:
                    inference.append(
                        dict(strategy=name, **bootstrap(s, passive, block))
                    )
    pd.DataFrame(results).to_csv(output / "metrics.csv", index=False)
    (output / "inference.json").write_text(json.dumps(inference, indent=2) + "\n")
    audit = dict(
        days=len(calendar),
        weekly_or_event_decisions=len(plan),
        solver_calls=len(decisions),
        delisting_liquidations=delist_trades,
        approximate_state_annotated_ideal_trade_notionals=state_trades,
        max_carried_mark_weight=float(daily.carried_mark_weight.max()),
        holdout_opened=bool(evaluation),
        pristine_independent_holdout=False,
        inputs=dict(
            scores_sha256=digest(scorepath),
            risk_sha256=digest(riskpath),
            evaluation_risk_sha256=(
                digest(evaluation_riskpath) if evaluation_riskpath else None
            ),
            market_partitions=[
                dict(year=y, sha256=digest(quotes / f"year={y}/data.parquet"))
                for y in range(2019, 2027 if evaluation else 2025)
            ],
            master_sha256=digest(master),
        ),
    )
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        pd.DataFrame(results)[
            [
                "strategy",
                "window",
                "active_ir",
                "geometric_net_active",
                "realized_annual_te",
            ]
        ].to_string(index=False),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ["inputs", "quotes", "master", "output"]:
        p.add_argument("--" + x, required=True)
    p.add_argument("--score-override")
    p.add_argument("--candidate-id")
    p.add_argument("--evaluation", action="store_true")
    run(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
