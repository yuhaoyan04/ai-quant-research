"""Transfer frozen all-A-share stock forecasts to a capped index overlay."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from index_build.decision_ledger import NATIVE_DIGEST, assert_roster_matches_basket, verified_weekly_baskets, weekly_input_proof
from index_build.governance import AdmissionError, require_archive_coverage
from index_build.weekly_enhancement import WEEKLY, rebalance_dates, risk_bound, scores_known_before
from build_factor_risk import PROJECT, STOCKS, TRADING_YEAR
from enhancement_families import active_weights, exposures_capped
from research_csi1000_optimizer import ranked
from study_short_horizon import dated_weekly_rosters, weekly_risk_dates
from study_strategy_families import REFERENCES, summarize, validation_pick
from sweep_index_enhancement import PANEL, benchmark, clip_active, load_market, research_replay, signal_rows


START = "2020-01-01"
END = "2024-12-31"
SOURCE = STOCKS / "a_share_framework_transfer_scores_repaired_v24"
FIELDS = ("xgboost_plain_score", "xgboost_defensive_score", "rf_plain_score", "ridge_plain_score")
RULES = ("xgb_month", "xgb_week", "xgb_style_neutral", "xgb_matched", "xgb_defensive",
         "equal_model_blend", "smooth_xgb", "xgb_entry_blend", "xgb_top_bottom", "f1_score_blend")
CATALOG = {"B0": (None, "linear"), "F1": ("mix", "original"), "B0_week": (None, "linear"),
           **{s: (s, "prepared_fixed") for s in RULES}}
REFINEMENTS = ("tail_buffer05", "tail_buffer1", "tail_liquid_buffer", "tail_partial50",
               "tail_biweekly_a", "tail_biweekly_b", "tail_blend_buffer")
STAGGERED = ("stagger_two", "stagger_three", "stagger_liquid", "stagger_buffer",
             "persistent_tail", "top_side", "bottom_side")
DIRECTIONAL = ("bottom_biweekly_a", "bottom_biweekly_b", "bottom_buffer",
               "bottom_persistent", "bottom_average_two", "bottom_average_buffer")


def load_scores(first, last, *, verify_digest=False):
    path = SOURCE / "fitted/scores.parquet"
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    if last > END or manifest["holdout_accessed"] or manifest["training_last_known"] >= START:
        raise ValueError("Frozen feature forecasts must precede evaluation and stay inside the research periods")
    if verify_digest:
        with path.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != manifest["scores"]["sha256"]:
                raise ValueError("The frozen score archive differs from its manifest")
    scores = pd.read_parquet(path, columns=["trade_date", "available_date", "security_id", *FIELDS],
                             filters=[("trade_date", ">=", pd.Timestamp(first).date()),
                                      ("trade_date", "<=", pd.Timestamp(last).date())])
    scores["trade_date"] = scores["trade_date"].astype(str)
    scores["available_date"] = scores["available_date"].astype(str)
    return {d: frame.set_index("security_id", verify_integrity=True) for d, frame in scores.groupby("trade_date")}, manifest


def mix_score(x, industry, beta, fit):
    return {"mix": x[:, [0, 2, 4]].mean(axis=1)}


def risk(active, factor_root, d):
    return np.sqrt(TRADING_YEAR * (np.square(factor_root @ active).sum() + d @ np.square(active)))


def aims_at(records, scores, calendar, monthly, refine=False, stagger=False, directional=False):
    books, coverage = {}, []
    previous = older = None
    recent = set()
    older_targets = []
    for day, stamp, rows, fields, industry, beta, adv, factor_root, _ in records:
        if day in monthly:
            recent = previous.difference(older) if older is not None else set()
            older, previous = previous, set(rows.index)
        today = scores.get(stamp, pd.DataFrame(columns=[*FIELDS, "available_date"])).reindex(rows.index)
        today = today[list(FIELDS)].where(today["available_date"].le(day), axis=0)
        coverage.append((day, stamp, today.notna().mean().min()))
        xgb, defensive, rf, ridge = [ranked(today[k]) for k in FIELDS]
        pos = calendar.get_loc(stamp)
        past = []
        for earlier in calendar[max(0, pos - 4):pos + 1]:
            frame = scores.get(earlier)
            if frame is not None:
                frame = frame.reindex(rows.index)
                known = frame["xgboost_plain_score"].where(frame["available_date"].le(day))
                past.append(ranked(known))
        smooth = np.mean(past, axis=0) if past else xgb
        b = rows["benchmark_weight"].to_numpy()
        group = industry.argmax(axis=1)
        design = np.column_stack([industry, beta, rows[["size", "value", "momentum"]].to_numpy()])
        style_neutral = ranked(pd.Series(xgb - design @ np.linalg.lstsq(design, xgb, rcond=None)[0]))
        f1 = mix_score(fields, industry, beta, None)["mix"]
        f1_target = exposures_capped(.25 * b * (f1 - b @ f1), industry, beta)
        base = active_weights(xgb, b, group)
        d = rows["specific_variance_daily"].to_numpy()
        est = risk(base, factor_root, d)
        matched = base * min(1., risk(f1_target, factor_root, d) / est) if est > 0 else base
        entries = rows.index.isin(recent).astype(float)
        ranked_tails = np.sign(xgb) * np.maximum(np.abs(xgb) - .6, 0)
        proposed = {
            "xgb_month": base, "xgb_week": base,
            "xgb_matched": matched,
            "xgb_style_neutral": active_weights(style_neutral, b, group),
            "xgb_defensive": active_weights(defensive, b, group),
            "equal_model_blend": active_weights((xgb + rf + ridge) / 3, b, group),
            "smooth_xgb": active_weights(smooth, b, group),
            "xgb_entry_blend": .5 * base + .5 * active_weights(entries, b, group),
            "xgb_top_bottom": active_weights(ranked_tails, b, group),
            "f1_score_blend": active_weights(.5 * xgb + .5 * f1, b, group),
        }
        if refine:
            tail = proposed["xgb_top_bottom"]
            proposed.update({name: tail for name in REFINEMENTS})
            proposed["tail_blend_buffer"] = .75 * tail + .25 * proposed["f1_score_blend"]
        if stagger or directional:
            week = pd.Timestamp(day).to_period("W-SUN")
            history = [(a, s) for stamp, a, s in older_targets if stamp < week]
            tail = proposed["xgb_top_bottom"]
            prior_aims = [a.reindex(rows.index, fill_value=0.).to_numpy() for a, _ in history[-2:]]
            two = clip_active(np.mean([tail, *prior_aims[-1:]], axis=0), b, group)
            three = clip_active(np.mean([tail, *prior_aims], axis=0), b, group)
            prior_score = history[-1][1].reindex(rows.index, fill_value=0.).to_numpy() if history else ranked_tails
            persistent = np.where(prior_score * ranked_tails > 0, ranked_tails, 0.)
            proposed.update({"stagger_two": two, "stagger_three": three, "stagger_liquid": two,
                             "stagger_buffer": three, "persistent_tail": active_weights(persistent, b, group),
                             "top_side": active_weights(np.maximum(ranked_tails, 0), b, group),
                             "bottom_side": active_weights(np.minimum(ranked_tails, 0), b, group)})
            if directional:
                bottom = proposed["bottom_side"]
                average = active_weights(.5 * np.minimum(ranked_tails, 0) + .5 * np.minimum(prior_score, 0), b, group)
                proposed.update({"bottom_biweekly_a": bottom, "bottom_biweekly_b": bottom, "bottom_buffer": bottom,
                                 "bottom_persistent": active_weights(np.minimum(persistent, 0), b, group),
                                 "bottom_average_two": average, "bottom_average_buffer": average})
            older_targets = [(t, a, s) for t, a, s in older_targets[-3:] if t < week]
            older_targets.append((week, pd.Series(tail, index=rows.index), pd.Series(ranked_tails, index=rows.index)))
        books[day] = {name: exposures_capped(a, industry, beta) for name, a in proposed.items()}
    return books, pd.DataFrame(coverage, columns=["execution_date", "signal_date", "minimum_model_coverage"])


def manage_turnover(name, target, benchmark, current, industry, beta, adv):
    adjustments = {"tail_buffer05": .00005, "tail_buffer1": .00010, "tail_blend_buffer": .00005,
                   "stagger_buffer": .00005, "bottom_buffer": .00005, "bottom_average_buffer": .00005}
    liquidity_buffered = name in {"tail_liquid_buffer", "stagger_liquid"}
    if current.sum() <= 0:
        return target
    gap = target - current
    if name == "tail_partial50":
        desired = current + .5 * gap
    elif name in adjustments or liquidity_buffered:
        if liquidity_buffered:
            positive = adv[adv > 0]
            typical = np.median(positive) if len(positive) else 0
            fraction = np.divide(typical, adv, out=np.full(len(adv), 9.0), where=adv > 0)
            deadband = .00005 * np.sqrt(fraction).clip(.5, 3)
        else:
            deadband = adjustments[name]
        desired = current + np.sign(gap) * np.maximum(np.abs(gap) - deadband, 0)
    else:
        return target
    active = clip_active(desired - benchmark, benchmark, industry.argmax(axis=1))
    return benchmark + exposures_capped(active, industry, beta)


def freeze_weekly_targets(records, scores, calendar, monthly, source, output, *, proof=None):
    """Create the primary and control targets without running the legacy fee replay."""
    dates = rebalance_dates(calendar, min(monthly), END)
    if dates.difference(record[0] for record in records):
        raise ValueError("Missing decision inputs on the weekly rebalance calendar")
    targets, audit = [], []
    missing = pd.DataFrame(columns=["available_date", WEEKLY.signal_field])
    for day, stamp, rows, fields, industry, beta, _, factor_root, _ in records:
        b = rows["benchmark_weight"].to_numpy()
        securities = rows.index.to_numpy()
        books = {"B0": b} if day in monthly else {}
        if day in dates:
            session = calendar.get_loc(day)
            if session == 0 or stamp != calendar[session - 1]:
                raise ValueError(f"The weekly signal on {day} must use the previous exchange session")
            signal = scores_known_before(scores.get(stamp, missing), rows.index, day)
            coverage = signal.notna().mean()
            q = ranked(signal)
            tails = np.sign(q) * np.maximum(np.abs(q) - WEEKLY.tail_cut, 0)
            groups = industry.argmax(axis=1)
            proposed = active_weights(tails, b, groups) if coverage >= WEEKLY.minimum_score_coverage else np.zeros_like(b)
            defensive = mix_score(fields, industry, beta, None)["mix"]
            f1 = clip_active(.25 * b * (defensive - b @ defensive), b, groups)
            d = rows["specific_variance_daily"].to_numpy()
            for name, a in ((WEEKLY.primary_strategy, proposed), ("F1", f1)):
                active = risk_bound(exposures_capped(a, industry, beta), b, industry, beta, factor_root, d)
                books[name] = b + active
                audit.append((day, stamp, name, coverage, np.abs(active).sum() / 2, risk(active, factor_root, d)))
            books[WEEKLY.passive_control] = b
        for name, weights in books.items():
            targets.append(pd.DataFrame({"trade_date": day, "strategy": name,
                                         "security_id": securities, "target_weight": weights}))
    if proof is not None and not any(row[2] == WEEKLY.primary_strategy and row[3] >= WEEKLY.minimum_score_coverage
                                    for row in audit):
        raise AdmissionError("All active weeks lack timely scores. No active target archive was produced.")
    path = output / "targets.parquet"
    pd.concat(targets, ignore_index=True).to_parquet(path, index=False)
    pd.DataFrame(audit, columns=["execution_date", "signal_date", "strategy", "forecast_coverage",
                               "active_share", "predicted_annual_tracking_error"]).to_csv(
        output / "target_audit.csv", index=False)
    with path.open("rb") as file:
        target_hash = file_digest(file, "sha256").hexdigest()
    manifest = {
        "policy": WEEKLY.manifest(), "targets_sha256": target_hash,
        "research_end": END, "weekly_dates": sorted(dates),
        "source_training_last_known": source["training_last_known"],
        "source_scores_sha256": source["scores"]["sha256"], "holdout_accessed": False,
        **({"decision_proof": proof} if proof is not None else {}),
    }
    (output / "selection.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", choices=list(REFERENCES), default="000852")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--refine", action="store_true", help="Evaluate cost-aware variants of tail allocation")
    parser.add_argument("--stagger", action="store_true", help="Average multiple weeks or separate directional tails")
    parser.add_argument("--directional", action="store_true", help="Skip weak stocks while keeping both rebalance phases")
    parser.add_argument("--phase-controls", action="store_true", help="Add passive controls for each biweekly phase")
    parser.add_argument("--weekly-only", action="store_true", help="Use a single planned rebalance per trading week")
    parser.add_argument("--readiness-ledger", type=Path, help="Verified CSI 1000 readiness ledger")
    parser.add_argument("--weekly-receipts", type=Path, help="Point-in-time receipts for every weekly opening")
    parser.add_argument("--receipt-files", type=Path, help="Directory with immutable source receipt files")
    args = parser.parse_args()
    if args.index != "000852" and not args.freeze:
        parser.error("Supply the CSI 1000 research-period selection for transfer")
    if args.phase_controls and not args.refine:
        parser.error("Phase controls are defined for the biweekly tail experiment")
    proof = None
    if args.weekly_only:
        if args.index != "000852" or not args.readiness_ledger or any((args.refine, args.directional, args.stagger, args.freeze)):
            parser.error("The weekly specification requires CSI 1000 readiness and a standalone run")
        try:
            require_archive_coverage(args.readiness_ledger, args.index, "2014-11-03", END,
                                     calendar_path=PANEL / "calendar.csv")
            stored, expected, proof = weekly_input_proof(PANEL / "calendar.csv", args.readiness_ledger,
                                                         args.weekly_receipts, args.receipt_files, START, END)
        except AdmissionError as error:
            parser.error(str(error))
    args.output.mkdir(parents=True)
    cfg = json.loads((PROJECT / "config/research-v1.json").read_text())
    basket, f, names, official = benchmark(args.index, target_cutoff=END if args.weekly_only else None)
    basket = basket.loc[basket["risk_date"].between(START, END)]
    if official is not None:
        official = official.loc[official.index <= END]
    monthly = set(basket["risk_date"])
    direct_roster = args.weekly_only and NATIVE_DIGEST in proof
    if args.weekly_only:
        admitted = verified_weekly_baskets(args.weekly_receipts, args.receipt_files, proof["weekly_receipts_sha256"])
        if direct_roster:
            from bind_opening_roster import read_native_roster
            basket, f, names, monthly = read_native_roster(args.readiness_ledger, proof[NATIVE_DIGEST], admitted,
                                                          stored, START, END, basket)
        if rebalance_dates(stored, min(monthly), END) != expected:
            raise AdmissionError("The historical basket does not cover the independently verified weekly calendar")
    else:
        stored = pd.Index(pd.read_csv(PANEL / "calendar.csv", dtype=str)["trade_date"])
    extra = weekly_risk_dates(stored[stored <= END], monthly)
    anchors = [stored[stored.get_loc(d) - 1] for d in extra]
    features, prices, sessions = load_market(basket, anchors, replay_start=min(monthly))
    sessions = sessions[sessions <= END]
    weekly, f = (basket, f) if direct_roster else dated_weekly_rosters(basket, prices, sessions, f, extra)
    records, _ = signal_rows(weekly, features, prices, sessions, f, names, sample_until=min(monthly),
                             strict_prior=args.weekly_only)
    if args.weekly_only:
        for day, _, roster, *_ in records:
            if day in expected:
                assert_roster_matches_basket(day, roster, admitted[day])
    scores, source = load_scores("2020-01-01", END, verify_digest=args.weekly_only)
    if args.weekly_only:
        freeze_weekly_targets(records, scores, stored, monthly, source, args.output, proof=proof)
        return
    targets, coverage = aims_at(records, scores, sessions, monthly, args.refine, args.stagger, args.directional)
    coverage.to_csv(args.output / "score_coverage.csv", index=False)
    catalog = dict(CATALOG)
    variants = args.refine or args.stagger or args.directional
    if variants:
        keep = ("B0", "F1", "B0_week", "f1_score_blend", "xgb_top_bottom")
        catalog = {name: CATALOG[name] for name in keep}
        for enabled, rules in ((args.refine, REFINEMENTS), (args.stagger, STAGGERED),
                               (args.directional, ("bottom_side", *DIRECTIONAL))):
            if enabled:
                catalog.update({name: (name, "prepared_fixed") for name in rules})
    schedules = {name: monthly if name in {"B0", "F1", "xgb_month"} else monthly | extra for name in catalog}
    for enabled, pair in ((args.refine, ("tail_biweekly_a", "tail_biweekly_b")),
                          (args.directional, ("bottom_biweekly_a", "bottom_biweekly_b"))):
        if not enabled:
            continue
        # Use alternate calendar weeks, retaining all baseline monthly updates.
        for phase, name in enumerate(pair):
            dates = {date for date in extra if (pd.Timestamp(date) - pd.Timestamp("2020-01-06")).days // 7 % 2 == phase}
            schedules[name] = monthly | dates
    controls = {"B0_phase_a", "B0_phase_b"} if args.phase_controls else set()
    if controls:
        for suffix in ("a", "b"):
            name = f"B0_phase_{suffix}"
            catalog[name] = CATALOG["B0"]
            schedules[name] = schedules[f"tail_biweekly_{suffix}"]
    picked = json.loads(args.freeze.read_text())["selected_in_2020_2021"] if args.freeze else None
    windows = ({"transfer_2024": ("2024-01-01", END)} if args.freeze else
               {"selection_2020_2021": (START, "2021-12-31"),
                "historical_2022_2024": ("2022-01-01", END),
                "2022_2023": ("2022-01-01", "2023-12-31"), "2024": ("2024-01-01", END)})
    for fee in ((20, 10) if variants else (10, 20)):
        daily, audit, weights = research_replay(
            records, prices, sessions, official, cfg, catalog, None, fee,
            catalog=catalog, replay_start=min(monthly), score_builder=mix_score, schedule=schedules,
            prepared_active=targets, adjust_prepared=manage_turnover if variants else None,
        )
        evaluation = daily.loc[~daily["strategy"].isin(controls)]
        metrics = pd.concat([summarize(evaluation, REFERENCES[args.index], *bounds, name)
                            for name, bounds in windows.items()],
                            ignore_index=True)
        if picked is None:
            m = metrics.query("window == 'selection_2020_2021' and strategy != 'B0_week'")
            picked = validation_pick(m)
        folder = args.output / f"cost-{fee}"
        folder.mkdir()
        daily.to_csv(folder / "daily.csv", index=False)
        audit.to_csv(folder / "rebalance.csv", index=False)
        weights.to_parquet(folder / "weights.parquet", index=False)
        metrics.to_csv(folder / "metrics.csv", index=False)
        if fee == (20 if variants else 10):
            (args.output / "selection.json").write_text(json.dumps({
                "index": args.index, "selected_in_2020_2021": picked,
                "source_training_last_known": source["training_last_known"],
                "source_scores_sha256": source["scores"]["sha256"],
                "source_target": source["target"], "source_label_window": source["label_window"],
                "research_dates": windows, "holdout_accessed": False,
                "selection_cost_bp": fee, "refinements_selected_after_initial_study": variants,
            }, indent=2) + "\n")
        print(args.index, fee, picked, flush=True)


if __name__ == "__main__":
    main()
