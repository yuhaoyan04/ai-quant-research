"""Registered long-only economic replacement and causal multi-period portfolio study."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from pathlib import Path
import multiprocessing
import json
import numpy as np
import pandas as pd
import yaml
from quant_research.ingest import ROOT
from quant_research.research_boundary import require_sealed_research_policy
from quant_research.research_review import (
    freeze_plan,
    digest,
    checked_file,
    validate_training_segments,
    verify_cached_bundle,
)
from quant_research.portfolio_risk_inputs import read_risk_inputs
from quant_research.listing_status import read_listing_notices, restrictions_at
from quant_research.intraday_backtest import load_settings, dec, child_size
from fit_rich_factor_study import write_json
from run_close1d_research_replay import reference, observed_bar
from direction_account_v44 import DirectionAccount, adjust_intents
from plan_portfolio_v45 import plan
from analyze_framework_review_v35 import metrics

CONFIG = ROOT / "config/portfolio_decisions_v45.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
P = ROOT / CFG["output"]
CFG["variants"] = {
    name: dict(
        **spec,
        long=0.99,
        short=0.0,
        execution="strict",
        strict=True,
        borrow_rate=0.0,
        margin=1.0,
        liquid_short=False,
        direction="long",
    )
    for name, spec in CFG["variants"].items()
}

P37 = ROOT / "data/processed/a_share_advanced_pipeline_v37"
STAGED = ROOT / "data/processed/a_share_invested_budget_v39"
RISK = ROOT / "data/processed/a_share_portfolio_execution_v34/risk_inputs.npz"
NOTICES = ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv"
CONTEXT = {}


def choose(ranked, old, count=100, keep=200):
    candidates = set(ranked[:keep])
    retained = [sid for sid in old if sid in candidates]
    retained_set = set(retained)
    return (retained + [sid for sid in ranked if sid not in retained_set])[:count]


def simulate(task):
    model, variant = task
    ctx = CONTEXT
    spec = CFG["variants"][variant]
    out = ctx["out"] / f"{model}__{variant}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").exists():
        receipt = json.loads((out / "receipt.json").read_text())
        verify_cached_bundle(out, receipt)
        return receipt["result"]
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        max_participation=dec(0.05),
        reuse_sell_cash=True,
        average_fill_price=True,
        split_parent_orders=True,
        fee_scope="child",
        half_spread_tick_floor=dec(0.5),
        volatility_impact_coefficient=dec(0.5),
    )
    a = DirectionAccount(
        settings,
        capital=CFG["capital_cny"],
        borrow_rate=spec["borrow_rate"],
        margin_ratio=spec["margin"],
        execution_mode=spec["execution"],
    )
    targets = [{} for _ in range(5)]
    members = [{1: [], -1: []} for _ in range(5)]
    sources = [None] * 5
    vintage_days = [None] * 5
    session_index = {d: i for i, d in enumerate(ctx["sessions"])}
    nav = []
    positions = []
    plans = []
    previous = {}
    allocation_details = []
    refresh_count = 0
    for day_index, day in enumerate(ctx["sessions"]):
        a.begin(day)
        today = ctx["market"].get(day, {})
        status = ctx["restrictions"][day]
        for sid in list(a.positions):
            row = today.get(sid)
            if (
                row is not None
                and sid not in status.closed
                and np.isfinite(row.pre_close)
                and row.pre_close > 0
            ):
                action_count = len(a.actions)
                a.apply_action(sid, row.pre_close)
                if len(a.actions) > action_count:
                    adjust_intents(targets, a.actions[-1])
        for sleeve in targets:
            for sid in list(sleeve):
                row, prior = today.get(sid), previous.get(sid)
                if (
                    sid not in a.positions
                    and row is not None
                    and prior is not None
                    and np.isfinite(row.pre_close)
                    and np.isfinite(prior.close)
                    and abs(row.pre_close - prior.close) > 0.010001
                ):
                    sleeve.pop(sid)
        marks = {
            sid: float(reference(today.get(sid))[0]) if reference(today.get(sid)) else p
            for sid, p in a.prices.items()
        }
        score = ctx["scores"].get(day)
        signal = None
        planning_diagnostics = {}
        if score is not None:
            signal, ranking = score
            ranked = [
                sid
                for sid, val in ranking[model]
                if sid not in status.no_buy
                and sid in today
                and reference(today[sid]) is not None
                and not bool(today[sid].prefix_zero)
                and (sid not in previous or previous[sid].is_st != 1)
            ]
            ranked_set = set(ranked)
            low = [sid for sid, val in reversed(ranking[model]) if sid in ranked_set]
            if spec["liquid_short"]:
                est = ctx["risk"].at(signal, low)
                if est["source_date"] > np.datetime64(signal):
                    raise ValueError("Future ADV borrow proxy")
                liquid = [
                    sid
                    for sid, adv in sorted(
                        zip(low, est["adv"]), key=lambda p: (-p[1], p[0])
                    )
                    if sid.startswith(("sh.", "sz.")) and adv > 0
                ][:1000]
                allowed = set(liquid)
                low = [sid for sid in low if sid in allowed]
            refresh = refresh_count % 5
            refresh_count += 1
            capital = a.cash + sum(
                q * marks.get(sid, a.prices.get(sid, 0))
                for sid, q in a.positions.items()
            )
            sources[refresh] = signal
            vintage_days[refresh] = day
            refreshed = (
                [refresh]
                if spec["policy"] == "swap"
                else [j for j in range(5) if vintage_days[j] is not None]
            )
            state_snapshot = [sl.copy() for sl in targets]
            diagnostics = []
            for j in refreshed:
                vintage = vintage_days[j]
                vintage_rank = [
                    sid
                    for sid, val in ctx["scores"][vintage][1][model]
                    if sid in ranked_set
                ]
                age = session_index[day] - session_index[vintage]
                new, chosen, detail, rows = plan(
                    account=a,
                    today=today,
                    marks=marks,
                    ranked=vintage_rank,
                    old_names=members[j][1],
                    active_targets=state_snapshot[j],
                    all_targets=state_snapshot,
                    alpha=ctx["alphas"][vintage][model],
                    risk=ctx["risk"],
                    signal=signal,
                    capital=capital,
                    spec=spec,
                    portfolio=CFG["portfolio"],
                    rho=ctx["persistence"][model]["rho"],
                    age=age,
                    alpha_origin=sources[j],
                )
                for row in rows:
                    row["sleeve"] = j
                allocation_details.extend(rows)
                members[j][1] = chosen
                targets[j] = new
                diagnostics.append(detail)
            planning_diagnostics = dict(
                planned_budget=sum(d["planned_budget"] for d in diagnostics),
                replanned_sleeves=len(diagnostics),
                solver_retries=sum(d.get("retries", 0) for d in diagnostics),
                solver_fallbacks=sum(
                    d["status"].startswith("fallback") for d in diagnostics
                ),
                residual=max([d.get("residual", 0.0) for d in diagnostics] or [0.0]),
                swaps=sum(d.get("swaps", 0) for d in diagnostics),
                target_names=sum(d.get("target_names", 0) for d in diagnostics),
                forecast_fallbacks=sum(
                    d.get("forecast_fallbacks", 0) for d in diagnostics
                ),
            )
        # Known adverse states override every sleeve immediately; long and short exits both persist.
        risky = status.no_buy | {
            sid for sid in a.positions if sid in previous and previous[sid].is_st == 1
        }
        for sleeve in targets:
            for sid in list(sleeve):
                if sid in risky or sid in status.closed:
                    sleeve.pop(sid)
        desired = {}
        for sleeve in targets:
            for sid, q in sleeve.items():
                desired[sid] = desired.get(sid, 0) + q
        desired = {sid: q for sid, q in desired.items() if q}
        for sid in desired:
            quote = reference(today.get(sid))
            if quote:
                marks[sid] = float(quote[0])
        capital = a.cash + sum(
            q * marks.get(sid, a.prices.get(sid, 0)) for sid, q in a.positions.items()
        )
        funding = sum(
            max(q, 0) * marks.get(sid, 0)
            + spec["margin"] * max(-q, 0) * marks.get(sid, 0)
            for sid, q in desired.items()
        )
        scale = min(1.0, 0.99 * capital / funding) if funding > 0 else 1.0
        if scale < 1:
            for sleeve in targets:
                for sid, q in list(sleeve.items()):
                    sleeve[sid] = (1 if q > 0 else -1) * int(abs(q) * scale)
                    if not sleeve[sid]:
                        sleeve.pop(sid)
            desired = {}
            for sleeve in targets:
                for sid, q in sleeve.items():
                    desired[sid] = desired.get(sid, 0) + q
        tasks = []
        for sid in sorted(desired.keys() | a.positions.keys()):
            old = a.positions.get(sid, 0)
            target = desired.get(sid, 0)
            row = today.get(sid)
            quote = reference(row)
            if quote is None or sid in status.closed:
                continue
            p = float(quote[0])
            marks[sid] = p
            if old > 0 and target < old:
                tasks.append((0, sid, "long_sell", old - max(0, target), p))
            if old < 0 and target > old:
                tasks.append((1, sid, "cover", min(0, target) - old, p))
            if target < min(0, old):
                tasks.append((2, sid, "short_open", min(0, old) - target, p))
            if target > max(0, old):
                tasks.append((3, sid, "long_buy", target - max(0, old), p))
        fill_start = len(a.fills)
        events_start = len(a.events)
        from types import MappingProxyType

        marks = MappingProxyType(marks)
        a.prepare_marks(marks)
        task_names = list(dict.fromkeys(t[1] for t in tasks))
        batch_risk = (
            ctx["risk"].at(signal, task_names)
            if signal is not None and task_names
            else None
        )
        if batch_risk is not None and batch_risk["source_date"] > np.datetime64(signal):
            raise ValueError("Future execution risk")
        risk_index = {sid: i for i, sid in enumerate(task_names)}
        for _, sid, kind, q, p in sorted(tasks):
            row = today[sid]
            if kind in {"long_buy", "short_open"} and (sid in risky or row.is_st == 1):
                continue
            if signal is None:
                continue
            bar = observed_bar(
                row,
                previous.get(sid),
                settings.window_end,
                halted=not bool(row.observed_trade),
                session_ordinals=ctx["ordinals"],
            )
            if bar is not None:
                j = risk_index[sid]
                bar = replace(
                    bar,
                    daily_volatility=batch_risk["sigma"][j],
                    average_daily_amount=batch_risk["adv"][j],
                )
            prior_fills = len(a.fills)
            a.execute(
                sid, row.instrument_id, kind, q, p, bar, signal=signal, marks=marks
            )
            if len(a.fills) > prior_fills:
                origins = [
                    sources[i]
                    for i, sl in enumerate(targets)
                    if sid in sl and sources[i] is not None
                ]
                a.fills[-1]["intent_origin_date"] = min(origins) if origins else signal
        closing = {
            sid: float(today[sid].close)
            for sid in a.positions
            if sid in today and np.isfinite(today[sid].close) and today[sid].close > 0
        }
        record = a.close(closing, status.closed)
        fills = a.fills[fill_start:]
        record.update(
            turnover=sum(f["notional"] for f in fills) / max(capital, 1),
            fees=sum(f["fee"] for f in fills),
            slippage=sum(f["slippage"] for f in fills),
            orders=len(tasks),
            fills=len(fills),
            planning_scale=scale,
            model_signal_date=signal,
            margin_deficit=max(0.0, -record["free_cash"]),
            requested_shares=sum(t[3] for t in tasks),
            filled_shares=sum(f["shares"] for f in fills),
        )
        nav.append(record)
        for sid, q in a.positions.items():
            positions.append(
                dict(
                    trade_date=day,
                    security_id=sid,
                    shares=q,
                    mark=a.prices[sid],
                    value=q * a.prices[sid],
                    restricted=a.restricted.get(sid, 0.0),
                )
            )
        plans.append(
            dict(
                trade_date=day,
                signal_date=signal,
                desired_long=sum(
                    max(q, 0) * marks.get(sid, 0) for sid, q in desired.items()
                ),
                desired_short=sum(
                    max(-q, 0) * marks.get(sid, 0) for sid, q in desired.items()
                ),
                scale=scale,
                **planning_diagnostics,
                **{f"sleeve_{i}_signal": source for i, source in enumerate(sources)},
            )
        )
        previous = today
    frames = {
        "nav": pd.DataFrame(nav).rename(columns={"return_": "return"}),
        "positions": pd.DataFrame(positions),
        "fills": pd.DataFrame(a.fills),
        "events": pd.DataFrame(a.events),
        "actions": pd.DataFrame(a.actions),
        "borrow": pd.DataFrame(a.funding),
        "plans": pd.DataFrame(plans),
        "allocations": pd.DataFrame(allocation_details),
    }
    for name, frame in frames.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    n = frames["nav"]
    stat = metrics(
        n["return"].to_numpy(), (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days
    )
    result = dict(
        model=model,
        variant=variant,
        execution=spec["execution"],
        direction=spec["direction"],
        **stat,
        mean_gross=float(n.gross_exposure.iloc[20:].mean()),
        mean_net=float(n.net_exposure.iloc[20:].mean()),
        mean_long=float(n.long_weight.iloc[20:].mean()),
        mean_short=float(n.short_weight.iloc[20:].mean()),
        mean_cash=float((n.cash / n.nav).mean()),
        mean_restricted=float((n.restricted_proceeds / n.nav).mean()),
        annual_turnover=float(n.turnover.mean() * 252),
        fees=float(n.fees.sum()),
        borrow=float(n.borrow_fee.sum()),
        slippage=float(n.slippage.sum()),
        orders=int(n.orders.sum()),
        fills=int(n.fills.sum()),
        margin_deficit_days=int(n.margin_deficit.gt(0.02).sum()),
        max_margin_deficit=float(n.margin_deficit.max()),
        unresolved_closed_shorts=int(n.unresolved_closed_shorts.iloc[-1]),
    )
    write_json(
        out / "receipt.json",
        dict(
            result=result,
            holdout_accessed=False,
            files={f.name: digest(f) for f in out.glob("*.parquet")},
        ),
    )
    print(
        ctx["label"],
        model,
        variant,
        f"Sharpe {stat['sharpe']:.3f} CAGR {stat['cagr']:.2%} DD {stat['max_drawdown']:.2%}",
        flush=True,
    )
    return result


def one(year, preflight=False):
    label = "continuous" if year is None else f"fold_{year}"
    out = P / ("technical_preflight" if preflight else "") / label
    if (out / "receipt.json").exists():
        verify_cached_bundle(out, json.loads((out / "receipt.json").read_text()))
        return
    score_root = P37 / label / "scores"
    sm = json.loads((score_root / "manifest.json").read_text())
    checked_file(score_root / sm["scores"]["path"], sm["scores"]["sha256"])
    market_root = STAGED / label / "market"
    mm = json.loads((market_root / "manifest.json").read_text())
    checked_file(market_root / "market.parquet", mm["files"]["market.parquet"])
    sessions = [date.fromisoformat(d) for d in mm["sessions"]]
    if preflight:
        sessions = sessions[:8]
    require_sealed_research_policy(
        dict(holdout_accessed=False, research_end_exclusive="2025-01-01")
    )
    scores = pd.read_parquet(
        score_root / sm["scores"]["path"],
        columns=[
            "trade_date",
            "available_date",
            "security_id",
            "xgb_score",
            "ridge_score",
            "xgb_curve_raw_score",
            "ridge_curve_raw_score",
        ],
    )
    scores = scores.loc[
        pd.to_datetime(scores.available_date).le(pd.Timestamp(sessions[-1]))
    ].copy()
    validate_training_segments(scores.trade_date, sm)
    order = {d: i for i, d in enumerate(sessions)}
    scores.trade_date = pd.to_datetime(scores.trade_date).dt.date
    scores.available_date = pd.to_datetime(scores.available_date).dt.date
    if not all(
        order[t] + 1 == order[a]
        for t, a in zip(scores.trade_date, scores.available_date)
    ):
        raise ValueError("Wrong score lag")
    # Verify every original OOF calibration used by the immutable score channels.
    for cut in (CFG["folds"] if year is None else [year]):
        source = P37 / f"fold_{cut}"
        fold_manifest = json.loads((source / "scores/manifest.json").read_text())
        for file, sha in fold_manifest["calibration_files"].items():
            checked_file(source / "calibration" / file, sha)
            cal = json.loads((source / "calibration" / file).read_text())
            if cal["last_label_known"] >= f"{cut}-01-01":
                raise ValueError("Immature return calibration")
    forecast_folder = P / "inputs" / label
    forecast_manifest = json.loads((forecast_folder / "manifest.json").read_text())
    verify_cached_bundle(forecast_folder, forecast_manifest)
    if forecast_manifest["source_sha256"] != digest(market_root / "manifest.json"):
        raise ValueError("Mismatched liquidity source")
    frame = pd.read_parquet(market_root / "market.parquet")
    frame = frame.merge(
        pd.read_parquet(forecast_folder / "liquidity.parquet"),
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    frame.trade_date = pd.to_datetime(frame.trade_date).dt.date
    frame.first_trade_date = pd.to_datetime(frame.first_trade_date).dt.date
    markets = {
        d: {r.security_id: r for r in g.itertuples(index=False)}
        for d, g in frame.groupby("trade_date", sort=False)
    }
    predictions = {}
    alphas = {}
    for day, g in scores.groupby("available_date", sort=False):
        signal = g.trade_date.iloc[0]
        alphas[day] = {
            model: dict(zip(g.security_id, g[f"{model}_curve_raw_score"]))
            for model in CFG["models"]
        }
        if any(sid not in markets.get(day, {}) for sid in g.security_id):
            raise ValueError("Bottom-score market coverage incomplete")
        predictions[day] = (
            signal,
            {
                model: sorted(
                    zip(g.security_id, g[f"{model}_score"]), key=lambda p: (-p[1], p[0])
                )
                for model in CFG["models"]
            },
        )
    notices = read_listing_notices(NOTICES, date.fromisoformat(mm["sessions"][-1]))
    calendar = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet",
        filters=[
            ("is_open", "=", "1"),
            ("cal_date", ">=", "2019-12-01"),
            ("cal_date", "<", "2025-01-01"),
        ],
    )
    ordinals = {
        day: i
        for i, day in enumerate(sorted(pd.to_datetime(calendar.cal_date).dt.date))
    }
    CONTEXT.update(
        label=label,
        out=out,
        sessions=sessions,
        market=markets,
        scores=predictions,
        alphas=alphas,
        persistence=json.loads((P / "inputs/persistence.json").read_text())["models"],
        risk=read_risk_inputs(RISK),
        restrictions={d: restrictions_at(notices, d) for d in sessions},
        ordinals=ordinals,
    )
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=CFG["workers_per_batch"],
        mp_context=multiprocessing.get_context("fork"),
    ) as pool:
        results = list(
            pool.map(
                simulate,
                [(model, v) for model in CFG["models"] for v in CFG["variants"]],
            )
        )
    pd.DataFrame(results).to_csv(out / "summary.csv", index=False)
    files = [
        out / "summary.csv",
        *[
            out / f"{m}__{v}/receipt.json"
            for m in CFG["models"]
            for v in CFG["variants"]
        ],
    ]
    write_json(
        out / "receipt.json",
        dict(
            holdout_accessed=False,
            market_manifest_sha256=digest(market_root / "manifest.json"),
            scores_manifest_sha256=digest(score_root / "manifest.json"),
            files={str(f.relative_to(out)): digest(f) for f in files},
        ),
    )


def run():
    require_sealed_research_policy(CFG)
    files = [
        CONFIG,
        Path(__file__),
        ROOT / "scripts/direction_account_v44.py",
        ROOT / "scripts/plan_portfolio_v45.py",
        ROOT / "scripts/portfolio_policy_v45.py",
        ROOT / "scripts/prepare_portfolio_v45.py",
        P / "inputs/persistence.json",
        *[
            P / "inputs" / label / "manifest.json"
            for label in ["continuous", *[f"fold_{y}" for y in CFG["folds"]]]
        ],
        ROOT / "scripts/run_close1d_research_replay.py",
        RISK,
        NOTICES,
        ROOT / "config/intraday_backtest.yaml",
        ROOT / "data/processed/a_share_direction_execution_v44_final/audit.json",
    ]
    files += list((ROOT / "src/quant_research").glob("*.py"))
    freeze_plan(
        P / "registered_plan.json",
        dict(
            protocol=CFG,
            sources={str(f.relative_to(ROOT)): digest(f) for f in files},
            holdout_accessed=False,
        ),
    )
    for f in files:
        if f.suffix in [".py", ".yaml"]:
            dst = P / "executed_sources" / f.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                dst.write_bytes(f.read_bytes())
            checked_file(dst, digest(f))
    one(None)
    with ProcessPoolExecutor(
        max_workers=CFG["parallel_batches"],
        mp_context=multiprocessing.get_context("fork"),
    ) as pool:
        list(pool.map(one, CFG["folds"]))


if __name__ == "__main__":
    import sys

    one(2020, preflight=True) if "--preflight" in sys.argv else run()
