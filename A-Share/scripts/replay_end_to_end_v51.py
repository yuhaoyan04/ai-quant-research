"""Clock-specific shared-account replay of independently fitted close/open Y.

The opening scenario is conditional on auction liquidity, which five-minute
data cannot verify. Auction quantities use the prior close, not the unknown
opening price. Tail targets use a known 14:45 quote. All daily NAVs use EOD marks.
"""

import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, time
import json
import multiprocessing
from types import MappingProxyType
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from quant_research.ingest import ROOT
from quant_research.intraday_backtest import load_settings, dec, child_size
from quant_research.listing_status import read_listing_notices, restrictions_at
from quant_research.sleeve_attribution import SleeveAttribution
from quant_research.research_review import digest, freeze_plan, verify_cached_bundle
from direction_account_v44 import adjust_intents
from direction_account_v51 import DirectionAccount
from run_close1d_research_replay import observed_bar, band
from quant_research.auction_funding import reserve_opening_intents
from research_direction_execution_v44 import choose
from analyze_framework_review_v35 import metrics
from fit_rich_factor_study import write_json
from research_end_to_end_v51 import P, DATA, CFG, context, tasks, task_id

CTX = {}


def setup():
    if CTX:
        return
    freeze_plan(
        P / "auction_funding_plan.json",
        dict(
            parent_plan_sha256=digest(P / "plan.json"),
            rules="Reserve known upper-limit cash and fees before all opening matches; no same-window sale proceeds, favorable-price releases or unfilled-order releases fund other bids. Cover may use its own restricted proceeds/cash collateral. Identical rule retained in first-5m execution sensitivity.",
            implementation_sha256=digest(
                ROOT / "src/quant_research/auction_funding.py"
            ),
            account_sha256=digest(ROOT / "scripts/direction_account_v51.py"),
            outcomes_used_to_choose_policy=False,
            holdout_accessed=False,
        ),
    )
    # Millions of immutable, acyclic market tuples otherwise trigger repeated
    # whole-heap cyclic-GC scans. Reference-counted reclamation remains active.
    gc.disable()
    c = context()
    fields = [
        "security_id",
        "instrument_id",
        "trade_date",
        "pre_close",
        "open",
        "close",
        "is_st",
        "first_trade_date",
        "qfq_status",
        "qfq_history_multiplier",
        "decision_quote",
        "low",
        "high",
        "shares",
        "amount",
        "quote_valid",
        "trades_valid",
        "prefix_zero",
        "sigma",
        "adv",
    ]
    f = pd.read_parquet(DATA / "market.parquet", columns=fields)
    f.trade_date = pd.to_datetime(f.trade_date).dt.date
    f.first_trade_date = pd.to_datetime(f.first_trade_date).dt.date
    opened = pd.read_parquet(P / "open_windows/windows.parquet")
    opened.trade_date = pd.to_datetime(opened.trade_date).dt.date
    g = f.drop(
        columns=[
            "decision_quote",
            "low",
            "high",
            "shares",
            "amount",
            "quote_valid",
            "trades_valid",
            "prefix_zero",
        ]
    )
    g = g.merge(
        opened[
            [
                "security_id",
                "trade_date",
                "low",
                "high",
                "shares",
                "amount",
                "quote_valid",
                "trades_valid",
            ]
        ],
        on=["security_id", "trade_date"],
        how="left",
        validate="one_to_one",
    )
    # Only known reference is used for auction order sizing. Realized opening
    # price stays in row.open for fill/marking, never reference().
    g["decision_quote"] = g.pre_close
    g["prefix_zero"] = False
    f["prefix_zero"] = f.prefix_zero.fillna(False)
    days = sorted(f.trade_date.unique())
    notices = read_listing_notices(
        ROOT / "data/a_share_full/delisting_notices_research_v2/listing_notices.csv",
        days[-1],
    )
    restrictions = {d: restrictions_at(notices, d) for d in days}
    markets = {
        clock: {
            d: {r.security_id: r for r in z.itertuples(index=False)}
            for d, z in frame.groupby("trade_date", sort=True)
        }
        for clock, frame in [("close", f), ("open", g)]
    }
    approved = {
        d: set(z.security_id)
        for d, z in f.loc[
            f.qfq_status.eq("linked") & f.qfq_history_multiplier.sub(1).abs().gt(1e-10)
        ].groupby("trade_date")
    }
    official = {
        (d, s): float(p)
        for d, s, p in f[["trade_date", "security_id", "open"]].itertuples(
            index=False, name=None
        )
        if np.isfinite(p) and p > 0
    }
    calendar = pd.read_parquet(
        ROOT / "data/a_share_full/calendar.parquet",
        filters=[("cal_date", "<", "2025-01-01")],
    )
    cal = sorted(
        pd.to_datetime(
            calendar.loc[calendar.is_open.astype(str).eq("1"), "cal_date"]
        ).dt.date
    )
    assert days == [d for d in cal if d.year >= 2020]
    CTX.update(
        markets=markets,
        days=days,
        restrictions=restrictions,
        approved=approved,
        official_open=official,
        ordinals={d: i for i, d in enumerate(cal)},
        slices={pd.Timestamp(c["dates"][s.start]).date(): s for s in c["slices"]},
        previous=dict(zip(days[1:], days[:-1])),
    )
    print("Paired execution clocks ready", len(days), flush=True)


def planning_price(row):
    if row is None:
        return None
    p = row.decision_quote
    return float(p) if np.isfinite(p) and p > 0 else None


def weights_for(selected, scores, rows, kind, direction):
    if not selected:
        return np.array([])
    a = np.array([direction * scores[s] for s in selected])
    if kind == "equal":
        w = np.ones(len(a))
    elif kind == "rank_tilt":
        w = 0.5 + (rankdata(a) - 1) / max(1, len(a) - 1)
    elif kind == "z_softmax":
        sd = a.std()
        w = np.exp(np.clip((a - a.mean()) / sd, -3, 3)) if sd > 0 else np.ones(len(a))
    elif kind == "inverse_vol":
        tilt = 0.5 + (rankdata(a) - 1) / max(1, len(a) - 1)
        w = tilt / np.array([max(0.005, rows[s].sigma) for s in selected])
    else:
        raise ValueError("Unknown weight algorithm")
    return w / w.sum()


def predictions_for(spec):
    """Map each signal day to a precomputed fit; no fitting inside replay."""
    c = context()
    if spec["kind"] == "fit":
        ids = [spec["fit_id"]]
    else:
        model, label = spec["model"], spec["label"]
        regime, span = spec["regime"], spec["months"]
        ids = []
        for boundary in pd.date_range(
            spec.get("start", "2020-01-01"), "2024-12-01", freq=f"{span}MS"
        ):
            start = (
                pd.Timestamp("2010-01-01")
                if regime == "expanding"
                else boundary - pd.DateOffset(years=5 if regime == "rolling5" else 8)
            )
            covered = (
                6 if boundary.month in (1, 7) else 3 if boundary.month in (4, 10) else 1
            )
            end = min(
                boundary + pd.DateOffset(months=covered), pd.Timestamp("2025-01-01")
            )
            ids.append(
                task_id(
                    (
                        label,
                        model,
                        "rank",
                        "median",
                        str(start.date()),
                        str(boundary.date()),
                        str(end.date()),
                        "adaptive",
                    )
                )
            )
    out = {}
    for fitid in ids:
        folder = P / "fits" / fitid
        meta = json.loads((folder / "receipt.json").read_text())
        pred = np.load(folder / "prediction.npy", mmap_mode="r")
        first, last = meta["first"], meta["last"]
        signalend = np.datetime64(meta["task"][6])
        if spec["kind"] != "fit":
            signalend = min(
                signalend,
                np.datetime64(
                    pd.Timestamp(meta["task"][5]) + pd.DateOffset(months=spec["months"])
                ),
            )
        for day, s in CTX["slices"].items():
            if s.start < first or s.stop > last or np.datetime64(day) >= signalend:
                continue
            val = np.asarray(pred[s.start - first : s.stop - first], float)
            if spec.get("risk", 0):
                rank = 2 * (rankdata(val) - 1) / max(1, len(val) - 1) - 1
                cols = [
                    c["names"].index(n)
                    for n in [
                        "volatility_60d",
                        "downside_volatility_60d",
                        "market_residual_vol_60d",
                    ]
                ]
                val = rank - spec["risk"] * c["x"]["rank"][s][:, cols].mean(axis=1)
            names = c["keys"].security_id.iloc[s].to_numpy()
            order = np.lexsort((names, -val))
            out[day] = list(zip(names[order], val[order]))
    return out


def simulate(spec):
    out = P / "accounts" / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "receipt.json").exists():
        receipt = json.loads((out / "receipt.json").read_text())
        verify_cached_bundle(out, receipt)
        return receipt["result"]
    scores = predictions_for(spec)
    clock = "open" if spec["label"] == "open5d" else "close"
    start = spec.get("start", date(2020, 1, 1))
    if isinstance(start, str):
        start = date.fromisoformat(start)
    days = [d for d in CTX["days"] if d >= start]
    participation = spec.get("participation", 0.05)
    settings = replace(
        load_settings(slippage="vwap_with_impact"),
        max_participation=dec(participation),
        reuse_sell_cash=True,
        average_fill_price=True,
        split_parent_orders=True,
        fee_scope="child",
        half_spread_tick_floor=dec(0.5),
        volatility_impact_coefficient=dec(spec.get("impact_coefficient", 0.5)),
    )
    direction = spec.get("direction", "long")
    long, short = {"long": (0.99, 0), "short": (0, 0.99), "long_short": (0.495, 0.495)}[
        direction
    ]
    a = DirectionAccount(
        settings,
        capital=1e8,
        borrow_rate=0.08 if short else 0,
        margin_ratio=1,
        execution_mode="strict",
        clock=clock,
        official_open=CTX["official_open"],
        approved_actions=CTX["approved"],
        opening_basis=spec.get("opening_basis", "official"),
        participation=participation,
    )
    book = SleeveAttribution(1e8)
    targets = [{} for _ in range(5)]
    members = [{1: [], -1: []} for _ in range(5)]
    origins = [None] * 5
    nav, position_rows, sleeve_rows, plans = [], [], [], []
    unconfirmed_events = []
    opening_reservations = []
    count = 0
    previous = {}
    for day in days:
        a.begin(day)
        rows = CTX["markets"][clock][day]
        status = CTX["restrictions"][day]
        before_actions = len(a.actions)
        for sid in list(a.positions):
            r = rows.get(sid)
            if (
                r is not None
                and getattr(r, "qfq_status", "") == "unconfirmed_action_break"
            ):
                unconfirmed_events.append(
                    dict(
                        trade_date=day,
                        security_id=sid,
                        shares=a.positions[sid],
                        previous_mark=a.prices.get(sid),
                        published_reference=r.pre_close,
                    )
                )
            if (
                r is not None
                and sid not in status.closed
                and np.isfinite(r.pre_close)
                and r.pre_close > 0
            ):
                n = len(a.actions)
                a.apply_action(sid, r.pre_close)
                if len(a.actions) > n:
                    adjust_intents(targets, a.actions[-1])
        book.apply_actions(a.actions[before_actions:])
        before = dict(a.positions)
        start_prices = dict(a.prices)
        marks = {sid: planning_price(rows.get(sid)) or p for sid, p in a.prices.items()}
        signal = CTX["previous"].get(day)
        ranking = scores.get(signal) if signal is not None and signal >= start else None
        if ranking is not None:
            ranked = [
                s
                for s, v in ranking
                if s not in status.no_buy
                and s in rows
                and rows[s].is_st == 0
                and planning_price(rows[s]) is not None
                and not bool(rows[s].prefix_zero)
                and (
                    not spec.get("adv_floor_cny", 0)
                    or np.isfinite(rows[s].adv)
                    and rows[s].adv >= spec["adv_floor_cny"]
                )
            ]
            low = list(reversed(ranked))
            values = dict(ranking)
            refresh = count % 5
            count += 1
            capital = a.cash + sum(q * marks[s] for s, q in a.positions.items())
            names_per_leg = 200 // (int(long > 0) + int(short > 0))
            new = {}
            old_target = targets[refresh]
            for sign, candidates, budget in [(1, ranked, long), (-1, low, short)]:
                old = [
                    s
                    for s in members[refresh][sign]
                    if a.positions.get(s, 0) * sign > 0
                ]
                selected = (
                    choose(candidates, old, count=names_per_leg, keep=2 * names_per_leg)
                    if budget
                    else []
                )
                # Opposite legs must not select the same security in a small pool.
                selected = [s for s in selected if s not in new]
                members[refresh][sign] = selected
                w = weights_for(
                    selected, values, rows, spec.get("weights", "equal"), sign
                )
                for sid, weight in zip(selected, w):
                    r = rows[sid]
                    p = planning_price(r)
                    marks[sid] = p
                    q = child_size(
                        r.instrument_id,
                        "buy",
                        int(capital * budget / 5 * weight / p),
                        0,
                        parent=True,
                    )
                    prior = sign * old_target.get(sid, 0)
                    if prior > 0 and abs(q - prior) <= 0.1 * prior:
                        q = prior
                    if q:
                        new[sid] = sign * q
            targets[refresh] = new
            origins[refresh] = signal
        risky = status.no_buy | {
            s for s in a.positions if s in rows and rows[s].is_st != 0
        }
        for sleeve in targets:
            for sid in list(sleeve):
                if sid in risky or sid in status.closed:
                    sleeve.pop(sid)
        desired = {}
        for sleeve in targets:
            for sid, q in sleeve.items():
                desired[sid] = desired.get(sid, 0) + q
        for sid in desired:
            p = planning_price(rows.get(sid))
            if p:
                marks[sid] = p
        capital = a.cash + sum(
            q * marks.get(s, a.prices.get(s, 0)) for s, q in a.positions.items()
        )
        funding = sum(abs(q) * marks.get(s, 0) for s, q in desired.items())
        scale = min(1, 0.99 * capital / funding) if funding > 0 else 1
        if scale < 1:
            desired = {}
            for sleeve in targets:
                for sid, q in list(sleeve.items()):
                    sleeve[sid] = int(q * scale)
                    desired[sid] = desired.get(sid, 0) + sleeve[sid]
        trades = []
        for sid in sorted(set(desired) | set(a.positions)):
            old, target = a.positions.get(sid, 0), desired.get(sid, 0)
            p = planning_price(rows.get(sid))
            if p is None or sid in status.closed:
                continue
            marks[sid] = p
            if old > 0 and target < old:
                trades.append((0, sid, "long_sell", old - max(0, target), p))
            if old < 0 and target > old:
                trades.append((1, sid, "cover", min(0, target) - old, p))
            if target < min(0, old):
                trades.append((2, sid, "short_open", min(0, old) - target, p))
            if target > max(0, old):
                trades.append((3, sid, "long_buy", target - max(0, old), p))
        if clock == "open":
            intents = []
            for _, sid, kind, q, p in sorted(trades):
                row = rows[sid]
                limits = band(row, previous.get(sid), CTX["ordinals"])
                intents.append(
                    dict(
                        security_id=sid,
                        instrument_id=row.instrument_id,
                        kind=kind,
                        quantity=q,
                        upper_limit=None if limits is None else limits[1],
                        reference=p,
                        signal=signal,
                    )
                )
            a.opening_quantity_caps, reservations = reserve_opening_intents(
                a, intents, marks
            )
            opening_reservations.extend(reservations)
        marks = MappingProxyType(marks)
        a.prepare_marks(marks)
        fillstart = len(a.fills)
        for _, sid, kind, q, p in sorted(trades):
            r = rows[sid]
            if (
                signal is None
                or kind in {"long_buy", "short_open"}
                and (sid in risky or r.is_st != 0)
            ):
                continue
            # Realized bar existence/capacity is an execution outcome, never a
            # reason to replace an unavailable selected stock by another one.
            bar = observed_bar(
                r,
                previous.get(sid),
                time(9, 35) if clock == "open" else time(14, 55),
                halted=False,
                session_ordinals=CTX["ordinals"],
            )
            if bar is not None:
                bar = replace(
                    bar,
                    daily_volatility=float(r.sigma),
                    average_daily_amount=float(r.adv) if np.isfinite(r.adv) else 0,
                )
            n = len(a.fills)
            a.execute(sid, r.instrument_id, kind, q, p, bar, signal=signal, marks=marks)
            if len(a.fills) > n:
                a.fills[-1]["intent_origin_date"] = min(
                    [
                        origins[i]
                        for i, t in enumerate(targets)
                        if sid in t and origins[i] is not None
                    ]
                    or [signal]
                )
        closing = {
            s: float(rows[s].close)
            for s in a.positions
            if s in rows and np.isfinite(rows[s].close) and rows[s].close > 0
        }
        record = a.close(closing, status.closed)
        fills = a.fills[fillstart:]
        names = set(before) | set(a.positions) | {f["security_id"] for f in fills}
        opens = {
            s: CTX["official_open"].get(
                (day, s), start_prices.get(s, a.prices.get(s, 0))
            )
            for s in names
        }
        end = {
            s: a.prices.get(s, closing.get(s, start_prices.get(s, 0))) for s in names
        }
        overnight = sum(before.get(s, 0) * (opens[s] - start_prices[s]) for s in before)
        intraday = sum(before.get(s, 0) * (end[s] - opens[s]) for s in before)
        intraday += sum(
            (1 if f["side"] == "buy" else -1)
            * f["shares"]
            * (end[f["security_id"]] - f["fill_price"])
            for f in fills
        )
        fees = sum(f["fee"] for f in fills)
        pnl = record["nav"] - (nav[-1]["nav"] if nav else 1e8)
        residual = pnl - (overnight + intraday - fees - a.borrow_cost)
        assert abs(residual) < 0.1, (day, residual)
        transfer = {
            s: (
                opens[s]
                if clock == "open"
                else planning_price(rows.get(s)) or start_prices.get(s, end[s])
            )
            for s in names
        }
        book.reconcile(a.positions, targets, transfer, a.cash)
        ss = book.close(a.prices, record["nav"])
        assert (
            abs(sum(s["return_contribution"] for s in ss) - record["return_"]) < 1e-10
        )
        for row in ss:
            sleeve_rows.append(dict(trade_date=day, **row))
        record.update(
            turnover=sum(f["notional"] for f in fills) / max(capital, 1),
            fees=fees,
            slippage=sum(f["slippage"] for f in fills),
            orders=len(trades),
            fills=len(fills),
            planning_scale=scale,
            overnight_pnl=overnight,
            intraday_pnl=intraday,
            pnl_residual=residual,
            margin_deficit=max(0, -record["free_cash"]),
            signal_date=signal,
        )
        nav.append(record)
        for sid, q in a.positions.items():
            position_rows.append(
                dict(
                    trade_date=day,
                    security_id=sid,
                    shares=q,
                    mark=a.prices[sid],
                    value=q * a.prices[sid],
                    **{
                        f"sleeve_{i}_shares": s.get(sid, 0)
                        for i, s in enumerate(book.inventory)
                    },
                )
            )
        plans.append(
            dict(
                trade_date=day,
                signal_date=signal,
                desired_gross=sum(abs(q) * marks.get(s, 0) for s, q in desired.items()),
                scale=scale,
                **{f"sleeve_{i}_signal": s for i, s in enumerate(origins)},
            )
        )
        previous = rows
    frames = dict(
        nav=pd.DataFrame(nav).rename(columns={"return_": "return"}),
        positions=pd.DataFrame(position_rows),
        fills=pd.DataFrame(a.fills),
        events=pd.DataFrame(a.events),
        actions=pd.DataFrame(a.actions),
        borrow=pd.DataFrame(a.funding),
        sleeves=pd.DataFrame(sleeve_rows),
        plans=pd.DataFrame(plans),
        unconfirmed_events=pd.DataFrame(unconfirmed_events),
        opening_reservations=pd.DataFrame(opening_reservations),
    )
    for name, frame in frames.items():
        frame.to_parquet(out / f"{name}.parquet", index=False)
    n = frames["nav"]
    stat = metrics(
        n["return"].to_numpy(), (n.trade_date.iloc[-1] - n.trade_date.iloc[0]).days
    )
    result = dict(
        **spec,
        **stat,
        mean_gross=float(n.gross_exposure.iloc[20:].mean()),
        mean_long=float(n.long_weight.iloc[20:].mean()),
        mean_short=float(n.short_weight.iloc[20:].mean()),
        annual_turnover=float(n.turnover.mean() * 252),
        fees=float(n.fees.sum()),
        borrow=float(n.borrow_fee.sum()),
        slippage=float(n.slippage.sum()),
        margin_deficit_days=int(n.margin_deficit.gt(0.02).sum()),
        max_margin_deficit=float(n.margin_deficit.max()),
        pnl_max_error=float(n.pnl_residual.abs().max()),
        unresolved_closed_shorts=int(n.unresolved_closed_shorts.iloc[-1]),
        unconfirmed_held_events=len(unconfirmed_events),
    )
    write_json(
        out / "receipt.json",
        dict(
            result=result,
            spec=spec,
            holdout_accessed=False,
            source_sha256=digest(__file__),
            files={f.name: digest(f) for f in out.glob("*.parquet")},
        ),
    )
    print("Replay", spec["id"], f"Sharpe {stat['sharpe']:.3f}", flush=True)
    return result


def fit_specs():
    return [
        dict(
            id=task_id(t),
            fit_id=task_id(t),
            kind="fit",
            label=t[0],
            model=t[1],
            x=t[2],
            y=t[3],
            group=t[-1],
            start=t[5],
            cut=t[5],
            weights="equal",
            direction="long",
            risk=0.0,
        )
        for t in tasks()
        if t[-1] != "adaptive"
    ]


def run(stage, workers=24, ready_only=False):
    setup()
    if stage == "core":
        specs = fit_specs()
    elif stage == "adaptive":
        specs = [
            dict(
                id=f"policy__{l}_{m}_{r}_{b}_fold{year}",
                kind="policy",
                label=l,
                model=m,
                regime=r,
                months=b,
                start=f"{year}-01-01",
                cut=f"{year}-01-01",
                weights="equal",
                direction="long",
                risk=0.0,
                group="training",
            )
            for l in CFG["labels"]
            for m in CFG["ablation_models"]
            for r in ("expanding", "rolling5", "rolling8")
            for b in (1, 3, 6)
            for year in CFG["folds"]
        ]
    else:
        specs = []
        for t in tasks():
            if t[-1] != "core" or t[1] not in CFG["ablation_models"]:
                continue
            for w in CFG["portfolio"]["weights"]:
                for risk in (0.0, 0.65):
                    for direction in ("long", "short", "long_short"):
                        specs.append(
                            dict(
                                id=f"portfolio__{task_id(t)}__{w}_{risk}_{direction}",
                                fit_id=task_id(t),
                                kind="fit",
                                label=t[0],
                                model=t[1],
                                x=t[2],
                                y=t[3],
                                group="portfolio",
                                start=t[5],
                                cut=t[5],
                                weights=w,
                                direction=direction,
                                risk=risk,
                            )
                        )
    freeze_plan(
        P / f"{stage}_replay_plan.json",
        dict(specs=specs, holdout_accessed=False, clock_assumptions=CFG["execution"]),
    )
    if ready_only:
        specs = [
            s
            for s in specs
            if s["kind"] == "fit"
            and (P / "fits" / s["fit_id"] / "receipt.json").exists()
        ]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        result = list(pool.map(simulate, specs))
    pd.DataFrame(result).to_csv(P / f"{stage}_backtest_results.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["core", "adaptive", "portfolio"])
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--ready-only", action="store_true")
    a = p.parse_args()
    run(a.stage, a.workers, a.ready_only)
