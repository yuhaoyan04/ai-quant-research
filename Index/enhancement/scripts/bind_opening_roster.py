"""Use the effective baskets directly, retaining the selected factor risk model."""

import json

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT
from compare_factor_risk import MODELS, risk_inputs
from export_factor_covariance import HISTORICAL_INPUTS, loadings
from index_build.decision_ledger import NATIVE_BASKETS, assert_roster_matches_basket
from index_build.governance import AdmissionError, read_archive
from index_build.readiness_evidence import checked_file
from index_build.weekly_enhancement import WEEKLY
from sweep_index_enhancement import PRIMARY_RISK


def bind_dated_basket(day, opening, weekly, local_close, risk, variance, names, prior):
    if risk.exposure_date.max() >= day:
        raise AdmissionError(f"Future factor risk inputs on {day}")
    if opening is not None:
        inputs, key = opening, "instrument_id"
    elif weekly is not None:
        inputs, key = weekly, "security_id"
    else:
        inputs, key = local_close, "security_id"
    if key == "instrument_id":
        indices = risk.index.get_indexer(inputs.index)
    else:
        indices = pd.Index(risk.security_id).get_indexer(inputs.index)
    if len(inputs) != 1000 or (indices < 0).any():
        raise AdmissionError(f"Missing dated risk coverage for an admitted index basket on {day}")
    selected = risk.iloc[indices]
    diagonal = variance[indices]
    load = loadings(selected, names)
    if not np.isfinite(load).all() or not np.isfinite(diagonal).all() or (diagonal <= 0).any():
        raise AdmissionError(f"Invalid specific or factor risk inputs on {day}")
    result = pd.DataFrame(load, columns=names, index=selected.index).assign(
        risk_date=day, weight_as_of=prior, benchmark_weight=inputs.to_numpy(),
        security_id=selected.security_id.to_numpy(), specific_variance_daily=diagonal,
    )
    if weekly is not None:
        assert_roster_matches_basket(day, result.set_index("security_id"), weekly)
    return result.reset_index()


def read_native_roster(readiness, basket_digest, weekly, calendar, first, last, prior_monthly):
    native_file = checked_file(readiness.resolve().parent, NATIVE_BASKETS, basket_digest)
    raw = pd.read_parquet(native_file, filters=[("effective_date", ">=", first), ("effective_date", "<=", last)])
    native = {day: entries.set_index("instrument_id", verify_integrity=True).benchmark_weight
              for day, entries in raw.groupby("effective_date")}
    archive = read_archive(readiness.read_bytes())
    months = archive.loc[archive.index_code.eq(WEEKLY.index_code) & archive.execution_date.between(first, last)]
    native_months = set(months.loc[months.weight_basis.eq("issuer_next_open"), "execution_date"])
    if not native_months.issubset(native):
        raise AdmissionError("An admitted month is missing its native next-opening basket")
    month_days = set(months.execution_date)
    dated = sorted(month_days | set(weekly))
    old = {day: frame.set_index("security_id", verify_integrity=True).benchmark_weight
           for day, frame in prior_monthly.groupby("risk_date")}
    if not (month_days - native_months).issubset(old):
        raise AdmissionError("An admitted monthly closing-weight basket is missing its local risk inputs")
    alias = json.loads(HISTORICAL_INPUTS.read_text())["historical_price_code_mapping"]
    choice = json.loads((PRIMARY_RISK / "manifest.json").read_text())["optimizer_default"]
    names, snapshots, factors, diagonals = risk_inputs(PROJECT / "data/risk" / MODELS[choice["model"]],
                                                       dated, alias, research_end=last)
    frames = []
    for day in dated:
        wanted = native.get(day) if day in native_months or day in weekly else None
        if day in month_days and day not in native_months and day in weekly:
            # Preserve the admitted monthly control where it shares a weekly order.
            assert_roster_matches_basket(day, old[day].to_frame("benchmark_weight"), weekly[day])
        frames.append(bind_dated_basket(day, wanted, weekly.get(day), old.get(day), snapshots[day],
                                        diagonals[day][choice["D"]], names, calendar[calendar.get_loc(day) - 1]))
    return pd.concat(frames, ignore_index=True), {day: factors[day][choice["F"]] for day in dated}, names, month_days
