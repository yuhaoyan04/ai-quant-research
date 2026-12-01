"""Assemble a dated stock covariance or audit monthly CSI 1000 risk coverage."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import FACTORS, INDUSTRIES, PROJECT, TRADING_YEAR


BASELINE = PROJECT / "data/baseline/csi1000-20261125/month_end_weights.parquet"
HISTORICAL_INPUTS = PROJECT / "data/inception/20261125/manifest.json"


def read_stock_risk(model, date, alias):
    path = model / "stock_risk" / f"{date[:4]}.parquet"
    rows = pd.read_parquet(path, filters=[("risk_date", "=", date)])
    rows["provider_instrument_id"] = rows["instrument_id"]
    use_historical_ticker = (rows["exposure_date"].lt(alias["before_date"])
                             & rows["instrument_id"].eq(alias["market_provider_ticker"]))
    rows.loc[use_historical_ticker, "instrument_id"] = alias["historical_ticker"]
    return rows.set_index("instrument_id", verify_integrity=True)


def loadings(rows, factors=FACTORS):
    industry = rows["industry"].to_numpy()[:, None] == np.asarray(INDUSTRIES)[None, :]
    if not industry.sum(axis=1).astype(bool).all():
        raise ValueError("Stock risk snapshot has unrecognized industry exposures")
    styles = factors[1 + len(INDUSTRIES):]
    return np.column_stack([np.ones(len(rows)), industry, rows[styles].to_numpy()])


def portfolio_variance(weights, exposures, factor_covariance, specific_variance):
    """Return daily common and specific variance, also for signed active weights."""
    exposure = exposures.T @ weights
    return float(exposure @ factor_covariance @ exposure), float(weights ** 2 @ specific_variance)


def daily_covariance(model):
    file = model / "factor_covariances.npz"
    with np.load(file) as data:
        if list(data["factors"]) != FACTORS:
            raise ValueError("The factor order differs from the stock exposure definition")
        dates = list(data["risk_dates"])
        half_lives = list(data["half_lives"])
        matrices = data["covariance_daily"]
    receipt = json.loads((model / "manifest.json").read_text())
    return dict(zip(dates, matrices, strict=True)), half_lives, receipt["factor_half_life"]


def month_end_risk(model, weights, covariances, half_lives, alias):
    records = []
    for date, basket in weights.groupby("weight_as_of", sort=True):
        risk_date = basket["next_session"].unique().item()
        ids = basket["instrument_id"]
        risk = read_stock_risk(model, risk_date, alias)
        rows = risk.reindex(ids)
        values = basket["benchmark_weight"].to_numpy(dtype=float)
        covered = rows["specific_variance_daily"].notna().to_numpy()
        info = {"weight_as_of": date, "risk_date": risk_date, "constituents": len(basket),
                "risk_rows": int(covered.sum()), "covered_weight": float(values[covered].sum()),
                "missing_instruments": " ".join(ids[~covered])}
        if covered.all():
            b = loadings(rows)
            d = rows["specific_variance_daily"].to_numpy()
            info.update(dict(zip(FACTORS, b.T @ values, strict=True)))
            info["weight_with_stock_residuals"] = float(values[rows["specific_source"].eq("stock_residuals")].sum())
            for half_life, covariance in zip(half_lives, covariances[risk_date], strict=True):
                common, specific = portfolio_variance(values, b, covariance, d)
                info[f"annual_volatility_f{half_life}"] = np.sqrt(TRADING_YEAR * (common + specific))
                info[f"common_variance_daily_f{half_life}"] = common
                info["specific_variance_daily"] = specific
        records.append(info)
    return pd.DataFrame(records)


def export_snapshot(model, date, ids, covariance, output, half_life, alias):
    rows = read_stock_risk(model, date, alias).reindex(ids)
    if not rows["specific_variance_daily"].gt(0).all():
        raise ValueError(f"Missing dated risk inputs for {rows.index[~rows['specific_variance_daily'].gt(0)].tolist()}")
    b = loadings(rows)
    d = rows["specific_variance_daily"].to_numpy()
    common = b @ covariance @ b.T
    sigma = common + np.diag(d)
    scale = np.sqrt(np.diag(sigma))
    correlation = sigma / np.outer(scale, scale)
    if (not np.allclose(correlation.diagonal(), 1.0) or np.linalg.eigvalsh(covariance).min() < -1e-12
            or not np.isfinite(sigma).all() or not np.allclose(sigma, sigma.T)):
        raise ValueError("Invalid assembled risk matrix")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f"matrix-{date}.npz", instrument_id=rows.index.to_numpy(dtype=str), factors=FACTORS,
                        risk_date=date, factor_half_life=half_life, exposures=b, factor_covariance_daily=covariance,
                        specific_variance_daily=d, covariance_daily=sigma, correlation=correlation)
    rows["factor_variance_daily"] = common.diagonal()
    rows["total_volatility_annual"] = scale * np.sqrt(TRADING_YEAR)
    rows.to_csv(output / f"stock-exposures-{date}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=BASELINE)
    parser.add_argument("--membership", type=Path, help="A dated membership CSV used with --risk-date")
    parser.add_argument("--risk-date", help="Optional exact forecast date. Otherwise use the latest weight snapshot's next session")
    parser.add_argument("--weight-as-of", help="Select a specific historical weight snapshot")
    parser.add_argument("--audit-monthly", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    covariances, half_lives, primary = daily_covariance(args.model)
    alias = json.loads(HISTORICAL_INPUTS.read_text())["historical_price_code_mapping"]
    weights = pd.read_parquet(args.weights)
    if args.membership:
        if not args.risk_date:
            parser.error("--membership requires the exact --risk-date")
        date = args.risk_date
        members = pd.read_csv(args.membership, dtype={"index_code": str}).query("index_code == '000852'")
        if not members["membership_as_of"].lt(date).all():
            raise ValueError("Membership input must precede the risk date")
        ids = members["instrument_id"].sort_values()
    else:
        anchor = args.weight_as_of or weights["weight_as_of"].max()
        latest = weights.loc[weights["weight_as_of"].eq(anchor)].sort_values("instrument_id")
        date = latest["next_session"].unique().item()
        if args.risk_date and date != args.risk_date:
            parser.error("The forecast date must match the weight snapshot's next session")
        ids = latest["instrument_id"]
    if len(ids) != 1000 or not ids.is_unique:
        raise ValueError("Expected a dated CSI 1000 roster of 1,000 unique securities")
    export_snapshot(args.model, date, ids, covariances[date][half_lives.index(primary)], args.output, primary, alias)
    if args.audit_monthly:
        month_end_risk(args.model, weights, covariances, half_lives, alias).to_csv(args.output / "monthly_risk.csv", index=False)


if __name__ == "__main__":
    main()
