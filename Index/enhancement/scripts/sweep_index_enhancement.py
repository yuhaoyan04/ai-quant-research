"""Compare index-enhancement designs under a common active-share budget."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_factor_risk import PROJECT, STOCKS, TRADING_YEAR
from compare_factor_risk import risk_inputs
from export_factor_covariance import HISTORICAL_INPUTS, loadings
from index_paths import REPLICATION
from research_csi1000_optimizer import evaluate, prepare_day, ranked, solve_target, trade


PRIMARY_RISK = PROJECT / "data/risk/csi1000-calibrated-v2"
DATA = REPLICATION / "data/broad_v1"
PANEL = PROJECT / "data/inception/20261125"
SIGNALS = {
    "earnings": ("earnings_yield_ttm", 1), "book": ("book_to_price_mrq", 1),
    "quality": ("roe_proxy", 1), "margin": ("net_margin_proxy", 1),
    "momentum": ("momentum_252d_skip21d", 1), "momentum120": ("momentum_120d", 1),
    "reversal5": ("momentum_5d", -1), "reversal20": ("momentum_20d", -1),
    "low_residual_risk": ("market_residual_vol_60d", -1), "low_max_return": ("max_return_20d", -1),
    "liquidity": ("amihud_20d", -1), "size": ("log_float_mcap", 1),
}
STRATEGIES = {
    "B0": (None, "linear"), "F1": ("mix", "original"),
    "relative_mix": ("mix_neutral", "neutral"), "value_quality": ("value_quality", "linear"),
    "relative_value_quality": ("value_quality_neutral", "neutral"),
    "medium_trend": ("trend", "linear"), "short_reversal": ("reversal", "linear"),
    "relative_reversal": ("reversal_neutral", "neutral"),
    "low_risk": ("low_risk", "linear"), "relative_low_risk": ("low_risk_neutral", "neutral"),
    "ridge": ("ridge", "linear"), "ridge_relative": ("ridge_neutral", "neutral"),
    "ic_blend": ("ic", "linear"), "ic_relative": ("ic_neutral", "neutral"),
    "ridge_partial": ("ridge", "partial"), "quality_partial": ("value_quality", "partial"),
    "mix_so_capped": ("mix", "cone"), "ridge_so_capped": ("ridge", "cone"),
}
MAX_SHARE = .05
HORIZON = 20


def benchmark(index, *, target_cutoff=None):
    if index == "000852":
        filters = [("risk_date", "<=", target_cutoff)] if target_cutoff else None
        stocks = pd.read_parquet(PRIMARY_RISK / "stock_inputs.parquet", filters=filters)
        with np.load(PRIMARY_RISK / "factor_covariances.npz") as f:
            dates = f["risk_dates"]
            mask = dates <= target_cutoff if target_cutoff else np.ones(len(dates), dtype=bool)
            cov = dict(zip(dates[mask], f["covariance_daily"][mask], strict=True))
            factor_names = list(f["factors"])
        if target_cutoff is not None:
            return stocks, cov, factor_names, None
        series = pd.read_csv(PROJECT / "data/baseline/csi1000-20261125/daily_benchmark.csv")
        reference = series.set_index("trade_date")["official_total_return"]
        return stocks, cov, factor_names, reference

    cal = pd.read_csv(PANEL / "calendar.csv", dtype=str)["trade_date"]
    months = cal.groupby(cal.str[:7]).max()
    next_session = dict(zip(cal.iloc[:-1], cal.iloc[1:], strict=True))
    roster = pd.read_parquet(DATA / "snapshots.parquet", filters=[("index_code", "=", index)])
    roster = roster.loc[roster["weight_as_of"].isin(months) & roster["weight_as_of"].ge("2024-01-01")].copy()
    roster["risk_date"] = roster["weight_as_of"].map(next_session)
    roster = roster.rename(columns={"normalized_benchmark_weight": "benchmark_weight"})
    dates = sorted(roster["risk_date"].dropna().unique())
    alias = json.loads(HISTORICAL_INPUTS.read_text())["historical_price_code_mapping"]
    names, values, fs, ds = risk_inputs(PROJECT / "data/risk/csi1000-factor-with_beta-v2", dates, alias)
    frames = []
    for date in dates:
        anchor = roster.loc[roster["risk_date"].eq(date)].set_index("instrument_id", verify_integrity=True)
        rows = values[date]
        j = rows.index.get_indexer(anchor.index)
        if len(j) != {"000905": 500, "000300": 300}[index] or (j < 0).any():
            raise ValueError(f"Unavailable {index} risk inputs for {date}")
        exposures = pd.DataFrame(loadings(rows.iloc[j], names), columns=names, index=anchor.index)
        frames.append(exposures.assign(risk_date=date, weight_as_of=anchor["weight_as_of"],
            benchmark_weight=anchor["benchmark_weight"], security_id=rows["security_id"].iloc[j].to_numpy(),
            specific_variance_daily=ds[date]["ewma40"][j]).reset_index())
    raw = json.loads((DATA / f"H{index[1:]}.json").read_text())["data"]
    close = pd.DataFrame(raw).assign(date=lambda x: pd.to_datetime(x["tradeDate"], format="%Y%m%d").dt.strftime("%Y-%m-%d"))
    ref = close.set_index("date")["close"].astype(float).sort_index().pct_change(fill_method=None)
    return pd.concat(frames, ignore_index=True), {date: fs[date]["ewma20"] for date in dates}, names, ref


def load_market(roster, extra_anchors=(), *, replay_start="2024-01-01", signal_spec=SIGNALS,
                include_previous_year=False):
    sessions = pd.read_csv(PANEL / "calendar.csv", dtype=str)["trade_date"]
    features, prices = [], {}
    anchors = set(roster["weight_as_of"]).union(extra_anchors)
    live_ids = set(roster.loc[roster["risk_date"].ge(replay_start), "security_id"])
    first_year = int(min(anchors)[:4]) - int(include_previous_year)
    for year in range(first_year, int(roster["risk_date"].max()[:4]) + 1):
        year_anchors = [pd.Timestamp(day).date() for day in anchors if day.startswith(str(year))]
        path = f"daily/year={year}/data.parquet"
        if year_anchors:
            f = pd.read_parquet(STOCKS / "daily_factors_amount_verified_v1" / path,
                columns=["trade_date", "available_date", "security_id", "amount_mean_20d", "market_beta_60d", *[v[0] for v in signal_spec.values()]],
                filters=[("canonical_security_day", "=", True), ("trade_date", "in", year_anchors)])
            f["trade_date"] = f["trade_date"].astype(str)
            f["available_date"] = f["available_date"].astype(str)
            features.append(f)
        periods = roster.loc[roster["risk_date"].str[:4].isin([str(year - 1), str(year), str(year + 1)])]
        quote_ids = set(periods["security_id"])
        if year >= int(replay_start[:4]):
            quote_ids.update(live_ids)
        cols = ["trade_date", "security_id", "instrument_id", "open", "close", "pre_close", "observed_trade",
                "qfq_status", "qfq_return_1d", "is_st", "trade_status"]
        q = pd.read_parquet(STOCKS / "daily_qfq_amount_verified_v1" / path, columns=cols,
                filters=[("canonical_security_day", "=", True), ("security_id", "in", sorted(quote_ids))])
        q["trade_date"] = q["trade_date"].astype(str)
        prices.update(dict(iter(q.groupby("trade_date", sort=True))))
        print(f"Loaded {year}", flush=True)
    all_dates = pd.Index([d for d in sessions if d in prices])
    return pd.concat(features, ignore_index=True), prices, all_dates


def signal_rows(roster, factors, prices, sessions, cov, names, *, sample_until, horizon_days=HORIZON,
                signal_spec=SIGNALS, strict_prior=False):
    by_anchor = dict(iter(factors.groupby("trade_date", sort=False)))
    records = []
    labels = []
    for date, rows in roster.groupby("risk_date", sort=True):
        b = rows.set_index("security_id", verify_integrity=True).sort_index()
        stamp = rows["weight_as_of"].iat[0]
        v = by_anchor[stamp].set_index("security_id", verify_integrity=True).reindex(b.index)
        safe = v["available_date"].lt(date) if strict_prior else v["available_date"].le(date)
        observed = v.filter(items=[key for key, direction in signal_spec.values()]).loc[safe]
        x = np.column_stack([ranked(v[key].where(safe)) * direction for key, direction in signal_spec.values()])
        raw_beta = v["market_beta_60d"].where(safe)
        beta = raw_beta.fillna(raw_beta.median()).fillna(1).to_numpy()
        adv = v["amount_mean_20d"].where(safe).fillna(0).clip(lower=0).to_numpy()
        industry = b[[k for k in names if k.startswith("industry_")]].to_numpy(dtype=float)
        root = np.linalg.eigh(cov[date])
        L = (np.sqrt(root[0].clip(0))[:, None] * root[1].T) @ b[names].to_numpy().T
        records.append((date, stamp, b, x, industry, beta, adv, L, observed.notna().sum().div(len(b)).min()))
        if date >= sample_until:
            continue
        pos = sessions.get_loc(date)
        horizon = sessions[pos:pos+horizon_days]
        if len(horizon) < horizon_days or horizon[-1] >= sample_until:
            continue
        daily = [prepare_day(prices[day], b.index) for day in horizon]
        growth = np.stack([daily[0][2], *[item[0] for item in daily[1:]]])
        missing = np.stack([item[-1] for item in daily]).any(axis=0)
        ret = np.where(missing, np.nan, growth.prod(axis=0)-1)
        labels.append((date, horizon[-1], x, ret))
    return records, labels


def fit_alphas(labels):
    train = [entry for entry in labels if entry[1] < "2024-01-01"]
    xx = np.zeros((len(SIGNALS), len(SIGNALS)))
    xy = np.zeros(len(SIGNALS))
    ics = []
    for date, last, x, y in train:
        good = np.isfinite(y)
        if good.sum() < 500:
            continue
        X = x[good] - x[good].mean(axis=0)
        target = ranked(pd.Series(y[good]))
        xx += X.T@X/len(X)
        xy += X.T@target/len(X)
        sd = X.std(axis=0)*target.std()
        ics.append(np.divide((X*target[:,None]).mean(axis=0), sd, out=np.zeros(len(SIGNALS)), where=sd>0))
    if len(ics) < 50:
        raise ValueError("Need at least 50 complete pre-2024 labels")
    ridge = np.linalg.solve(xx + np.eye(len(SIGNALS))*len(ics)*.10, xy)
    ic = np.mean(ics, axis=0)
    return {"ridge": ridge, "ic": ic, "training_months": len(ics), "last_label_date": train[-1][1]}


def scores_at(x, industry, beta, fit):
    s = dict(zip(SIGNALS, x.T, strict=True))
    signal = {"mix": np.mean([s["earnings"],s["quality"],s["momentum"]],axis=0),
              "value_quality": np.mean([s["earnings"],s["book"],s["quality"],s["margin"]],axis=0),
              "trend": (s["momentum"]+s["momentum120"])/2, "reversal": (s["reversal5"]+s["reversal20"])/2,
              "low_risk": (s["low_residual_risk"]+s["low_max_return"])/2,
              "ridge": ranked(pd.Series(x@fit["ridge"])), "ic": ranked(pd.Series(x@fit["ic"]))}
    design = np.column_stack([industry, beta, s["size"]])
    for key, score in list(signal.items()):
        signal[key+"_neutral"] = ranked(pd.Series(score-design@np.linalg.lstsq(design,score,rcond=None)[0]))
    return signal


def clip_active(proposed, b, groups):
    upper=np.minimum(np.maximum(.01,b)-b,.005)
    a=np.clip(proposed,-np.minimum(b,.005),upper)
    for g in np.unique(groups):
        ix=groups==g
        up=ix & (a>0)
        down=ix & (a<0)
        long=a[up].sum()
        short=-a[down].sum()
        if long>short:
            a[up]*=short/long
        if short>long:
            a[down]*=long/short
    share=np.abs(a).sum()/2
    return a*min(1.0,MAX_SHARE/share) if share>0 else a


def target(mode, score, b, current, outside, H, beta, L, d, cfg):
    if mode=="cone":
        w,status=solve_target(b,current,outside,score,H,beta,L,d,cfg,"O2_te2",1,active_share_limit=MAX_SHARE)
        if w is None:
            w,recovered=solve_target(b,current,outside,score,H,beta,L,d,cfg,"O2_te2",1,restore=True,active_share_limit=MAX_SHARE)
            status=f"{status}_restored" if w is not None else f"{status}_{recovered}_passive"
        return (b if w is None else w),status
    if mode=="original":
        w,status=solve_target(b,current,outside,score,H,beta,L,d,cfg,"F1",1,active_share_limit=MAX_SHARE)
        if w is None:
            w,recovered=solve_target(b,current,outside,score,H,beta,L,d,cfg,"F1",1,restore=True,active_share_limit=MAX_SHARE)
            status=f"{status}_restored" if w is not None else f"{status}_{recovered}_passive"
        return (b if w is None else w),status
    groups=H.argmax(axis=1) if mode=="neutral" else np.zeros(len(b))
    center=score.copy()
    for g in np.unique(groups):
        j=groups==g
        center[j]-=np.average(center[j],weights=b[j])
    raw=b*center
    raw*=MAX_SHARE/(np.abs(raw).sum()/2) if np.abs(raw).any() else 0
    aim=clip_active(raw,b,groups)
    if mode=="partial" and current.sum()>0:
        aim=clip_active(.50*aim+.50*(current-b),b,groups)
    return b+aim,"rule"


def research_replay(records, prices, sessions, reference, cfg, selected, fit, fee, *,
                    schedule=None, catalog=STRATEGIES, replay_start="2024-01-01", score_builder=scores_at,
                    prepared_active=None, adjust_prepared=None, custom_target=None):
    dates={e[0]:e for e in records if e[0]>=replay_start}
    both=sorted(set().union(*(set(item[2].index) for item in dates.values())))
    calendar=sessions[(sessions>=min(dates)) & sessions.isin(reference.dropna().index)]
    assets=pd.Index(both)
    holding={s:np.zeros(len(assets)) for s in selected}
    cash=dict.fromkeys(selected,cfg["execution"]["initial_capital_cny"])
    adv_previous=np.zeros(len(assets))
    outcomes,audit,book=[],[],[]
    cost=fee/10000
    for day in calendar:
        gross,night,intra,buy,sell,missing=prepare_day(prices[day],assets)
        if day in dates:
            _,stamp,rows,x,H,beta,adv,L,coverage=dates[day]
            loc=assets.get_indexer(rows.index)
            b=rows["benchmark_weight"].to_numpy()
            d=rows["specific_variance_daily"].to_numpy()
            score=score_builder(x,H,beta,fit)
            f1_risk = None
            capacity=adv_previous.copy()
            capacity[loc]=adv
            capacity*=cfg["execution"]["max_trade_fraction_of_prior_adv_20"]
        for strategy in selected:
            h=holding[strategy]
            nav=h.sum()+cash[strategy]
            unknown=h[missing].sum()/nav
            cost_value,turn=0,0
            if day in dates and (schedule is None or day in schedule[strategy]):
                now=h[loc]/nav
                outside=h.sum()/nav-now.sum()
                key,mode=catalog[strategy]
                method = {"buffered_f1": "original", "buffered_linear": "linear", "match_f1_risk": "linear"}.get(mode, mode)
                if mode == "custom":
                    w, status = custom_target(key, score, b, now, outside, H, beta, L, d, rows, adv, cfg, cost)
                elif mode in ("prepared_fixed", "prepared_match_f1"):
                    w, status = b + prepared_active[day][key], "prepared"
                    if adjust_prepared is not None:
                        w = adjust_prepared(key, w, b, now, H, beta, adv)
                elif key is None:
                    w, status = b, "baseline"
                else:
                    w, status = target(method,score[key],b,now,outside,H,beta,L,d,cfg)
                if mode.startswith("buffered_") and now.sum() > 0:
                    gap = w - now
                    move = np.sign(gap) * np.maximum(np.abs(gap) - .0005, 0)
                    w = b + clip_active(now + move - b, b, np.zeros(len(b)))
                active = w - b
                predicted = np.sqrt(TRADING_YEAR * (np.square(L @ active).sum() + d @ (active ** 2)))
                if strategy == "F1":
                    f1_risk = predicted
                if mode in ("match_f1_risk", "prepared_match_f1"):
                    if f1_risk is None:
                        raise ValueError("Run F1 before the risk-matched strategy on each rebalance date")
                    if predicted > f1_risk:
                        w = b + active * (f1_risk / predicted)
                        predicted = f1_risk
                if w.min()<-1e-10 or abs(w.sum()-1)>1e-7 or np.abs(w-b).sum()/2>MAX_SHARE+1e-6:
                    raise ValueError(f"Invalid target for {strategy} on {day}")
                full=np.zeros(len(assets));full[loc]=w
                h,cash[strategy],cost_value,turn=trade(h*night,cash[strategy],full,buy,sell,capacity,cost)
                audit.append((day,strategy,status,np.abs(w-b).sum()/2,predicted,turn,coverage))
                book.append(pd.DataFrame({"trade_date":day,"strategy":strategy,"security_id":rows.index.to_numpy(),
                    "benchmark_weight":b,"target_weight":w,"executed_weight":h[loc]/(h.sum()+cash[strategy])}))
                h=h*intra
            else:
                h=h*gross
            holding[strategy]=h
            new=h.sum()+cash[strategy]
            outcomes.append((day,strategy,new/nav-1,new,turn,cost_value/nav,unknown,cash[strategy]/new,reference.at[day]))
        if day in dates and (schedule is None or day in schedule["B0"]):
            adv_previous[loc]=adv
    daily=pd.DataFrame(outcomes,columns=["trade_date","strategy","net_return","nav","turnover_one_way",
        "cost_fraction","missing_weight","cash_weight","official_return"])
    return daily,pd.DataFrame(audit,columns=["trade_date","strategy","solver_status","target_active_share",
        "predicted_te_annual","turnover_one_way","min_signal_coverage"]),pd.concat(book,ignore_index=True)


def select(metrics):
    candidates=metrics.query("sample=='validation' and benchmark=='B0' and strategy not in ['B0','F1']")
    return candidates.sort_values(["active_sharpe","strategy"],ascending=[False,True])["strategy"].iat[0]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--index",choices=["000852","000905"],default="000852")
    parser.add_argument("--cost",type=float,nargs="+",default=[10,5,20])
    parser.add_argument("--freeze",type=Path,help="Use a preselected strategy and coefficients for transfer")
    args=parser.parse_args()
    cfg=json.loads((PROJECT/"config/research-v1.json").read_text())
    if args.index=="000905" and not args.freeze:
        parser.error("The CSI 500 is reserved for a frozen transfer test")
    roster,cov,names,reference=benchmark(args.index)
    if args.freeze:
        roster=roster.loc[roster["risk_date"].ge("2024-01-01")]
    f, p, sessions=load_market(roster)
    signals, labels=signal_rows(roster,f,p,sessions,cov,names,sample_until="2024-01-01")
    frozen=json.loads(args.freeze.read_text()) if args.freeze else None
    fit=({k:np.array(frozen["fit"][k]) if k in ("ridge","ic") else frozen["fit"][k] for k in frozen["fit"]}
         if frozen else fit_alphas(labels))
    group=["B0","F1",frozen["selected_on_2024"]] if frozen else list(STRATEGIES)
    champion=frozen["selected_on_2024"] if frozen else None
    args.output.mkdir(parents=True)
    for cost in args.cost:
        chosen=group if champion is None or cost==10 else ["B0","F1",champion]
        daily,audit,book=research_replay(signals,p,sessions,reference,cfg,chosen,fit,cost)
        metrics=evaluate(daily)
        if args.index=="000905":
            metrics["benchmark"]=metrics["benchmark"].replace({"H00852":"H00905"})
        if champion is None:
            champion=select(metrics)
            (args.output/"selection.json").write_text(json.dumps({"selected_on_2024":champion,
                "fit":{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in fit.items()},
                "features":list(SIGNALS), "active_share_limit":MAX_SHARE, "index":args.index},indent=2)+"\n")
        out=args.output/f"cost-{cost:g}"
        out.mkdir()
        metrics.to_csv(out/"metrics.csv",index=False)
        daily.to_csv(out/"daily.csv",index=False)
        audit.to_csv(out/"rebalance.csv",index=False)
        book.to_parquet(out/"weights.parquet",index=False)
        print(f"{args.index} {cost:g} bp candidate {champion}",flush=True)
        print(metrics.query("benchmark=='B0' and strategy!='B0'").sort_values(["sample","active_sharpe"],ascending=[True,False]).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
