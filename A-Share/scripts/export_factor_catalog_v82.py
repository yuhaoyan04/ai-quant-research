"""Export formula metadata only, including complete repaired core definitions; no observations."""
import json
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from build_factors_v82 import B
def main():
    catalog=json.loads((B/"factor_catalog.json").read_text())
    f={
      "float_mcap_est":"raw_C * (raw_volume / turnover_fraction)",
      "log_float_mcap":"log(float_mcap_est)","log_float_shares":"log(raw_volume / turnover_fraction)",
      "float_mcap_change_20d":"float_mcap_est_t / float_mcap_est_(t-20) - 1",
      "earnings_yield_ttm":"1/PE_TTM; nonzero PE, losses retained",
      "book_to_price_mrq":"1/PB_MRQ; positive PB required","sales_yield_ttm":"1/PS_TTM; positive PS required",
      "net_cashflow_yield_ttm":"1/PCF_NCF_TTM; nonzero PCF; NCF is total net cashflow, not CFO",
      "roe_proxy":"positive_PB_MRQ / nonzero_PE_TTM; valuation-implied proxy",
      "net_margin_proxy":"positive_PS_TTM / nonzero_PE_TTM",
      "net_cashflow_margin_proxy":"positive_PS_TTM / nonzero_PCF_NCF_TTM",
      "net_cashflow_to_earnings_proxy":"positive_PE_TTM / nonzero_PCF_NCF_TTM",
      "momentum_accel_20_60d":"momentum_20d - momentum_60d",
      "market_relative_momentum_20d":"momentum_20d - (exp(sum20(log(1+CSI300_return)))-1)",
      "reversal_1d":"-g_t","reversal_overnight_1d":"1-causal_O_t/causal_C_(t-1)",
      "reversal_intraday_1d":"1-raw_C_t/raw_O_t",
      "trend_slope_60d":"OLS slope60(log(causal_C), observation index)",
      "trend_r2_60d":"OLS R2_60(log(causal_C), observation index)",
      "max_drawdown_60d":"max within-window drawdown from running peak over last60 prices, positive loss",
      "momentum_quality_60d":"momentum_60d * trend_r2_60d",
      "up_day_ratio_60d":"mean60(1[g>0]); unknown g remains missing",
      "volatility_ratio_20_60d":"sample_std20(g)/positive_sample_std60(g)",
      "downside_volatility_60d":"sqrt(mean60(min(g,0)^2))",
      "amplitude_20d":"mean20((causal_H-causal_L)/previous_causal_C)",
      "parkinson_volatility_20d":"sqrt(mean20(log(raw_H/raw_L)^2)/(4*log(2)))",
      "garman_klass_volatility_20d":"sqrt(max(mean20(0.5*log(H/L)^2-(2*log(2)-1)*log(C/O)^2),0))",
      "max_return_20d":"max20(g)",
      "market_beta_60d":"corr60(g,m)*sample_std60(g)/sample_std60(m)",
      "market_residual_vol_60d":"sample_std60(g)*sqrt(max(1-corr60(g,m)^2,0))",
      "rsi_14d":"100*Wilder14(max(delta_causal_C,0))/Wilder14(abs(delta_causal_C)); flat mature window=50",
      "macd_12_26_pct":"(EMA12(causal_C)-EMA26(causal_C))/causal_C",
      "macd_signal_9_pct":"EMA9(EMA12(causal_C)-EMA26(causal_C))/causal_C",
      "macd_hist_pct":"macd_12_26_pct - macd_signal_9_pct",
      "bollinger_pct_b_20d":"(causal_C-mean20(causal_C))/(4*population_std20(causal_C))+0.5",
      "atr_14d_pct":"Wilder14(max(H-L,abs(H-Cprev),abs(L-Cprev)))/causal_C",
      "turnover_mean_20d":"mean20(turnover_fraction)",
      "turnover_std_20d":"sample_std20(turnover_fraction)",
      "turnover_surprise_20d":"turnover_t/mean(previous20 turnover)-1",
      "volume_surprise_20d":"raw_volume_t/mean(previous20 raw_volume)-1",
      "amihud_20d":"1e8 * mean20(abs(g)/raw_amount)",
      "volume_ratio_5_20d":"4*sum5(raw_volume)/sum20(raw_volume)",
      "zero_return_share_20d":"mean20(1[g==0]); unknown g remains missing",
      "up_volume_share_20d":"sum20(raw_volume*1[g>0])/sum20(raw_volume); unknown g remains missing"}
    for n in [5,20,60,120,240]:f[f"momentum_{n}d"]=f"causal_C_t/causal_C_(t-{n})-1"
    for n in [126,252]:f[f"momentum_{n}d_skip21d"]=f"causal_C_(t-21)/causal_C_(t-{n})-1; total horizon {n}, not {n}+21"
    for n in [5,10,20]:f[f"reversal_{n}d"]=f"-(causal_C_t/causal_C_(t-{n})-1)"
    for n in [20,60,120]:f[f"volatility_{n}d"]=f"sample_std{n}(g); unannualized"
    for n in [20,60]:
        f[f"ma_gap_{n}d"]=f"causal_C/mean{n}(causal_C)-1"
        f[f"amount_mean_{n}d"]=f"mean{n}(raw_amount)"
    extra={
      "high_gap":"causal_C/max_n(causal_H)-1","low_gap":"causal_C/min_n(causal_L)-1",
      "channel_position":"(causal_C-min_n(causal_L))/(max_n(causal_H)-min_n(causal_L))",
      "path_efficiency":"abs(log(causal_C_t/causal_C_(t-n)))/sum_n(abs(logret)); clipped[0,1]",
      "skew":"population third central moment(g)/population_var(g)^1.5",
      "excess_kurtosis":"population fourth central moment(g)/population_var(g)^2-3",
      "lower_tail_mean":"mean of worst ceil(0.2*n) g","return_q10":"linear 10th percentile of g",
      "return_amount_corr":"corr_n(g,log(raw_amount))","return_amount_change_corr":"corr_n(g,delta(log(raw_amount)))",
      "signed_amount_balance":"sum_n(sign(g)*raw_amount)/sum_n(raw_amount)",
      "amount_close_location":"sum_n(((2*C-H-L)/(H-L))*raw_amount)/sum_n(raw_amount); flat bar location=0",
      "body_share":"mean_n((C-O)/(H-L)); flat bar body=0",
      "wick_imbalance":"mean_n((H-max(O,C)-(min(O,C)-L))/(H-L)); flat bar wick=0",
      "gap_intraday_corr":"corr_n(raw_O/reference_preclose-1,raw_C/raw_O-1)",
      "return_autocorr":"corr_n(g_t,g_(t-1))"}
    for stem,formula in extra.items():
        for n in [20,60]:f[f"{stem}_{n}d"]=formula.replace("_n",f"_{n}").replace("(g)","(g)").replace("n)",f"{n})")+f"; n={n}"
    for row in catalog["computed"]:
        if row["name"] in f:row["formula"]=f[row["name"]]
        require(row["formula"]!="Canonical audited V81 definition" and row["formula"]!="Audited feature_expansion.calculate_segment","Missing formula "+row["name"])
    catalog["version"]="public_formula_catalog_v82"
    catalog["definitions"]=dict(g="raw_close/reference_preclose-1 within approved consecutive core price segment",
       prices="causal OHLC = raw OHLC * exp(qfq_log_scale); constant rebasing leaves dimensionless factors unchanged",
       raw_volume="shares, never inferred round lots",turnover_fraction="daily turnover in [0,1]",
       core_clock="61 core factors reset on nonconsecutive exchange sessions or an unproved action break.",
       extensions_clock="218 extensions use valid observed-trade windows within an approved QFQ segment; calendar gaps are explicit activity factors. Market regressions exclude nonconsecutive-session return pairs.",
       ema="Arithmetic initial n-window mean, then alpha=2/(n+1); Wilder alpha=1/n. Missing state resets.",
       selection="Outcome-free pre-2020 coverage/rank-correlation pruning. No extra financial statement vintages invented.",
       lookback_observations="Conservative predefined ordering hint used in correlation pruning, not an assertion of earliest finite output. Exact warmup follows each formula, trading-clock rules and validity masks.")
    catalog["provenance"]=dict(candidate_catalog_sha256=sha256(B/"factor_catalog.json"),core_source_sha256=sha256(ROOT/"src/quant_research/factor_formula_audit.py"),
      sources=[{"url":r["url"],"use":r["use"],"sha256":r.get("sha256")} for r in json.loads((B/"public_sources.json").read_text())])
    require(len(catalog["computed"])==279 and len(f)==93,"Formula inventory differs")
    (ROOT/"config/factor_catalog_v82.json").write_text(json.dumps(catalog,indent=2,ensure_ascii=False)+"\n")
if __name__=="__main__":main()
