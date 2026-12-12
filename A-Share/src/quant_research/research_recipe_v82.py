"""Resolve actual frozen prediction defaults rather than inherited template labels."""
from quant_research.strict_integrity import require

STYLE_FACTORS=["earnings_yield_ttm","book_to_price_mrq","sales_yield_ttm","roe_proxy",
    "net_cashflow_to_earnings_proxy","volatility_60d","downside_volatility_60d","market_residual_vol_60d","market_beta_60d"]
CONSTRUCTION_FACTORS=["amount_mean_20d","market_beta_60d","market_residual_vol_60d"]

def resolve(spec):
    source=spec["signal_source"]
    require(source in ["control","prior_only","new"],"Unknown prediction source")
    families=(["rf","extratrees"] if source=="control" else [] if source=="prior_only" else
        spec.get("families",[spec.get("family","ridge")]))
    pool=spec.get("factor_pool","prune90" if source=="new" else "base61")
    if spec.get("training_policy"):
        require(source=="new" and families==["ridge"] and pool=="prune90","Adaptive task is fixed to Ridge/prune90")
    task_input=spec.get("input","rank")
    effective_input="z" if len(families)==1 and families[0] in ["z_equal","z_ic"] else task_input
    return dict(model_families=families,factor_pool=pool,input=effective_input,fit_task_input=task_input,target=spec.get("target","median"),
        allocation=spec["allocation"],training_policy=spec.get("training_policy","static"),test_months=spec.get("test_months"),
        fit_stage=spec.get("fit_stage","tree" if any(m in ["rf","extratrees","xgb","gbdt","catboost"] for m in families) else "pool"),
        signal_source=source,style_factor_columns=STYLE_FACTORS,
        construction_factor_columns=CONSTRUCTION_FACTORS+(["float_mcap_est"] if spec["allocation"] in ["float_cap","sqrt_float_cap"] else []))
