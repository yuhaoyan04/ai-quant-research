from quant_research.research_recipe_v82 import resolve

def test_adaptive_effective_defaults_are_ridge_197_and_not_legacy_template():
    r=resolve(dict(signal_source="new",allocation="minvar_turnover",training_policy="rolling5",test_months=3,model="rf",x="z"))
    assert r["model_families"]==["ridge"] and r["factor_pool"]=="prune90"
    assert r["input"]=="rank" and r["training_policy"]=="rolling5"

def test_controls_and_nonparametric_overrides_resolve_separately():
    assert resolve(dict(signal_source="control",allocation="minvar_turnover"))["model_families"]==["rf","extratrees"]
    assert resolve(dict(signal_source="prior_only",allocation="minvar_turnover"))["model_families"]==[]
    r=resolve(dict(signal_source="new",allocation="equal",factor_pool="full",family="z_ic"))
    assert r["factor_pool"]=="full" and r["model_families"]==["z_ic"]
    assert r["input"]=="z" and r["fit_task_input"]=="rank"
