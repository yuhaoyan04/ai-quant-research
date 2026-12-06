"""Unchanged financial/capacity audit plus long-QP saved diagnostics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from quant_research.ingest import ROOT
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from audit_holdout_capacity_v66 import audit as base_audit,load_market,load_raw_context


def audit(path):
    path=Path(path);base=base_audit(path);r=json.loads((path/'receipt.json').read_text())
    d=pd.read_parquet(path/'portfolio_diagnostics.parquet');nav=pd.read_parquet(path/'nav.parquet')
    if r['spec']['weights'] in {'hybrid_minvar','minvar_turnover'}:
        assert len(d)==len(nav)-1
        assert (d.feature_date<d.execution_date).all()
        np.testing.assert_allclose(d.sum_weight,1,atol=1e-8,rtol=0)
        assert d.max_weight.le(.030001).all() and d.kkt_free_max_error.le(1e-7).all()
        assert (d.portfolio_beta<=d.enforced_beta_cap+1e-7).all()
    else:assert d.empty
    result=dict(base,source_sha256=digest(__file__),capacity_audit_source_sha256=base['source_sha256'],long_optimizer_rows_checked=len(d))
    write_json(path/'physical_accounting_acceptance.json',result);return result
