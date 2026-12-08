"""Resolve executable work separately from explicitly unverified external facts."""
import json
import numpy as np
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256
from audit_remaining_v77 import B,save

GATES=['accounts','predictions','detail','execution','optimizer','fill_source','ols_design','increment','nav_clock']


def main():
    require(not (B/'delivery_release.json').exists(),'Review sealed')
    gates={n:json.loads((B/f'{n}_acceptance.json').read_text()) for n in GATES}
    require(all(r['status'].startswith('PASS') for r in gates.values()),'Unresolved executable audit failures')
    plan=json.loads((B/'plan.json').read_text());controls=0
    for name in plan['accounts']:
        s=json.loads((ROOT/name).read_text())['spec']
        for key in ['turnover_cost','beta_cap','stock_cap','risk_aversion','alpha_scale']:
            if key in s:require(np.isfinite(s[key]),'Nonfinite historical optimizer '+key);controls+=1
    resolutions=[
        dict(item='data_and_feature_arithmetic',status='CLOSED',evidence='Data75 full independent audit'),
        dict(item='training_maturity_and_direction',status='CLOSED',evidence='Model76 all958 fit protocol checks'),
        dict(item='full_prediction_replay',status='CLOSED',rows=gates['predictions']['rows']),
        dict(item='ols_numerical_reference',status='CLOSED_WITH_LIMITATION',evidence='Ten direct weighted-design TSQR/SVD checks; original truncated baseline explicitly labelled; current forests unchanged'),
        dict(item='optimizer_nonfinite_controls',status='FIXED',evidence='18 adversarial controls rejected,32 unchanged finite outputs,32 independent QP checks'),
        dict(item='all_research_ledger_arithmetic',status='CLOSED',accounts=1110),
        dict(item='dated_equity_and_borrow',status='CLOSED_FOR_REVIEWED_CASES',accounts=gates['detail']['accounts'],evidence='25 fixed control/conditional-short/event-rich cases; all1110 basic ledger checks'),
        dict(item='fees_impact_and_fill_references',status='CLOSED_FOR_REVIEWED_CASES',fills=gates['execution']['fills_checked']),
        dict(item='partial_fill_and_t1',status='CLOSED',evidence='Saved partial events plus synthetic multi-session fill/T+1 checks'),
        dict(item='performance_metrics_and_attribution',status='CLOSED',evidence='All1110 research account metrics and conservation equations'),
        dict(item='incremental_model_alpha',status='REVIEW_COMPLETE_NOT_ESTABLISHED',evidence='Fixed same-framework model/prior comparisons; no new account or selection'),
        dict(item='financial_available_dates',status='ACCEPTED_USER_ASSUMPTION',reason='Supplier original revision and announcement mapping absent; no independent PIT certificate'),
        dict(item='unknown_actions',status='CONTROLLED_DATA_GAP',reason='Explicit segment breaks and missing cross-segment labels; no fabricated distributions'),
        dict(item='auction_and_queue_capacity',status='CONDITIONAL_EXECUTION_ASSUMPTION',reason='5m bars do not identify auction queue or actual auction size'),
        dict(item='impact_calibration',status='UNCALIBRATED_ASSUMPTION',reason='No broker order/fill tape; mathematical integration verified, empirical impact not certified'),
        dict(item='borrow_locates',status='RESEARCH_ONLY_NOT_DEPLOYABLE',reason='Outstanding market balances are not available broker inventory'),
        dict(item='investor_dividend_tax_and_special_events',status='EXPLICIT_BOUNDARY',reason='Investor tax identity and some exceptional contract terms unavailable'),
        dict(item='pristine_holdout_and_selection_bias',status='IRREVERSIBLE_DISCLOSURE',reason='Earlier viewing cannot be undone; no new2025/2026 evaluation'),
        dict(item='complete_model_retraining',status='NOT_CERTIFIED_NOT_REQUIRED_FOR_SAVED_ARTIFACT_REPLAY',reason='958 full saved prediction vectors replayed; tree learning process not independently retrained in this audit')]
    save(B/'resolution_register.json',dict(status='EXECUTABLE_AUDITS_CLOSED_WITH_EXPLICIT_EXTERNAL_BOUNDARIES',resolutions=resolutions,
        pending_executable_audit_tasks=0,unverified_external_facts_remain=True,finite_historical_controls_checked=controls,
        new_selected_model_fits=0,diagnostic_linear_solves=10,new_strategy_backtests=0,new_holdout_evaluations=0,strategy_parameters_changed=False,production_approved=False,source_sha256=sha256(__file__)))
    print('Executable remaining audits closed; external assumptions NOT certified.',flush=True)


if __name__=='__main__':main()
