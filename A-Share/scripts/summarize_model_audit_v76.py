"""Separate arithmetic checks from unresolved scientific/model limitations."""
import json
from quant_research.ingest import ROOT
from quant_research.strict_integrity import require,sha256

BASE=ROOT/'data/processed/a_share_model_integrity_v76'


def main():
    require(not (BASE/'delivery_release.json').exists(),'Review already sealed')
    result=json.loads((BASE/'fit_acceptance.json').read_text());require(result['status']=='PASS','Fit review incomplete')
    fits=[json.loads(p.read_text()) for p in (BASE/'fits').glob('*.json') if not p.name.endswith('.failure.json')]
    require(len(fits)==958,'Fit evidence incomplete')
    ols=[r for r in fits if r['model']=='ols'];linear=[r for r in fits if 'stationarity_max' in r];cat=[r for r in fits if r['model']=='catboost']
    record=dict(status='ARITHMETIC_PASS_WITH_MODEL_LIMITATIONS',fits=958,
        observed_training_boundary_violations=0,baseline_direction_fit='Training mature labels only',
        forest_weighting=dict(library='sklearn1.9.1',meaning='date_equal_sampling_in_expectation',exact_per_tree_date_equality=False,trees_structure_checked=3072,independently_replayed=72),
        catboost=dict(models=10,native_features=[r['native_feature_count'] for r in cat],generic_feature_counts=[r['generic_deserialized_feature_count'] for r in cat],
            action='Validate native ordered names and reproduced predictions; do not patch saved models'),
        ols=dict(models=len(ols),normal_equation_condition_min=min(r['condition'] for r in ols),normal_equation_condition_max=max(r['condition'] for r in ols),
            issue='Severe collinearity; normal-equation pseudoinverse truncates at rcond1e-10. Coefficients are not unique or stable.',
            selected_strategy_uses_ols=False,arithmetic_certificate='Independent moments plus truncated-solution and intercept checks, not coefficient-inference certification',
            future_requirement='If OLS is promoted, compare directly weighted-design QR/SVD in a new protocol'),
        linear_stationarity_max=max(r['stationarity_max'] for r in linear),
        limitations=['Prediction numerical replay is deterministic sampling (247116 rows), not all prediction values',
            'No full numerical model retraining in this audit',
            'Financial available dates remain a supplier assumption',
            'Repeated and overlapping research folds do not prove independent alpha',
            'Execution, shareholder cashflows and portfolio incremental alpha require their own audits'],
        new_fits=0,new_backtests=0,new_holdout_evaluations=0,selected_strategy_changed=False,source_sha256=sha256(__file__))
    (BASE/'review_findings.json').write_text(json.dumps(record,indent=2)+'\n');print('Model limitations recorded; no strategy promotion.',flush=True)


if __name__=='__main__':main()
