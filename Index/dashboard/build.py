"""Build a static dashboard payload from public aggregate research results."""

import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
INDEX = HERE.parent
NAMES = dict(zip(("000852", "000300", "000905", "000906", "930050"),
                 ("中证1000", "沪深300", "中证500", "中证800", "中证A50"), strict=True))
STRATEGIES = {
    "xgb_top_bottom": ("周频双尾", "B0_week"),
    "f1_score_blend": ("XGBoost 与 F1 混合", "B0_week"),
    "F1": ("F1 多因子", "B0"),
    "tail_biweekly_a": ("双周 A", "B0_phase_a"),
    "tail_biweekly_b": ("双周 B", "B0_phase_b"),
}


def read(path):
    with (INDEX / path).open(newline="") as file:
        return list(csv.DictReader(file))


def build():
    stability = read("replication/reports/replication_summary_final/stability.csv")
    replication = []
    for code, name in NAMES.items():
        scope = "recent" if code == "000852" else "full"
        base = [r for r in stability if (r["index_code"], r["scope"], r["basis"]) == (code, scope, "total")]
        windows = {r["rolling_sessions"]: r for r in base}
        first = windows["63"]
        replication.append({"name": name, "code": code, "start": first["anchor"], "end": first["through"],
                            "days": int(first["days"]), "te": float(first["full_tracking_error"]),
                            "rolling": {k: float(row["maximum_rolling_tracking_error"]) for k, row in windows.items()}})
    scores = read("enhancement/analysis/ir-frontier-v1/paired_ir.csv")
    enhancement = []
    for strategy, (name, reference) in STRATEGIES.items():
        for r in scores:
            if (r["study"], r["strategy"], r["reference"]) != ("csi1000-frozen-scores-turnover-v3", strategy, reference):
                continue
            enhancement.append({"name": name, "id": strategy, "reference": reference,
                                **{k: r[k] for k in ("start", "end")},
                                **{k: int(r[k]) for k in ("days", "cost_bp")},
                                **{k: float(r[k]) for k in ("ir", "ir_ci_lower", "ir_ci_upper", "te_annual", "geometric_excess_annual")}})
    if len(enhancement) != 30:
        raise ValueError("Expected five historical strategies, three intervals and two fees")
    readiness = json.loads((HERE / "readiness.json").read_text())
    timing = json.loads((INDEX / "enhancement/analysis/csi1000-signal-clock-v1/summary.json").read_text())
    raw = read("enhancement/analysis/csi1000-paired-evidence-v1/paired_sensitivity.csv")
    uncertainty = [
        {**{k: int(r[k]) for k in ("block_sessions", "fee_bp", "sessions")}, "window": r["window"],
         **{k: float(r[k]) for k in ("active_sharpe", "ir_low", "ir_high", "annual_geometric_excess",
                                     "annual_excess_neutralize_top5", "top5_share_of_positive_log_excess")}}
        for r in raw
    ]
    if len({(r["window"], r["fee_bp"], r["block_sessions"]) for r in uncertainty}) != 12:
        raise ValueError("Incomplete paired uncertainty grid")
    retro_root = INDEX / 'enhancement/analysis/csi1000-retrospective-v1'
    retro_summary = json.loads((retro_root / 'summary.json').read_text())
    recent_root = INDEX / 'enhancement/analysis/csi1000-retrospective-enhancement-v6'
    recent_summary = json.loads((recent_root / 'summary.json').read_text())
    fields = ['geometric_net_excess', 'tracking_error', 'active_sharpe', 'annual_one_way_turnover']

    def current_metrics(filename):
        rows = read((recent_root / filename).relative_to(INDEX))
        return [{**{k: r[k] for k in ['window', 'strategy']}, **{k: float(r[k]) for k in fields}}
                for r in rows if r['strategy'] not in {'passive_weekly', 'official_total_return'}]

    retrospective = {'first': retro_summary['first_close'], 'last': retro_summary['last_close'],
        'expected_returns': retro_summary['expected_returns'],
        'replication': [r for r in retro_summary['metrics'] if r['basis'] == 'total'],
        'enhancement': current_metrics('metrics.csv'),
        'official_comparison': current_metrics('official_comparison.csv'),
        'stress': current_metrics('cost_stress_metrics.csv'),
        'selected_on_development': recent_summary['selected_on_development']}
    targeted_root = 'enhancement/analysis/csi1000-targeted-iteration-v2'
    metric_fields = fields + ['annual_cost_fraction','net_excess_ci_low','net_excess_ci_high',
                              'top_five_zeroed_excess']

    def targeted_metrics(filename):
        return [{**{k:r[k] for k in ['window','strategy']},
                 **{k:float(r[k]) for k in metric_fields}}
                for r in read(f'{targeted_root}/{filename}')
                if r['strategy'] not in {'passive_weekly','official'}]

    targeted = {
        'replication': [{**r, **{k:float(r[k]) for k in ['annual_tracking_error','maximum_rolling_te',
            'annual_mean_bias','ending_relative_gap']},
            **{k:int(r[k]) for k in ['returns','rolling_sessions','windows_above_0_5pct']}}
            for r in read(f'{targeted_root}/index/acceptance.csv')],
        'enhancement': targeted_metrics('strategy/metrics.csv'),
        'official_comparison': targeted_metrics('strategy/official_metrics.csv'),
        'stress': targeted_metrics('diagnostics/cost_stress_metrics.csv'),
        'risk': [{**r,'mean_qlike':float(r['mean_qlike'])} for r in read(
            f'{targeted_root}/diagnostics/risk_calibration_compare.csv')],
        'selected_on_development': 'style_neutral_cost',
        'exploratory_candidate': 'smooth_calibrated_cost',
    }
    stable_root='enhancement/analysis/csi1000-stability-evidence-v2'
    metrics=read(f'{stable_root}/metrics.csv')
    stable_names=['cost_reference','smooth_calibrated_cost','momentum_neutral_cost','soft_risk_cost',
                  'equal_four_cost','online_four_cost','equal_three_cost','defensive_cost']
    stability={
        'metrics':[{**{k:r[k] for k in ['window','strategy']},**{k:float(r[k]) for k in metric_fields}}
                   for r in metrics if r['strategy'] in stable_names],
        'acceptance':read(f'{stable_root}/acceptance.csv'),
        'summary':json.loads((INDEX/stable_root/'summary.json').read_text()),
        'exploratory_candidate':'equal_four_cost',
        'score_heads_are_independent_models':False,
        'official':[{**{k:r[k] for k in ['window','strategy']},
                     'active_sharpe':float(r['active_sharpe']),
                     'geometric_net_excess':float(r['geometric_net_excess'])}
                    for r in read(f'{stable_root}/study/official_metrics.csv') if r['strategy'] in stable_names],
        'stress':[{**{k:r[k] for k in ['window','strategy']},
                   'active_sharpe':float(r['active_sharpe']),
                   'geometric_net_excess':float(r['geometric_net_excess'])}
                  for r in read(f'{stable_root}/diagnostics/cost_stress_metrics.csv') if r['strategy'] in stable_names],
    }
    dev_root='enhancement/analysis/csi1000-development-evidence-v3'
    development={
        'metrics':[{**{k:r[k] for k in ['window','strategy']},**{k:float(r[k]) for k in metric_fields}}
                   for r in read(f'{dev_root}/metrics.csv') if r['strategy']!='passive_weekly'],
        'acceptance':read(f'{dev_root}/acceptance.csv'),
        'summary':json.loads((INDEX/dev_root/'summary.json').read_text()),
        'stage':json.loads((INDEX/'enhancement/config/research-stage.json').read_text()),
        'quality':read(f'{dev_root}/training/open_label_audit.csv'),
        'families':{'previous':['cost_reference','smooth_cost','blend_cost','style_neutral_cost','regime_cost',
                               'calibrated_risk_cost','smooth_calibrated_cost','momentum_neutral_cost','soft_risk_cost',
                               'equal_four_cost','online_four_cost','equal_three_cost','defensive_cost']},
        'labels':{},
    }
    for phase in json.loads((INDEX/dev_root/'phase_history.json').read_text())['phases']:
        development['families'][phase['label']]=[n for n in phase['candidates'] if n not in development['families']['previous']]
    development['labels']={
        'cost_reference':'原成本策略','smooth_calibrated_cost':'平滑＋风险校准','equal_four_cost':'旧四组等权',
        'pooled_rerank_cost':'融合后全池重排','industry_rerank_cost':'融合后行业重排','risk_component_cost':'拆出低风险分量',
        'industry_stack_cost':'行业内成熟标签 NNLS','equal_four_exact_impact':'精确凸冲击','momentum20_cost':'20日动量',
        'reversal5_cost':'5日反转','ensemble_momentum20_cost':'原融合＋20日动量','ensemble_reversal5_cost':'原融合＋5日反转',
        'open_ridge_static_cost':'开盘 Ridge 静态','open_ridge_rolling_cost':'开盘 Ridge 滚动',
        'open_hgb_static_cost':'开盘 HGB 静态','open_hgb_rolling_cost':'开盘 HGB 滚动',
        'ensemble_open_ridge_rolling_cost':'原融合＋滚动 Ridge','ensemble_open_hgb_rolling_cost':'原融合＋滚动 HGB',
        'open_ridge_static_joint_cost':'静态 Ridge 联合投影','open_ridge_rolling_joint_cost':'滚动 Ridge 联合投影',
        'open_hgb_static_joint_cost':'静态 HGB 联合投影','open_hgb_rolling_joint_cost':'滚动 HGB 联合投影',
        'verified_preference_cost':'已核验窗口的旧偏好','equal_active_cost':'个股等强度','diagonal_allocation_cost':'逆特异风险',
        'factor_allocation_cost':'逆完整风险','smooth_cost':'只平滑','blend_cost':'原模型融合',
        'style_neutral_cost':'三风格中性','regime_cost':'快速因子波动','calibrated_risk_cost':'只校准风险',
        'momentum_neutral_cost':'只约束动量','soft_risk_cost':'软风险惩罚','online_four_cost':'在线 NNLS',
        'equal_three_cost':'原三模型平滑','defensive_cost':'仅防御分数',
    }
    names={r['strategy'] for r in development['acceptance']}
    if names!=set(development['labels']):raise ValueError('Every development candidate needs a display label')
    if development['stage']['test_access_authorized']:raise ValueError('This dashboard expects sealed development research')
    clean_root=INDEX/'enhancement/analysis/csi1000-clean-data-seal-20261208-v2'
    native_root='enhancement/analysis/csi1000-native-development-20261208-v2'
    clean_data=json.loads((clean_root/'summary.json').read_text())
    native_summary=json.loads((INDEX/native_root/'summary.json').read_text())
    native={
        'summary':native_summary,
        'metrics':[{**{k:r[k] for k in ['window','strategy']},**{k:float(r[k]) for k in metric_fields}}
                   for r in read(f'{native_root}/metrics.csv') if r['strategy'] in native_summary['current_candidates']],
        'stress':[{**{k:r[k] for k in ['window','strategy']},**{k:float(r[k]) for k in metric_fields}}
                   for r in read(f'{native_root}/stress_metrics.csv') if r['strategy'] in native_summary['current_candidates']],
        'acceptance':[r for r in read(f'{native_root}/acceptance.csv') if r['strategy'] in native_summary['current_candidates']],
        'labels':{f'{target}_{model}_{mode}':f'{target.title()} {model.upper() if model=="hgb" else "Ridge"} {"静态" if mode=="static" else "滚动"}'
                  for target in ['open','close'] for model in ['ridge','hgb'] for mode in ['static','rolling']},
    }
    assert clean_data['research_data_sealed'] and len(native['acceptance'])==8
    assert native_summary['data_component_manifests']==clean_data['data_component_manifests']
    full_stage=json.loads((INDEX/'enhancement/config/research-stage.json').read_text())
    full_root=INDEX/full_stage['full_history_evidence_bundle']
    quote_root=INDEX/full_stage['research_quote_release']['bundle']
    fixed_research={'baseline':read('enhancement/analysis/csi1000-adjusted-baseline-20261210-v7/metrics.csv'),
        'weekly':read('enhancement/analysis/csi1000-adjusted-weekly-20261210-v3/metrics.csv')}
    alpha_research={'metrics':read('enhancement/analysis/csi1000-alpha-allocation-20261210-v3/metrics.csv'),
        'execution':read('enhancement/analysis/csi1000-alpha-allocation-20261210-v3/execution_summary.csv'),
        'followup':read('enhancement/analysis/csi1000-newrank-guarded-20261210-v2/combined_holm7_metrics.csv'),
        'risk':read('enhancement/analysis/price-only-adjusted-risk-calibration-20261210-v1/summary.csv')}
    subset_research={'metrics':read('enhancement/analysis/csi1000-weekly-subsets-20261210-v1/metrics.csv'),
        'effects':read('enhancement/analysis/csi1000-subset-comparisons-20261210-v1/paired_subset_effects.csv')}
    oldsignal_refinement={'metrics':read('enhancement/analysis/csi1000-oldsignal-refinement-20261210-v2/metrics.csv'),
        'paired':read('enhancement/analysis/csi1000-oldsignal-refinement-comparisons-20261210-v1/paired_increments.csv')}
    supervised={'metrics':read('enhancement/analysis/csi1000-supervised-enhancement-20261210-v1/metrics.csv'),
        'paired':read('enhancement/analysis/csi1000-supervised-comparisons-20261210-v1/paired_increments.csv'),
        'ic':read('enhancement/analysis/csi1000-final-quote-models-20261210-v1/annual_ic.csv')}
    shapes={'metrics':read('enhancement/analysis/csi1000-alpha-shape-portfolios-20261211-v1/metrics.csv'),
        'paired':read('enhancement/analysis/csi1000-alpha-shape-comparisons-20261211-v1/paired_contrasts.csv')}
    shape_risk={'metrics':read('enhancement/analysis/csi1000-shape-risk-portfolios-20261211-v1/metrics.csv'),
        'paired':read('enhancement/analysis/csi1000-shape-risk-comparisons-20261211-v1/paired_contrasts.csv'),
        'forward':read('enhancement/analysis/csi1000-shape-risk-scales-20261211-v1/forward_summary.csv'),
        'rolling':read('enhancement/analysis/csi1000-shape-risk-independent-audit-20261211-v1/realized_risk.csv')}
    fast_risk={
        'metrics':read('enhancement/analysis/csi1000-fast-risk-portfolios-20261211-v1/metrics.csv'),
        'paired':read('enhancement/analysis/csi1000-fast-risk-comparisons-20261211-v1/paired_contrasts.csv'),
        'paired60':read('enhancement/analysis/csi1000-fast-risk-block60-20261211-v1/paired_block60.csv'),
        'forward':read('enhancement/analysis/csi1000-fast-shape-risk-scales-20261211-v1/forward_summary.csv'),
        'rolling':read('enhancement/analysis/csi1000-fast-risk-independent-audit-20261211-v1/realized.csv')}
    consensus_root = INDEX / 'enhancement/analysis/csi1000-consensus-portfolios-20261211-v1'
    consensus_comparisons = INDEX / 'enhancement/analysis/csi1000-consensus-comparisons-20261211-v1'
    consensus = None
    if (consensus_root / 'manifest.json').exists() and (consensus_comparisons / 'manifest.json').exists():
        # Public published risk windows only; no private holdings or new candidate arithmetic.
        aggregates = {}
        for r in read((consensus_root / 'realized_rolling_risk.csv').relative_to(INDEX)):
            for span in (20, 252):
                key = (r['strategy'], span)
                item = aggregates.setdefault(key, dict(strategy=r['strategy'], window=span,
                                                       maximum=0., above_008=0, nonmissing=0))
                if r[f'trailing{span}_available'] == 'True':
                    value = float(r[f'trailing{span}_tracking_error'])
                    item['maximum'] = max(item['maximum'], value)
                    item['above_008'] += value > .008
                    item['nonmissing'] += 1
        consensus = {
            'metrics': read((consensus_root / 'metrics.csv').relative_to(INDEX)),
            'paired': read((consensus_comparisons / 'paired_contrasts.csv').relative_to(INDEX)),
            'cumulative': read((consensus_comparisons / 'combined_holm35_metrics.csv').relative_to(INDEX)),
            'rolling': list(aggregates.values()),
        }
    coherent_root = INDEX / 'enhancement/analysis/csi1000-coherent-portfolios-20261211-v1'
    coherent_comparisons = INDEX / 'enhancement/analysis/csi1000-coherent-comparisons-20261211-v1'
    coherent_audit = INDEX / 'enhancement/analysis/csi1000-coherent-independent-audit-20261211-v1'
    coherent = None
    if all((p / 'manifest.json').exists() for p in (coherent_root, coherent_comparisons, coherent_audit)):
        coherent = {
            'metrics': read((coherent_root / 'metrics.csv').relative_to(INDEX)),
            'paired': read((coherent_comparisons / 'paired_contrasts.csv').relative_to(INDEX)),
            'cumulative': read((coherent_comparisons / 'combined_holm41_metrics.csv').relative_to(INDEX)),
            'rolling': read((coherent_audit / 'realized.csv').relative_to(INDEX)),
        }
    full_history={'coherent':coherent,'consensus':consensus,'fast_risk':fast_risk,'shape_risk':shape_risk,'alpha_shapes':shapes,'supervised':supervised,'oldsignal_refinement':oldsignal_refinement,'subset_research':subset_research,'alpha_research':alpha_research,'fixed_research':fixed_research,'research_release':json.loads((quote_root/'summary.json').read_text()),'summary':json.loads((full_root/'summary.json').read_text()),
                  'decision':json.loads((full_root/'decision.json').read_text())}
    # Read complete public results only after the one economic attempt, both
    # independent receipts, and the final conclusion seal agree with the stage.
    stage_path = INDEX / 'enhancement/config/final-evaluation-stage.json'
    gross_root = INDEX / 'enhancement/analysis/csi1000-final-gross-reference-diagnostic-20261211-v1'
    stage = json.loads(stage_path.read_text()) if stage_path.exists() else None
    final_validation = {'stage': stage, 'results': None,
        'gross_reference': {'metrics': read((gross_root / 'metrics.csv').relative_to(INDEX)),
                            'summary': json.loads((gross_root / 'summary.json').read_text())}
        if (gross_root / 'manifest.json').exists() else None}
    if stage and stage.get('research_conclusion_sealed'):
        final_root = INDEX / 'enhancement/analysis/csi1000-final-evaluation-20261211-v1'
        study_root = INDEX / 'enhancement/analysis/csi1000-final-reserved-20261211-v1'
        account_root = INDEX / 'enhancement/analysis/csi1000-final-reserved-independent-audit-20261211-v1'
        statistics_root = INDEX / 'enhancement/analysis/csi1000-final-statistics-independent-audit-20261211-v1'
        load = lambda p: json.loads(p.read_text())
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        seal = load(final_root / 'seal.json')
        account = load(account_root / 'receipt.json')
        statistics = load(statistics_root / 'receipt.json')
        assert seal['research_conclusion_sealed'] and account['passed'] and statistics['passed']
        assert seal['economic_attempts'] == stage['economic_attempts_completed'] == 1
        assert seal['strategy_target_validated'] == stage['strategy_target_validated']
        assert sha(final_root / 'seal.json') == stage['conclusion_seal_sha256']
        assert sha(study_root / 'manifest.json') == seal['study_manifest_sha256']
        assert sha(final_root / 'manifest.json') == seal['statistics_manifest_sha256']
        assert sha(account_root / 'manifest.json') == seal['independent_audit_manifest_sha256']
        assert sha(statistics_root / 'receipt.json') == seal['independent_statistics_receipt_sha256']
        risk_rows = read((final_root / 'realized_risk.csv').relative_to(INDEX))
        rolling = []
        for span in (20,252):
            values = [float(r[f'realized_te_{span}']) for r in risk_rows if r[f'realized_te_{span}'] != '']
            rolling.append(dict(window=span, maximum=max(values), nonmissing=len(values), above_008=sum(v>.008 for v in values)))
        final_validation['results'] = {
            'summary': load(final_root / 'summary.json'), 'seal': seal,
            'metrics': read((final_root / 'metrics.csv').relative_to(INDEX)),
            'inference': read((final_root / 'inference.csv').relative_to(INDEX)),
            'rolling': rolling, 'quality': statistics['quality'],
            'account_audit': {k:account[k] for k in ('passed','accounts','account_days','decision_groups','stock_rows','retained_decisions','outer_breach_flags')},
            'statistics_audit_passed': statistics['passed'],
            'source_bindings': dict(seal_sha256=sha(final_root/'seal.json'),
                study_manifest_sha256=seal['study_manifest_sha256'], statistics_manifest_sha256=seal['statistics_manifest_sha256'],
                account_audit_manifest_sha256=seal['independent_audit_manifest_sha256'],
                independent_statistics_receipt_sha256=seal['independent_statistics_receipt_sha256']),
            'figures': load(HERE / 'final_figures.json'),
        }
    return {"replication": replication, "enhancement": enhancement, "readiness": readiness,
            "timing": timing["lags"], "uncertainty": uncertainty, 'retrospective': retrospective,
            'targeted': targeted, 'stability':stability,'development':development,
            'clean_data':clean_data,'native':native,'full_history':full_history,'final_validation':final_validation}


if __name__ == "__main__":
    target = HERE / "evidence.json"
    encoded = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    import sys
    if "--check" in sys.argv:
        if target.read_text() != encoded:
            raise SystemExit("Dashboard evidence is stale")
    else:
        target.write_text(encoded)
