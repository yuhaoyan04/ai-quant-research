"""Build a static dashboard payload from public aggregate research results."""

import csv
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
    return {"replication": replication, "enhancement": enhancement, "readiness": readiness,
            "timing": timing["lags"], "uncertainty": uncertainty, 'retrospective': retrospective,
            'targeted': targeted, 'stability':stability}


if __name__ == "__main__":
    target = HERE / "evidence.json"
    encoded = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    import sys
    if "--check" in sys.argv:
        if target.read_text() != encoded:
            raise SystemExit("Dashboard evidence is stale")
    else:
        target.write_text(encoded)
