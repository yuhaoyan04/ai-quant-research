"""Prepare methods-only v2 figures without opening any candidate outcomes.

Economic figures are deliberately gated until the complete comparison interface
and independent audit have been supplied. Preparation reads only preregistration
and sealed pure-X QA metadata. Existing research artifacts are never overwritten.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from index_paths import ENHANCEMENT

INDEX = ENHANCEMENT.parent
ROOT = ENHANCEMENT / "analysis/csi1000-research-v2-protocol-20261211-v1"
OUT = ENHANCEMENT / "analysis/csi1000-research-v2-method-figures-20261211-v1"
DASHBOARD = INDEX / "dashboard"
QA = ENHANCEMENT / "analysis/csi1000-research-v2-feature-quality-figures-20261211-v1"
PINS = {
    "registry.json": "aa4ace494a868844e66aeec23c29b3ccf1ae18174446c1fe433ec769a1e3b1d0",
    "design-decisions.json": "777459c9f607b1db6ed24bfbc273e521ee18a299f15cd8659b557b80e07d659d",
}
QA_PIN = "4269dd71aa6f2f037e41f5f4c9965b5432eb5ce48b52ea88571e5d41e34bf2fa"
GROUPS = [
    ("A  Holding horizon", [
        ("Archived mean20", "Frozen heuristic alpha / original soft horizon"),
        ("C1  old_mean_horizon5", "Same alpha; five-day soft risk preference")],
     "Risk penalty uses 5 x daily covariance; hard annual TE budget is unchanged."),
    ("B  Eligibility and target", [
        ("N1  Native raw HGB", "Archived prediction; original training eligibility"),
        ("N0  Matched-mask raw HGB", "Same price-context mask as residual models"),
        ("N2  Price-style residual", "Mature-date regression: beta rank / volatility / liquidity"),
        ("N3  Risk-normalized residual", "Lagged volatility normalization; undo at inference")],
     "A common market subtraction cancels after date-centering; it is not a new label."),
    ("C  Feature and learner", [
        ("N2  Base HGB", "18 original price/amount features"),
        ("N4  Rich HGB", "18 + 55 fixed OHLC/amount features"),
        ("N5  Rich Ridge", "Same 73 features and residual target")],
     "Fixed formulas and hyperparameters; no industry/financial vintage in new alpha labels."),
    ("D  Mature OOF calibration", [
        ("N6  Simplex HGB + Ridge", "Nonnegative weights; sum = 1"),
        ("N7  Add zero-prediction vertex", "Nonnegative weights; sum <= 1; no intercept"),
        ("N8  HGB-only shrinkage", "OOF slope in [0, 1]; no intercept")],
     "Only forward-OOF labels known strictly before annual Jan 1 fit; zero anchor permits abstention."),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def methods_figure():
    fig = Figure(figsize=(15, 11.2), layout="constrained", facecolor="#f7f8f4")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    for ax, (title, rows, foot) in zip(axes.flat, GROUPS, strict=True):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.text(.02, .98, title, va="top", fontsize=15, weight="bold", color="#123c43")
        count = len(rows); height = .145 if count == 4 else .18
        top = .86
        for i, (name, detail) in enumerate(rows):
            y = top - i * (height + .027)
            ax.add_patch(FancyBboxPatch((.025, y-height), .95, height,
                boxstyle="round,pad=0.012,rounding_size=0.012", linewidth=.8,
                edgecolor="#c4d4d1", facecolor="white"))
            ax.text(.055, y-.035, name, fontsize=11.4, weight="bold", va="top", color="#126977")
            ax.text(.055, y-.085, detail, fontsize=9.5, va="top", color="#425b63", wrap=True)
        # Explicit wrapping avoids shrinking the diagram on a narrow display.
        import textwrap
        ax.text(.025, .035, textwrap.fill(foot, 76), fontsize=9, color="#58656b", va="bottom")
    fig.suptitle("Research v2 | prespecified mechanism comparisons\n2016–2024 inputs; complete 2020–2024 evaluation only", fontsize=19, color="#142e36")
    fig.savefig(OUT / "v2_methods.png", dpi=170)


def prepare():
    for name, pin in PINS.items():
        assert sha(ROOT / name) == pin, name
    assert sha(QA / "manifest.json") == QA_PIN
    qm = json.loads((QA / "manifest.json").read_text())
    for name in ("family_correlation.png", "family_coverage.png"):
        assert sha(QA / name) == qm["files_sha256"][name]
    addendum = json.loads((ROOT / "calibration-addendum.json").read_text())
    assert addendum["before_new_candidate_economic_outcomes"] and addendum["new_model_fits"] == 0
    if OUT.exists():
        raise FileExistsError("Immutable methods destination already exists")
    OUT.mkdir(parents=True)
    methods_figure()
    account_rows = [
        {"id": "hgb_mean_fast20", "role": "archived_control", "mechanism": "v1 frozen mean20"},
        {"id": "passive_weekly", "role": "archived_control", "mechanism": "same-execution passive"},
        {"id": "old_mean_horizon5", "role": "new", "mechanism": "C1 / five-day soft risk preference"},
    ] + [{"id": key, "role": "new", "mechanism": value} for key, value in {
        "N0": "matched price-context mask / raw target", "N1": "native archived raw prediction",
        "N2": "base HGB / price-style residual", "N3": "base HGB / volatility-normalized residual",
        "N4": "rich HGB / price-style residual", "N5": "rich Ridge / price-style residual",
        "N6": "mature OOF simplex HGB + Ridge", "N7": "mature OOF HGB + Ridge + zero vertex",
        "N8": "mature OOF HGB-only zero-anchor shrinkage",
    }.items()]
    payload = dict(schema_version=1, status="WAITING_COMPLETE_RESULTS", development_only=True,
        scope=dict(inputs="2016–2024", evaluation="2020–2024", reserved_period="2025–2026 previously exposed; not an independent v2 validation"),
        partial_candidate_outcomes_loaded=False, accounts=account_rows,
        source_pins={**PINS, "calibration-addendum.json": sha(ROOT / "calibration-addendum.json"),
                     "feature_quality_figures_manifest_sha256": QA_PIN},
        statistics=dict(original_contrasts=16, combined_contrasts=20, blocks=[20, 60],
                        separate_families=["IR", "geometric relative-net increment"], annual="descriptive only"),
        figures=dict(methods="v2_methods.png", correlation="v2_feature_correlation.png", coverage="v2_feature_coverage.png"),
        metrics=None, paired=None, rolling=None, costs=None, bridge=None,
        results_policy="Load all twelve accounts together only after complete output and independent audit; retain every negative result.")
    put(OUT / "display_shell.json", payload)
    (OUT / "METHODS.md").write_text("""# Research v2: display notes before results

This package contains methods and pure-X QA only. No new candidate return,
ranking, partial-year outcome or forecast IC has been read for this preparation.
The complete twelve-account packet is pending; missing results are null, not zero.

Figure M1 maps four prespecified mechanism groups. All ten new accounts and both
archived controls must remain visible after completion. N0 versus N1 separates
training context eligibility; N2 versus N0 changes the target. Comparing richer
models without the matched-mask control would confound those mechanisms.

Native predictions are decimal predictions of a clipped/date-centered or
price-style residual open-to-open five-day target. They are not the old 0.0025
heuristic score, guaranteed economic expected returns, or net-of-cost returns.
Five-day soft risk uses 5*k*dailySigma while the hard annual TE budget is unchanged;
one-time execution cost is included once. The old-score C1 is explicitly a soft
horizon preference control and does not turn heuristic scores into calibrated returns.

OOF calibration uses only forward out-of-fold predictions with labels strictly
known before annual January 1. N7/N8 were added before new economic performance,
train no extra predictive model and can shrink toward zero. Report the original
16 and combined 20 comparison families separately; the combined family governs
this batch. Both block20 and block60 must be shown; annual figures are descriptive.

The new alpha target excludes vendor historical-asof industry and financial
vintages. The legacy risk/budget industry proxy remains a separately disclosed
condition. All new accounts share the frozen common k path in this first batch;
it is not direction-specific fresh risk calibration. Daily valuation carry,
retrospective baskets and intraday availability limitations remain.

Feature QA figures refer to 2016–2019 eligible encoded inputs only. Their group
Pearson correlations are neither return IC nor proof of independent alpha. Raw
input coverage comes from receipts, not zero-encoded counts or label filtering.

Evaluation remains development-only. The exposed 2025–2026 period cannot become
a pristine holdout by retraining or improving a development point estimate.
The complete historical v1 final verification must remain separately accessible.
""")
    put(OUT / "manifest.json", dict(methods_only=True, candidate_outcomes_read=False,
        source_code_sha256=sha(Path(__file__)), source_pins=payload["source_pins"],
        files_sha256={p.name: sha(p) for p in OUT.iterdir() if p.is_file()}))
    publish_shell()


def publish_shell():
    check()
    payload = json.loads((OUT / "display_shell.json").read_text())
    payload["method_manifest_sha256"] = sha(OUT / "manifest.json")
    put(DASHBOARD / "research_v2.json", payload)
    shutil.copyfile(OUT / "v2_methods.png", DASHBOARD / "v2_methods.png")
    for name, dest in [("family_correlation.png", "v2_feature_correlation.png"),
                       ("family_coverage.png", "v2_feature_coverage.png")]:
        shutil.copyfile(QA / name, DASHBOARD / dest)


def check():
    m = json.loads((OUT / "manifest.json").read_text())
    assert m["methods_only"] and not m["candidate_outcomes_read"]
    for name, pin in m["files_sha256"].items():
        assert sha(OUT / name) == pin, name
    for name, pin in PINS.items():
        assert sha(ROOT / name) == pin, name
    assert sha(QA / "manifest.json") == QA_PIN
    p = json.loads((OUT / "display_shell.json").read_text())
    assert len(p["accounts"]) == 12 and len({x["id"] for x in p["accounts"]}) == 12
    assert p["metrics"] is None and not p["partial_candidate_outcomes_loaded"]
    print("Methods-only check PASS; no candidate outcome loaded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--publish-shell", action="store_true")
    args = parser.parse_args()
    (prepare if args.prepare else publish_shell if args.publish_shell else check)()
