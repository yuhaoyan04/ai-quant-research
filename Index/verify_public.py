"""Check final public results without training or opening private market inputs."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from index_research.validation import validate

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="Compatibility alias; public-only is always enforced",
    )
    args = parser.parse_args()
    result = validate(ROOT)
    from index_research.evaluation_validation import validate as validate_evaluation
    result.update(validate_evaluation(ROOT))
    if result["evaluation_rows"]:
        import pandas as pd
        fits = pd.read_csv(ROOT / "results/research_evaluation/annual_fit_clock.csv")
        assert fits.label_known_max.lt(fits.fit_date).all()
        assert fits.fit_date.tolist() == ["2025-01-01", "2026-01-01"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
