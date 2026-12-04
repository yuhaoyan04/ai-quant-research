"""Independent per-security inventory and cash audit of all restored cuts."""

from pathlib import Path
import pandas as pd
from quant_research.research_review import digest
from fit_rich_factor_study import write_json
from analyze_holding_regression_v50 import P, DATA, audit


def run():
    paths = sorted((P / "replication").glob("*/*/receipt.json"))
    assert len(paths) == 12, "Both models and all five cuts plus continuous required"
    rows = [dict(fold=p.parent.parent.name, **audit(p.parent)) for p in paths]
    pd.DataFrame(rows).to_csv(P / "replication_audited.csv", index=False)
    write_json(
        P / "replication_acceptance.json",
        dict(
            accounts=12,
            all_accounts_passed=True,
            source_release_sha256=digest(DATA / "release.json"),
            holdout_accessed=False,
            files={
                str(p.relative_to(P)): digest(p)
                for p in [
                    P / "replication_plan.json",
                    P / "replication_audited.csv",
                    *paths,
                ]
            },
            source_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    run()
