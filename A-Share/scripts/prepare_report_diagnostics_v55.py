"""Validate derived figures before sealing numerical diagnostic source files."""

import pandas as pd
from publish_end_to_end_v55 import P, FIG, figures, prediction_diagnostics
from factor_ic_groups_v55 import build


def run():
    assert P.name == "a_share_end_to_end_v55"
    modules = pd.read_csv(P / "all_module_results.csv")
    final = pd.read_csv(P / "final_results.csv")
    figures(modules, final)
    prediction_diagnostics(final)
    build(FIG)
    print(
        "All report figure diagnostics generated before scientific freeze", flush=True
    )


if __name__ == "__main__":
    run()
