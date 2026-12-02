"""Resume the identical frozen v43 cases with more independent CPU workers.

Only executor sizes change. Original strategy source, arithmetic, inputs and
case receipts stay frozen. Existing completed cases are verified and reused.
"""

import inspect
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from quant_research.research_review import digest, freeze_plan
from fit_rich_factor_study import write_json
import research_long_short_v43 as study


def scheduled_executor(*args, **kwargs):
    caller = inspect.currentframe().f_back.f_code.co_name
    if caller not in {"one", "run"}:
        raise ValueError("Unexpected research executor caller")
    if kwargs.get("max_workers") != 2:
        raise ValueError("Original registered executor changed")
    kwargs["max_workers"] = 6 if caller == "one" else 3
    return ProcessPoolExecutor(*args, **kwargs)


def run():
    receipt = dict(
        original_strategy_source_sha256=digest(Path(study.__file__)),
        registered_plan_sha256=digest(study.P / "registered_plan.json"),
        scheduler_source_sha256=digest(Path(__file__)),
        inner_workers=6,
        outer_workers=3,
        financial_settings_changed=False,
        completed_cases_reused=True,
        holdout_accessed=False,
    )
    freeze_plan(study.P / "parallel_scheduler.json", receipt)
    study.ProcessPoolExecutor = scheduled_executor
    study.run()


if __name__ == "__main__":
    run()
