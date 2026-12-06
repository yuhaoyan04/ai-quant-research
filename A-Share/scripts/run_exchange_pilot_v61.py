"""Reproduce the exact blocked case before rerunning the complete fixed matrix."""
from replay_full_market_v61 import setup, verify_execution_inputs, physical
from run_full_physical_matrix_v61 import one
from run_paired_replays_v55 import planned_specs
from fit_rich_factor_study import write_json


def main():
    setup();verify_execution_inputs()
    name="close5d__xgb__rank_raw__2010-01-01_2020-01-01_2025-01-01__y"
    spec=next(s for s in planned_specs() if s["id"]==name)
    result=one(dict(spec,id="matrix__"+name))
    write_json(physical.P/"share_exchange_pilot.json",result)
    assert result["status"]=="ACCOUNT_ARITHMETIC_PASSED_NOT_FINAL_PERFORMANCE",result
    print("Previously stale account now fully reconciled with dated share exchange",flush=True)


if __name__=="__main__":main()
