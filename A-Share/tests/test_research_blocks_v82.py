from datetime import date
import pandas as pd
import pytest
from replay_modular_v82 import adaptive_task
from train_modular_v82 import tasks,identifier

def test_every_day_uses_registered_cut_and_fits_inside_its_prediction_window():
    registered={identifier(t) for t in tasks() if t["stage"]=="adaptive"}
    for months in [1,3,6]:
        for mode in ["expanding","rolling5","rolling8"]:
            for day in pd.date_range("2020-01-01","2024-12-31"):
                task=adaptive_task("close5d",day.date(),mode,months)
                assert identifier(task) in registered
                assert task["cut"]<=str(day.date())<task["end"]
                assert task["start"]<task["cut"]
                assert task["end"]<="2025-01-01"

def test_reserved_period_is_refused_before_loading_any_data():
    with pytest.raises(ValueError,match="Invalid research block"):
        adaptive_task("open5d",date(2025,1,2),"rolling5",3)
