import pandas as pd
from select_strict_medians_v82 import eligible

def test_positive_median_paired_gain_does_not_prove_actual_median_improvement():
    # [1,2,3,4,5] -> [1.1,2.1,.1,4.1,5.1]: 4 wins and
    # positive median paired gain, but actual median falls from 3 to 2.1.
    rows=[]
    for label in ["close5d","open5d"]:
        rows.extend([dict(variant="control",label=label,sharpe_median=3,delta_sharpe_median=0,wins=0,worst_drawdown_not_worse=True),
                     dict(variant="false_improvement",label=label,sharpe_median=2.1,delta_sharpe_median=.1,wins=4,worst_drawdown_not_worse=True),
                     dict(variant="true_improvement",label=label,sharpe_median=3.1,delta_sharpe_median=.1,wins=4,worst_drawdown_not_worse=True)])
    assert [x["variant"] for x in eligible(pd.DataFrame(rows))]==["true_improvement"]
