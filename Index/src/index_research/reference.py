"""Final strategy components; extracted from the frozen research implementation."""

import numpy as np
import pandas as pd


def reference_gross(rows, previous_mark, gap):
    """A valid active-day reference is self-contained. A halt needs a prior holding mark."""
    traded = rows.observed_trade.eq(True)
    mark = rows.mark_close
    reference = rows.pre_close
    has_mark = np.isfinite(mark) & mark.gt(0)
    has_reference = np.isfinite(reference) & reference.gt(0)
    prior = np.isfinite(previous_mark) & previous_mark.gt(0)
    gross = pd.Series(np.nan, index=rows.index, dtype=float)
    active = (
        ~gap
        & traded
        & has_mark
        & has_reference
        & np.isfinite(rows.close)
        & rows.close.gt(0)
    )
    gross.loc[active] = rows.loc[active, "close"] / reference[active]
    # A non-trading ex-date may reset the quote mark. Its own reference determines
    # the adjusted move. An unchanged mark carries, including a code change
    # where the successor symbol reports a stale, unrelated reference.
    halt = ~gap & ~traded & prior & has_mark
    same_mark = halt & mark.eq(previous_mark)
    quoted = halt & ~same_mark & has_reference
    gross.loc[quoted] = mark[quoted] / reference[quoted]
    gross.loc[same_mark] = 1.0
    return gross
