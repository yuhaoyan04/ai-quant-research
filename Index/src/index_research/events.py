"""Historical basket events: separate reference closes and effective sessions."""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Update:
    day: str
    prior: str
    members: pd.Index
    source: str
    close_weights: pd.Series | None = None


def schedule(dates, weights, reviewed, temporary):
    by_date = {
        day: group.set_index("instrument_id", verify_integrity=True)[
            "normalized_benchmark_weight"
        ]
        for day, group in weights.groupby("weight_as_of")
    }
    temporary = {day: group for day, group in temporary.groupby("effective_date")}
    members = by_date[dates[0]].index
    updates = [Update(dates[0], dates[0], members, "initial_close", by_date[dates[0]])]
    for prior, day in zip(dates[:-1], dates[1:], strict=True):
        if day in temporary:
            event = temporary[day]
            removed, added = pd.Index(event["outgoing"]), pd.Index(event["incoming"])
            if (
                not removed.difference(members).empty
                or not added.intersection(members).empty
                or not event["notice_close_date"].eq(prior).all()
            ):
                raise ValueError(f"Temporary event disagrees with holdings on {day}")
            members = members.difference(removed, sort=False).append(added)
            updates.append(Update(day, prior, members, "temporary_event"))
        elif day in reviewed:
            members = reviewed[day]
            updates.append(Update(day, prior, members, "regular_review"))
        elif prior in by_date and prior != dates[0]:
            members = by_date[prior].index
            updates.append(
                Update(day, prior, members, "archived_close", by_date[prior])
            )
    return updates


def open_target(update, holding, prior_close, proxy_shares):
    if update.close_weights is not None:
        return update.close_weights.copy()
    continuing = update.members.intersection(holding.index)
    newcomers = update.members.difference(continuing)
    proxy_value = proxy_shares * prior_close
    history = proxy_value.reindex(continuing)
    scale = (holding.reindex(continuing) / history.where(history.gt(0))).median()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Cannot scale historical shares on {update.day}")
    newcomer_values = proxy_value.reindex(newcomers) * scale
    target = pd.concat([holding.loc[continuing], newcomer_values]).reindex(
        update.members
    )
    if not np.isfinite(target).all() or not target.gt(0).all():
        missing = target.index[~(np.isfinite(target) & target.gt(0))].tolist()
        raise ValueError(f"Invalid opening weights on {update.day}: {missing}")
    return target / target.sum()


def delisting_loss(holding, last_close, event):
    previous = last_close.get(event["outgoing"], np.nan)
    terminal = event["terminal_price"]
    if not 0 < terminal <= previous or event["outgoing"] not in holding.index:
        raise ValueError(
            f'Delisting valuation lacks audited holdings for {event["outgoing"]}'
        )
    return float(holding.loc[event["outgoing"]] * (terminal / previous - 1))
