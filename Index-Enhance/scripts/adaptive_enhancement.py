"""Point-in-time adaptive prediction, temporal features and graph smoothing."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor

from enhancement_families import CATALOG, FEATURES, active_weights, exposures_capped
from research_csi1000_optimizer import ranked


TRAIN_BEFORE = "2021-01-01"
RULES = ("rolling_ridge", "temporal_mlp", "graph_smoothing", "adaptive_experts")
ADAPTIVE = {name: CATALOG[name] for name in ("B0", "F1")}
ADAPTIVE.update({name: (name, "prepared_match_f1") for name in RULES})


def dated_sequences(records):
    history = []
    for date, _, rows, x, *_ in records:
        signal = pd.DataFrame(x, index=rows.index)
        earlier = [h.reindex(rows.index).fillna(0).to_numpy() for h in history[-2:]]
        padded = [np.zeros_like(x)] * (2 - len(earlier))
        yield date, np.column_stack([*padded, *earlier, x])
        history.append(signal)


def temporal_model(records, labels):
    sequence = dict(dated_sequences(records))
    available = [(date, stop, y) for date, stop, _, y in labels
                 if stop < TRAIN_BEFORE and np.isfinite(y).sum() >= 500]
    xs, ys = [], []
    for date, _, future in available:
        known = np.isfinite(future)
        xs.append(sequence[date][known])
        ys.append(ranked(pd.Series(future[known])))
    model = MLPRegressor(hidden_layer_sizes=(24, 12), alpha=1, max_iter=80, random_state=852)
    model.fit(np.concatenate(xs), np.concatenate(ys))
    return model, len(available), available[-1][1]


def training_statistics(x, future):
    known = np.isfinite(future)
    valid = x[known] - x[known].mean(axis=0)
    ranks = ranked(pd.Series(future[known]))
    return valid.T @ valid / len(valid), valid.T @ ranks / len(valid)


def neighboring_score(x, industry, mix):
    # Industry anchors the graph, while observed style ranks identify close peers.
    position = np.column_stack([3 * industry, x[:, [0, 2, 4, 8, 10, 11]]])
    model = NearestNeighbors(n_neighbors=7).fit(position)
    neighbors = model.kneighbors(return_distance=False)
    return .5 * mix + .5 * mix[neighbors].mean(axis=1)


def adaptive_targets(records, labels, model, start):
    targets = {}
    by_date = {d: (end, y) for d, end, _, y in labels}
    dated = dict(dated_sequences(records))
    completed = []
    eye = np.eye(len(FEATURES))
    for date, _, rows, x, industry, beta, _, _, _ in records:
        benchmark = rows["benchmark_weight"].to_numpy()
        sector = industry.argmax(axis=1)
        m = x[:, [0, 2, 4]].mean(axis=1)
        components = [m, x[:, :4].mean(axis=1), x[:, 4:6].mean(axis=1), x[:, 6:8].mean(axis=1), x[:, 8:10].mean(axis=1)]
        expert = np.column_stack([active_weights(score, benchmark, sector) for score in components])
        if date in by_date:
            end, future = by_date[date]
            if np.isfinite(future).mean() >= .8:
                stats = training_statistics(x, future)
                completed.append((end, *stats, np.nan_to_num(future) @ expert))
        if date < start:
            continue
        prior = [x for x in completed if x[0] < date][-36:]
        if prior:
            _, xx, xy, reward = zip(*prior, strict=True)
            slope = np.linalg.solve(np.mean(xx, axis=0) + .10 * eye, np.mean(xy, axis=0))
            performance = np.sum(reward[-24:], axis=0) * 100
            weights = np.exp(performance - performance.max())
            weights /= weights.sum()
        else:
            slope = np.zeros(len(FEATURES))
            weights = np.full(expert.shape[1], 1 / expert.shape[1])
        score = {
            "rolling_ridge": ranked(pd.Series(x @ slope)),
            "temporal_mlp": ranked(pd.Series(model.predict(dated[date]))),
            "graph_smoothing": neighboring_score(x, industry, m),
        }
        proposed = {name: active_weights(ranks, benchmark, sector) for name, ranks in score.items()}
        proposed["adaptive_experts"] = expert @ weights
        targets[date] = {name: exposures_capped(a, industry, beta) for name, a in proposed.items()}
    return targets
