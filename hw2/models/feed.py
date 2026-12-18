import numpy as np
import pandas as pd

from .metrics import score_topk
from .rankers import pair_lookup

POPULAR = "Популярность"
RAW = "Релевантность без фильтра"
REL = "Релевантность с фильтром"
ATTR = "Аттрактивность с фильтром"


def _top(ids, weights, seen, m):
    score = np.bincount(ids, weights=weights, minlength=len(seen))
    score[seen] = 0
    valid = np.flatnonzero(score > 0)
    order = np.argsort(-score[valid], kind="stable")[:m]
    return valid[order].astype(np.int32)


def recommend(known, history, pairs, cfg, *, with_attr=True):
    n_users, n_items = known.shape
    lookup = pair_lookup(pairs, n_items, False)
    pop = (history > 0).sum(axis=0).A1
    by_pop = np.argsort(-pop, kind="stable")
    item, keep, rel = pairs.item.values, pairs.keep.values, pairs.rel.values
    if with_attr:
        attr = pairs.attr.values
        assert np.isfinite(attr[keep]).all()
    names = [POPULAR, RAW, REL] + ([ATTR] if with_attr else [])
    feeds = {name: [] for name in names}
    seen = np.zeros(n_items, dtype=bool)
    m = cfg.candidate_limit
    for u in range(n_users):
        s = slice(known.indptr[u], known.indptr[u+1])
        rated = known.indices[s]
        seen[rated] = True
        anchors = rated[known.data[s] == 1]
        ix = lookup[anchors].ravel()
        ix = ix[ix >= 0]
        feeds[POPULAR].append(by_pop[~seen[by_pop]][:m].astype(np.int32))
        feeds[RAW].append(_top(item[ix], rel[ix], seen, m))
        ix = ix[keep[ix]]
        feeds[REL].append(_top(item[ix], rel[ix], seen, m))
        if with_attr:
            feeds[ATTR].append(_top(item[ix], attr[ix], seen, m))
        seen[rated] = False
    return feeds


def _eligible(known, targets, original, in_catalog):
    has_anchor = (known > 0).getnnz(axis=1) > 0
    remaining = np.fromiter(map(len, targets), dtype=np.int64)
    evaluable = has_anchor & (remaining > 0)
    stages = [("Исходно", len(targets), int(original)),
              ("В каталоге", len(targets), int(in_catalog)),
              ("Не оценены ранее", len(targets), int(remaining.sum())),
              ("Есть опора", int(has_anchor.sum()), int(remaining[has_anchor].sum())),
              ("Есть допустимая цель", int(evaluable.sum()), int(remaining[evaluable].sum()))]
    audit = pd.DataFrame(stages, columns=["Правило", "Пользователи", "Цели"]).set_index("Правило")
    audit["Искл. пользователей"] = -audit["Пользователи"].diff().fillna(0).astype(int)
    audit["Искл. целей"] = -audit["Цели"].diff().fillna(0).astype(int)
    return {u: targets[u] for u in np.flatnonzero(evaluable)}, audit


def validation_targets(data):
    known = data.history + data.learn
    v = data.valid > 0
    assert known.multiply(v).nnz == 0
    targets = [set(v.indices[v.indptr[u]:v.indptr[u+1]]) for u in range(v.shape[0])]
    return _eligible(known, targets, data.valid_positives.sum(), v.nnz)


def test_targets(data, test):
    index = {j: i for i, j in enumerate(data.meta.itemId)}
    known = data.known
    targets, total, in_catalog = [], 0, 0
    for u, ratings in enumerate(test):
        positives = {j for j, rating in ratings.items() if rating == 1}
        total += len(positives)
        ids = {index[j] for j in positives if j in index}
        in_catalog += len(ids)
        targets.append(ids.difference(known.indices[known.indptr[u]:known.indptr[u+1]]))
    return _eligible(known, targets, total, in_catalog)


def evaluate(feeds, targets, cfg):
    table, per_user = {}, {}
    k, m = cfg.top_k, cfg.candidate_limit
    for name, lists in feeds.items():
        scores = []
        for u, goals in targets.items():
            ranked = lists[u]
            ndcg, recall = score_topk(ranked, goals, k)
            recall_m = len(goals.intersection(ranked[:m])) / len(goals)
            scores.append((ndcg, recall, recall_m, min(m, len(ranked))))
        frame = pd.DataFrame(scores, index=list(targets),
                             columns=[f"NDCG@{k}", f"Recall@{k}", f"Recall@{m}", f"До {m}"])
        per_user[name] = frame
        table[name] = frame.mean()
    return pd.DataFrame(table).T, per_user


def paired_intervals(per_user, seed, repeats=1000):
    rng = np.random.default_rng(seed)
    out = []
    for lhs, rhs in [(REL, RAW), (ATTR, REL), (ATTR, POPULAR)]:
        diff = (per_user[lhs] - per_user[rhs]).iloc[:, :2]
        values = diff.to_numpy()
        means = np.empty((repeats, 2))
        for b in range(repeats):
            means[b] = values[rng.integers(len(values), size=len(values))].mean(axis=0)
        lo, hi = np.quantile(means, [.025, .975], axis=0)
        for i, metric in enumerate(diff.columns):
            out.append([f"{lhs} − {rhs}", metric, values[:, i].mean(), lo[i], hi[i]])
    return pd.DataFrame(out, columns=["Сравнение", "Метрика", "Δ", "2.5%", "97.5%"])


def target_stages(known, pairs, targets, ranked, cfg):
    lookup = pair_lookup(pairs, known.shape[1], False)
    item, keep = pairs.item.values, pairs.keep.values
    counts = np.zeros(5, dtype=np.int64)
    hit_users = np.zeros_like(counts)
    for u, goals in targets.items():
        s = slice(known.indptr[u], known.indptr[u+1])
        anchors = known.indices[s][known.data[s] == 1]
        ix = lookup[anchors].ravel()
        ix = ix[ix >= 0]
        before = goals.intersection(item[ix])
        after = goals.intersection(item[ix[keep[ix]]])
        at_m = goals.intersection(ranked[u][:cfg.candidate_limit])
        at_k = goals.intersection(ranked[u][:cfg.top_k])
        assert at_k <= at_m <= after <= before <= goals
        n = np.array([len(goals), len(before), len(after), len(at_m), len(at_k)])
        counts += n
        hit_users += n > 0
    index = ["Все допустимые", "В исходных списках", "После фильтра",
             f"В первых {cfg.candidate_limit}", f"В первых {cfg.top_k}"]
    return pd.DataFrame({"Цели": counts, "Потеряно за шаг": -np.diff(counts, prepend=counts[0]),
                         "Доля от всех целей": counts / counts[0],
                         "Пользователи с попаданием": hit_users}, index=index)
