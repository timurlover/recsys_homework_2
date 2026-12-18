import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from .metrics import score_topk
from .rankers import pair_lookup, parameters, training_users

POPULAR = "Популярность"
RAW = "Релевантность без фильтра"
REL = "Релевантность с фильтром"
ATTR = "Аттрактивность с фильтром"
FINAL = "Персональный CatBoost"


def _rrf(pairs, col, cfg):
    rank = pairs.groupby("anchor")[col].rank(method="first", ascending=False)
    return 1.0 / (cfg.rrf_constant + rank.to_numpy())


def _top(ids, scores, m):
    order = np.argsort(-scores, kind="stable")[:m]
    return ids[order].astype(np.int32)


def _candidates(known, history, pairs, cfg, users, *, ranked):
    n_items = history.shape[1]
    lookup = pair_lookup(pairs, n_items, False)
    item, keep = pairs.item.values, pairs.keep.values
    assert np.all(np.diff(pairs.anchor.values.astype(np.int64) * n_items + item) > 0)
    rel = _rrf(pairs, "rel", cfg)
    likes = (history > 0).getnnz(axis=0)
    views = history.getnnz(axis=0)
    ctr = (likes + 20 * likes.sum() / views.sum()) / (views + 20)
    if ranked:
        attr = _rrf(pairs, "attr", cfg)
        assert np.isfinite(attr[keep]).all() and np.isnan(attr[~keep]).all()
    seen = np.zeros(n_items, dtype=bool)
    for u in users:
        s = slice(known.indptr[u], known.indptr[u+1])
        rated = known.indices[s]
        anchors = rated[known.data[s] == 1]
        seen[rated] = True
        ix = lookup[anchors].ravel()
        ix = ix[ix >= 0]
        ix = ix[~seen[item[ix]]]
        seen[rated] = False
        raw = np.bincount(item[ix], weights=rel[ix], minlength=n_items)
        before = np.flatnonzero(raw)
        ix = ix[keep[ix]]
        cand = item[ix]
        support = np.bincount(cand, minlength=n_items)
        ids = np.flatnonzero(support)
        rel_sum = np.bincount(cand, weights=rel[ix], minlength=n_items)[ids]
        features = None
        if ranked:
            attr_sum = np.bincount(cand, weights=attr[ix], minlength=n_items)[ids]
            best_rel, best_attr = np.zeros((2, n_items))
            np.maximum.at(best_rel, cand, rel[ix])
            np.maximum.at(best_attr, cand, attr[ix])
            features = np.column_stack([
                rel_sum, attr_sum, best_rel[ids], best_attr[ids], support[ids],
                np.full(len(ids), len(anchors)), likes[ids], views[ids], ctr[ids],
            ]).astype(np.float32)
        yield u, rated, before, raw[before], ids, rel_sum, features


def fit_personal(data, pairs, cfg):
    _, users = training_users(len(data.users), cfg)
    rows, labels = [], []
    h, a = data.history, data.learn
    for u, _, _, _, ids, _, x in _candidates(h, h, pairs, cfg, users, ranked=True):
        s = slice(a.indptr[u], a.indptr[u+1])
        _, take, observed = np.intersect1d(ids, a.indices[s], assume_unique=True, return_indices=True)
        if take.size:
            rows.append(x[take])
            labels.append((a.data[s][observed] > 0).astype(np.int8))
    y = np.concatenate(labels)
    model = CatBoostClassifier(loss_function="Logloss", **parameters(cfg, cfg.final_steps, cfg.seed))
    model.fit(np.vstack(rows), y)
    stats = {"Пользователи": len(rows), "Примеры": len(y),
             "0": int((y == 0).sum()), "1": int(y.sum())}
    return model, stats


def _predict_batch(model, batch, cfg):
    lengths = np.array([len(ids) for ids, _ in batch])
    if lengths.sum():
        scores = model.predict_proba(np.vstack([x for _, x in batch]), thread_count=cfg.threads)[:, 1]
    else:
        scores = np.empty(0)
    chunks = np.split(scores, np.cumsum(lengths)[:-1])
    return [_top(ids, part, cfg.candidate_limit) for (ids, _), part in zip(batch, chunks)]


def recommend(known, history, pairs, cfg, model=None):
    pop = (history > 0).getnnz(axis=0)
    by_pop = np.argsort(-pop, kind="stable")
    names = [POPULAR, RAW, REL] + ([ATTR, FINAL] if model is not None else [])
    feeds = {name: [] for name in names}
    m = cfg.candidate_limit
    seen = np.zeros(len(pop), dtype=bool)
    batch = []
    users = range(known.shape[0])
    rows = _candidates(known, history, pairs, cfg, users, ranked=model is not None)
    for u, rated, before, raw, ids, rel, x in rows:
        seen[rated] = True
        feeds[POPULAR].append(by_pop[~seen[by_pop]][:m].astype(np.int32))
        seen[rated] = False
        feeds[RAW].append(_top(before, raw, m))
        feeds[REL].append(_top(ids, rel, m))
        if model is not None:
            feeds[ATTR].append(_top(ids, x[:, 1], m))
            batch.append((ids, x))
            if len(batch) == 96 or u == len(users) - 1:
                feeds[FINAL].extend(_predict_batch(model, batch, cfg))
                batch.clear()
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
    for lhs, rhs in [(REL, RAW), (ATTR, REL), (FINAL, ATTR), (FINAL, POPULAR)]:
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
