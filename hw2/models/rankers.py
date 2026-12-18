import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import grouped_ndcg

REL_FEATURES = ["lead_cos", "title_cos", "source", "graph_cos", "rp3", "co",
                "shown", "conditional", "likes_i", "likes_j"]
ATTR_FEATURES = REL_FEATURES + ["ctr_i", "ctr_j", "views_j", "rel"]


def _boost(seed, steps):
    return HistGradientBoostingClassifier(
        learning_rate=.09, max_iter=steps, max_leaf_nodes=15, min_samples_leaf=60,
        l2_regularization=3., early_stopping=False, random_state=seed,
    )


def relevance(pairs, labels, cfg):
    i, j = pairs.anchor.values, pairs.item.values
    fold = np.random.default_rng(cfg.seed).permutation(i.max() + 1) % cfg.n_folds
    x = pairs[REL_FEATURES].to_numpy(dtype=np.float32)
    y = labels.linked.to_numpy()
    pred = np.empty(len(i), dtype=np.float32)
    for f in range(cfg.n_folds):
        val = fold[i] == f
        train = ~val & (fold[j] != f)
        model = _boost(cfg.seed + f, steps=65).fit(x[train], y[train])
        pred[val] = model.predict_proba(x[val])[:, 1]
    out = pairs.assign(rel=pred)
    rank = out.groupby("anchor").rel.rank(method="first", ascending=False)
    quota = np.ceil(cfg.keep_fraction * out.groupby("anchor").item.transform("size"))
    out["keep"] = rank <= quota
    return out


def filter_report(pairs, labels):
    report = {}
    for name, mask in [("До", np.ones(len(pairs), bool)), ("После", pairs.keep)]:
        by_anchor = labels.linked[mask].groupby(pairs.anchor[mask])
        report[name] = {"Пар": mask.sum(), "Средняя длина": by_anchor.size().mean(),
                        "Связаны · микро": labels.linked[mask].mean(),
                        "Связаны · макро": by_anchor.mean().mean(),
                        "Сохранено связанных": labels.linked[mask].sum() / labels.linked.sum()}
    return pd.DataFrame(report).T, roc_auc_score(labels.linked, pairs.rel), \
        average_precision_score(labels.linked, pairs.rel)


def pair_lookup(pairs, n_items, filtered):
    part = pairs[pairs.keep] if filtered else pairs
    within = part.groupby("anchor").cumcount().values
    lookup = np.full((n_items, within.max() + 1), -1, dtype=np.int32)
    lookup[part.anchor.values, within] = part.index.values
    return lookup


def _matches(pairs, h, held):
    n_users, n_items = h.shape
    lookup = pair_lookup(pairs, n_items, True)
    candidate = pairs.item.values
    pairs_seen, ys, users = [], [], []
    row = np.zeros(n_items, dtype=np.int8)
    positive = h > 0
    for u in range(n_users):
        pos = positive.indices[positive.indptr[u]:positive.indptr[u+1]]
        ix = lookup[pos].ravel()
        ix = ix[ix >= 0]
        s = slice(held.indptr[u], held.indptr[u+1])
        row[held.indices[s]] = held.data[s]
        y = row[candidate[ix]]
        row[held.indices[s]] = 0
        observed = y != 0
        pairs_seen.append(ix[observed])
        ys.append((y[observed] > 0).astype(np.int8))
        users.append(np.full(observed.sum(), u, np.int32))
    return np.concatenate(pairs_seen), np.concatenate(ys), np.concatenate(users)


def attractiveness(pairs, data, cfg):
    ix, y, users = _matches(pairs, data.history, data.learn)
    bins = np.bincount(ix * 2 + y)
    active = np.flatnonzero(bins)
    x = pairs[ATTR_FEATURES].to_numpy(dtype=np.float32)
    model = _boost(cfg.seed, steps=90)
    model.fit(x[active // 2], active % 2, sample_weight=bins[active])
    score = np.full(len(pairs), np.nan, dtype=np.float32)
    score[pairs.keep] = model.predict_proba(x[pairs.keep])[:, 1]
    stats = {"Пользователи": np.unique(users).size, "Уникальные пары": np.unique(ix).size,
             "Тройки": len(ix), "0": int((y == 0).sum()), "1": int(y.sum())}
    return pairs.assign(attr=score), stats


def evaluate_groups(pairs, data, cfg):
    ix, y, users = _matches(pairs, data.history, data.valid)
    item = pairs.item.values[ix]
    groups = users.astype(np.int64) * len(data.meta) + pairs.anchor.values[ix]
    a = grouped_ndcg(y, pairs.rel.values[ix], item, groups, cfg.top_k)
    b = grouped_ndcg(y, pairs.attr.values[ix], item, groups, cfg.top_k)
    assert a[["n", "positives"]].equals(b[["n", "positives"]])
    report = {}
    for name, mask in [("Все с оценками", a.n > 0), ("Есть хотя бы одна 1", a.positives > 0),
                       ("Есть и 0, и 1", (a.positives > 0) & (a.positives < a.n))]:
        old, new = a.ndcg[mask], b.ndcg[mask]
        report[name] = {"Группы": len(old), "Тройки": a.n[mask].sum(),
                        "Релевантность": old.mean(), "Аттрактивность": new.mean(),
                        "Разница": (new - old).mean()}
    return pd.DataFrame(report).T
