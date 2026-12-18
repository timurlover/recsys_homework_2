import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.metrics import average_precision_score, roc_auc_score

from .metrics import grouped_ndcg

REL_FEATURES = ["tfidf_cos", "svd_cos", "als_cos", "audience", "log_shared",
                "min_likes", "max_likes"]
ATTR_FEATURES = REL_FEATURES + ["likes_i", "likes_j", "views_j", "ctr_i", "ctr_j", "rel"]


def parameters(cfg, iterations, seed):
    return dict(iterations=iterations, depth=cfg.depth, learning_rate=cfg.learning_rate,
                l2_leaf_reg=cfg.l2, random_seed=seed, thread_count=cfg.threads,
                allow_writing_files=False, verbose=False)


def relevance(pairs, labels, cfg):
    i, j = pairs.anchor.values, pairs.item.values
    fold = np.random.default_rng(cfg.seed).permutation(i.max() + 1) % cfg.n_folds
    x = pairs[REL_FEATURES].to_numpy(dtype=np.float32)
    y = labels.linked.to_numpy()
    pred = np.empty(len(i), dtype=np.float32)
    for f in range(cfg.n_folds):
        val = fold[i] == f
        train = ~val & (fold[j] != f)
        model = CatBoostClassifier(loss_function="Logloss",
                                   **parameters(cfg, cfg.relevance_steps, cfg.seed + f))
        model.fit(x[train], y[train].astype(np.int8))
        pred[val] = model.predict_proba(x[val], thread_count=cfg.threads)[:, 1]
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


def _matches(pairs, h, held, user_ids=None):
    n_users, n_items = h.shape
    lookup = pair_lookup(pairs, n_items, True)
    candidate = pairs.item.values
    pairs_seen, ys, users = [], [], []
    row = np.zeros(n_items, dtype=np.int8)
    positive = h > 0
    for u in (range(n_users) if user_ids is None else user_ids):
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


def training_users(n_users, cfg):
    order = np.random.default_rng(cfg.seed).permutation(n_users)
    cut = int(cfg.rank_share * n_users)
    return np.sort(order[:cut]), np.sort(order[cut:])


def _preferences(groups, y, cfg):
    rng = np.random.default_rng(cfg.seed)
    order = np.lexsort((rng.random(len(y)), -y, groups))
    _, start, count = np.unique(groups[order], return_index=True, return_counts=True)
    ones = np.add.reduceat(y[order], start, dtype=np.int64)
    mixed = (ones > 0) & (ones < count)
    pos = np.minimum(ones[mixed], cfg.positives_per_group)
    neg = np.minimum((count - ones)[mixed], cfg.negatives_per_group)
    lengths = pos + neg
    offsets = np.cumsum(lengths) - lengths
    row = np.arange(lengths.sum()) - np.repeat(offsets, lengths)
    source = np.repeat(start[mixed], lengths) + row
    source += np.where(row >= np.repeat(pos, lengths), np.repeat(ones[mixed] - pos, lengths), 0)
    selected = order[source]
    pair_count = pos * neg
    index = np.repeat(np.arange(len(pos)), pair_count)
    within = np.arange(index.size) - np.repeat(np.cumsum(pair_count) - pair_count, pair_count)
    winners = offsets[index] + within // neg[index]
    losers = offsets[index] + pos[index] + within % neg[index]
    comparisons = np.column_stack([winners, losers]).astype(np.int32)
    assert (y[selected[winners]] == 1).all() and (y[selected[losers]] == 0).all()
    assert np.array_equal(groups[selected[winners]], groups[selected[losers]])
    return selected, comparisons, int(mixed.sum())


def attractiveness(pairs, data, cfg):
    train_users, _ = training_users(len(data.users), cfg)
    ix, y, users = _matches(pairs, data.history, data.learn, train_users)
    groups = users.astype(np.int64) * len(data.meta) + pairs.anchor.values[ix]
    chosen, comparisons, n_groups = _preferences(groups, y, cfg)
    x = pairs[ATTR_FEATURES].to_numpy(dtype=np.float32)
    pool = Pool(x[ix[chosen]], label=y[chosen], group_id=groups[chosen],
                pairs=comparisons, thread_count=cfg.threads)
    model = CatBoostRanker(loss_function="PairLogit", **parameters(cfg, cfg.rank_steps, cfg.seed))
    model.fit(pool)
    score = np.full(len(pairs), np.nan, dtype=np.float32)
    score[pairs.keep] = model.predict(x[pairs.keep], thread_count=cfg.threads)
    stats = {"Пользователи": np.unique(users[chosen]).size, "Группы": n_groups,
             "Тройки": len(chosen), "0": int((y[chosen] == 0).sum()),
             "1": int(y[chosen].sum()), "Сравнения": len(comparisons)}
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
