from functools import lru_cache
from itertools import islice
from math import log2

import numpy as np
import pandas as pd


@lru_cache(maxsize=32)
def _discounts(k):
    if k < 1:
        raise ValueError("k должно быть положительным")
    return tuple(1 / log2(rank + 1) for rank in range(1, k + 1))


def score_topk(ranked, targets, k=10) -> tuple[float, float]:
    weights = _discounts(k)
    top = list(islice(ranked, k))
    if len(set(top)) != len(top):
        raise ValueError("В топ-k есть повторяющиеся объекты")
    if not targets:
        return 0.0, 0.0
    hits = [weight for item, weight in zip(top, weights) if item in targets]
    ideal = sum(weights[:len(targets)])
    return sum(hits) / ideal, len(hits) / len(targets)


def grouped_ndcg(labels, scores, item_ids, group_ids, k=10) -> pd.DataFrame:
    weights = np.asarray(_discounts(k))
    frame = pd.DataFrame({
        "group_id": pd.Index(group_ids, tupleize_cols=False),
        "item_id": np.asarray(item_ids),
        "label": np.asarray(labels),
        "score": np.asarray(scores, dtype=float),
    })
    if not frame["label"].isin([0, 1]).all() or not np.isfinite(frame["score"]).all():
        raise ValueError("Ожидались бинарные оценки и конечные баллы")
    if frame[["group_id", "item_id"]].isna().any().any():
        raise ValueError("Пропущен идентификатор группы или объекта")
    if frame.duplicated(["group_id", "item_id"]).any():
        raise ValueError("Объект встречается в одной группе дважды")
    frame["label"] = frame["label"].astype("int64")
    frame.sort_values(["group_id", "score", "item_id"], ascending=[True, False, True],
                      inplace=True)
    groups = frame.groupby("group_id", sort=False)
    rank = groups.cumcount().to_numpy()
    frame["gain"] = frame["label"] * np.r_[weights, 0.0][rank.clip(max=k)]
    result = groups.agg(n=("label", "size"), positives=("label", "sum"), ndcg=("gain", "sum"))
    ideal = np.r_[0.0, weights.cumsum()][result["positives"].clip(upper=k)]
    result["ndcg"] /= np.where(ideal > 0, ideal, 1.0)
    return result
