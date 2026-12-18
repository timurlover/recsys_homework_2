from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import heapq
from hashlib import blake2b
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass(frozen=True)
class Config:
    seed: int = 2026
    sample_size: int = 35_000
    min_events: int = 50
    min_likes: int = 10
    history_part: float = .65
    learn_part: float = .20
    catalog_size: int = 16_000
    als_k: int = 90
    text_k: int = 30
    factors: int = 64
    als_iterations: int = 30
    regularization: float = 0.1
    alpha: float = 20.
    svd_dim: int = 128
    n_folds: int = 4
    keep_fraction: float = .65
    rank_share: float = .80
    positives_per_group: int = 3
    negatives_per_group: int = 5
    depth: int = 6
    learning_rate: float = .08
    l2: float = 5.
    relevance_steps: int = 80
    rank_steps: int = 100
    final_steps: int = 100
    threads: int = 3
    rrf_constant: int = 60
    candidate_limit: int = 100
    top_k: int = 10


def locate_data():
    default = [Path("data/zen_dataset"), Path("data"), Path.home() / "Downloads/zen_dataset"]
    paths = [Path(os.environ["ZEN_DATA"]).expanduser()] if "ZEN_DATA" in os.environ else default
    for path in paths:
        if all((path / name).is_file() for name in ("user_ratings.gz", "item_meta.gz")):
            return path
    raise FileNotFoundError("Распакуйте данные по DATA.md или укажите каталог в ZEN_DATA")


def _rows(path, name):
    csv.field_size_limit(64 * 1024**2)
    with gzip.open(path / name, "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        expected = (["userId", "trainRatings", "testRatings"] if name == "user_ratings.gz"
                    else ["itemId", "title", "content"])
        if header[1:] != expected:
            raise ValueError(f"Неожиданные колонки {header}")
        yield from reader


def _parse(s):
    ratings = json.loads(s.replace("'", '"'))
    if not set(ratings.values()) <= {0, 1}:
        raise ValueError("Ожидались оценки 0/1")
    return ratings


def _key(uid, seed):
    return int.from_bytes(blake2b(f"{seed}:{uid}".encode(), digest_size=8).digest(), "big")


def _partition(ratings, key, cfg):
    ids = np.fromiter(ratings, np.int64)
    labels = np.fromiter(ratings.values(), np.int8)
    order = ids.argsort()
    np.random.default_rng(key).shuffle(order)
    n_h, n_a = int(len(ids) * cfg.history_part), int(len(ids) * cfg.learn_part)
    return [(ids[ix], labels[ix]) for ix in np.split(order, [n_h, n_h + n_a])]


def _to_csr(rows, catalog):
    lengths = np.fromiter((len(row[0]) for row in rows), np.int32)
    items = np.concatenate([row[0] for row in rows])
    labels = np.concatenate([row[1] for row in rows])
    idx = np.searchsorted(catalog, items).clip(max=len(catalog)-1)
    keep = catalog[idx] == items
    users = np.repeat(np.arange(len(rows), dtype=np.int32), lengths)
    return sparse.csr_matrix((2 * labels[keep] - 1, (users[keep], idx[keep])),
                             shape=(len(rows), len(catalog)), dtype=np.int8)


def counts(n_users, n_items, n_ratings, n_likes):
    return {"Пользователи": n_users, "Объекты": n_items, "Оценки": n_ratings,
            "0": n_ratings - n_likes, "1": n_likes}


def matrix_counts(x):
    return counts(np.count_nonzero(np.diff(x.indptr)), np.unique(x.indices).size,
                  x.nnz, (x.data == 1).sum())


@dataclass
class TrainData:
    users: np.ndarray
    meta: pd.DataFrame
    history: sparse.csr_matrix
    learn: sparse.csr_matrix
    valid: sparse.csr_matrix
    sizes: pd.DataFrame
    lengths: np.ndarray
    popularity: np.ndarray
    metadata_size: int
    eligible: int
    all_items: set
    sample_items: set
    valid_positives: np.ndarray

    @property
    def known(self):
        return self.history + self.learn + self.valid


def _select_users(path, cfg):
    candidates, all_items = [], set()
    n_all = n_pos = n_users = 0
    for _, uid, train, _ in _rows(path, "user_ratings.gz"):
        ratings = _parse(train)
        all_items.update(ratings)
        likes = sum(ratings.values())
        n_users += 1
        n_all += len(ratings)
        n_pos += likes
        if len(ratings) >= cfg.min_events and likes >= cfg.min_likes:
            key = _key(uid, cfg.seed)
            candidates.append((key % 5, key, int(uid)))
    if not 0 < cfg.sample_size <= len(candidates):
        raise ValueError(f"Нужно {cfg.sample_size} пользователей, доступно {len(candidates)}")
    selected = sorted(candidates)[:cfg.sample_size]
    keys = {uid: key for _, key, uid in selected}
    if len(keys) != cfg.sample_size:
        raise ValueError("В данных есть повторяющиеся userId")
    return keys, len(candidates), all_items, counts(n_users, len(all_items), n_all, n_pos)


def _catalog(path, h_likes, limit):
    best = []
    n_meta = 0
    for _, raw_id, title, content in _rows(path, "item_meta.gz"):
        n_meta += 1
        item = int(raw_id)
        if item not in h_likes or not title.strip() or not content.strip():
            continue
        record = (h_likes[item], -item, title.strip(), content.strip()[:3500])
        if len(best) < limit:
            heapq.heappush(best, record)
        else:
            heapq.heappushpop(best, record)
    if len(best) < limit:
        raise ValueError(f"Нужно {limit} статей с метаданными, доступно {len(best)}")
    rows = sorted((-neg_id, title, body) for _, neg_id, title, body in best)
    return pd.DataFrame(rows, columns=["itemId", "title", "content"]), n_meta


def load_train(path, cfg):
    keys, eligible, all_items, full_counts = _select_users(path, cfg)
    sample_views, h_likes = Counter(), Counter()
    by_user = {}
    for _, raw_uid, train, _ in _rows(path, "user_ratings.gz"):
        uid = int(raw_uid)
        if uid not in keys:
            continue
        ratings = _parse(train)
        sample_views.update(ratings.keys())
        part = _partition(ratings, keys[uid], cfg)
        by_user[uid] = part
        ids, y = part[0]
        h_likes.update(ids[y == 1].tolist())

    user_ids = list(keys)
    parts = [by_user[u] for u in user_ids]
    del by_user
    lengths = np.array([sum(len(ids) for ids, _ in part) for part in parts])
    sampled_pos = sum(int(y.sum()) for part in parts for _, y in part)
    valid_positives = np.array([row[2][1].sum() for row in parts])
    meta, n_meta = _catalog(path, h_likes, cfg.catalog_size)
    catalog = meta.itemId.to_numpy(dtype=np.int64)
    assert meta.itemId.is_unique and len(catalog) == cfg.catalog_size
    h, a, v = (_to_csr(rows, catalog) for rows in zip(*parts))
    del parts
    known = h + a + v
    assert known.nnz == h.nnz + a.nnz + v.nnz
    sizes = {"Весь train": full_counts,
             "После отбора пользователей": counts(len(user_ids), len(sample_views), int(lengths.sum()), sampled_pos),
             "После ограничения каталога": matrix_counts(known),
             "H · история": matrix_counts(h), "A · обучение": matrix_counts(a),
             "V · валидация": matrix_counts(v)}
    return TrainData(np.asarray(user_ids), meta, h, a, v, pd.DataFrame(sizes).T,
                     np.asarray(lengths), np.asarray(list(sample_views.values())),
                     n_meta, eligible, all_items, set(sample_views),
                     valid_positives)


def load_test(path, data):
    chosen = set(data.users.tolist())
    test = {}
    all_items, sample_items = set(), set()
    n_all = n_pos = n_sample = n_sample_pos = 0
    for i, (_, user, _, raw_test) in enumerate(_rows(path, "user_ratings.gz"), 1):
        ratings = _parse(raw_test)
        all_items.update(ratings)
        n_all += len(ratings)
        n_pos += sum(ratings.values())
        if int(user) in chosen:
            sample_items.update(ratings)
            test[int(user)] = {int(j): r for j, r in ratings.items()}
            n_sample += len(ratings)
            n_sample_pos += sum(ratings.values())
    assert chosen == set(test)
    sizes = {"Весь test": counts(i, len(all_items), n_all, n_pos),
             "Test выбранных пользователей": counts(len(test), len(sample_items), n_sample, n_sample_pos)}
    for label, train, test_name, items in [
        ("Весь архив", "Весь train", "Весь test", data.all_items | all_items),
        ("После отбора пользователей", "После отбора пользователей",
         "Test выбранных пользователей", data.sample_items | sample_items),
    ]:
        row, t = data.sizes.loc[train], sizes[test_name]
        sizes[label] = counts(row["Пользователи"], len(items), row["Оценки"] + t["Оценки"],
                              row["1"] + t["1"])
    catalog = set(data.meta.itemId)
    users_in, items_in, n_in, likes_in = 0, set(), 0, 0
    for ratings in test.values():
        in_catalog = {j for j in ratings if j in catalog}
        users_in += bool(in_catalog)
        items_in.update(in_catalog)
        n_in += len(in_catalog)
        likes_in += sum(ratings[j] for j in in_catalog)
    sizes["Test в доступном каталоге"] = counts(users_in, len(items_in), n_in, likes_in)
    return [test[int(u)] for u in data.users], pd.DataFrame(sizes).T
