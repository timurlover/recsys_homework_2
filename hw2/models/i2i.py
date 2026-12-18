import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits


def _tfidf(text):
    return TfidfVectorizer(token_pattern=r"(?u)\b[а-яёa-z]{4,}\b", min_df=3,
                           max_df=.15, sublinear_tf=True, max_features=50000,
                           dtype=np.float32).fit_transform(text)


def _project(words, cfg):
    model = TruncatedSVD(n_components=cfg.svd_dim, n_iter=6, random_state=cfg.seed)
    return normalize(model.fit_transform(words))


def _als(likes, cfg):
    with threadpool_limits(limits=1, user_api="blas"):
        model = AlternatingLeastSquares(
            factors=cfg.factors, regularization=cfg.regularization, alpha=cfg.alpha,
            iterations=cfg.als_iterations, random_state=cfg.seed,
            use_gpu=False, num_threads=cfg.threads,
        )
        model.fit(likes, show_progress=False)
    assert len(model.item_factors) == likes.shape[1]
    return normalize(model.item_factors)


def _neighbors(vectors, anchors, k):
    scores = vectors[anchors] @ vectors.T
    rows = np.arange(len(anchors))[:, None]
    scores[rows[:, 0], anchors] = -np.inf
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    selected = np.zeros(scores.shape, dtype=bool)
    selected[rows, top] = scores[rows, top] > 0
    return scores, selected


def _row_cosine(x, i, j):
    out = np.empty(i.size, dtype=np.float32)
    for left in range(0, i.size, 8192):
        s = slice(left, left + 8192)
        out[s] = x[i[s]].multiply(x[j[s]]).sum(axis=1).A1
    return out


def build_pairs(data, cfg):
    likes = (data.history > 0).astype(np.float32)
    degree = likes.sum(axis=0).A1
    views = data.history.getnnz(axis=0).astype(np.float32)
    prior = degree.sum() / views.sum()
    ctr = (degree + 20 * prior) / (views + 20)
    factors = _als(likes, cfg)
    words = _tfidf(data.meta.title + " " + data.meta.content.str[:450])
    text = _project(words, cfg)
    chunks = []
    for left in range(0, len(degree), 192):
        anchors = np.arange(left, min(left + 192, len(degree)))
        als_cos, from_als = _neighbors(factors, anchors, cfg.als_k)
        svd_cos, from_text = _neighbors(text, anchors, cfg.text_k)
        r, j = np.nonzero(from_als | from_text)
        i = anchors[r]
        co = (likes[:, anchors].T @ likes).toarray()[r, j]
        audience = co / np.sqrt(degree[i] * degree[j])
        audience *= np.where(co >= 2, co / (co + 10), 0)
        chunks.append(pd.DataFrame({
            "anchor": i.astype(np.int32), "item": j.astype(np.int32),
            "source": from_als[r, j].astype(np.uint8) + 2 * from_text[r, j].astype(np.uint8),
            "als_cos": als_cos[r, j], "svd_cos": svd_cos[r, j],
            "audience": audience, "log_shared": np.log1p(co),
            "likes_i": degree[i], "likes_j": degree[j], "views_j": views[j],
            "ctr_i": ctr[i], "ctr_j": ctr[j],
        }))
    pairs = pd.concat(chunks, ignore_index=True)
    i, j = pairs.anchor.values, pairs.item.values
    assert not (i == j).any()
    assert not pairs.duplicated(["anchor", "item"]).any()
    pairs["tfidf_cos"] = _row_cosine(words, i, j)
    pairs["min_likes"] = np.minimum(degree[i], degree[j])
    pairs["max_likes"] = np.maximum(degree[i], degree[j])
    return pairs


def label_pairs(pairs, meta, cfg):
    words = _tfidf(meta.content)
    latent = _project(words, cfg)
    i, j = pairs.anchor.values, pairs.item.values
    lex = _row_cosine(words, i, j)
    sem = np.empty_like(lex)
    for start in range(0, len(pairs), 8192):
        s = slice(start, start + 8192)
        sem[s] = np.einsum("ij,ij->i", latent[i[s]], latent[j[s]])
    linked = (lex >= .10) | ((lex >= .035) & (sem >= .60))
    return pd.DataFrame({"body_cos": lex, "body_svd_cos": sem, "linked": linked}, index=pairs.index)
