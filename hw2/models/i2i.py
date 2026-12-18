import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

BATCH = 192


def _word_vectors(text):
    return TfidfVectorizer(token_pattern=r"(?u)\b[а-яёa-z]{4,}\b", min_df=3,
                           max_df=.15, sublinear_tf=True, max_features=50000,
                           dtype=np.float32).fit_transform(text)


def _top(matrix, k):
    return np.argsort(-matrix, axis=1, kind="stable")[:, :k]


def _row_cosine(x, i, j):
    out = np.empty(i.size, dtype=np.float32)
    for left in range(0, i.size, 8192):
        s = slice(left, left + 8192)
        out[s] = x[i[s]].multiply(x[j[s]]).sum(axis=1).A1
    return out


def build_pairs(data, cfg):
    x = (data.history > 0).astype(np.float32)
    exposed = abs(data.history).astype(np.float32)
    degree = x.sum(axis=0).A1
    views = exposed.sum(axis=0).A1
    base_rate = degree.sum() / views.sum()
    ctr = (degree + 30 * base_rate) / (views + 30)
    transition = normalize(x, norm="l1", axis=1)
    penalty = degree ** (-cfg.beta)
    title = data.meta.title
    lead = _word_vectors(title + " " + title + " " + data.meta.content.str[:450])
    chunks = []
    for left in range(0, x.shape[1], BATCH):
        stop = min(left + BATCH, x.shape[1])
        anchors = np.arange(left, stop)
        rows = np.arange(len(anchors))
        from_items = x[:, left:stop].T.tocsr()
        walk = (from_items @ transition).toarray() * penalty / degree[anchors, None]
        lexical = (lead[left:stop] @ lead.T).toarray()
        walk[rows, anchors] = lexical[rows, anchors] = -1
        graph_top, text_top = _top(walk, cfg.graph_k), _top(lexical, cfg.text_k)
        mask = np.zeros(walk.shape, np.uint8)
        mask[rows[:, None], graph_top] = 1
        mask[rows[:, None], text_top] += 2
        mask[lexical <= 0] &= 1
        mask[walk <= 0] &= 2
        r, j = np.nonzero(mask)
        i = anchors[r]
        co = (from_items @ x).toarray()[r, j]
        shown = (from_items @ exposed).toarray()[r, j]
        chunks.append(pd.DataFrame({
            "anchor": i.astype(np.int32), "item": j.astype(np.int32), "source": mask[r, j],
            "rp3": walk[r, j], "lead_cos": lexical[r, j],
            "co": co, "graph_cos": co / np.sqrt(degree[i] * degree[j]),
            "conditional": (co + 15 * ctr[j]) / (shown + 15), "shown": shown,
            "likes_i": degree[i], "likes_j": degree[j], "views_j": views[j],
            "ctr_i": ctr[i], "ctr_j": ctr[j],
        }))
    pairs = pd.concat(chunks, ignore_index=True)
    assert not (pairs.anchor == pairs.item).any()
    assert not pairs.duplicated(["anchor", "item"]).any()
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3,
                            sublinear_tf=True, dtype=np.float32).fit_transform(title)
    pairs["title_cos"] = _row_cosine(chars, pairs.anchor.values, pairs.item.values)
    return pairs


def label_pairs(pairs, meta, cfg):
    words = _word_vectors(meta.content)
    encoder = TruncatedSVD(n_components=cfg.lsa_dim, n_iter=6, random_state=cfg.seed)
    latent = normalize(encoder.fit_transform(words))
    i, j = pairs.anchor.values, pairs.item.values
    lex = _row_cosine(words, i, j)
    sem = np.empty_like(lex)
    for start in range(0, len(pairs), 8192):
        s = slice(start, start + 8192)
        sem[s] = np.einsum("ij,ij->i", latent[i[s]], latent[j[s]])
    linked = (lex >= .10) | ((lex >= .035) & (sem >= .60))
    return pd.DataFrame({"body_cos": lex, "lsa_cos": sem, "linked": linked}, index=pairs.index)
