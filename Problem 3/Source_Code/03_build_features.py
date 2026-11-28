"""STEP 3 - Hashtag user-user network + node attributes (per seed).

Hashtag network: users u,w are linked if they share >=1 hashtag; weight = #UNIQUE shared hashtags.
  Computed with a sparse product B @ B.T on the binary user x hashtag matrix.
  Hashtags used by > features.hashtag_max_users users are skipped (a hashtag with 100k users would create
  ~5e9 pairs). Optional top-k neighbour pruning keeps the graph small.
Node attributes: SVD of TF-IDF(user x hashtag), language one-hot, location one-hot, log(#tweets),
  log(#hashtags), log in/out degree computed from the TRAIN mention graph only.
Leakage control: tweets listed in excluded_tids.parquet (they contain a held-out mention) are ignored here.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD

from common import base_parser, load_config, rpath, save_json, seed_dir, seeds_from, set_seed


def user_hashtag_matrix(cfg, out, node_ids):
    interim = rpath(cfg, "interim_dir")
    tw = pd.read_parquet(interim / "tweets", columns=["tid", "author_id", "hashtags"]).drop_duplicates("tid")
    excl = pd.read_parquet(out / "excluded_tids.parquet")["tid"]
    if len(excl):
        tw = tw[~tw["tid"].isin(set(excl))]
    tw = tw[tw["hashtags"].map(len) > 0].explode("hashtags")
    tw["u"] = pd.Index(node_ids).get_indexer(tw["author_id"])
    tw = tw[tw["u"] >= 0]
    cnt = tw.groupby(["u", "hashtags"]).size().reset_index(name="c")
    tag_codes, tag_names = pd.factorize(cnt["hashtags"])
    M = sp.csr_matrix((cnt["c"].to_numpy(float), (cnt["u"].to_numpy(), tag_codes)),
                      shape=(len(node_ids), len(tag_names)))
    return M, np.asarray(tag_names)


def hashtag_network(M, fc):
    B = (M > 0).astype(np.float32).tocsc()
    df = np.asarray(B.sum(0)).ravel()
    keep = np.where((df >= 2) & (df <= fc["hashtag_max_users"]))[0]
    Bk = B[:, keep].tocsr()
    W = sp.triu(Bk @ Bk.T, k=1).tocoo()
    src, dst, w = W.row, W.col, W.data
    sel = w >= fc["hashtag_min_shared"]
    src, dst, w = src[sel], dst[sel], w[sel]
    k = fc["hashtag_max_neighbors"]
    if k:  # keep an edge if it is within the top-k strongest of EITHER endpoint
        d = pd.DataFrame({"a": np.r_[src, dst], "b": np.r_[dst, src], "w": np.r_[w, w], "i": np.r_[np.arange(len(w)), np.arange(len(w))]})
        d = d.sort_values(["a", "w"], ascending=[True, False])
        d = d[d.groupby("a").cumcount() < k]
        ids = np.unique(d["i"].to_numpy())
        src, dst, w = src[ids], dst[ids], w[ids]
    return src.astype(np.int64), dst.astype(np.int64), w.astype(np.float32), len(keep)


def node_attributes(cfg, M, node_ids, train_pos, fc):
    n = len(node_ids)
    users = pd.read_parquet(rpath(cfg, "interim_dir") / "users.parquet").set_index("author_id").reindex(node_ids)
    # TF-IDF + SVD (unsupervised, on allowed tweets only)
    df = np.asarray((M > 0).sum(0)).ravel()
    keep = np.where(df >= fc["tfidf_min_df"])[0]
    names = []
    if len(keep) > 1:
        X = M[:, keep].copy()
        X.data = np.log1p(X.data)
        idf = np.log((1 + n) / (1 + df[keep])) + 1
        X = X.multiply(idf).tocsr()
        norm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
        norm[norm == 0] = 1
        X = sp.diags(1 / norm) @ X
        d = min(fc["svd_dim"], X.shape[1] - 1)
        Z = TruncatedSVD(n_components=d, random_state=0).fit_transform(X)
        names += [f"svd_{i}" for i in range(Z.shape[1])]
    else:
        Z = np.zeros((n, 0))
    parts = [Z]
    lang = users["lang"].fillna("unk").astype(str)
    top = lang.value_counts().index[: fc["top_langs"]]
    parts.append(np.stack([(lang == l).to_numpy(float) for l in top], 1)); names += [f"lang_{l}" for l in top]
    loc = users["location"].fillna("").astype(str).str.lower().str.split(",").str[0].str.strip()
    top = [l for l in loc.value_counts().index if l][: fc["top_locations"]]
    if top:
        parts.append(np.stack([(loc == l).to_numpy(float) for l in top], 1)); names += [f"loc_{l}" for l in top]
    outd = np.bincount(train_pos[:, 0], minlength=n)
    ind = np.bincount(train_pos[:, 1], minlength=n)
    nh = np.asarray(M.sum(1)).ravel()
    extra = np.stack([np.log1p(users["n_tweets"].fillna(0).to_numpy(float)), np.log1p(nh), (nh > 0).astype(float),
                      np.log1p(outd), np.log1p(ind)], 1)
    names += ["log_n_tweets", "log_n_hashtags", "has_hashtag", "log_train_outdeg", "log_train_indeg"]
    F = np.hstack(parts + [extra])
    F = (F - F.mean(0)) / (F.std(0) + 1e-8)
    return F.astype(np.float32), names


def main():
    ap = base_parser("Hashtag network + node features")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fc = cfg["features"]
    for seed in seeds_from(cfg, args):
        set_seed(seed)
        out = seed_dir(cfg, seed)
        sp_ = np.load(out / "split.npz", allow_pickle=False)
        node_ids, train_pos = sp_["node_ids"], sp_["train_pos"]
        M, tags = user_hashtag_matrix(cfg, out, node_ids)
        src, dst, w, n_tags_used = hashtag_network(M, fc)
        F, names = node_attributes(cfg, M, node_ids, train_pos, fc)
        np.savez_compressed(out / "hashtag_graph.npz", src=src, dst=dst, weight=w)
        np.save(out / "features.npy", F)
        save_json({"n_users_with_hashtags": int((np.asarray(M.sum(1)).ravel() > 0).sum()), "n_hashtags": int(len(tags)),
                   "n_hashtags_used_for_edges": int(n_tags_used), "n_hashtag_edges": int(len(w)),
                   "feature_dim": int(F.shape[1]), "feature_names": names}, out / "feature_summary.json")
        print(f"[seed {seed}] hashtag graph: {len(w):,} undirected edges over {len(node_ids):,} users; features {F.shape}")


if __name__ == "__main__":
    main()
