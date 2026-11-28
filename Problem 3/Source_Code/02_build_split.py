"""STEP 2 - Build the directed mention graph and create the leakage-free split.

Graph policy ("core" graph): nodes = authors present in the dataset; edge u -> v exists if author u
mentioned (or retweeted) the screen_name of author v at least once. Self loops removed, duplicates collapsed.

Split (per seed):
  * 5% of directed edges  -> TEST positives (the "missing links")
  * remaining 95%         -> TRAIN graph;  5% of it is carved off as VALIDATION positives (GNN early stopping)
  * negatives             -> uniformly sampled non-edges (test: not in the FULL edge set; val: not in TRAIN)
  * strict_feature_isolation: tweets that contain a held-out mention are listed in excluded_tids.parquet
    and are ignored when step 3 builds the hashtag network / features, so test links cannot leak via text.
"""
import numpy as np
import pandas as pd

from common import (base_parser, edge_codes, load_config, rpath, sample_negatives, save_json,
                    seed_dir, seeds_from, set_seed)


def build_edges(cfg):
    interim = rpath(cfg, "interim_dir")
    tweets = pd.read_parquet(interim / "tweets", columns=["tid", "author_id", "mentions"])
    tweets = tweets.drop_duplicates("tid")
    users = pd.read_parquet(interim / "users.parquet")
    users["sl"] = users["screen_name"].str.lower()
    name2id = users.drop_duplicates("sl", keep="last").set_index("sl")["author_id"]

    m = tweets[["tid", "author_id", "mentions"]].explode("mentions").dropna(subset=["mentions"])
    m["dst"] = m["mentions"].map(name2id)
    m = m.dropna(subset=["dst"])
    m = m[m["author_id"] != m["dst"]].rename(columns={"author_id": "src"})[["tid", "src", "dst"]]
    print(f"mention rows between known authors: {len(m):,}")

    mc = cfg["graph"]["max_nodes"]
    if mc:
        deg = pd.concat([m["src"], m["dst"]]).value_counts()
        keep = set(deg.index[:mc])
        m = m[m["src"].isin(keep) & m["dst"].isin(keep)]
        print(f"max_nodes={mc}: kept {len(m):,} mention rows")
    node_ids = np.unique(np.concatenate([m["src"].to_numpy(), m["dst"].to_numpy()]).astype(str))
    idx = pd.Index(node_ids)
    m = m.assign(u=idx.get_indexer(m["src"]), v=idx.get_indexer(m["dst"]))
    return m, node_ids


def main():
    ap = base_parser("Build mention graph + split")
    args = ap.parse_args()
    cfg = load_config(args.config)
    m, node_ids = build_edges(cfg)
    n = len(node_ids)
    edges = m[["u", "v"]].drop_duplicates().to_numpy(np.int64)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    e = len(edges)
    print(f"Mention graph: {n:,} nodes, {e:,} unique directed edges, density={e / (n * (n - 1)):.2e}")
    sc = cfg["split"]

    for seed in seeds_from(cfg, args):
        set_seed(seed)
        rng = np.random.default_rng(seed)
        out = seed_dir(cfg, seed)
        perm = rng.permutation(e)
        n_test = int(round(sc["test_frac"] * e))
        test_pos, train_pos = edges[perm[:n_test]], edges[perm[n_test:]]
        n_val = int(round(sc["val_frac"] * len(train_pos)))
        vperm = rng.permutation(len(train_pos))
        val_pos = train_pos[vperm[:n_val]]

        all_codes, train_codes = edge_codes(edges, n), edge_codes(train_pos, n)
        test_neg = sample_negatives(n_test * sc["neg_ratio"], n, all_codes, rng)
        val_neg = sample_negatives(n_val * sc["neg_ratio"], n, train_codes, rng)
        test_edges = np.vstack([test_pos, test_neg])
        test_labels = np.r_[np.ones(len(test_pos), int), np.zeros(len(test_neg), int)]

        # ---- feature isolation: tweets carrying a held-out mention are hidden from step 3
        excl = np.empty(0, dtype=str)
        if sc["strict_feature_isolation"]:
            hit = np.isin(edge_codes(m[["u", "v"]].to_numpy(), n), edge_codes(test_pos, n))
            excl = m.loc[hit, "tid"].astype(str).unique()
        pd.DataFrame({"tid": excl}).to_parquet(out / "excluded_tids.parquet", index=False)

        np.savez_compressed(out / "split.npz", node_ids=node_ids, edges=edges, train_pos=train_pos,
                            val_pos=val_pos, val_neg=val_neg, test_pos=test_pos, test_neg=test_neg,
                            test_edges=test_edges, test_labels=test_labels)
        save_json({"seed": seed, "n_nodes": n, "n_edges": e, "n_train": len(train_pos), "n_val": len(val_pos),
                   "n_test_pos": len(test_pos), "n_test_neg": len(test_neg), "n_val_neg": len(val_neg),
                   "n_excluded_tweets": int(len(excl)), "config_split": sc}, out / "split_summary.json")
        print(f"[seed {seed}] train={len(train_pos):,} (val {len(val_pos):,}) test_pos={len(test_pos):,} "
              f"test_neg={len(test_neg):,} excluded_tweets={len(excl):,}")


if __name__ == "__main__":
    main()
