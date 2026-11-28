"""STEP 7 - Descriptive visualisations (first seed): degree distribution, network sample, top hashtags,
top mentioned users, hashtag-edge weight distribution, GNN training curves, embedding t-SNE."""
import json

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from common import base_parser, load_config, rpath, seed_dir, seeds_from


def main():
    ap = base_parser("Visualise")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = seeds_from(cfg, args)[0]
    out, viz = seed_dir(cfg, seed), rpath(cfg, "viz_dir")
    viz.mkdir(parents=True, exist_ok=True)
    d = np.load(out / "split.npz"); n = len(d["node_ids"]); tp = d["train_pos"]
    users = pd.read_parquet(rpath(cfg, "interim_dir") / "users.parquet").set_index("author_id").reindex(d["node_ids"])

    # 1. degree distributions (train mention graph)
    indeg, outdeg = np.bincount(tp[:, 1], minlength=n), np.bincount(tp[:, 0], minlength=n)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, deg, t in zip(ax, (indeg, outdeg), ("in-degree", "out-degree")):
        v, c = np.unique(deg[deg > 0], return_counts=True)
        a.loglog(v, c, "o", ms=3); a.set_xlabel(t); a.set_ylabel("#users"); a.set_title(f"Mention graph {t}"); a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(viz / "degree_distribution.png", dpi=150); plt.close()

    # 2. network sample: induced subgraph of top-degree nodes
    top = np.argsort(-(indeg + outdeg))[:150]
    G = nx.DiGraph(); G.add_nodes_from(top.tolist())
    mask = np.isin(tp[:, 0], top) & np.isin(tp[:, 1], top)
    G.add_edges_from(map(tuple, tp[mask].tolist()))
    pos = nx.spring_layout(G, seed=seed, k=0.4)
    plt.figure(figsize=(9, 9))
    nx.draw_networkx(G, pos, node_size=[20 + 4 * (indeg[i] + outdeg[i]) for i in G], width=0.3, arrows=False,
                     with_labels=False, node_color=[indeg[i] for i in G], cmap="viridis", alpha=.85)
    plt.title("Mention graph: 150 highest-degree users (train edges)"); plt.axis("off"); plt.tight_layout()
    plt.savefig(viz / "network_sample.png", dpi=150); plt.close()

    # 3. top mentioned users + top hashtags
    names = users["screen_name"].fillna("?").to_numpy()
    o = np.argsort(-indeg)[:20]
    plt.figure(figsize=(7, 5)); plt.barh(names[o][::-1], indeg[o][::-1]); plt.title("Top mentioned users (in-degree, train)")
    plt.tight_layout(); plt.savefig(viz / "top_mentioned_users.png", dpi=150); plt.close()
    tw = pd.read_parquet(rpath(cfg, "interim_dir") / "tweets", columns=["hashtags"])
    vc = tw["hashtags"].explode().dropna().value_counts().head(20)
    plt.figure(figsize=(7, 5)); plt.barh(vc.index[::-1], vc.values[::-1]); plt.title("Top 20 hashtags")
    plt.tight_layout(); plt.savefig(viz / "top_hashtags.png", dpi=150); plt.close()

    # 4. hashtag-network edge weights
    hg = np.load(out / "hashtag_graph.npz")
    v, c = np.unique(hg["weight"], return_counts=True)
    plt.figure(figsize=(6, 4)); plt.loglog(v, c, "o-"); plt.xlabel("#unique shared hashtags (edge weight)"); plt.ylabel("#user pairs")
    plt.title("Hashtag network: edge-weight distribution"); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(viz / "hashtag_edge_weights.png", dpi=150); plt.close()

    # 5. training curves + embeddings
    for kind in cfg["gnn"]["models"]:
        hp = out / f"history_{kind}.json"
        if hp.exists():
            h = pd.DataFrame(json.load(open(hp)))
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
            ax[0].plot(h.epoch, h.train_loss); ax[0].set_title(f"{kind.upper()} train loss"); ax[0].set_xlabel("epoch")
            ax[1].plot(h.epoch, h.val_auc); ax[1].set_title(f"{kind.upper()} validation AUC"); ax[1].set_xlabel("epoch")
            plt.tight_layout(); plt.savefig(viz / f"training_curves_{kind}.png", dpi=150); plt.close()
        ep = out / f"embeddings_{kind}.npy"
        if ep.exists():
            Z = np.load(ep).astype(np.float32)
            rng = np.random.default_rng(seed)
            idx = rng.choice(n, min(3000, n), replace=False)
            T = TSNE(2, random_state=seed, init="pca", perplexity=30).fit_transform(Z[idx])
            plt.figure(figsize=(6, 6)); plt.scatter(T[:, 0], T[:, 1], s=4, c=np.log1p(indeg + outdeg)[idx], cmap="viridis")
            plt.colorbar(label="log(1+degree)"); plt.title(f"t-SNE of {kind.upper()} embeddings"); plt.axis("off")
            plt.tight_layout(); plt.savefig(viz / f"tsne_{kind}.png", dpi=150); plt.close()
    print("saved visualisations to", viz)


if __name__ == "__main__":
    main()
