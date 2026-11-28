"""STEP 4 - Classical link-prediction heuristics: Common Neighbours, Adamic-Adar, Katz.

All scores use ONLY the training graph (train_pos, i.e. the 95% of edges), projected to an undirected,
unweighted adjacency matrix A.  Test pairs (test_pos + test_neg) are scored afterwards.

  CN(u,v)   = |N(u) ∩ N(v)|                              = (A^2)[u,v]
  AA(u,v)   = Σ_{z∈N(u)∩N(v)} 1 / log(deg z)
  Katz(u,v) = Σ_{k=1..L} β^k (A^k)[u,v]                  (truncated; β capped at 0.9/λmax so it converges)

Walks of length k are counted with a meet-in-the-middle product of sparse rows, so only the rows
of the scored pairs are materialised (no N x N matrix inverse).
Note: the undirected projection scores (u,v) and (v,u) identically; direction is ignored.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from common import base_parser, load_config, save_json, seed_dir, seeds_from, set_seed


def adjacency(train_pos, n):
    A = sp.csr_matrix((np.ones(len(train_pos), np.float32), (train_pos[:, 0], train_pos[:, 1])), shape=(n, n))
    A = A.maximum(A.T)
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A.tocsr()


def rowsum(X, Y):
    return np.asarray(X.multiply(Y).sum(1)).ravel()


def score_pairs(A, pairs, L, beta, bs):
    deg = np.asarray(A.sum(1)).ravel()
    w = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
    cn, aa, katz = (np.zeros(len(pairs)) for _ in range(3))
    for s in range(0, len(pairs), bs):
        u, v = pairs[s:s + bs, 0], pairs[s:s + bs, 1]
        Ru, Rv = A[u], A[v]
        common = Ru.multiply(Rv)                       # rows: indicator of common neighbours
        cn[s:s + bs] = np.asarray(common.sum(1)).ravel()
        aa[s:s + bs] = common @ w
        k = np.zeros(len(u))
        k += beta * np.asarray(A[u, v]).ravel()                     # k = 1
        if L >= 2: k += beta ** 2 * cn[s:s + bs]                    # k = 2
        if L >= 3:
            R2u = Ru @ A
            k += beta ** 3 * rowsum(R2u, Rv)                        # k = 3
        if L >= 4:
            k += beta ** 4 * rowsum(R2u, Rv @ A)                    # k = 4
        katz[s:s + bs] = k
    return {"common_neighbours": cn, "adamic_adar": aa, "katz": katz}


def main():
    ap = base_parser("Heuristic link prediction")
    args = ap.parse_args()
    cfg = load_config(args.config)
    hc = cfg["heuristics"]
    for seed in seeds_from(cfg, args):
        set_seed(seed)
        out = seed_dir(cfg, seed)
        d = np.load(out / "split.npz")
        n = len(d["node_ids"])
        A = adjacency(d["train_pos"], n)          # <- test edges are NOT in this matrix
        try:
            lam = float(eigsh(A.astype(np.float64), k=1, which="LA", return_eigenvectors=False)[0])
        except Exception:
            lam = float(np.asarray(abs(A).sum(1)).max())
        beta = min(hc["katz_beta"], 0.9 / lam)
        scores = score_pairs(A, d["test_edges"], hc["katz_max_len"], beta, hc["batch_size"])
        for name, s in scores.items():
            np.save(out / f"scores_{name}.npy", s)
        save_json({"lambda_max": lam, "beta_used": beta, "katz_max_len": hc["katz_max_len"]}, out / "heuristics_info.json")
        print(f"[seed {seed}] heuristics done (lambda_max={lam:.1f}, beta={beta:.5f})")


if __name__ == "__main__":
    main()
