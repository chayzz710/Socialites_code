"""Shared helpers: config, seeding, paths, negative sampling, metrics."""
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    path = Path(path) if path else Path(__file__).with_name("config.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def rpath(cfg, key):
    """Resolve a config path relative to project root."""
    p = ROOT / cfg["paths"][key]
    return p


def seed_dir(cfg, seed):
    d = rpath(cfg, "output_dir") / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed):
    """Seed python, numpy and torch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def base_parser(desc):
    import argparse
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--seed", type=int, default=None, help="override: run a single seed")
    return ap


def seeds_from(cfg, args):
    return [args.seed] if args.seed is not None else cfg["seeds"]


def edge_codes(edges, n):
    """Encode (u,v) pairs as one int64 so set operations are fast."""
    edges = np.asarray(edges, dtype=np.int64)
    return edges[:, 0] * np.int64(n) + edges[:, 1]


def sample_negatives(n_samples, n_nodes, exclude_codes, rng, forbid_self=True):
    """Uniformly sample unique directed node pairs (u,v) that are NOT in `exclude_codes`
    (int64 array of u*N+v). Returns an (n, 2) array (n may be < n_samples on tiny graphs)."""
    exclude_codes = np.unique(exclude_codes)
    codes = np.empty(0, dtype=np.int64)
    for _ in range(100):
        if len(codes) >= n_samples:
            break
        m = int((n_samples - len(codes)) * 1.3) + 16
        u = rng.integers(0, n_nodes, m)
        v = rng.integers(0, n_nodes, m)
        c = u.astype(np.int64) * n_nodes + v
        ok = ~np.isin(c, exclude_codes) & ~np.isin(c, codes)
        if forbid_self:
            ok &= u != v
        c = np.unique(c[ok])
        codes = np.concatenate([codes, c[rng.permutation(len(c))]])
    codes = codes[:n_samples]
    return np.stack([codes // n_nodes, codes % n_nodes], axis=1)


def evaluate_scores(y, s, cfg=None, seed=0):
    """AUC, AP, Precision@k, Precision@R and Hits@k (OGB-style: positives scored above
    the k-th best negative). Ties are broken randomly (seeded)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    ks_p = (cfg or {}).get("eval", {}).get("precision_at_k", [100, 1000])
    ks_h = (cfg or {}).get("eval", {}).get("hits_at_k", [50, 100])
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(s)), -s))
    n_pos = int(y.sum())
    res = {"auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s))}
    for k in ks_p + [n_pos]:
        kk = min(k, len(y))
        name = "precision@R" if k == n_pos and k not in ks_p else f"precision@{k}"
        res[name] = float(y[order[:kk]].sum() / kk)
    neg_sorted = np.sort(s[y == 0])[::-1]
    pos = s[y == 1]
    for k in ks_h:
        if len(neg_sorted) >= k:
            res[f"hits@{k}"] = float((pos > neg_sorted[k - 1]).mean())
        else:
            res[f"hits@{k}"] = float("nan")
    return res


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
