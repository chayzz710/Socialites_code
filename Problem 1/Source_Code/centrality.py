"""
Step 2 - Compute centrality scores on the mention graph.

Measures:
  * In-degree centrality  - share of users who mention a user (popularity)
  * Betweenness centrality - approximated with k=500 sampled sources, seed=42
  * PageRank               - weighted by mention count, damping d=0.85

Input : <out>/mention_graph.pkl
Output: <out>/centrality_scores.csv (columns: user, in_degree, betweenness, pagerank)

Usage: python Source_Code/centrality.py [--out outputs/en] [--k 100]
       (defaults: --out outputs/te, --k 500)
"""
import argparse
import pickle
import time
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=ROOT / "outputs" / "te", help="folder holding mention_graph.pkl")
ap.add_argument("--k", type=int, default=500, help="sampled sources for betweenness")
args = ap.parse_args()
OUT_DIR = Path(args.out)

BETWEENNESS_K = args.k # number of sampled source nodes (default 500)
SEED = 42              # random seed for reproducible sampling
DAMPING = 0.85         # PageRank damping factor

with open(OUT_DIR / "mention_graph.pkl", "rb") as f:
    G = pickle.load(f)
print("Loaded graph:", G.number_of_nodes(), "nodes")

t0 = time.time()
print("Computing in-degree...")
in_deg = nx.in_degree_centrality(G)

print(f"  done in {time.time()-t0:.0f}s"); t0 = time.time()
print(f"Computing betweenness (sampled, k={BETWEENNESS_K})...")
btw = nx.betweenness_centrality(G, k=min(BETWEENNESS_K, G.number_of_nodes()), seed=SEED)

print(f"  done in {time.time()-t0:.0f}s"); t0 = time.time()
print("Computing PageRank...")
pr = nx.pagerank(G, alpha=DAMPING, weight="weight")
print(f"  done in {time.time()-t0:.0f}s")

res = pd.DataFrame({"in_degree": in_deg, "betweenness": btw, "pagerank": pr})
res.index.name = "user"
res.to_csv(OUT_DIR / "centrality_scores.csv")
print("Saved", OUT_DIR / "centrality_scores.csv")

for col in res.columns:
    print(f"\nTop 10 by {col}:")
    print(res[col].sort_values(ascending=False).head(10).to_string())
