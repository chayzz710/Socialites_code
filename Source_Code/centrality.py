"""
Step 2 - Compute centrality scores on the mention graph.

Measures:
  * In-degree centrality  - share of users who mention a user (popularity)
  * Betweenness centrality - approximated with k=500 sampled sources, seed=42
  * PageRank               - weighted by mention count, damping d=0.85

Input : outputs/mention_graph.pkl
Output: outputs/centrality_scores.csv (columns: user, in_degree, betweenness, pagerank)
"""
import pickle
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

BETWEENNESS_K = 500    # number of sampled source nodes
SEED = 42              # random seed for reproducible sampling
DAMPING = 0.85         # PageRank damping factor

with open(OUT_DIR / "mention_graph.pkl", "rb") as f:
    G = pickle.load(f)
print("Loaded graph:", G.number_of_nodes(), "nodes")

print("Computing in-degree...")
in_deg = nx.in_degree_centrality(G)

print("Computing betweenness (sampled)...")
btw = nx.betweenness_centrality(G, k=min(BETWEENNESS_K, G.number_of_nodes()), seed=SEED)

print("Computing PageRank...")
pr = nx.pagerank(G, alpha=DAMPING, weight="weight")

res = pd.DataFrame({"in_degree": in_deg, "betweenness": btw, "pagerank": pr})
res.index.name = "user"
res.to_csv(OUT_DIR / "centrality_scores.csv")
print("Saved", OUT_DIR / "centrality_scores.csv")

for col in res.columns:
    print(f"\nTop 10 by {col}:")
    print(res[col].sort_values(ascending=False).head(10).to_string())
