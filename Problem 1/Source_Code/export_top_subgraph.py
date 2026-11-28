"""
Step 3b (large graphs) - Export only the top-influencer subgraph for Neo4j.

Importing millions of edges into Neo4j is slow, so this keeps the top N
PageRank users and each one's M highest-weight mentioners - the same view
used for the Bloom visualization.

Input : <out>/mention_graph.pkl, <out>/centrality_scores.csv
Output: <out>/neo4j/centrality_scores.csv, <out>/neo4j/edges.csv
        (same file names, so neo4j_import.cypher works unchanged)

Usage: python Source_Code/export_top_subgraph.py --out outputs/en [--top 10] [--per 30]
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=ROOT / "outputs" / "te", help="folder holding the graph and scores")
ap.add_argument("--top", type=int, default=10, help="number of top PageRank users")
ap.add_argument("--per", type=int, default=30, help="strongest mentioners kept per top user")
args = ap.parse_args()
OUT_DIR = Path(args.out)
NEO_DIR = OUT_DIR / "neo4j"
NEO_DIR.mkdir(exist_ok=True)

with open(OUT_DIR / "mention_graph.pkl", "rb") as f:
    G = pickle.load(f)
scores = pd.read_csv(OUT_DIR / "centrality_scores.csv", index_col="user")

top_users = scores["pagerank"].nlargest(args.top).index

rows = []
for u in top_users:
    # incoming edges = users who mention u; keep the highest-weight ones
    incoming = sorted(G.in_edges(u, data="weight"), key=lambda e: e[2], reverse=True)
    rows += [{"source": a, "target": b, "weight": w} for a, b, w in incoming[: args.per]]

edges = pd.DataFrame(rows)
nodes = set(edges["source"]) | set(edges["target"]) | set(top_users)

edges.to_csv(NEO_DIR / "edges.csv", index=False)
scores.loc[sorted(nodes)].to_csv(NEO_DIR / "centrality_scores.csv")
print(f"Saved {len(nodes)} nodes and {len(edges)} edges to {NEO_DIR}")
