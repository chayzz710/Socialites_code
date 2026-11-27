"""
Step 3 - Export the edge list for Neo4j import.

Input : outputs/mention_graph.pkl
Output: outputs/edges.csv (columns: source, target, weight)
"""
import pickle
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

with open(OUT_DIR / "mention_graph.pkl", "rb") as f:
    G = pickle.load(f)

nx.to_pandas_edgelist(G).to_csv(OUT_DIR / "edges.csv", index=False)
print("Saved", OUT_DIR / "edges.csv")
