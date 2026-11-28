"""
Step 3 - Export the edge list for Neo4j import.

Input : <out>/mention_graph.pkl
Output: <out>/edges.csv (columns: source, target, weight)

Usage: python Source_Code/export_edges.py [--out outputs/en]   (default: outputs/te)
"""
import argparse
import pickle
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=ROOT / "outputs" / "te", help="folder holding mention_graph.pkl")
OUT_DIR = Path(ap.parse_args().out)

with open(OUT_DIR / "mention_graph.pkl", "rb") as f:
    G = pickle.load(f)

nx.to_pandas_edgelist(G).to_csv(OUT_DIR / "edges.csv", index=False)
print("Saved", OUT_DIR / "edges.csv")
