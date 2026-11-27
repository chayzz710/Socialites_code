"""
Step 1 - Build the directed User Mention Network.

Reads the tweet dataset (data/raw_data_te.jsonl), extracts @mentions from
each tweet and builds a directed, weighted graph:
    author_screen_name  --(weight = number of mentions)-->  mentioned user

Output: outputs/mention_graph.pkl (pickled networkx.DiGraph)
"""
import pickle
import re
from pathlib import Path

import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "raw_data_te.jsonl"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# Load only the two fields needed for this problem
df = pd.read_json(DATA_FILE, lines=True, encoding="utf-8")
df = df[["author_screen_name", "tweet_text"]].dropna()

# Twitter handles contain only letters, digits and underscores,
# so the match stops cleanly before any Telugu text.
mention_pattern = re.compile(r"@([A-Za-z0-9_]+)")
df["mentions"] = df["tweet_text"].apply(mention_pattern.findall)

G = nx.DiGraph()
for author, mentions in zip(df["author_screen_name"], df["mentions"]):
    src = author.lower()                 # handles are case-insensitive
    for m in mentions:
        tgt = m.lower()
        if src == tgt:                   # drop self-mentions
            continue
        if G.has_edge(src, tgt):         # repeated mention -> increase weight
            G[src][tgt]["weight"] += 1
        else:
            G.add_edge(src, tgt, weight=1)

print("Total tweets:", len(df))
print("Tweets with mentions:", (df["mentions"].str.len() > 0).sum())
print("Nodes:", G.number_of_nodes(), "Edges:", G.number_of_edges())

with open(OUT_DIR / "mention_graph.pkl", "wb") as f:
    pickle.dump(G, f)
print("Saved", OUT_DIR / "mention_graph.pkl")
