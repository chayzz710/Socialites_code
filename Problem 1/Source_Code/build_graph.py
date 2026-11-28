"""
Step 1 - Build the directed User Mention Network.

Reads a tweet dataset (default: data/raw_data_te.jsonl) line by line, extracts
@mentions from each tweet and builds a directed, weighted graph:
    author_screen_name  --(weight = number of mentions)-->  mentioned user

The file is streamed (never fully loaded into memory), so large datasets
(several GB) work on a normal laptop. Progress is printed every 500,000 lines.

Output: <out>/mention_graph.pkl (pickled networkx.DiGraph)

Usage:
    python Source_Code/build_graph.py                                   # Telugu
    python Source_Code/build_graph.py --data data/raw_data_en.jsonl --out outputs/en
"""
import argparse
import json
import pickle
import re
from collections import Counter
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=ROOT / "data" / "raw_data_te.jsonl", help="input .jsonl file")
ap.add_argument("--out", default=ROOT / "outputs" / "te", help="output folder")
args = ap.parse_args()
DATA_FILE = Path(args.data)
OUT_DIR = Path(args.out)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Twitter handles contain only letters, digits and underscores, so the match
# stops cleanly before any non-handle text (Telugu script, punctuation, spaces).
mention_pattern = re.compile(r"@([A-Za-z0-9_]+)")

edge_counts = Counter()          # (author, mentioned) -> number of mentions
total = with_mentions = bad = 0

print("Reading", DATA_FILE)
with open(DATA_FILE, encoding="utf-8") as f:
    for line in f:
        total += 1
        if total % 500_000 == 0:
            print(f"  {total:,} lines read, {len(edge_counts):,} edges so far")
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad += 1                     # skip malformed lines
            continue
        if not isinstance(rec, dict):    # skip valid JSON that isn't a record
            bad += 1
            continue
        author, text = rec.get("author_screen_name"), rec.get("tweet_text")
        if not author or not text:       # same as dropna() on these two fields
            continue
        mentions = mention_pattern.findall(text)
        if mentions:
            with_mentions += 1
        src = author.lower()             # handles are case-insensitive
        for m in mentions:
            tgt = m.lower()
            if src != tgt:               # drop self-mentions
                edge_counts[(src, tgt)] += 1   # repeated mention -> higher weight

G = nx.DiGraph()
G.add_weighted_edges_from((s, t, w) for (s, t), w in edge_counts.items())

print("Total lines:", total, "| malformed skipped:", bad)
print("Tweets with mentions:", with_mentions)
print("Nodes:", G.number_of_nodes(), "Edges:", G.number_of_edges())

with open(OUT_DIR / "mention_graph.pkl", "wb") as f:
    pickle.dump(G, f)
print("Saved", OUT_DIR / "mention_graph.pkl")
