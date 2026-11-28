"""OPTIONAL - generate a synthetic JSONL with the same schema as the real data, to smoke-test the
pipeline (python make_synthetic_sample.py --n_tweets 30000 --out ../data/tweets.jsonl).
Users belong to communities; mentions and hashtags are community-biased so link prediction has signal."""
import argparse
import json
import random

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n_tweets", type=int, default=30000)
ap.add_argument("--n_users", type=int, default=3000)
ap.add_argument("--out", default="../data/tweets.jsonl")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = np.random.default_rng(a.seed)
random.seed(a.seed)
C = 20
comm = rng.integers(0, C, a.n_users)
members = [np.where(comm == c)[0] for c in range(C)]
act = rng.pareto(1.5, a.n_users) + 1
act /= act.sum()
names = [f"User_{i}x" for i in range(a.n_users)]
locs = ["New Delhi", "Mumbai, India", "Chennai, India", "India", "Guwahati, Assam", None]
tags = [[f"Topic{c}_{j}" for j in range(6)] + ["IPL2022", "India"] for c in range(C)]
with open(a.out, "w", encoding="utf-8") as f:
    for t in range(a.n_tweets):
        u = rng.choice(a.n_users, p=act)
        c = comm[u]
        parts = []
        if rng.random() < 0.6:  # mention
            pool = members[c] if rng.random() < 0.8 else np.arange(a.n_users)
            v = rng.choice(pool)
            parts.append(f"@{names[v]}")
        if rng.random() < 0.5:  # external (non-author) mention
            parts.append("@ANI")
        for _ in range(rng.integers(0, 3)):
            parts.append("#" + random.choice(tags[c] if rng.random() < 0.85 else tags[rng.integers(0, C)]))
        text = " ".join(parts + ["some text &amp; words", "https://t.co/abc123"])
        if rng.random() < 0.2:
            text = f"RT @{names[rng.choice(members[c])]}: " + text
        if rng.random() < 0.05:
            text += " #Cut\u2026"
        rec = {"tid": str(10**18 + t), "author_id": str(10**17 + int(u)), "author_screen_name": names[u],
               "tweet_text": text, "lang": "en" if rng.random() < 0.9 else "hi",
               "datetime": "2021-06-10T14:37:26.000Z", "location": random.choice(locs)}
        f.write(json.dumps(rec) + "\n")
print("wrote", a.out)
