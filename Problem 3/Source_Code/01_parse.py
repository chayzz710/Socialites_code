"""STEP 1 - Stream the raw JSONL (4 GB OK) and extract users, @mentions and #hashtags.

Outputs (data/interim/):
  users.parquet            one row per author: author_id, screen_name, lang, location, n_tweets
  tweets/part-*.parquet    tweets that contain >=1 mention or hashtag: tid, author_id, hashtags[], mentions[]

Memory use is bounded by `parse.chunk_size`; only the small per-user dict is kept in RAM.
"""
import gzip
import html
import json
import re
import time

import pandas as pd

from common import base_parser, load_config, rpath

URL = re.compile(r"https?://\S+")
MENTION = re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{1,15})")
HASHTAG = re.compile(r"(?<!\w)#(\w+)")
RT_PREFIX = re.compile(r"^RT @([A-Za-z0-9_]{1,15}):")


def parse_tweet(text, count_rt=True):
    """Return (sorted unique mentions, sorted unique hashtags), all lower-cased."""
    t = html.unescape(URL.sub(" ", text or ""))
    # Truncated tweets end with an ellipsis: the last token may be a cut-off @user / #tag -> drop it
    if t.rstrip().endswith("\u2026"):
        toks = t.split()
        if toks and toks[-1][:1] in "@#":
            t = " ".join(toks[:-1])
    ments = [m.lower() for m in MENTION.findall(t)]
    if not count_rt:
        m = RT_PREFIX.match(t)
        if m and m.group(1).lower() in ments:
            ments.remove(m.group(1).lower())
    tags = [h.lower() for h in HASHTAG.findall(t)]
    return sorted(set(ments)), sorted(set(tags))


def open_any(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")


def main():
    ap = base_parser("Parse raw tweets")
    cfg = load_config(ap.parse_args().config)
    pc = cfg["parse"]
    raw = rpath(cfg, "raw_data")
    out = rpath(cfg, "interim_dir")
    (out / "tweets").mkdir(parents=True, exist_ok=True)
    for f in (out / "tweets").glob("part-*.parquet"):
        f.unlink()

    users, buf, part, n, bad, t0 = {}, [], 0, 0, 0, time.time()

    def flush():
        nonlocal buf, part
        if buf:
            pd.DataFrame(buf).to_parquet(out / "tweets" / f"part-{part:05d}.parquet", index=False)
            part += 1
            buf = []

    with open_any(raw) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                aid = str(r["author_id"])
                name = r["author_screen_name"]
            except (json.JSONDecodeError, KeyError):
                bad += 1
                continue
            n += 1
            u = users.get(aid)
            if u is None:
                users[aid] = [name, r.get("lang"), r.get("location"), 1]
            else:
                u[0], u[3] = name, u[3] + 1
                if r.get("location"):
                    u[2] = r["location"]
            ments, tags = parse_tweet(r.get("tweet_text", ""), pc["count_retweet_mentions"])
            if ments or tags:
                buf.append({"tid": str(r.get("tid")), "author_id": aid, "hashtags": tags, "mentions": ments})
            if len(buf) >= pc["chunk_size"]:
                flush()
                print(f"  {n:,} tweets parsed ({time.time() - t0:.0f}s)")
            if pc["max_rows"] and n >= pc["max_rows"]:
                break
    flush()
    df = pd.DataFrame(
        [(k, v[0], v[1], v[2], v[3]) for k, v in users.items()],
        columns=["author_id", "screen_name", "lang", "location", "n_tweets"],
    )
    df.to_parquet(out / "users.parquet", index=False)
    print(f"Done: {n:,} tweets, {len(df):,} authors, {bad} malformed lines skipped, {part} parquet parts.")


if __name__ == "__main__":
    main()
