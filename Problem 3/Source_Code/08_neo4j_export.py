"""STEP 8 (optional) - Export the graphs for Neo4j.

Writes outputs/seed_<s>/neo4j/{users.csv, mentions.csv, shares_hashtag.csv, import.cypher}.
  (:User {id, screen_name, lang, location, n_tweets})
  (:User)-[:MENTIONS {split: 'train'|'test'}]->(:User)      <- test edges are the held-out missing links
  (:User)-[:SHARES_HASHTAG {weight}]-(:User)                 <- stored once per pair (query it undirected)
Copy the CSVs into Neo4j's `import/` folder and run import.cypher in Neo4j Browser / cypher-shell.
"""
import numpy as np
import pandas as pd

from common import base_parser, load_config, rpath, seed_dir, seeds_from

CYPHER = """// Run these statements one by one (Neo4j 5). CSVs must be in the server's import/ directory.
CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///users.csv' AS r
CALL { WITH r CREATE (:User {id: toInteger(r.id), author_id: r.author_id, screen_name: r.screen_name,
                             lang: r.lang, location: r.location, n_tweets: toInteger(r.n_tweets)}) } IN TRANSACTIONS;

LOAD CSV WITH HEADERS FROM 'file:///mentions.csv' AS r
CALL { WITH r MATCH (a:User {id: toInteger(r.src)}), (b:User {id: toInteger(r.dst)})
       CREATE (a)-[:MENTIONS {split: r.split}]->(b) } IN TRANSACTIONS;

LOAD CSV WITH HEADERS FROM 'file:///shares_hashtag.csv' AS r
CALL { WITH r MATCH (a:User {id: toInteger(r.src)}), (b:User {id: toInteger(r.dst)})
       CREATE (a)-[:SHARES_HASHTAG {weight: toInteger(r.weight)}]->(b) } IN TRANSACTIONS;

// ---- example queries ----
// Top 10 most mentioned users (train graph)
MATCH (:User)-[m:MENTIONS {split:'train'}]->(u:User) RETURN u.screen_name, count(m) AS c ORDER BY c DESC LIMIT 10;
// Held-out links whose endpoints are 2 hops apart in the training graph
MATCH (a:User)-[:MENTIONS {split:'test'}]->(b:User)
WHERE EXISTS { MATCH (a)-[:MENTIONS {split:'train'}]-()-[:MENTIONS {split:'train'}]-(b) } RETURN count(*);
// User pairs sharing >= 3 hashtags
MATCH (a:User)-[s:SHARES_HASHTAG]-(b:User) WHERE s.weight >= 3 AND id(a) < id(b) RETURN a.screen_name, b.screen_name, s.weight ORDER BY s.weight DESC LIMIT 20;
// Shortest mention path between two users
MATCH p = shortestPath((a:User {screen_name:'USER_A'})-[:MENTIONS*..6]->(b:User {screen_name:'USER_B'})) RETURN p;
"""


def main():
    ap = base_parser("Neo4j export")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for seed in seeds_from(cfg, args)[:1]:
        out = seed_dir(cfg, seed)
        nd = out / "neo4j"; nd.mkdir(exist_ok=True)
        d = np.load(out / "split.npz"); hg = np.load(out / "hashtag_graph.npz")
        u = pd.read_parquet(rpath(cfg, "interim_dir") / "users.parquet").set_index("author_id").reindex(d["node_ids"])
        u.insert(0, "id", np.arange(len(u))); u = u.reset_index()
        u.to_csv(nd / "users.csv", index=False)
        pd.concat([pd.DataFrame(d["train_pos"], columns=["src", "dst"]).assign(split="train"),
                   pd.DataFrame(d["test_pos"], columns=["src", "dst"]).assign(split="test")]).to_csv(nd / "mentions.csv", index=False)
        pd.DataFrame({"src": hg["src"], "dst": hg["dst"], "weight": hg["weight"].astype(int)}).to_csv(nd / "shares_hashtag.csv", index=False)
        (nd / "import.cypher").write_text(CYPHER)
        print(f"Neo4j files written to {nd}")


if __name__ == "__main__":
    main()
