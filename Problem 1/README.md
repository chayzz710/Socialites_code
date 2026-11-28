# Problem 1 – Influencer & KOL Discovery via Centrality Metrics (CS5399)

Builds a directed **User Mention Network** (author → mentioned user) from two datasets i.e, English and Telugu,
ranks users by **In-degree centrality, Betweenness centrality and PageRank**, and
visualises the top influencers in **Neo4j**.

## Folder structure
```
Source_Code/
  build_graph.py        # Step 1: parse @mentions, build weighted DiGraph
  centrality.py         # Step 2: in-degree, betweenness, PageRank -> CSV
  export_edges.py       # Step 3: edge list for Neo4j (full graph)
  export_top_subgraph.py # Step 3b: top-influencer subgraph for Neo4j (large graphs)
  neo4j_import.cypher   # Step 4: Neo4j import + visualization query
Visualizations/         # Neo4j Bloom screenshots
requirements.txt
README.md
```
`data/` and `outputs/` are created locally and are **not** included (no dataset is shared).

## Setup
- Python 3.12, Neo4j Desktop 2.3.1 (Browser + Bloom)
```bash
pip install -r requirements.txt
```
Place the course datasets in a `data/` folder in the project root, e.g. `data/raw_data_te.jsonl` (Telugu) and `data/raw_data_en.jsonl` (English).
Each record must have `author_screen_name` and `tweet_text` fields.

## Execution
Run from the project root, in order.

**Telugu (default paths):**
```bash
python Source_Code/build_graph.py     # -> outputs/te/mention_graph.pkl
python Source_Code/centrality.py      # -> outputs/te/centrality_scores.csv
python Source_Code/export_edges.py    # -> outputs/te/edges.csv
```
**English (or any other dataset):**
```bash
python Source_Code/build_graph.py --data data/raw_data_en.jsonl --out outputs/en
python Source_Code/centrality.py  --out outputs/en --k 100   # smaller k: ~2M-node graph
python Source_Code/export_top_subgraph.py --out outputs/en   # -> outputs/en/neo4j/ (top 10 x 30 mentioners)
```
The English graph (1.95M nodes, 6.9M edges) is too large to import fully, so only the
top-influencer subgraph in `outputs/en/neo4j/` is loaded into Neo4j.
Then in Neo4j (use a separate database per dataset):
1. Copy `centrality_scores.csv` and `edges.csv` from `outputs/te/` (or `outputs/en/`) into the database's `import` folder.
2. Run the statements in `Source_Code/neo4j_import.cypher` in Neo4j Browser (one at a time).
3. In Bloom, use the last query as a saved Cypher search; style node size by `pagerank` and caption by `name`.

## Configuration & reproducibility
| Setting | Value |
|---|---|
| Mention regex | `@([A-Za-z0-9_]+)` |
| Preprocessing | handles lowercased, self-mentions dropped, repeated mentions summed as edge weight |
| Betweenness | approximate, `seed = 42`; `k = 500` sampled sources (Telugu), `k = 100` (English, ~2M nodes) |
| PageRank | `alpha (damping) = 0.85`, `weight = "weight"` |
| Dataset split | not applicable (no train/test split in Problem 1) |

## Expected output
- Graph: 30,648 nodes, 72,711 edges (from 82,533 tweets; 60,474 contain mentions)
- Top KOLs (in-degree & PageRank): `ysjagan`, `ncbn`, `pawankalyan`, `narendramodi`
- Neo4j should report 72,711 relationships created.
