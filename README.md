# Problem 1 – Influencer & KOL Discovery via Centrality Metrics (CS5399)

Builds a directed **User Mention Network** (author → mentioned user) from Telugu tweets,
ranks users by **In-degree centrality, Betweenness centrality and PageRank**, and
visualises the top influencers in **Neo4j**.

## Folder structure
```
Source_Code/
  build_graph.py        # Step 1: parse @mentions, build weighted DiGraph
  centrality.py         # Step 2: in-degree, betweenness, PageRank -> CSV
  export_edges.py       # Step 3: edge list for Neo4j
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
Place the course dataset at `data/raw_data_te.jsonl` (create the `data/` folder in the project root).

## Execution
Run from the project root, in order:
```bash
python Source_Code/build_graph.py     # -> outputs/mention_graph.pkl
python Source_Code/centrality.py      # -> outputs/centrality_scores.csv
python Source_Code/export_edges.py    # -> outputs/edges.csv
```
Then in Neo4j:
1. Copy `outputs/centrality_scores.csv` and `outputs/edges.csv` into the database's `import` folder.
2. Run the statements in `Source_Code/neo4j_import.cypher` in Neo4j Browser (one at a time).
3. In Bloom, use the last query as a saved Cypher search; style node size by `pagerank` and caption by `name`.

## Configuration & reproducibility
| Setting | Value |
|---|---|
| Mention regex | `@([A-Za-z0-9_]+)` |
| Preprocessing | handles lowercased, self-mentions dropped, repeated mentions summed as edge weight |
| Betweenness | approximate, `k = 500` sampled sources, `seed = 42` |
| PageRank | `alpha (damping) = 0.85`, `weight = "weight"` |
| Dataset split | not applicable (no train/test split in Problem 1) |

## Expected output
- Graph: 30,648 nodes, 72,711 edges (from 82,533 tweets; 60,474 contain mentions)
- Top KOLs (in-degree & PageRank): `ysjagan`, `ncbn`, `pawankalyan`, `narendramodi`
- Neo4j should report 72,711 relationships created.
