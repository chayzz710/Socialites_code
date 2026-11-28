# Link Prediction on a Tweet Mention Network

Predict missing user→user **mention** links using (a) classical heuristics (Common Neighbours, Adamic-Adar, Katz)
and (b) GNN node embeddings (GCN / GAT) computed on a **hashtag-sharing user network** plus node attributes,
followed by an MLP link classifier. Optional Neo4j export included.

## 1. Problem formulation (design decisions)

| Item | Decision |
|---|---|
| Target graph (what we predict) | **Directed mention graph**: edge `u → v` if author `u` mentioned `@screen_name` of author `v` (retweets `RT @x:` count by default, switch in `config.yaml`). |
| Nodes | Authors present in the dataset ("core graph"). Mentions of accounts that never authored a tweet (e.g. `@ANI`) are dropped, because they have no attributes. Self-loops and duplicate edges removed. |
| Hashtag network (features, not target) | Two users are linked if they share ≥1 hashtag; **edge weight = number of unique shared hashtags**. Hashtags used by >500 users are skipped; each user keeps its 50 strongest neighbours (both configurable). |
| Missing links | Random **5 %** of directed mention edges (test positives) + an equal number of sampled non-edges (test negatives). |
| Metrics | AUC-ROC, Average Precision, Precision@100, Precision@1000, Precision@R, Hits@50, Hits@100. |

## 2. Folder layout

```
Source_Code/
  config.yaml                 all hyper-parameters, seeds, paths
  common.py                   seeding, negative sampling, metrics
  01_parse.py                 stream JSONL -> users + tweets(parquet)  (@mentions, #hashtags)
  02_build_split.py           mention graph, 5 % test split, validation slice, negatives
  03_build_features.py        hashtag network + node attributes (per seed)
  04_heuristics.py            Common Neighbours, Adamic-Adar, Katz
  05_gnn_link_prediction.py   GCN / GAT encoder + MLP classifier
  06_evaluate.py              metrics table, ROC/PR curves, bar chart
  07_visualize.py             degree distribution, network sample, top hashtags/users, curves, t-SNE
  08_neo4j_export.py          CSVs + import.cypher for Neo4j
  run_all.py                  runs everything
  make_synthetic_sample.py    optional fake data with the same schema (smoke test)
Visualizations/               generated figures + results tables
requirements.txt
README.md
data/tweets.jsonl             <- put your dataset here (not shipped)
outputs/seed_<s>/             per-seed splits, scores, embeddings, logs (generated)
```

## 3. Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
`torch` installs a CPU build by default; for a GPU follow https://pytorch.org/get-started. Set `gnn.device` in the config (`auto` uses CUDA if present).

## 4. Execution

```bash
# place the data at data/tweets.jsonl (or edit paths.raw_data); .jsonl.gz also works
cd Source_Code
python run_all.py                  # all steps, all seeds in config.yaml
# or step by step (each accepts --seed 42 and --config path):
python 01_parse.py                 # once; shared by all seeds
python 02_build_split.py && python 03_build_features.py && python 04_heuristics.py \
  && python 05_gnn_link_prediction.py && python 06_evaluate.py && python 07_visualize.py && python 08_neo4j_export.py
```

**Recommended first run on the 4 GB file:** set `parse.max_rows: 500000` and `seeds: [42]` to verify the setup, then
set `max_rows: null` for the full run. If RAM is limited, set `graph.max_nodes` (e.g. 200000) to keep only the
highest-degree users, and/or lower `features.hashtag_max_users`. Smoke test without real data:
`python make_synthetic_sample.py --n_tweets 40000` (writes `../data/tweets.jsonl`).

## 5. Methods

* **Parsing** – HTML-unescape, URLs removed, regex `@mention` / `#hashtag`, lower-cased, de-duplicated per tweet; a trailing
  cut-off token in truncated tweets (`…`) is discarded. Screen names are mapped to `author_id` via the users table.
* **Common Neighbours** `|N(u)∩N(v)|`, **Adamic-Adar** `Σ 1/log deg(z)` and **Katz** `Σ_{k≤3} β^k (A^k)[u,v]` are computed on the
  **undirected, unweighted** projection of the training graph (so they cannot distinguish `u→v` from `v→u`; this is a known
  limitation of these heuristics). β = min(0.005, 0.9/λmax). Only rows of the scored pairs are materialised – no matrix inverse.
* **GNN** – encoder: 2-layer GCN (edge weight = `log1p(#shared hashtags)`) or GAT (4 heads, weights ignored) on the hashtag network;
  node attributes = 64-d SVD of the TF-IDF user×hashtag matrix, language and location one-hots, log #tweets, log #hashtags,
  log train in/out-degree. Classifier: MLP on `[z_u ‖ z_v ‖ z_u⊙z_v]` (direction-aware), BCE loss, fresh negative samples at each step.

## 6. Reproducibility

* **Software** – Python 3.12.3; versions in `requirements.txt` (pandas 3.0.6, numpy 2.5.4, scipy 1.18.1, networkx 3.7,
  scikit-learn 1.9.1, torch 2.15.0, torch_geometric 2.8.1).
* **Seeds** – `[42, 43, 44]`. Every script calls `set_seed` (Python, NumPy, PyTorch; `PYTHONHASHSEED`, cuDNN deterministic). The seed controls
  the edge split, negative sampling, SVD init (fixed 0), model init and training negatives. Results are reported as mean ± std over seeds.
  GPU runs may differ marginally from CPU runs.
* **Splitting** (`02_build_split.py`) – unique directed edges are permuted with `np.random.default_rng(seed)`; first 5 % → test positives,
  rest → train graph; 5 % of the train graph → validation positives (early stopping only). Test negatives: uniform random pairs not in the
  *full* edge set; validation negatives: not in the train set. Split arrays are saved to `outputs/seed_<s>/split.npz`.
* **Hyper-parameters** – all in `Source_Code/config.yaml` (GNN: hidden 128, out 64, 2 layers, dropout 0.5, Adam lr 0.005, wd 5e-4,
  ≤200 epochs, patience 20 on validation AUC, batch 65 536 supervised edges, 1 negative per positive). Per-run settings actually used
  are logged in `gnn_info.json`, `heuristics_info.json`, `feature_summary.json`, `split_summary.json`.
* **No test-edge leakage**
  1. CN / AA / Katz use an adjacency matrix built from `train_pos` only.
  2. The GNN message-passing graph is the hashtag network (default) – it contains no mention edges. With
     `message_passing: hashtag+mention_train` only train edges (minus validation edges) are added.
  3. Training negatives are sampled against train edges only; model selection uses the validation slice only; test data is scored once with the best checkpoint.
  4. Node attributes use degrees from train edges only.
  5. `strict_feature_isolation: true` removes every tweet that contains a held-out mention (`excluded_tids.parquet`) from the hashtag network and
     TF-IDF/SVD features, so the held-out interaction cannot leak through the tweet's hashtags.
  6. Test negatives are drawn only after the full edge set is known and are never used in training.

## 7. Outputs

`Visualizations/` – `results_table.md`, `results_summary.csv`, `results_all_seeds.csv`, `roc_curves.png`, `pr_curves.png`, `metrics_bar.png`,
`degree_distribution.png`, `network_sample.png`, `top_hashtags.png`, `top_mentioned_users.png`, `hashtag_edge_weights.png`,
`training_curves_{gcn,gat}.png`, `tsne_{gcn,gat}.png`.

## 8. Neo4j (optional)

`08_neo4j_export.py` writes `outputs/seed_<first>/neo4j/{users,mentions,shares_hashtag}.csv` and `import.cypher` (constraint, `LOAD CSV`
statements and example queries). Copy the CSVs into Neo4j's `import/` folder and run the Cypher file in Neo4j Browser. Held-out edges are
labelled `split:'test'`.

## 9. Notes / limitations

* Tweets in the sample are mostly mentions of accounts that do not author tweets in the dataset; these are dropped (core graph). Report
  the node/edge counts printed by step 2 (and `split_summary.json`) in your write-up.
* The hashtag cap/pruning is an approximation that makes the hashtag network tractable at 4 GB scale.
* Full-batch GNN training needs the hashtag graph and features in memory; use `graph.max_nodes` for very large graphs.(Max Nodes used for final visualization are 500K.)
