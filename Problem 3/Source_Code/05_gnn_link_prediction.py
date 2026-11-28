"""STEP 5 - GNN node embeddings on the HASHTAG network + MLP link classifier.

Encoder  : GCN or GAT (PyTorch Geometric) run on the user-user hashtag graph (edge weight = #shared hashtags,
           used by GCN as log1p(weight); GAT ignores weights) with the node attributes from step 3.
           message_passing="hashtag+mention_train" additionally adds TRAIN mention edges (validation edges excluded).
Classifier: MLP on [z_u || z_v || z_u*z_v]  (concatenation keeps edge direction u -> v).
Training : positives = TRAIN mention edges (95% split minus validation slice), negatives = fresh random non-edges
           (w.r.t. train edges) resampled every step. Early stopping on validation AUC.
Test edges never enter message passing, features, negatives-exclusion or model selection.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GATConv, GCNConv

from common import (base_parser, edge_codes, load_config, sample_negatives, save_json, seed_dir, seeds_from,
                    set_seed)


class Encoder(nn.Module):
    def __init__(self, kind, in_dim, hid, out, layers, heads, drop):
        super().__init__()
        self.kind, self.drop = kind, drop
        dims = [in_dim] + [hid] * (layers - 1) + [out]
        self.convs = nn.ModuleList()
        for i in range(layers):
            last = i == layers - 1
            if kind == "gcn":
                self.convs.append(GCNConv(dims[i], dims[i + 1]))
            else:  # gat: hidden layers concat heads, last layer single head
                h = 1 if last else heads
                self.convs.append(GATConv(dims[i], dims[i + 1] // (1 if last else heads), heads=h,
                                          concat=not last, dropout=drop))

    def forward(self, x, ei, ew):
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, self.drop, self.training)
            x = conv(x, ei, ew) if self.kind == "gcn" else conv(x, ei)
            if i < len(self.convs) - 1:
                x = F.elu(x) if self.kind == "gat" else F.relu(x)
        return x


class Decoder(nn.Module):
    def __init__(self, d, hid, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3 * d, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, 1))

    def forward(self, z, e):
        zu, zv = z[e[:, 0]], z[e[:, 1]]
        return self.net(torch.cat([zu, zv, zu * zv], 1)).squeeze(-1)


def message_passing_graph(cfg, d, hg, n, dev):
    src, dst, w = hg["src"], hg["dst"], np.log1p(hg["weight"])
    ei = np.stack([np.r_[src, dst], np.r_[dst, src]])
    ew = np.r_[w, w].astype(np.float32)
    if cfg["gnn"]["message_passing"] == "hashtag+mention_train":
        val_codes = edge_codes(d["val_pos"], n)
        tp = d["train_pos"][~np.isin(edge_codes(d["train_pos"], n), val_codes)]
        ei = np.concatenate([ei, tp.T, tp[:, ::-1].T], 1)
        ew = np.r_[ew, np.ones(2 * len(tp), np.float32)]
    return torch.tensor(ei, dtype=torch.long, device=dev), torch.tensor(ew, device=dev)


def run_model(kind, cfg, d, X, ei, ew, n, seed, dev):
    g = cfg["gnn"]
    set_seed(seed)
    rng = np.random.default_rng(seed)
    enc = Encoder(kind, X.shape[1], g["hidden_dim"], g["out_dim"], g["num_layers"], g["gat_heads"], g["dropout"]).to(dev)
    dec = Decoder(g["out_dim"], g["decoder_hidden"], g["dropout"]).to(dev)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=g["lr"], weight_decay=g["weight_decay"])

    val_codes = edge_codes(d["val_pos"], n)
    train_sup = d["train_pos"][~np.isin(edge_codes(d["train_pos"], n), val_codes)]   # supervised positives
    train_codes = edge_codes(d["train_pos"], n)                                    # negatives avoid TRAIN edges only
    val_e = torch.tensor(np.vstack([d["val_pos"], d["val_neg"]]), device=dev)
    val_y = np.r_[np.ones(len(d["val_pos"])), np.zeros(len(d["val_neg"]))]

    hist, best, best_state, bad, t0 = [], -1, None, 0, time.time()
    for ep in range(1, g["epochs"] + 1):
        enc.train(); dec.train()
        perm = rng.permutation(len(train_sup))
        losses = []
        for s in range(0, len(perm), g["batch_size"]):
            pos = train_sup[perm[s:s + g["batch_size"]]]
            neg = sample_negatives(len(pos) * g["neg_ratio"], n, train_codes, rng)
            e = torch.tensor(np.vstack([pos, neg]), device=dev)
            y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(dev)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(dec(enc(X, ei, ew), e), y)
            loss.backward(); opt.step(); losses.append(loss.item())
        enc.eval(); dec.eval()
        with torch.no_grad():
            vs = dec(enc(X, ei, ew), val_e).cpu().numpy()
        vauc = roc_auc_score(val_y, vs)
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_auc": float(vauc)})
        if vauc > best:
            best, bad = vauc, 0
            best_state = ({k: v.clone() for k, v in enc.state_dict().items()}, {k: v.clone() for k, v in dec.state_dict().items()})
        else:
            bad += 1
            if bad >= g["patience"]:
                break
    enc.load_state_dict(best_state[0]); dec.load_state_dict(best_state[1])
    enc.eval(); dec.eval()
    with torch.no_grad():
        z = enc(X, ei, ew)
        test_scores = torch.sigmoid(dec(z, torch.tensor(d["test_edges"], device=dev))).cpu().numpy()
    return test_scores, z.cpu().numpy(), hist, best, time.time() - t0


def main():
    ap = base_parser("GNN link prediction")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dev = torch.device("cuda" if (cfg["gnn"]["device"] == "auto" and torch.cuda.is_available()) or cfg["gnn"]["device"] == "cuda" else "cpu")
    for seed in seeds_from(cfg, args):
        out = seed_dir(cfg, seed)
        d = np.load(out / "split.npz")
        n = len(d["node_ids"])
        hg = np.load(out / "hashtag_graph.npz")
        X = torch.tensor(np.load(out / "features.npy"), device=dev)
        ei, ew = message_passing_graph(cfg, d, hg, n, dev)
        info = {}
        for kind in cfg["gnn"]["models"]:
            sc, z, hist, best, secs = run_model(kind, cfg, d, X, ei, ew, n, seed, dev)
            np.save(out / f"scores_gnn_{kind}.npy", sc)
            np.save(out / f"embeddings_{kind}.npy", z.astype(np.float16))
            save_json(hist, out / f"history_{kind}.json")
            info[kind] = {"best_val_auc": best, "epochs_run": len(hist), "seconds": secs, "device": str(dev)}
            print(f"[seed {seed}] {kind}: best val AUC={best:.4f}, epochs={len(hist)}, {secs:.0f}s")
        save_json({"gnn_config": cfg["gnn"], "runs": info, "hashtag_edges_used": int(ei.shape[1])}, out / "gnn_info.json")


if __name__ == "__main__":
    main()
