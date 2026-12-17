# -*- coding: utf-8 -*-
import argparse, gzip, io, math, os, shutil, time, urllib.request, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, f1_score

ROOT = os.path.dirname(os.path.abspath(__file__))
URL = "https://archive.ics.uci.edu/static/public/280/higgs.zip"
RAW = os.path.join(ROOT, "data_uci", "higgs_raw")
N_TRAIN, N_TEST = 10_500_000, 500_000


def fetch():
    tr = os.path.join(ROOT, "data_uci", "higgs_full_train.npz")
    te = os.path.join(ROOT, "data_uci", "higgs_full_test.npz")
    if os.path.exists(tr) and os.path.exists(te):
        a, b = np.load(tr), np.load(te)
        return (a["X"], a["y"]), (b["X"], b["y"])
    csv = os.path.join(RAW, "HIGGS.csv")
    if not os.path.exists(csv):
        os.makedirs(RAW, exist_ok=True)
        print(f"downloading {URL}  (~2.6 GB)")
        t0 = time.time()
        with urllib.request.urlopen(URL, timeout=600) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        z.extractall(RAW)
        gz = os.path.join(RAW, "HIGGS.csv.gz")
        if os.path.exists(gz):
            with gzip.open(gz, "rb") as fi, open(csv, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        print(f"  done in {time.time() - t0:.0f}s")
    import pandas as pd
    df = pd.read_csv(csv, header=None, dtype=np.float32)
    X = df.iloc[:, 1:].to_numpy(dtype=np.float32)
    y = df.iloc[:, 0].to_numpy(dtype=np.int64)
    n = N_TRAIN + N_TEST
    return (X[:N_TRAIN], y[:N_TRAIN]), (X[N_TRAIN:n], y[N_TRAIN:n])


class MLP(nn.Module):
    def __init__(self, d_in, d_out=2, width=256, layers=6):
        super().__init__()
        dims = [d_in] + [width] * layers + [d_out]
        self.net = nn.Sequential(*[
            m for i in range(layers + 1)
            for m in ([nn.Linear(dims[i], dims[i + 1])] + ([nn.ReLU()] if i < layers else []))])
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def gate_eg2(k):
    mu = math.gamma(k / 2.0) / (math.sqrt(math.pi) * math.gamma((k + 1.0) / 2.0))
    return 1.0 - mu + 1.0 / (2.0 * k)


class VBNDynLayer(nn.Module):
    def __init__(self, n_in, n_out, k):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(n_out, n_in))
        self.b1 = nn.Parameter(torch.zeros(n_out))
        self.W2 = nn.Parameter(torch.empty(n_out, n_in))
        self.b2 = nn.Parameter(torch.zeros(n_out))
        self.e1 = nn.Parameter(torch.zeros(n_out, k))
        self.e2 = nn.Parameter(torch.zeros(n_out, k))
        self.b = nn.Parameter(torch.ones(k))
        self.bias = nn.Parameter(torch.zeros(n_out, k))
        self.wp = nn.Parameter(torch.tensor(0.1))

    def forward(self, A):
        V = torch.einsum("bik,ji->bjk", A, self.W1) + self.b1.view(1, -1, 1)
        V2 = torch.einsum("bik,ji->bjk", A, self.W2) + self.b2.view(1, -1, 1)
        cos = F.cosine_similarity(V + self.e1, self.wp * V2 + self.e2, dim=2)
        return torch.clamp(1.0 + cos, 0.0, 1.0).unsqueeze(2) * V * self.b + self.bias


class VBNDyn(nn.Module):
    def __init__(self, d_in, d_out=2, n=128, k=4, layers=6, w1_eq_w2=True):
        super().__init__()
        self.d_in, self.k = d_in, k
        self.register_buffer("proj", F.normalize(torch.randn(d_in, k), p=2, dim=-1))
        dims = [d_in] + [n] * (layers - 1) + [d_out]
        self.blocks = nn.ModuleList([VBNDynLayer(dims[i], dims[i + 1], k) for i in range(layers)])
        self.head_w = nn.Parameter(torch.randn(k) / math.sqrt(k))
        self.head_b = nn.Parameter(torch.zeros(d_out))
        eg2 = gate_eg2(k)
        with torch.no_grad():
            for lay in self.blocks:
                cin = lay.W1.shape[1]
                lay.W1.normal_(0.0, 1.0 / math.sqrt(eg2 * cin))
                if w1_eq_w2:
                    lay.W2.copy_(lay.W1)
                else:
                    lay.W2.normal_(0.0, 1.0 / math.sqrt(cin))

    def forward(self, x):
        A = x.unsqueeze(-1) * self.proj.view(1, self.d_in, -1)
        for b in self.blocks:
            A = b(A)
        return (A * self.head_w.view(1, 1, -1)).sum(-1) + self.head_b


def run(name, model, Xtr, ytr, Xte, yte, epochs, bs=2048, lr=1e-3, wd=1e-4, dev="cuda"):
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n=== {name}  params {n_par:,} ===")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tot = nb = 0
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sch.step()
        print(f"  ep {ep + 1:>2}/{epochs}  loss={tot / nb:.4f}  ({time.time() - t0:.0f}s)")
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(Xte[i:i + 4096]) for i in range(0, len(Xte), 4096)])
        pr = torch.softmax(logits, 1)[:, 1].cpu().numpy()
    y = yte.cpu().numpy()
    pred = (pr > 0.5).astype(int)
    res = dict(name=name, params=n_par,
               acc=float((pred == y).mean()), f1=float(f1_score(y, pred)),
               auc=float(roc_auc_score(y, pr)), brier=float(((y - pr) ** 2).mean()),
               secs=round(time.time() - t0))
    print(f"  acc={res['acc'] * 100:.4f}%  F1={res['f1']:.4f}  AUC={res['auc']:.6f}  Brier={res['brier']:.6f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n_train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"

    (Xtr_np, ytr_np), (Xte_np, yte_np) = fetch()
    if a.n_train and a.n_train < len(Xtr_np):
        sel = np.random.default_rng(a.seed).choice(len(Xtr_np), a.n_train, replace=False)
        Xtr_np, ytr_np = Xtr_np[sel], ytr_np[sel]
    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr_np)).to(dev)
    ytr = torch.from_numpy(ytr_np).long().to(dev)
    Xte = torch.from_numpy(np.ascontiguousarray(Xte_np)).to(dev)
    yte = torch.from_numpy(yte_np).long().to(dev)
    d_in = Xtr.shape[1]
    print(f"UCI HIGGS (id 280): train {len(Xtr):,}  test {len(Xte):,}  d_in={d_in}  "
          f"pos_rate={float(ytr.float().mean()):.3f}")

    torch.manual_seed(a.seed)
    r1 = run("MLP 256x6 (He)", MLP(d_in).to(dev), Xtr, ytr, Xte, yte, a.epochs, dev=dev)
    torch.manual_seed(a.seed)
    r2 = run("VBNDyn 128x6 K=4 (W1=W2)", VBNDyn(d_in).to(dev), Xtr, ytr, Xte, yte, a.epochs, dev=dev)

    print(f"\n{'model':<28}{'params':>10}{'acc':>10}{'AUC':>10}{'Brier':>10}{'secs':>8}")
    for r in (r1, r2):
        print(f"{r['name']:<28}{r['params']:>10,}{r['acc'] * 100:>9.4f}%{r['auc']:>10.6f}"
              f"{r['brier']:>10.6f}{r['secs']:>7}s")
