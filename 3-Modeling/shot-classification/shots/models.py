"""Model heads. All fitting happens on training rows only; every function returns predictions for the test rows.

Video-only (pixels):  fit_predict_challenger (mean-pool + LogReg), fit_predict_lstm (LSTM over 16 frames)
Hybrid / reference:   fit_predict_geometry, fit_predict_hybrid_lr, fit_predict_hybrid_mlp
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .metrics import prior_correct


# ----------------------------------------------------------------------------- video-only models
def fit_predict_challenger(cfg, Xtr, ytr, gtr, Xte):
    """Mean-pool the 16 frame vectors -> standardise -> class-weighted logistic regression.
    C is chosen by an inner match-grouped CV on the training rows only."""
    Ptr, Pte = Xtr.mean(1), Xte.mean(1)
    grid = cfg["video_models"]["challenger_c_grid"]
    best, best_c = -1, grid[0]
    inner = GroupKFold(n_splits=cfg["cv"]["inner_folds"])
    for C in grid:
        oof = np.zeros(len(ytr))
        for a, b in inner.split(Ptr, ytr, gtr):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
            m.fit(Ptr[a], ytr[a])
            oof[b] = m.predict_proba(Ptr[b])[:, 1]
        sc = average_precision_score(ytr, oof)
        if sc > best:
            best, best_c = sc, C
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000)).fit(Ptr, ytr)
    return prior_correct(m.predict_proba(Pte)[:, 1], ytr.mean()), best_c


class SeqHead(nn.Module):
    def __init__(self, d_in=1280, d_proj=64, d_h=32, p=0.5):
        super().__init__()
        self.drop = nn.Dropout(p)
        self.proj = nn.Linear(d_in, d_proj)
        self.rnn = nn.LSTM(d_proj, d_h, batch_first=True)
        self.out = nn.Linear(d_h, 1)

    def forward(self, x):
        x = torch.relu(self.proj(self.drop(x)))
        _, (h, _) = self.rnn(x)
        return self.out(self.drop(h[-1])).squeeze(-1)


def fit_predict_lstm(cfg, Xtr, ytr, Xte, shuffle_frames=False):
    """Frame sequence -> LSTM -> logit. With shuffle_frames=True the frame order is randomised in training and
    testing (ablation: does the model use temporal order?). Averaged over the configured seeds."""
    c = cfg["video_models"]["lstm"]
    mu = Xtr.reshape(-1, Xtr.shape[-1]).mean(0)
    sd = Xtr.reshape(-1, Xtr.shape[-1]).std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    B = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    pos_w = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), dtype=torch.float32)
    preds = []
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        net = SeqHead()
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        for _ in range(c["epochs"]):
            net.train()
            perm = torch.randperm(len(A), generator=g)
            for i in range(0, len(A), c["batch_size"]):
                idx = perm[i:i + c["batch_size"]]
                xb = A[idx]
                if shuffle_frames:
                    xb = xb[:, torch.randperm(xb.shape[1], generator=g)]
                opt.zero_grad()
                lossf(net(xb), yt[idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            xb = B[:, torch.randperm(B.shape[1], generator=g)] if shuffle_frames else B
            preds.append(torch.sigmoid(net(xb)).numpy())
    return prior_correct(np.mean(preds, 0), ytr.mean())


# ----------------------------------------------------------------------------- geometry + hybrid models
def geo_prep(sd):
    g = sd.cfg["geometry_inputs"]
    return ColumnTransformer([("num", StandardScaler(), g["numeric"]), ("bool", "passthrough", g["boolean"]),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), g["categorical"])],
                             sparse_threshold=0)


def build_Z(sd, V, tr, te, gscale=1.0):
    """[standardised video | gscale * geometry]; scalers and encoders are fitted on the training rows only."""
    vs = StandardScaler().fit(V[tr])
    gp = geo_prep(sd).fit(sd.d.iloc[tr][sd.geo_cols])
    gtr, gte = gp.transform(sd.d.iloc[tr][sd.geo_cols]), gp.transform(sd.d.iloc[te][sd.geo_cols])
    return np.hstack([vs.transform(V[tr]), gscale * gtr]), np.hstack([vs.transform(V[te]), gscale * gte]), gtr.shape[1]


def fit_predict_geometry(sd, tr, te):
    """Geometry-only logistic regression (reference). C chosen by inner match-grouped CV on training rows."""
    cfg, y, groups, d, cols = sd.cfg, sd.y, sd.groups, sd.d, sd.geo_cols
    grid = cfg["hybrid_models"]["geometry_c_grid"]
    inner = GroupKFold(n_splits=cfg["cv"]["inner_folds"])
    best, best_c = -1, grid[0]
    for C in grid:
        oo = np.zeros(len(tr))
        for a, b in inner.split(tr, y[tr], groups[tr]):
            gp = geo_prep(sd).fit(d.iloc[tr[a]][cols])
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(gp.transform(d.iloc[tr[a]][cols]), y[tr[a]])
            oo[b] = m.predict_proba(gp.transform(d.iloc[tr[b]][cols]))[:, 1]
        sc = average_precision_score(y[tr], oo)
        if sc > best:
            best, best_c = sc, C
    gp = geo_prep(sd).fit(d.iloc[tr][cols])
    m = LogisticRegression(C=best_c, class_weight="balanced", max_iter=3000).fit(gp.transform(d.iloc[tr][cols]), y[tr])
    return prior_correct(m.predict_proba(gp.transform(d.iloc[te][cols]))[:, 1], y[tr].mean()), best_c


def fit_predict_hybrid_lr(sd, tr, te):
    """Hybrid logistic regression on [video | g * geometry]. (C, g) are chosen by inner match-grouped CV on the
    training rows. g up-weights the ~25 geometry columns so one L2 penalty does not drown them among 1,280 video
    dimensions."""
    cfg, y, groups, V = sd.cfg, sd.y, sd.groups, sd.V
    h = cfg["hybrid_models"]
    inner = GroupKFold(n_splits=cfg["cv"]["inner_folds"])
    best, bp = -1, (h["hybrid_c_grid"][0], 1.0)
    for g_ in h["geometry_scale_grid"]:
        splits = []
        for a, b in inner.split(tr, y[tr], groups[tr]):
            Za, Zb, _ = build_Z(sd, V, tr[a], tr[b], g_)
            splits.append((a, b, Za, Zb))
        for C in h["hybrid_c_grid"]:
            oo = np.zeros(len(tr))
            for a, b, Za, Zb in splits:
                oo[b] = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Za, y[tr[a]]).predict_proba(Zb)[:, 1]
            sc = average_precision_score(y[tr], oo)
            if sc > best:
                best, bp = sc, (C, g_)
    C, g_ = bp
    Ztr, Zte, _ = build_Z(sd, V, tr, te, g_)
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Ztr, y[tr])
    return prior_correct(m.predict_proba(Zte)[:, 1], y[tr].mean()), bp


class HybridHead(nn.Module):
    def __init__(self, d_vid=1280, d_geo=0, d_h=64, p=0.5):
        super().__init__()
        self.d_vid = d_vid
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(d_vid + d_geo, d_h)
        self.out = nn.Linear(d_h, 1)

    def forward(self, z):
        z = torch.cat([self.drop(z[:, :self.d_vid]), z[:, self.d_vid:]], 1)      # dropout only on the video block
        return self.out(self.drop(torch.relu(self.fc(z)))).squeeze(-1)


def fit_predict_hybrid_mlp(sd, tr, te):
    c, y, V = sd.cfg["hybrid_models"]["mlp"], sd.y, sd.V
    Ztr, Zte, ng = build_Z(sd, V, tr, te, 1.0)
    A, B = torch.tensor(Ztr, dtype=torch.float32), torch.tensor(Zte, dtype=torch.float32)
    yt = torch.tensor(y[tr], dtype=torch.float32)
    pw = torch.tensor((len(tr) - y[tr].sum()) / max(y[tr].sum(), 1), dtype=torch.float32)
    ps = []
    for seed in c["seeds"]:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        net = HybridHead(d_geo=ng)
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        lf = nn.BCEWithLogitsLoss(pos_weight=pw)
        for _ in range(c["epochs"]):
            net.train()
            perm = torch.randperm(len(A), generator=g)
            for i in range(0, len(A), c["batch_size"]):
                idx = perm[i:i + c["batch_size"]]
                opt.zero_grad()
                lf(net(A[idx]), yt[idx]).backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            ps.append(torch.sigmoid(net(B)).numpy())
    return prior_correct(np.mean(ps, 0), y[tr].mean())
