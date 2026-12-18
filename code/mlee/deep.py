"""Training loop for MLP / SimpleCNN / ResNet-18 (gradient descent + backprop)."""
import time, numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from .models import build
from .evaluate import metrics

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(X):
    return ((torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255) - MEAN) / STD


def augment(x):
    """Cheap augmentation: random horizontal flip + small random shift."""
    flip = torch.rand(x.size(0)) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    dx, dy = np.random.randint(-4, 5, 2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))


@torch.no_grad()
def predict(model, X, dev, bs=128):
    model.eval(); outs = []
    for i in range(0, len(X), bs):
        outs.append(torch.softmax(model(X[i:i + bs].to(dev)), 1).cpu())
    return torch.cat(outs).numpy()


def train_model(name, X, y, split, n_classes, size, epochs, lr, bs, dev, seed=0, log=print, cb=None):
    torch.manual_seed(seed); np.random.seed(seed)
    T = to_tensor(X)
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    model = build(name, n_classes, size).to(dev)
    counts = np.bincount(y[tr], minlength=n_classes).clip(1)
    w = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32).to(dev)   # class weights
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loader = DataLoader(TensorDataset(T[tr], torch.from_numpy(y[tr])), batch_size=bs, shuffle=True)
    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
    best, best_state, t0 = -1, None, time.time()
    for ep in range(epochs):
        model.train(); tl = tc = n = 0
        for xb, yb in loader:
            xb, yb = augment(xb).to(dev), yb.to(dev)
            opt.zero_grad(); out = model(xb); loss = crit(out, yb); loss.backward(); opt.step()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == yb).sum().item(); n += len(yb)
        sched.step()
        pv = predict(model, T[va], dev)
        vl = float(nn.functional.nll_loss(torch.log(torch.from_numpy(pv) + 1e-8), torch.from_numpy(y[va]), weight=w.cpu()))
        va_acc = float((pv.argmax(1) == y[va]).mean())
        for k, v in zip(hist, [tl / n, vl, tc / n, va_acc]): hist[k].append(v)
        if va_acc > best:                       # model selection on VALIDATION only
            best = va_acc; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  [{name}] epoch {ep + 1}/{epochs} loss {tl / n:.3f} acc {tc / n:.3f} | val acc {va_acc:.3f}")
        if cb: cb(ep + 1, epochs, tl / n, tc / n, vl, va_acc)
    model.load_state_dict(best_state)
    proba = predict(model, T[te], dev)
    res = metrics(y[te], proba.argmax(1), proba)
    res.update(best_val_accuracy=float(best), train_seconds=round(time.time() - t0, 1),
               params=int(sum(p.numel() for p in model.parameters())),
               pretrained_weights=bool(getattr(model, "pretrained_loaded", False)))
    return model, res, hist, proba
