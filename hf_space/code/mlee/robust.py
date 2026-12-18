"""Robust training (v2): strong augmentation, label smoothing, mixup, higher weight decay.

Used by run_experiments.py --robust.  deep.py (v1) is untouched.
Training-time annotation overlays here deliberately differ from the stress test's (stress_test.annotate):
different shapes (ticks, brackets, crosses, dashed lines, filled boxes, blobs), different colours and fonts, and a
separate random generator, so the stress test is not measuring memorised overlays.
"""
import io, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from .models import build
from .evaluate import metrics
from .deep import MEAN, STD, predict, to_tensor


def _jpeg(a, q):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=int(q)); return np.asarray(Image.open(b).convert("RGB"))


def overlay_train(a, r):
    """Random annotation-like marks. 30% of overlays are coloured, the rest white / grey / black (like real text overlays)."""
    im = Image.fromarray(a); d = ImageDraw.Draw(im); h, w = a.shape[:2]
    coloured = r.rand() < 0.3
    for _ in range(int(r.randint(1, 6))):
        if coloured:
            c = tuple(int(v) for v in (np.array(colorsys_hsv(r.rand(), r.uniform(.6, 1), r.uniform(.6, 1))) * 255))
        else:
            g = int(r.choice([0, 255, 200, 120])); c = (g, g, g)
        k = r.randint(7)
        x0, y0 = int(r.randint(0, w)), int(r.randint(0, h)); L = int(r.randint(4, w // 2 + 4)); t = 1 + int(r.randint(2))
        if k == 0:   d.line([x0, y0, x0 + L, y0], fill=c, width=t); d.line([x0, y0 - 2, x0, y0 + 2], fill=c, width=t)     # tick / scale bar
        elif k == 1: d.rectangle([x0, y0, x0 + L, y0 + max(3, L // 2)], outline=c, width=t)                                 # box
        elif k == 2: d.rectangle([x0, y0, x0 + L // 2 + 2, y0 + 4], fill=c)                                                   # filled bar
        elif k == 3: d.line([x0 - 4, y0, x0 + 4, y0], fill=c, width=t); d.line([x0, y0 - 4, x0, y0 + 4], fill=c, width=t)   # cross
        elif k == 4:                                                                                                          # dashed line
            for s in range(0, L, 6): d.line([x0 + s, y0, x0 + s + 3, y0 + s // 4], fill=c, width=t)
        elif k == 5: d.text((x0, y0), "".join(chr(int(r.randint(65, 91))) for _ in range(int(r.randint(1, 5)))), fill=c)    # random letters
        else: d.polygon([(x0, y0), (x0 + L, y0 + 3), (x0 + L // 2, y0 + L // 2)], outline=c)                                 # polygon
    return np.asarray(im)


def colorsys_hsv(h, s, v):
    import colorsys; return colorsys.hsv_to_rgb(h, s, v)


def augment_batch(xb, r):
    """xb: uint8 [B,H,W,3] numpy -> normalized float tensor [B,3,H,W] with strong augmentation."""
    out = np.empty_like(xb)
    for i in range(len(xb)):
        im = xb[i]
        if r.rand() < 0.3: im = overlay_train(im, r)
        if r.rand() < 0.3: im = _jpeg(im, r.randint(15, 80))
        if r.rand() < 0.2: im = np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(float(r.uniform(.5, 2)))))
        out[i] = im
    t = torch.from_numpy(out).permute(0, 3, 1, 2).float() / 255
    B = t.size(0)
    s = torch.empty(B).uniform_(0.75, 1.0).sqrt()                      # random resized crop (area 0.75-1)
    ang = torch.empty(B).uniform_(-10, 10) * math.pi / 180             # rotation up to 10 degrees
    flip = (torch.rand(B) < 0.5).float() * 2 - 1
    tx, ty = (1 - s) * torch.empty(B).uniform_(-1, 1), (1 - s) * torch.empty(B).uniform_(-1, 1)
    theta = torch.stack([torch.stack([s * ang.cos() * flip, -s * ang.sin(), tx], 1),
                         torch.stack([s * ang.sin() * flip, s * ang.cos(), ty], 1)], 1)
    t = F.grid_sample(t, F.affine_grid(theta, t.shape, align_corners=False), padding_mode="border", align_corners=False)
    c = torch.empty(B, 1, 1, 1).uniform_(0.7, 1.3); b = torch.empty(B, 1, 1, 1).uniform_(-0.12, 0.12)   # brightness / contrast
    m = t.mean((1, 2, 3), keepdim=True); t = ((t - m) * c + m + b).clamp(0, 1)
    return (t - MEAN) / STD


def train_model_robust(name, X, y, split, n_classes, size, epochs, lr, bs, dev, seed=0, log=print, cb=None,
                       weight_decay=5e-4, label_smoothing=0.1, mixup_alpha=0.2):
    torch.manual_seed(seed); np.random.seed(seed); r = np.random.RandomState(seed + 99)
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    Xtr, ytr = X[tr], y[tr]; Tva, Tte = to_tensor(X[va]), to_tensor(X[te])
    model = build(name, n_classes, size).to(dev)
    counts = np.bincount(ytr, minlength=n_classes).clip(1)
    w = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32).to(dev)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=label_smoothing)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc"]}
    best, best_state, t0 = -1, None, time.time(); N = len(Xtr)
    for ep in range(epochs):
        model.train(); perm = r.permutation(N); tl = tc = n = 0
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            xb = augment_batch(Xtr[idx], r).to(dev); yb = torch.from_numpy(ytr[idx]).to(dev)
            lam = float(np.random.beta(mixup_alpha, mixup_alpha)) if mixup_alpha > 0 else 1.0
            j = torch.randperm(len(idx)).to(dev); xm = lam * xb + (1 - lam) * xb[j]
            opt.zero_grad(); out = model(xm)
            loss = lam * crit(out, yb) + (1 - lam) * crit(out, yb[j]); loss.backward(); opt.step()
            tl += loss.item() * len(yb); tc += (out.argmax(1) == (yb if lam >= 0.5 else yb[j])).sum().item(); n += len(yb)
        sched.step()
        pv = predict(model, Tva, dev)
        vl = float(nn.functional.nll_loss(torch.log(torch.from_numpy(pv) + 1e-8), torch.from_numpy(y[va]), weight=w.cpu()))
        va_acc = float((pv.argmax(1) == y[va]).mean())
        for k, v in zip(hist, [tl / n, vl, tc / n, va_acc]): hist[k].append(v)
        if va_acc > best:
            best = va_acc; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  [{name}] epoch {ep + 1}/{epochs} loss {tl / n:.3f} acc {tc / n:.3f} | val acc {va_acc:.3f}")
        if cb: cb(ep + 1, epochs, tl / n, tc / n, vl, va_acc)
    model.load_state_dict(best_state)
    proba = predict(model, Tte, dev)
    res = metrics(y[te], proba.argmax(1), proba)
    res.update(best_val_accuracy=float(best), train_seconds=round(time.time() - t0, 1),
               params=int(sum(p.numel() for p in model.parameters())),
               pretrained_weights=bool(getattr(model, "pretrained_loaded", False)))
    return model, res, hist, proba
