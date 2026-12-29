"""The per-person model.

The two recognition backbones were trained on tens of millions of faces; re-training them on a few dozen
photos would make them worse. What *is* learnable from a few dozen photos is one person's own region of
that identity space, so each person gets a small network trained on the GPU:

    z      = normalise(x + (x V) U)          low-rank adapter, starts as the identity
    score  = soft-max over K prototypes      different ages, hair, glasses, angles
    logit  = scale * (score - bias)

It is trained with a margin against thousands of other faces, with extra weight on look-alikes and on
faces the user rejected. Cross-validation (grouped by photo) then compares it with the plain average-face
baseline, and only the winner is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCALE0, BIAS0, TEMP = 24.0, 0.30, 16.0


class PersonHead(nn.Module):
    def __init__(self, dim: int, protos: int, rank: int = 16) -> None:
        super().__init__()
        self.v = nn.Parameter(torch.randn(dim, rank) / math.sqrt(dim))
        self.u = nn.Parameter(torch.zeros(rank, dim))
        self.protos = nn.Parameter(torch.zeros(protos, dim))
        self.log_scale = nn.Parameter(torch.tensor(math.log(SCALE0)))
        self.bias = nn.Parameter(torch.tensor(BIAS0))
        self.register_buffer("anchor", torch.zeros(protos, dim))

    def cosine(self, x: torch.Tensor) -> torch.Tensor:
        """(N, D) unit vectors -> (N,) similarity to the closest learned appearance."""
        z = F.normalize(x + (x @ self.v) @ self.u, dim=1)
        c = z @ F.normalize(self.protos, dim=1).T
        return (torch.softmax(TEMP * c, 1) * c).sum(1)

    def forward(self, x: torch.Tensor, shift: torch.Tensor | float = 0.0) -> torch.Tensor:
        return self.log_scale.exp() * (self.cosine(x) - self.bias + shift)


@dataclass
class TrainSet:
    pos: np.ndarray            # (P, C, D) copy 0 is the clean crop
    pos_group: np.ndarray      # (P,) photo id: copies and burst twins never straddle a fold
    pos_weight: np.ndarray     # (P,) image quality
    neg: np.ndarray            # (N, D) strangers
    neg_group: np.ndarray      # (N,) identity id
    hard: np.ndarray           # (H, D) faces known not to be this person
    hard_group: np.ndarray     # (H,)
    answers: int = 0           # questions the user has answered about this person


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


ODD_ONE_OUT = 0.26         # genuine photos agree with the person's other photos at 0.39 or more; mix-ups at 0.10 or less


def agrees_with_the_rest(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Which photos plausibly show the same person as the others.

    One photo of someone else would teach the model that stranger's face, and it would then file their
    photos too. A photo that looks unlike the average is still trusted when two other photos back it up,
    which is how childhood pictures or a changed look get in.
    """
    keep = np.ones(len(x), bool)
    if len(np.unique(group)) < 3:
        return keep
    sim = x @ x.T
    other = group[:, None] != group[None]
    for _ in range(3):
        total = (other & keep[None]).astype(np.float32) @ x
        fit = (x * _unit(total)).sum(1)
        backing = np.array([len(np.unique(group[other[i] & keep & (sim[i] >= 0.45)])) for i in range(len(x))])
        now = (fit >= ODD_ONE_OUT) | (backing >= 2)
        if (now == keep).all():
            break
        keep = now
    return keep if keep.sum() >= max(1, len(x) // 2) else np.ones(len(x), bool)


def look_like_them(pos: np.ndarray, weight: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Which faces said to be someone else look as much like the person as the person's own photos do.

    The filing threshold sits above every known stranger, so one slip of the finger here would make the model
    refuse half of the person's real photos. These faces are asked about again before they count.
    """
    if len(pos) < 10 or not len(others):
        return np.zeros(len(others), bool)
    centre = pick_prototypes(pos, weight, 1)[0]
    return others @ centre >= np.quantile(pos @ centre, 0.10)


def pick_prototypes(x: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Weighted mean first, then farthest-point picks refined by a few k-means steps."""
    mean = _unit((x * w[:, None]).sum(0, keepdims=True))
    if k <= 1:
        return mean
    centres = mean
    for _ in range(k - 1):
        far = int((x @ centres.T).max(1).argmin())
        centres = np.vstack([centres, x[far:far + 1]])
    for _ in range(8):
        own = (x @ centres.T).argmax(1)
        for j in range(k):
            sel = own == j
            if sel.any():
                # Pull every cluster toward the overall mean, so one odd photo cannot own a prototype.
                centres[j] = _unit((x[sel] * w[sel, None]).sum(0) + 2.0 * mean[0] * w.mean())
    members = np.bincount((x @ centres.T).argmax(1), minlength=k)
    return centres[members >= 2] if (members >= 2).any() else mean


def baseline_head(ds: TrainSet, idx: np.ndarray, device: torch.device) -> PersonHead:
    """Quality-weighted average face, no learning."""
    head = PersonHead(ds.pos.shape[2], 1)
    centre = pick_prototypes(ds.pos[idx, 0], ds.pos_weight[idx], 1)
    head.protos.data = torch.from_numpy(centre).float()
    head.anchor = head.protos.data.clone()
    return head.to(device).eval()


def fit_head(ds: TrainSet, idx: np.ndarray, neg_idx: np.ndarray, hard_idx: np.ndarray,
             device: torch.device, steps: int = 300, seed: int = 0) -> PersonHead:
    torch.manual_seed(seed)
    gen = torch.Generator(device).manual_seed(seed)
    k = int(np.clip(len(idx) // 8 + 1, 1, 6))
    centres = pick_prototypes(ds.pos[idx, 0], ds.pos_weight[idx], k)
    head = PersonHead(ds.pos.shape[2], len(centres))
    head.protos.data = torch.from_numpy(centres).float()
    head.anchor = head.protos.data.clone()
    head.to(device).train()

    pos = torch.from_numpy(ds.pos[idx]).float().to(device)
    weight = torch.from_numpy(ds.pos_weight[idx]).float().to(device)
    neg = torch.from_numpy(ds.neg[neg_idx]).float().to(device)
    hard = torch.from_numpy(ds.hard[hard_idx]).float().to(device)
    opt = torch.optim.AdamW([
        {"params": [head.protos], "lr": 2e-3},
        {"params": [head.u, head.v], "lr": 1e-3},
        {"params": [head.log_scale, head.bias], "lr": 5e-3},
    ], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-3, 1e-3, 5e-3], total_steps=steps, pct_start=0.15)
    n_pos, copies = pos.shape[:2]
    margin = 0.08
    mined = torch.empty(0, dtype=torch.long, device=device)

    for step in range(steps):
        if len(neg) and step % 25 == 0:
            with torch.no_grad():
                mined = head.cosine(neg).topk(min(384, len(neg))).indices
        pi = torch.multinomial(weight, 128, replacement=True, generator=gen)
        ci = torch.randint(copies, (128,), device=device, generator=gen)
        p = pos[pi, ci]
        # Mixing two of the person's own photos fills the gaps between them.
        lam = torch.rand(128, 1, device=device, generator=gen) * 0.4
        mate = pos[torch.randint(n_pos, (128,), device=device, generator=gen), 0]
        p = F.normalize((1 - lam) * p + lam * mate, dim=1)
        parts = [p]
        if len(neg):
            parts += [neg[mined], neg[torch.randint(len(neg), (256,), device=device, generator=gen)]]
        if len(hard):
            parts.append(hard[torch.randint(len(hard), (min(192, 4 * len(hard)),), device=device, generator=gen)])
        x = torch.cat(parts)
        y = torch.zeros(len(x), device=device)
        y[:128] = 1
        logit = head(x, torch.where(y > 0, -margin, margin))
        per = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
        per = per * (1 - torch.exp(-per)).pow(1.0)                  # focal: concentrate on mistakes
        loss = per[:128].mean() + per[128:].sum() / max(len(x) - 128, 1) * 2
        # Stay close to the starting point; with little data this prior does most of the work.
        reg = 6.0 * head.u.pow(2).sum() + 40.0 / n_pos * (head.protos - head.anchor).pow(2).sum()
        reg = reg + 0.5 * (head.log_scale - math.log(SCALE0)).pow(2) + 4.0 * (head.bias - BIAS0).pow(2)
        opt.zero_grad(set_to_none=True)
        (loss + reg).backward()
        nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        opt.step()
        sched.step()
    return head.eval()


@torch.inference_mode()
def score(head: PersonHead, x: np.ndarray, device: torch.device) -> np.ndarray:
    if not len(x):
        return np.empty(0, np.float32)
    head = head.to(device)
    return np.concatenate([
        head(torch.from_numpy(np.asarray(x[i:i + 65536], np.float32)).to(device)).float().cpu().numpy()
        for i in range(0, len(x), 65536)])


def _folds(groups: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq = np.unique(groups)
    fold = np.random.default_rng(seed).permutation(len(uniq)) % k
    return fold[np.searchsorted(uniq, groups)]


@dataclass
class Fitted:
    head: PersonHead
    auto: float                # logit at or above which a face is filed without asking
    review: float              # logit at or above which the user is asked
    metrics: dict


# Below this logit nothing is filed automatically, whatever cross-validation claims: strangers in the
# user's own library can resemble the person more than the benchmark strangers do.
FLOOR_AUTO, FLOOR_REVIEW = 1.0, -2.0
ENOUGH_ANSWERS = 40


def _operating_points(pos: np.ndarray, neg: np.ndarray, hard: np.ndarray, answers: int = 0) -> tuple[float, float]:
    worst = float(np.quantile(neg, 1 - 1e-4)) if len(neg) else -4.0
    auto = max(FLOOR_AUTO, worst + 1.0)
    if len(hard):
        auto = max(auto, float(hard.max()) + 0.5)
    # Never demand more than the person's own median photo achieves.
    if len(pos):
        auto = min(auto, max(FLOOR_AUTO, float(np.quantile(pos, 0.5))))
    review = max(FLOOR_REVIEW, worst - 1.0)
    # Answers show how low the person's own faces really score. Well below that there are only strangers.
    if answers >= ENOUGH_ANSWERS and len(pos):
        review = max(review, float(np.quantile(pos, 0.005)) - 1.0)
    review = min(auto - 1.0, review)
    return auto, review


def train_person(ds: TrainSet, device: torch.device, seed: int = 0, progress=None) -> Fitted:
    """Cross-validate baseline vs trained head, then refit the winner on everything."""
    say = progress or (lambda *_: None)
    keep = agrees_with_the_rest(ds.pos[:, 0], ds.pos_group)
    set_aside = int((~keep).sum())
    if set_aside:
        ds = replace(ds, pos=ds.pos[keep], pos_group=ds.pos_group[keep], pos_weight=ds.pos_weight[keep])
    n_groups = len(np.unique(ds.pos_group))
    everyone, all_neg, all_hard = np.arange(len(ds.pos)), np.arange(len(ds.neg)), np.arange(len(ds.hard))
    if n_groups < 3:
        head = baseline_head(ds, everyone, device)
        return Fitted(head, FLOOR_AUTO + 1.0, FLOOR_REVIEW, {
            "kind": "starter", "photos": n_groups, "set_aside": set_aside, "validated": False,
            "note": "At least three reference photos are needed to train and validate a model."})

    k = min(5, n_groups)
    pf, nf = _folds(ds.pos_group, k, seed), _folds(ds.neg_group, k, seed + 1)
    hf = _folds(ds.hard_group, k, seed + 2) if len(ds.hard) else np.empty(0, int)
    oof = {name: {"pos": np.zeros(len(ds.pos)), "aug": np.zeros(ds.pos.shape[:2]), "neg": np.zeros(len(ds.neg)),
                  "hard": np.zeros(len(ds.hard))} for name in ("baseline", "trained")}
    for f in range(k):
        tr, te = np.where(pf != f)[0], np.where(pf == f)[0]
        nte, hte = np.where(nf == f)[0], np.where(hf == f)[0]
        heads = {
            "baseline": baseline_head(ds, tr, device),
            "trained": fit_head(ds, tr, np.where(nf != f)[0], np.where(hf != f)[0], device, seed=seed),
        }
        for name, h in heads.items():
            o = oof[name]
            o["aug"][te] = score(h, ds.pos[te].reshape(-1, ds.pos.shape[2]), device).reshape(len(te), -1)
            o["pos"][te] = o["aug"][te, 0]
            o["neg"][nte] = score(h, ds.neg[nte], device)
            o["hard"][hte] = score(h, ds.hard[hte], device)
        say("Validating", (f + 1) / (k + 1))

    report = {}
    for name, o in oof.items():
        auto, review = _operating_points(o["pos"], o["neg"], o["hard"], ds.answers)
        impostors = np.concatenate([o["neg"], o["hard"]])
        report[name] = {
            "auto": auto, "review": review,
            "recall": float((o["pos"] >= auto).mean()),
            "recall_tough": float((o["aug"][:, 1:] >= auto).mean()) if ds.pos.shape[1] > 1 else None,
            "found_or_asked": float((o["pos"] >= review).mean()),
            "false_accept": float((impostors >= auto).mean()) if len(impostors) else 0.0,
            "false_accept_known": float((o["hard"] >= auto).mean()) if len(o["hard"]) else 0.0,
            # Equal-footing comparison: hardest-case recall when no stranger at all gets through.
            "merit": float((o["aug"] > impostors.max()).mean()) if len(impostors) else 0.0,
        }
    winner = "trained" if report["trained"]["merit"] >= report["baseline"]["merit"] else "baseline"
    head = (fit_head(ds, everyone, all_neg, all_hard, device, seed=seed) if winner == "trained"
            else baseline_head(ds, everyone, device))
    say("Validating", 1.0)
    chosen = report[winner]
    return Fitted(head, chosen["auto"], chosen["review"], {
        "kind": winner, "validated": True, "set_aside": set_aside, "photos": n_groups, "faces": len(ds.pos), "folds": k,
        "strangers": len(ds.neg), "known_negatives": len(ds.hard), **chosen,
        "baseline_merit": report["baseline"]["merit"], "trained_merit": report["trained"]["merit"]})


def confidence(logit: np.ndarray, auto: float, review: float) -> np.ndarray:
    """Map logits to 0..1 so that the filing threshold always reads 90% and the asking threshold 50%."""
    slope = math.log(9) / max(auto - review, 1e-3)
    return 1 / (1 + np.exp(-np.clip(slope * (logit - review), -30, 30)))


def save_head(fit: Fitted, path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"state": {k: v.cpu() for k, v in fit.head.state_dict().items()},
                "auto": fit.auto, "review": fit.review}, tmp)
    tmp.replace(path)


def load_head(path, device: torch.device) -> tuple[PersonHead, float, float]:
    d = torch.load(path, map_location="cpu", weights_only=True)
    head = PersonHead(d["state"]["protos"].shape[1], d["state"]["protos"].shape[0], d["state"]["v"].shape[1])
    head.load_state_dict(d["state"])
    return head.to(device).eval(), float(d["auto"]), float(d["review"])
