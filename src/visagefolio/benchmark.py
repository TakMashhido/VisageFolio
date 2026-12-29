"""Measure the thing users care about: teach a person from N photos, then sort a library that also
contains thousands of strangers. Nobody used for testing is ever seen during training."""

from __future__ import annotations

import time

import numpy as np

from . import heads
from .cohort import load_strangers, stranger_crops
from .config import EMB_DIM, Paths
from .learning import MAX_AUG_COPIES
from .vision import VisionEngine


def run(engine: VisionEngine, paths: Paths, refs: tuple[int, ...] = (3, 5, 10), people: int = 12,
        seed: int = 0) -> list[dict]:
    x, names = load_strangers(paths)
    ids, group, count = np.unique(names, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ids))
    train_ids, test_ids = order[: len(ids) // 2], order[len(ids) // 2:]
    train = np.isin(group, train_ids)
    neg = x[train].reshape(-1, EMB_DIM)
    neg_group = np.repeat(group[train], 2)
    subjects = [i for i in test_ids if count[i] >= max(refs) + 8][:people]
    test = np.where(~train)[0]
    out = []
    for n in refs:
        rows, t0 = [], time.time()
        for pid in subjects:
            own = rng.permutation(np.where(group == pid)[0])
            ref, rest = own[:n], own[n:]
            others = test[group[test] != pid]
            practice = engine.embed_augmented(stranger_crops(paths, ref), MAX_AUG_COPIES, seed=int(pid) + 1000)
            ds = heads.TrainSet(practice, ref, np.ones(n, np.float32), neg, neg_group,
                                np.empty((0, EMB_DIM), np.float32), np.empty(0, int))
            fit = heads.train_person(ds, engine.device)
            res = {"kind": fit.metrics["kind"]}
            for tag, view in (("clean", 0), ("tough", 1)):
                p = heads.score(fit.head, x[rest, view], engine.device)
                s = heads.score(fit.head, x[others, view], engine.device)
                res |= {f"{tag}_filed": (p >= fit.auto).sum(), f"{tag}_asked": ((p >= fit.review) & (p < fit.auto)).sum(),
                        f"{tag}_total": len(p), f"{tag}_wrong": (s >= fit.auto).sum(),
                        f"{tag}_ask_wrong": ((s >= fit.review) & (s < fit.auto)).sum(), f"{tag}_strangers": len(s),
                        f"{tag}_clean_split": (p > s.max()).sum()}
            rows.append(res)
        total = {k: int(sum(r[k] for r in rows)) for k in rows[0] if k != "kind"}
        row = {"refs": n, "people": len(rows), "seconds_each": round((time.time() - t0) / len(rows), 1),
               "trained_chosen": sum(r["kind"] == "trained" for r in rows)}
        for tag in ("clean", "tough"):
            filed, wrong = total[f"{tag}_filed"], total[f"{tag}_wrong"]
            row |= {f"{tag}_recall": filed / total[f"{tag}_total"],
                    f"{tag}_recall_with_review": (filed + total[f"{tag}_asked"]) / total[f"{tag}_total"],
                    f"{tag}_precision": filed / max(filed + wrong, 1), f"{tag}_wrong": wrong,
                    f"{tag}_questions_per_person": (total[f"{tag}_asked"] + total[f"{tag}_ask_wrong"]) / len(rows),
                    f"{tag}_comparisons": total[f"{tag}_strangers"]}
        out.append(row)
    return out


def show(rows: list[dict]) -> None:
    print(f"\n{'Photos':>7} {'Condition':<10} {'Filed':>8} {'+ asked':>8} {'Precision':>10} {'Wrong / strangers':>20} {'Questions':>10}")
    for r in rows:
        for tag, label in (("clean", "original"), ("tough", "degraded")):
            print(f"{r['refs']:>7} {label:<10} {r[f'{tag}_recall']:>8.2%} {r[f'{tag}_recall_with_review']:>8.2%} "
                  f"{r[f'{tag}_precision']:>10.2%} {r[f'{tag}_wrong']:>8,} / {r[f'{tag}_comparisons']:<9,} "
                  f"{r[f'{tag}_questions_per_person']:>10.1f}")
    print(f"\n{rows[0]['people']} people; training took {np.mean([r['seconds_each'] for r in rows]):.1f} s each.")
