# -*- coding: utf-8 -*-
"""Stricter segment-level check: precision@k with an IoU threshold.

A model segment counts as a hit only if it overlaps a human span with IoU >= 0.3, so
the score cannot be inflated by the human spans covering most of the message. Random
segments of the same lengths are scored the same way (50 repeats per message).

Reads data/human_evidence_spans.jsonl. Prints a table; writes nothing.

  python tools/segment_precision.py
"""
import json
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# In some environments (Colab, nbclient) stdout is a wrapper without reconfigure
# (ipykernel OutStream / StringIO): call it only when the method exists.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT))
from v7.engine import v7_raw, normalize_js

eng = v7_raw()
REV = {j: g for g, j in eng.vocab.items()}
ann = [json.loads(l) for l in open(ROOT / "data/human_evidence_spans.jsonl", encoding="utf-8")]
rng = random.Random(42)


def phi_terms(text):
    s = normalize_js(text)
    counts = eng.grams(s)
    if not counts:
        return [], s
    v = {j: (1.0 + math.log(c)) * eng.idf[j] for j, c in counts.items()}
    nrm = math.sqrt(sum(x * x for x in v.values()))
    v = {j: x / nrm for j, x in v.items()}
    terms = sorted([(REV[j], eng.scam_coef[j] * v[j]) for j in v], key=lambda x: -x[1])
    out, used = [], [False] * len(s)
    for g, val in terms:
        idx = s.find(g)
        while idx >= 0:
            sp = range(idx, idx + len(g))
            if not any(used[k] for k in sp):
                for k in sp:
                    used[k] = True
                out.append((idx, idx + len(g), g, val))
                break
            idx = s.find(g, idx + 1)
    return out, s


def merge(terms, s, topk=30, gap=2):
    pos = sorted((st, en) for st, en, g, val in terms[:topk])
    if not pos:
        return []
    segs, cs, ce = [], *pos[0]
    for st, en in pos[1:]:
        if st <= ce + gap:
            ce = max(ce, en)
        else:
            segs.append((cs, ce))
            cs, ce = st, en
    segs.append((cs, ce))
    out = []
    for st, en in segs:
        tot = sum(val for s2, e2, g, val in terms if s2 >= st and e2 <= en)
        if tot > 0:
            out.append((st, en, tot))
    return sorted(out, key=lambda x: -x[2])


def iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union else 0.0


def prec(k, reps=50):
    model_p, rand_p, n = [], [], 0
    for row in ann:
        spans = [(h["start"], h["end"]) for h in row["spans"]]
        if not spans:
            continue
        terms, s = phi_terms(row["text"])
        segs = merge(terms, s)[:k]
        if not segs:
            continue
        n += 1
        hit = sum(1 for a, b, _ in segs if any(iou((a, b), h) >= 0.3 for h in spans))
        model_p.append(hit / k)
        rp = []
        for _ in range(reps):
            h2 = 0
            for a, b, _ in segs:
                L = b - a
                st = rng.randrange(0, max(1, len(s) - L))
                if any(iou((st, st + L), h) >= 0.3 for h in spans):
                    h2 += 1
            rp.append(h2 / k)
        rand_p.append(statistics.fmean(rp))
    return statistics.fmean(model_p), statistics.fmean(rand_p), n


print(f"{'口径':<24} {'模型 precision':>14} {'随机 precision':>14} {'差':>9}")
print("-" * 66)
for k in (1, 2, 3, 5):
    m, r, n = prec(k)
    print(f"{'片段 IoU≥0.3  precision@' + str(k):<24} {m:>14.3f} {r:>14.3f} {m-r:>+9.3f}  (n={n})")
