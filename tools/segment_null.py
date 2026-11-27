# -*- coding: utf-8 -*-
"""Segment-level check: model segments against random segments.

The attribution grams are merged into segments (the top 30 grams, gaps of up to 2
characters joined). A segment hits if a human span covers at least 30% of it. The
random baseline uses segments of the same lengths, placed uniformly. Only if the model
segments hit clearly more often than random ones does the explanation carry information.

Reads data/human_evidence_spans.jsonl. Prints a table; writes nothing.

  python tools/segment_null.py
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
    terms = [(REV[j], eng.scam_coef[j] * v[j]) for j in v]
    terms.sort(key=lambda x: -x[1])
    out, used = [], [False] * len(s)
    for g, val in terms:
        idx = s.find(g)
        while idx >= 0:
            span = range(idx, idx + len(g))
            if not any(used[k] for k in span):
                for k in span:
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


def ov(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def covered(seg, spans, thr=0.3):
    return any(ov(seg, (h["start"], h["end"])) >= thr * (seg[1] - seg[0]) for h in spans)


def eval_level(k, reps=100):
    model_hits = rand_hits = n = 0
    rand_rates = []
    for row in ann:
        spans = row["spans"]
        if not spans:
            continue
        terms, s = phi_terms(row["text"])
        segs = merge(terms, s)[:k]
        if not segs:
            continue
        n += 1
        model_hits += 1 if any(covered((a, b), spans) for a, b, _ in segs) else 0
        lengths = [(b - a) for a, b, _ in segs]
        reps_hit = 0
        for _ in range(reps):
            ok = False
            for L in lengths:
                st = rng.randrange(0, max(1, len(s) - L))
                if covered((st, st + L), spans):
                    ok = True
                    break
            reps_hit += 1 if ok else 0
        rand_rates.append(reps_hit / reps)
    return model_hits, n, statistics.fmean(rand_rates), statistics.pstdev(rand_rates)


print(f"{'口径':<28} {'模型命中率':>10} {'随机片段':>10} {'差':>9}")
print("-" * 62)
for k in (1, 2, 3, 5):
    mh, n, rm, rs = eval_level(k)
    if n:
        print(f"{'片段级 top-' + str(k):<28} {mh/n:>10.3f} {rm:>10.3f} {mh/n-rm:>+9.3f}  (n={n})")

# for reference: how much of the text the human spans cover
cov = []
for row in ann:
    if not row["spans"]:
        continue
    t = row["text"]
    c = sum(h["end"] - h["start"] for h in row["spans"])
    cov.append(c / max(1, len(t)))
print(f"\n参考：人工证据 span 平均覆盖原文 {statistics.fmean(cov)*100:.1f}% 的字符")
print("（覆盖率高 ⇒ 随机片段也容易命中，所以必须看'模型 − 随机'的差）")
