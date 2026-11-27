# -*- coding: utf-8 -*-
"""Closed-form attribution for the v7 filter.

v7 is a linear model, so the contribution of every feature is exact. For feature j:
    phi_j = scam_coef[j] * (v_j - vbar_j)
where v is the message's feature vector (sublinear tf x idf, L2-normalised), vbar is
the mean vector of 400 normal messages sampled from the training corpus (seed 42) and
scam_coef is the sum of the non-normal class coefficients. The grams with the largest
positive phi are mapped back to their first occurrence in the original text.

Usage:
  python tools/attribution.py --text "message text" --topk 10
  python tools/attribution.py --jsonl data/human_evidence_spans.jsonl --out results/model_evidence.jsonl

Output: one JSON object per line, {id, label, text, v7: {pCal, pRaw, band, topType,
top: [{gram, phi, start, end}]}}. The scores are the shipped configuration's (cleaning
step built in, whitelist applied).
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# In some environments (Colab, nbclient) stdout is a wrapper without reconfigure
# (ipykernel OutStream / StringIO): call it only when the method exists.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
CORPUS = REPO / "v7" / "training" / "artifacts" / "corpus.jsonl"
EXP_DIR = REPO / "results"
BG_CACHE = EXP_DIR / "cache_background_mean.npz"
BG_N = 400

# ============================================================ closed-form attribution


def _js_ws_char(ch: str) -> bool:
    """True for one whitespace character under the ECMAScript semantics of the engine (the class stripped by engine.normalize_js, JS_WS in v7/engine.py)."""
    return bool(re.fullmatch(r"[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]", ch))


def build_norm_map(text: str):
    """Map the original text to the engine's normalised string, character by character.

    Returns (norm_s, spans, align). norm_s equals the engine's
    normalize_js(canonicalize(text)); spans[i] is the range of original code points
    (orig_start, orig_end, inclusive) behind character i of the normalised string.
    align is 'exact' when every character can be followed, and 'fuzzy' when a
    cross-character NFKC composition forces a difflib alignment.
    """
    from v7 import engine as v7e

    # 1) canonicalize, character by character (REMOVE drops a character; SPACE_MAP, the full-width fold and lowercasing are 1:1)
    canon_pairs = []  # (canon_char, orig_idx)
    for i, ch in enumerate(text):
        c = v7e.canonicalize(ch)
        if c:
            canon_pairs.append((c, i))
    canon = "".join(c for c, _ in canon_pairs)

    # 2) NFKC and lowercase, expanded character by character; 3) strip ECMAScript whitespace
    pieces = []  # (expansion_str, orig_idx)
    for c, oi in canon_pairs:
        pieces.append((unicodedata.normalize("NFKC", c).lower(), oi))
    norm_parts, spans = [], []
    for exp, oi in pieces:
        for ch in exp:
            if _js_ws_char(ch):
                continue
            norm_parts.append(ch)
            spans.append((oi, oi))
    composed = "".join(norm_parts)
    engine_s = v7e.normalize_js(v7e.canonicalize(text))
    if composed == engine_s:
        return engine_s, spans, "exact"

    # fallback alignment: line the composed string up with the engine's, block by block; a mismatched block takes the envelope of the original characters
    sm = difflib.SequenceMatcher(a=composed, b=engine_s, autojunk=False)
    aligned = []
    fuzzy_blocks = 0
    ci = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            aligned.extend(spans[i1:i2])
            ci = max(ci, i2)
        else:
            blk = spans[i1:i2] or ([spans[min(ci, len(spans) - 1)]] * (j2 - j1) if spans else [])
            if i1 < i2:
                env = (min(s for s, _ in spans[i1:i2]), max(e for _, e in spans[i1:i2]))
            elif aligned:
                env = aligned[-1]
            else:
                env = (0, max(0, len(text) - 1))
            aligned.extend([env] * (j2 - j1))
            fuzzy_blocks += 1
    return engine_s, aligned[: len(engine_s)], "fuzzy" if fuzzy_blocks else "exact"


class V7Attributor:
    def __init__(self):
        from v7 import engine as v7e

        self.eng = v7e.v7()  # shipped configuration (cleaning step built in); report its whitelist/band
        self.rev_vocab = {j: g for g, j in self.eng.vocab.items()}

    # ---- background mean ----
    def background_mean(self, refresh=False):
        import numpy as np

        if BG_CACHE.exists() and not refresh:
            z = np.load(BG_CACHE, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            st = CORPUS.stat()
            if meta["seed"] == SEED and meta["n"] == BG_N and meta["corpus_size"] == st.st_size:
                return z["vbar"].astype(float)
        rows = [json.loads(l) for l in io.open(CORPUS, encoding="utf-8") if l.strip()]
        normals = [r["text"] for r in rows if r.get("label") == "normal"]
        rng = random.Random(SEED)
        sample = rng.sample(normals, BG_N)
        D = len(self.eng.idf)
        acc = [0.0] * D
        for t in sample:
            s, counts = self._vec(t)
            if counts is None:
                continue
            v = self._unit(s, counts)
            for j, x in enumerate(v):
                if x != 0.0:
                    acc[j] += x
        vbar = [a / BG_N for a in acc]
        EXP_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            BG_CACHE,
            vbar=np.asarray(vbar, dtype=np.float64),
            meta=json.dumps({"seed": SEED, "n": BG_N, "source": str(CORPUS),
                             "corpus_size": CORPUS.stat().st_size}),
        )
        return vbar

    def _vec(self, text):
        from v7 import engine as v7e

        s = v7e.normalize_js(v7e.canonicalize(text))
        counts = self.eng.grams(s)
        if not counts:
            return s, None
        return s, counts

    def _unit(self, s, counts):
        v = [0.0] * len(self.eng.idf)
        for j, c in counts.items():
            v[j] = (1.0 + math.log(c)) * self.eng.idf[j]
        nrm = math.sqrt(sum(x * x for x in v))
        return [x / nrm for x in v] if nrm > 0 else v

    # ---- attribution ----
    def attribute(self, text: str, k: int = 10, vbar=None):
        t0 = time.perf_counter()
        if vbar is None:
            vbar = self.background_mean()
        score = self.eng.score(text)  # the shipped configuration's score, whitelist cap included
        s, counts = self._vec(text)
        res = {"pCal": score["pCal"], "pRaw": score["pRaw"], "band": score["band"],
               "topType": score.get("topType"), "whitelist": score.get("whitelist", []),
               "map_align": None, "top": [], "map_failures": 0}
        if counts is None:
            res["note"] = "empty-vector (no vocab gram hit)"
            return res
        v = self._unit(s, counts)
        norm_s, spans, align = build_norm_map(text)
        assert norm_s == s, "norm map disagrees with engine vectorization"
        res["map_align"] = align
        phis = []
        for j, x in enumerate(v):
            if x != 0.0:
                phis.append((self.eng.scam_coef[j] * (x - vbar[j]), j, x))
        phis.sort(key=lambda t: -t[0])
        pos = [p for p in phis if p[0] > 0]
        ranked = pos if pos else phis
        for phi, j, x in ranked[:k]:
            g = self.rev_vocab[j]
            p = s.find(g)  # first occurrence, in the normalised string
            item = {"gram": g, "j": j, "phi": round(phi, 6), "v_j": round(x, 6),
                    "vbar_j": round(vbar[j], 6), "coef": round(self.eng.scam_coef[j], 6),
                    "start": None, "end": None, "excerpt": None, "mapped": False}
            if p >= 0 and p + len(g) - 1 < len(spans):
                st = min(sp[0] for sp in spans[p: p + len(g)])
                en = max(sp[1] for sp in spans[p: p + len(g)])
                item.update(start=st, end=en + 1, excerpt=text[st: en + 1], mapped=True)
            else:
                res["map_failures"] += 1
            res["top"].append(item)
        res["n_positive_feats"] = len(pos)
        res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return res


# ============================================================ CLI


def run_message(v7a: V7Attributor, row, k: int, vbar=None):
    text = row["text"]
    out = {"id": row.get("id"), "label": row.get("label"), "text": text}
    out["v7"] = v7a.attribute(text, k=k, vbar=vbar)
    return out


def fmt_char_span(text, st, en):
    if st is None:
        return "«unmapped»"
    return f"[{st}:{en}] {text[st: en]!r}"


def pretty(rec):
    lines = [f"== {rec['id']} ({rec.get('label')}) {rec['text']}"]
    v7r = rec.get("v7", {})
    lines.append(f"[v7] pCal={v7r.get('pCal'):.4f} pRaw={v7r.get('pRaw'):.4f} band={v7r.get('band')} "
                 f"topType={v7r.get('topType')} wl={v7r.get('whitelist')} align={v7r.get('map_align')} "
                 f"({v7r.get('elapsed_ms')}ms)")
    for i, t in enumerate(v7r.get("top", []), 1):
        lines.append(f"  {i:2d}. φ={t['phi']:+.4f} gram={t['gram']!r:14} → {fmt_char_span(rec['text'], t['start'], t['end'])}"
                     + ("" if t["mapped"] else "  (map failed)"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Closed-form attribution on v7")
    ap.add_argument("--text", help="single message text")
    ap.add_argument("--jsonl", help="batch mode: JSONL with {id, text[, label]} on each line")
    ap.add_argument("--out", help="output attribution JSONL path (default: stdout)")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--refresh-bg", action="store_true")
    a = ap.parse_args()
    if not a.text and not a.jsonl:
        ap.error("need --text or --jsonl")

    v7a = V7Attributor()
    vbar = v7a.background_mean(refresh=a.refresh_bg)

    rows = ([{"id": "adhoc-1", "text": a.text}] if a.text
            else [json.loads(l) for l in io.open(a.jsonl, encoding="utf-8") if l.strip()])
    outs = []
    for row in rows:
        rec = run_message(v7a, row, k=a.topk, vbar=vbar)
        outs.append(rec)
        print(pretty(rec))
        print()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with io.open(a.out, "w", encoding="utf-8") as f:
            for rec in outs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[written] {a.out} ({len(outs)} records)")


if __name__ == "__main__":
    main()
