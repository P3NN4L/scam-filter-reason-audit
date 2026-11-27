# -*- coding: utf-8 -*-
"""Agreement between the model's top-k evidence and the human evidence spans,
next to two baselines that use no model.

Metric (agreement@k): for every scam message that has human spans, take the model's
top-k evidence spans. Each one counts as a hit if it overlaps a human span by at least
one character. The message's score is hits / k (missing spans count as misses), and
agreement@k is the mean over messages. k = 5 and 10.

Baselines:
  null-random    the same number of spans of the same lengths, placed uniformly at
                 random in the same message: mean and std over 100 repeats (seed 42).
                 This is an equal-budget comparison: random gets exactly what the
                 model gets.
  null-freqgram  the k most frequent vocabulary grams of the training corpus, placed at
                 their first occurrence in the message. Deterministic.

Usage:
  python tools/agreement.py --annotations data/human_evidence_spans.jsonl \
      --attributions results/model_evidence.jsonl --out results/agreement_and_floors

Output: <out>.json (everything), <out>.md (short summary) and <out>_intensity.png
(optional; skipped when matplotlib is missing or --no-plot is given).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
# In some environments (Colab, nbclient) stdout is a wrapper without reconfigure
# (ipykernel OutStream / StringIO): call it only when the method exists.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SEED = 42
KS = (5, 10)
N_REPS = 100
CORPUS = REPO / "v7" / "training" / "artifacts" / "corpus.jsonl"
FREQ_CACHE = REPO / "results" / "cache_gram_frequencies.json"


def load_jsonl(p):
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]


def overlap(a, b):
    """Number of characters shared by the half-open spans a and b."""
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def hit_topk(spans_attr, spans_human, k):
    """Hits among the top-k spans; a missing span counts as a miss. Returns (hits, k)."""
    hits = 0
    for s in spans_attr[:k]:
        if s.get("start") is None:
            continue
        if any(overlap((s["start"], s["end"]), (h["start"], h["end"])) >= 1 for h in spans_human):
            hits += 1
    return hits, k


def random_baseline(text, lengths, spans_human, rng):
    """Hit rate of random spans of the given lengths (one draw)."""
    hits = 0
    for L in lengths:
        L = max(1, min(L, len(text)))
        st = rng.randint(0, len(text) - L)
        if any(overlap((st, st + L), (h["start"], h["end"])) >= 1 for h in spans_human):
            hits += 1
    return hits / len(lengths) if lengths else 0.0


def corpus_topgrams(eng, topn=10):
    """Most frequent vocabulary grams of the whole corpus, counted after the engine's normalisation. Cached."""
    if FREQ_CACHE.exists():
        d = json.loads(FREQ_CACHE.read_text(encoding="utf-8"))
        if d.get("seed") == SEED:
            return d["grams"][:topn], d["counts"][:topn]
    import collections

    from v7 import engine as v7e

    cnt = collections.Counter()
    for r in load_jsonl(CORPUS):
        s = v7e.normalize_js(v7e.canonicalize(r["text"]))
        for j, c in eng.grams(s).items():
            cnt[j] += c
    rev = {j: g for g, j in eng.vocab.items()}
    ranked = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    grams = [rev[j] for j, _ in ranked]
    counts = [c for _, c in ranked]
    FREQ_CACHE.parent.mkdir(parents=True, exist_ok=True)
    FREQ_CACHE.write_text(json.dumps({"seed": SEED, "grams": grams, "counts": counts},
                                     ensure_ascii=False), encoding="utf-8")
    return grams[:topn], counts[:topn]


def freqgram_baseline(text, grams_k, spans_human, mapper):
    """Place each frequent gram at its first occurrence in the message and compare with the human spans."""
    from v7 import engine as v7e

    norm_s, sp, _align = mapper(text)
    hits = 0
    for g in grams_k:
        p = norm_s.find(v7e.normalize_js(v7e.canonicalize(g)))
        if p < 0 or p + len(g) - 1 >= len(sp):
            continue
        st = min(sp[q][0] for q in range(p, p + len(g)))
        en = max(sp[q][1] for q in range(p, p + len(g))) + 1
        if any(overlap((st, en), (h["start"], h["end"])) >= 1 for h in spans_human):
            hits += 1
    return hits / len(grams_k) if grams_k else 0.0


def intensity_stats(rows_attr, engine, field):
    """Distribution of the top-1..5 attribution strength, scam against normal."""
    out = {}
    for grp in ("scam", "normal"):
        vals = {d: [] for d in range(1, 6)}
        for rec, m in rows_attr:
            if m["label"] != grp:
                continue
            e = rec.get(engine)
            if not e:
                continue
            for i, t in enumerate(e.get("top", [])[:5], 1):
                if t.get(field) is not None:
                    vals[i].append(abs(t[field]))
        out[grp] = {f"top{d}": ({"n": len(vs), "mean": round(statistics.fmean(vs), 8),
                                 "median": round(statistics.median(vs), 8),
                                 "max": round(max(vs), 8)} if vs else None) for d, vs in vals.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description="Agreement between model evidence and human evidence, with random and frequency baselines")
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--attributions", required=True)
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.json / <out>.md / <out>_intensity.png)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()

    ann = {r["id"]: r for r in load_jsonl(a.annotations)}
    attr = [r for r in load_jsonl(a.attributions) if r["id"] in ann]
    # integrity check: every excerpt must match the message text character for character
    bad_excerpt = []
    for r in ann.values():
        for s in r.get("spans", []):
            if r["text"][s["start"]: s["end"]] != s["excerpt"]:
                bad_excerpt.append(r["id"])
    joined = [(rec, ann[rec["id"]]) for rec in attr]
    scam_rows = [(rec, m) for rec, m in joined if m["label"] == "scam" and m.get("spans")]
    weak_rows = [m for _, m in joined if m["label"] == "scam" and not m.get("spans")]
    norm_rows = [(rec, m) for rec, m in joined if m["label"] == "normal"]

    engines = [e for e in ("v7",) if any(e in rec for rec in attr)]

    # material for the frequency baseline (engine normalisation)
    from attribution import V7Attributor, build_norm_map

    v7a = V7Attributor()
    freq_grams, freq_counts = corpus_topgrams(v7a.eng, topn=max(KS))

    report = {"seed": SEED, "n_msgs": len(joined), "n_scam_with_spans": len(scam_rows),
              "n_weak_evidence": len(weak_rows), "n_normal": len(norm_rows),
              "excerpt_mismatches": bad_excerpt,
              "freqgram_top": freq_grams[:10], "freqgram_counts": freq_counts[:10],
              "engines": {}}

    for eng in engines:
        er = {}
        for k in KS:
            # agreement@k
            per_msg = []
            for rec, m in scam_rows:
                e = rec.get(eng) or {}
                h, kk = hit_topk(e.get("top", []), m["spans"], k)
                per_msg.append((rec["id"], h / kk))
            agree = round(statistics.fmean([x for _, x in per_msg]), 4) if per_msg else None
            # null-random (same length distribution, 100 repeats)
            rng = random.Random(SEED)
            rep_means = []
            for _ in range(N_REPS):
                rates = []
                for rec, m in scam_rows:
                    e = rec.get(eng) or {}
                    lens = [t["end"] - t["start"] for t in e.get("top", [])[:k]
                            if t.get("start") is not None]
                    if lens:
                        rates.append(random_baseline(m["text"], lens, m["spans"], rng))
                rep_means.append(statistics.fmean(rates) if rates else 0.0)
            # null-freqgram (deterministic)
            fg = [freqgram_baseline(m["text"], freq_grams[:k], m["spans"], build_norm_map)
                  for _, m in scam_rows]
            er[f"agreement@{k}"] = agree
            er[f"per_msg@{k}"] = {i: round(v, 4) for i, v in per_msg}
            er[f"null_random@{k}"] = {"mean": round(statistics.fmean(rep_means), 4),
                                      "std": round(statistics.pstdev(rep_means), 4)}
            er[f"null_freqgram@{k}"] = round(statistics.fmean(fg), 4) if fg else None
        # evidence on the normal messages
        f_int = intensity_stats(joined, eng, "phi") if eng == "v7" else intensity_stats(joined, eng, "dPCal")
        flagged = {}
        for rec, m in norm_rows:
            e = rec.get(eng) or {}
            if eng == "v7":
                flagged[rec["id"]] = {"pCal": e.get("pCal"), "band": e.get("band"),
                                      "whitelist": e.get("whitelist"),
                                      "top1_phi": e["top"][0]["phi"] if e.get("top") else None}
            else:
                flagged[rec["id"]] = {"pCal": e.get("pCal"),
                                      "top1_dPCal": e["top"][0]["dPCal"] if e.get("top") else None,
                                      "top1_dPRaw": e["top"][0].get("dPRaw") if e.get("top") else None}
        er["false_evidence_normals"] = flagged
        er["intensity"] = f_int
        report["engines"][eng] = er

    # ---- write ----
    out_json = Path(a.out + ".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    md = [f"# Agreement — {Path(a.annotations).name} x {Path(a.attributions).name}",
          f"seed={SEED} | msgs={len(joined)} (scam+spans {len(scam_rows)}, weak {len(weak_rows)}, normal {len(norm_rows)})",
          f"excerpt 校验：{'OK' if not bad_excerpt else 'MISMATCH ' + str(bad_excerpt)}", "",
          "| engine | agree@5 | rand@5 | freq@5 | agree@10 | rand@10 | freq@10 |",
          "|---|---|---|---|---|---|---|"]
    for eng in engines:
        er = report["engines"][eng]
        md.append(f"| {eng} | {er['agreement@5']} | {er['null_random@5']['mean']}±{er['null_random@5']['std']} "
                  f"| {er['null_freqgram@5']} | {er['agreement@10']} | {er['null_random@10']['mean']}±{er['null_random@10']['std']} "
                  f"| {er['null_freqgram@10']} |")
    md.append("")
    for eng in engines:
        er = report["engines"][eng]
        md.append(f"## {eng} 误报证据率（normal, spans=[]）")
        for rid, d in er["false_evidence_normals"].items():
            md.append(f"- {rid}: {json.dumps(d, ensure_ascii=False)}")
    md.append(f"\nnull-random: {N_REPS} reps, span 长度=该引擎真实 top-k 长度分布, 位置均匀; "
              f"null-freqgram: 全语料最高频 v7 词表 gram = {freq_grams[:5]}")
    Path(a.out + ".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    if not a.no_plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, len(engines), figsize=(9, 4))
            axes = [axes] if len(engines) == 1 else list(axes)
            fld_of = {"v7": "phi"}
            for ax, eng in zip(axes, engines):
                fld = fld_of[eng]
                data = {"scam": [], "normal": []}
                for rec, m in joined:
                    e = rec.get(eng) or {}
                    for t in e.get("top", [])[:5]:
                        if t.get(fld) is not None:
                            data[m["label"]].append(abs(t[fld]))
                for lbl, vals in data.items():
                    ax.hist(vals, bins=20, alpha=0.6, label=f"{lbl} (n={len(vals)})")
                ax.set_title(f"{eng}: |{fld}| top-5 distribution")
                ax.set_yscale("log")
                ax.legend()
            fig.tight_layout()
            fig.savefig(a.out + "_intensity.png", dpi=120)
            print(f"[plot] {a.out}_intensity.png")
        except Exception as e:  # noqa: BLE001
            print(f"[plot skipped] {type(e).__name__}: {str(e)[:120]}")
    print(f"[written] {out_json}")


if __name__ == "__main__":
    main()
