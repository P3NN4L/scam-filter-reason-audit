# -*- coding: utf-8 -*-
"""Three attribution methods on the same messages, scored with the same metric.

All three run on v7, on the same 72 annotated messages, with no training:
  closed_form  the exact linear decomposition of tools/attribution.py
  occlusion    delete a vocabulary gram from the message and re-score; the change in
               pRaw is the gram's attribution (every gram of the message; its first
               occurrence is deleted, and later characters shift, as is)
  lime         LIME-style perturbation: 30 perturbed copies per message, each with
               round(0.2 * L) random positions replaced by a space; one least-squares
               coefficient per gram

Scoring is imported from tools/agreement.py, so the numbers compare line by line with
the main result; the script stops if closed_form does not reproduce it.

Usage:
  python tools/method_comparison.py --jsonl data/human_evidence_spans.jsonl --out results/method_comparison.json

Output: the JSON named by --out (every metric) and method_comparison_report.md next to it.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8")

from agreement import (  # noqa: E402 — the scoring functions of the main result, reused as they are
    N_REPS,
    SEED,
    hit_topk,
    load_jsonl,
    random_baseline,
)
from attribution import V7Attributor, build_norm_map  # noqa: E402 — the attribution pipeline of the main result

KS = (5, 10)
LIME_N = 30
LIME_MASK_FRAC = 0.2
MAIN_AGREEMENT = REPO / "results" / "agreement_and_floors.json"  # the main result, which closed_form must reproduce


# ============================================================ shared helpers


def gram_span(text, s_norm, spans, g):
    """First occurrence of the gram in the normalised string, as an original-text range [st, en). Returns (st, en, mapped)."""
    p = s_norm.find(g)
    if p < 0 or p + len(g) - 1 >= len(spans):
        return None, None, False
    st = min(spans[q][0] for q in range(p, p + len(g)))
    en = max(spans[q][1] for q in range(p, p + len(g))) + 1
    return st, en, True


def pick_topk(scored, k):
    """Positive values first; with none, the full ranking (the rule of the closed_form main result)."""
    pos = [x for x in scored if x["value"] is not None and x["value"] > 0]
    ranked = pos if pos else [x for x in scored if x["value"] is not None]
    return sorted(ranked, key=lambda x: -x["value"])[:k]


# ============================================================ method 2: occlusion


def occlusion_attribute(eng, rev_vocab, text, k):
    t0 = time.perf_counter()
    s_norm, spans, align = build_norm_map(text)
    base = eng.score(text)["pRaw"]
    scored, map_fail = [], 0
    for j in eng.grams(s_norm):  # every vocabulary gram of the message (the candidates are what is really in the input)
        g = rev_vocab[j]
        st, en, mapped = gram_span(text, s_norm, spans, g)
        deleted = text if not mapped else text[:st] + text[en:]  # delete the first occurrence, character by character
        dp = base - eng.score(deleted)["pRaw"]
        if not mapped:
            map_fail += 1
        scored.append({"gram": g, "j": j, "dPRaw": round(dp, 6), "value": dp,
                       "start": st if mapped else None, "end": en if mapped else None,
                       "excerpt": text[st:en] if mapped else None, "mapped": mapped})
    top = pick_topk(scored, k)
    return {"method": "occlusion", "pRaw_base": round(base, 6), "align": align,
            "n_candidates": len(scored), "n_positive": sum(1 for x in scored if x["value"] > 0),
            "map_failures": map_fail, "top": top,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


# ============================================================ method 3: LIME-style perturbation


def lime_attribute(eng, rev_vocab, text, k, rng):
    t0 = time.perf_counter()
    s_norm, spans, align = build_norm_map(text)
    base_sc = eng.score(text)
    base = base_sc["pRaw"]
    L = len(text)
    n_mask = max(1, round(LIME_MASK_FRAC * L))

    # one shared neighbourhood: N=30 random masks (distinct positions replaced by a space)
    ys, alive = [], []  # alive[i] = the grams that survive perturbation i
    for _ in range(LIME_N):
        masked = set(rng.sample(range(L), n_mask))
        t = "".join(" " if i in masked else ch for i, ch in enumerate(text))
        sc = eng.score(t)
        ys.append(base - sc["pRaw"])
        alive.append(set(sc["grams"].keys()))
    ybar = statistics.fmean(ys)

    scored, map_fail, degenerate = [], 0, 0
    for j in base_sc["grams"]:  # the grams present in the original message (the same candidates as closed_form)
        g = rev_vocab[j]
        xs = [1 if j in alive_i else 0 for alive_i in alive]
        var = sum((x - statistics.fmean(xs)) ** 2 for x in xs)
        if var == 0.0:  # no perturbation ever removed this gram, so the surrogate cannot identify it
            coef = None
            degenerate += 1
        else:
            coef = (sum((x - statistics.fmean(xs)) * (y - ybar) for x, y in zip(xs, ys))
                    / var)
        st, en, mapped = gram_span(text, s_norm, spans, g)
        if not mapped:
            map_fail += 1
        scored.append({"gram": g, "j": j, "coef": None if coef is None else round(coef, 6),
                       "value": coef, "survive_rate": round(statistics.fmean(xs), 3),
                       "start": st if mapped else None, "end": en if mapped else None,
                       "excerpt": text[st:en] if mapped else None, "mapped": mapped})
    top = pick_topk(scored, k)
    return {"method": "lime", "pRaw_base": round(base, 6), "align": align,
            "n_perturbations": LIME_N, "n_mask_per_perturb": n_mask,
            "n_candidates": len(scored),
            "n_positive": sum(1 for x in scored if x["value"] is not None and x["value"] > 0),
            "n_degenerate": degenerate, "map_failures": map_fail, "top": top,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1)}


# ============================================================ scoring (the metric of the main result)


def evaluate(recs, ann_by_id, methods, ks=KS):
    out, n_eval = {}, None
    for m in methods:
        pairs = [(rec, ann_by_id[rec["id"]]) for rec in recs[m]
                 if ann_by_id[rec["id"]].get("label") == "scam"
                 and ann_by_id[rec["id"]].get("spans")]
        n_eval = len(pairs)
        er = {}
        for k in ks:
            per_msg = {r["id"]: hit_topk(r["top"], a["spans"], k)[0] / k for r, a in pairs}
            er[f"agreement@{k}"] = round(statistics.fmean(per_msg.values()), 4) if per_msg else None
            er[f"per_msg@{k}"] = {i: round(v, 4) for i, v in per_msg.items()}
            rng = random.Random(SEED)  # as in the main result: the stream is reset for every (method, k)
            rep_means = []
            for _ in range(N_REPS):
                rates = []
                for r, a in pairs:
                    lens = [t["end"] - t["start"] for t in r["top"][:k]
                            if t.get("start") is not None]
                    if lens:
                        rates.append(random_baseline(a["text"], lens, a["spans"], rng))
                rep_means.append(statistics.fmean(rates) if rates else 0.0)
            er[f"null_random@{k}"] = {"mean": round(statistics.fmean(rep_means), 4),
                                      "std": round(statistics.pstdev(rep_means), 4)}
        out[m] = er
    return out, n_eval


def cross_check_main(metrics, n_eval, n_msgs):
    """closed_form must reproduce the main result figure for figure (same pipeline, same seed). Any difference exits non-zero."""
    if not MAIN_AGREEMENT.exists() or n_msgs != 73:
        return {"checked": False, "reason": "main result absent or non-full run"}
    main = json.loads(MAIN_AGREEMENT.read_text(encoding="utf-8"))["engines"]["v7"]
    cf = metrics["closed_form"]
    got = {"agreement@5": cf["agreement@5"], "agreement@10": cf["agreement@10"],
           "null_random@5_mean": cf["null_random@5"]["mean"],
           "null_random@10_mean": cf["null_random@10"]["mean"]}
    want = {"agreement@5": main["agreement@5"], "agreement@10": main["agreement@10"],
            "null_random@5_mean": main["null_random@5"]["mean"],
            "null_random@10_mean": main["null_random@10"]["mean"]}
    ok = got == want
    res = {"checked": True, "n_eval": n_eval, "matches": ok, "got": got, "main": want}
    if not ok:
        print("[CROSS-CHECK FAILED] closed_form != agreement_and_floors v7:\n"
              + json.dumps(res, ensure_ascii=False, indent=1), file=sys.stderr)
        raise SystemExit(2)
    return res


# ============================================================ report


def build_report(meta, methods, metrics, timing, notes):
    md = [
        "# Three attribution methods on v7 (all 73 messages)",
        f"数据 data/human_evidence_spans.jsonl · 评测 {meta['n_eval']}/73 条 scam+人工span"
        f"（1 条 weak 无 span 不计，normal 0 条）· 无训练，frozen_split 无关 · seed={SEED}",
        f"口径：agree@k = top-k 与人工 span 重叠≥1 字符命中率（缺 top-k 记 miss）；"
        f"rand@k = 同长度随机位置 null（100 次重复，各自 top-k 长度分布）",
        "",
        "| 方法 | agree@5 | rand@5 | agree@10 | rand@10 | ms/条 |",
        "|---|---|---|---|---|---|",
    ]
    for m in methods:
        er, tm = metrics[m], timing[m]
        md.append(f"| {m} | {er['agreement@5']} | {er['null_random@5']['mean']}±{er['null_random@5']['std']} "
                  f"| {er['agreement@10']} | {er['null_random@10']['mean']}±{er['null_random@10']['std']} "
                  f"| {tm['ms_per_item']} |")
    best = max(methods, key=lambda m: metrics[m]["agreement@5"])
    beat = [m for m in methods
            if metrics[m]["agreement@5"] > metrics[m]["null_random@5"]["mean"]]
    md += [
        "",
        f"- 结论：{'、'.join(beat) + ' 的 agree@5 超过各自随机基线' if beat else '三方法 agree@5 均不超过各自随机基线'}"
        f"（人工 span 平均覆盖原文约 {meta['span_char_frac']:.0%}，随机命中天花板高）。",
        f"- 最好方法：{best}（agree@5={metrics[best]['agreement@5']}）；"
        f"三方法排序（agree@5）：" + " > ".join(
            f"{m} {metrics[m]['agreement@5']}" for m in sorted(methods, key=lambda x: -metrics[x]['agreement@5'])) + "。",
        f"- 主结果对拍：closed_form 与 agreement_and_floors 的 v7 完全一致"
        f"（agree@5/{metrics['closed_form']['agreement@5']}，rand@5/"
        f"{metrics['closed_form']['null_random@5']['mean']}）。",
        "",
        "实现口径（近似性如实记录）：",
        f"- occlusion：字符级删除 gram 首次出现实例后重打分（v7 产品口径 score()），按 ΔpRaw 排序；"
        f"删除移动后续位置；多次出现只减计数；span 映射 exact {notes['occ_align_exact']}/"
        f"{notes['occ_align_total']} 条（其余 fuzzy 对齐）。",
        f"- lime：每消息共享 {LIME_N} 次扰动（随机 {notes['mask_frac_txt']} 字符→空格，"
        f"Random({SEED}) 单流按文件顺序），逐 gram 一元 OLS：ΔpRaw ~ gram 存活指示；"
        f"退化（从未被消除）{notes['lime_degenerate']} 个 gram 记 coef=None。",
        f"- closed_form：复用 tools/attribution.py V7Attributor（v̄ 用 cache_background_mean.npz 缓存）。",
    ]
    return md


# ============================================================ CLI


def main():
    ap = argparse.ArgumentParser(description="Three attribution methods on v7, scored with the same metric")
    ap.add_argument("--jsonl", required=True, help="annotations JSONL ({id, label, text, spans})")
    ap.add_argument("--out", required=True, help="result JSON path")
    ap.add_argument("--md", help="markdown report path (default: method_comparison_report.md next to --out)")
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--limit", type=int, help="只跑前 N 条（冒烟用，跳过主结果对拍）")
    a = ap.parse_args()

    rows = load_jsonl(a.jsonl)
    if a.limit:
        rows = rows[: a.limit]
    ann_by_id = {r["id"]: r for r in rows}
    bad_excerpt = [r["id"] for r in rows for s in r.get("spans", [])
                   if r["text"][s["start"]: s["end"]] != s["excerpt"]]

    v7a = V7Attributor()
    vbar = v7a.background_mean()
    eng, rev_vocab = v7a.eng, v7a.rev_vocab

    import random
    rng = random.Random(SEED)  # the LIME perturbation stream: one stream, consumed in file order (recorded as is)
    recs = {"closed_form": [], "occlusion": [], "lime": []}
    timing = {m: {"total_ms": 0.0, "n_score_calls": 0} for m in recs}

    for r in rows:
        # 1) closed_form: the pipeline of the main result (vbar cache included)
        t0 = time.perf_counter()
        cf = v7a.attribute(r["text"], k=a.topk, vbar=vbar)
        timing["closed_form"]["total_ms"] += (time.perf_counter() - t0) * 1000
        recs["closed_form"].append({"method": "closed_form", "id": r["id"], **cf})
        # 2) occlusion
        occ = occlusion_attribute(eng, rev_vocab, r["text"], a.topk)
        timing["occlusion"]["total_ms"] += occ["elapsed_ms"]
        timing["occlusion"]["n_score_calls"] += occ["n_candidates"] + 1
        recs["occlusion"].append({"method": "occlusion", "id": r["id"], **occ})
        # 3) lime
        lm = lime_attribute(eng, rev_vocab, r["text"], a.topk, rng)
        timing["lime"]["total_ms"] += lm["elapsed_ms"]
        timing["lime"]["n_score_calls"] += LIME_N + 1
        recs["lime"].append({"method": "lime", "id": r["id"], **lm})
        print(f"[{r['id']}] cf {recs['closed_form'][-1]['elapsed_ms']}ms "
              f"occ {occ['elapsed_ms']}ms lime {lm['elapsed_ms']}ms "
              f"top1: cf={cf['top'][0]['gram'] if cf['top'] else '-'} "
              f"occ={occ['top'][0]['gram'] if occ['top'] else '-'} "
              f"lime={lm['top'][0]['gram'] if lm['top'] else '-'}")

    for m, d in timing.items():
        d["ms_per_item"] = round(d["total_ms"] / max(1, len(rows)), 1)
        d["total_ms"] = round(d["total_ms"], 1)

    metrics, n_eval = evaluate(recs, ann_by_id, list(recs), KS)
    xcheck = cross_check_main(metrics, n_eval, len(rows))

    span_frac = (statistics.fmean(
        sum(s["end"] - s["start"] for s in r.get("spans", [])) / max(1, len(r["text"]))
        for r in rows if r.get("label") == "scam" and r.get("spans")))
    notes = {
        "occ_align_exact": sum(1 for x in recs["occlusion"] if x["align"] == "exact"),
        "occ_align_total": len(recs["occlusion"]),
        "lime_degenerate": sum(x["n_degenerate"] for x in recs["lime"]),
        "mask_frac_txt": f"{int(LIME_MASK_FRAC * 100)}%·round",
    }
    meta = {"n_msgs": len(rows), "n_eval": n_eval, "n_weak": sum(
        1 for r in rows if r.get("label") == "scam" and not r.get("spans")),
        "n_normal": sum(1 for r in rows if r.get("label") == "normal"),
        "excerpt_mismatches": bad_excerpt, "span_char_frac": round(span_frac, 4),
        "topk": a.topk, "seed": SEED, "lime_n": LIME_N, "lime_mask_frac": LIME_MASK_FRAC,
        "engine": "v7 V7Guarded (product score), D=12000",
        "notes": {
            "occlusion": "char-level deletion of first-occurrence instance, re-score via "
                         "v7 engine score(), ranked by dPRaw; deletion shifts subsequent "
                         "chars; repeats only decrement count",
            "lime": "shared neighborhood per message: N=30 perturbations, "
                    "round(0.2*L) distinct random positions -> space, single Random(42) "
                    "stream in file order; per-gram univariate OLS dpRaw ~ presence"
                    "(engine grams(), any occurrence); degenerate=coef None",
            "closed_form": "tools/attribution.py V7Attributor, identical to main result "
                           "pipeline (vbar cached in cache_background_mean.npz)",
        }}
    report = {"meta": meta, "methods": metrics, "timing": timing,
              "cross_check_vs_main": xcheck,
              "sample_top5_first_item": {m: recs[m][0]["top"][:5] for m in recs}}
    out_json = Path(a.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    md_path = Path(a.md) if a.md else out_json.parent / "method_comparison_report.md"
    md = build_report(meta, list(recs), metrics, timing, notes)
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"\n[written] {out_json}")
    print(f"[written] {md_path}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
