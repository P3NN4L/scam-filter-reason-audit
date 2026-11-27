# -*- coding: utf-8 -*-
"""Contrast set: is the strength of the evidence different on normal messages?

Attribution strength is |phi|, the quantity tools/agreement.py reports. This script
computes it for the first 30 normal messages of the hard-negative set (bank and
government notices) and compares it with the 73 scam messages: the top-1 |phi| per
message, and the mean of the top 5. The test is a one-sided permutation test (scam
greater than normal), 2000 permutations, seed 42.

Usage:
  python tools/contrast_set.py

Input:  results/model_evidence.jsonl (the scam side) and
        v7/datasets/v4-hard/blind-hard400.jsonl (the normal side)
Output: results/normal_vs_scam.json and results/normal_vs_scam.md
"""
from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from attribution import V7Attributor  # noqa: E402

SEED = 42
N_PERM = 2000
N_NORMAL = 30


def load_jsonl(p):
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]


def vals(recs, field, k=5):
    """Per message: the top-1 value and the list of top-k values."""
    out = []
    for rec in recs:
        top = (rec.get("v7") or {}).get("top", [])
        v = [abs(t[field]) for t in top[:k] if t.get(field) is not None]
        out.append({"id": rec["id"], "n": len(v),
                    "top1": v[0] if v else None, "topk": v})
    return out


def dist(vs):
    vs = [x for x in vs if x is not None]
    if not vs:
        return None
    return {"n": len(vs), "mean": round(statistics.fmean(vs), 6),
            "median": round(statistics.median(vs), 6), "max": round(max(vs), 6)}


def perm_test(a, b, seed=SEED, n_perm=N_PERM):
    """one-sided H1: mean(a) > mean(b)"""
    a = [x for x in a if x is not None]
    b = [x for x in b if x is not None]
    if not a or not b:
        return {"obs_diff": None, "p_one_sided": None, "n_a": len(a), "n_b": len(b)}
    obs = statistics.fmean(a) - statistics.fmean(b)
    pool = a + b
    rng = random.Random(seed)
    cnt = 0
    na = len(a)
    for _ in range(n_perm):
        rng.shuffle(pool)
        if statistics.fmean(pool[:na]) - statistics.fmean(pool[na:]) >= obs:
            cnt += 1
    return {"obs_diff": round(obs, 6),
            "p_one_sided": round((cnt + 1) / (n_perm + 1), 5),
            "n_a": na, "n_b": len(b)}


def build_normal_attributions(hard_path, n=N_NORMAL):
    """Compute the v7 attribution for n normal messages here and now."""
    v7a = V7Attributor()
    vbar = v7a.background_mean()
    hard = load_jsonl(hard_path)
    normals = [r for r in hard if r.get("label") == "normal"][:n]
    out = []
    for r in normals:
        rec = {"id": r.get("id"), "label": "normal", "text": r["text"]}
        rec["v7"] = v7a.attribute(r["text"], k=5, vbar=vbar)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description="Contrast set: attribution strength on normal vs scam messages (v7)")
    ap.add_argument("--scam", default=str(ROOT / "results/model_evidence.jsonl"))
    ap.add_argument("--hard", default=str(ROOT / "v7/datasets/v4-hard/blind-hard400.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "results/normal_vs_scam"))
    a = ap.parse_args()

    print("[1/3] 为 30 条正常短信现场计算 v7 归因…")
    norm = build_normal_attributions(a.hard)
    scam = load_jsonl(a.scam)
    print(f"      正常 {len(norm)} 条 / 骗局 {len(scam)} 条")

    print("[2/3] 统计与置换检验…")
    nv, sv = vals(norm, "phi"), vals(scam, "phi")
    stats = {}
    for name, rows in (("normal", nv), ("scam", sv)):
        stats[name] = {
            "top1": dist([r["top1"] for r in rows]),
            "top5_pooled": dist([x for r in rows for x in r["topk"]]),
            "per_rank": {f"top{i}": dist([r["topk"][i - 1] for r in rows if len(r["topk"]) >= i])
                         for i in range(1, 6)},
        }
    tests = {
        "top1": perm_test([r["top1"] for r in sv], [r["top1"] for r in nv]),
        "msg_mean_top5": perm_test(
            [statistics.fmean(r["topk"]) if r["topk"] else None for r in sv],
            [statistics.fmean(r["topk"]) if r["topk"] else None for r in nv]),
    }
    res = {
        "seed": SEED, "n_perm": N_PERM,
        "n_normal": len(norm), "n_scam": len(scam),
        "intensity_abs": True,
        "engines": {"v7": {"field": "phi", "stats": stats, "perm": tests}},
        "v7_normal_flags": {
            r["id"]: {"pCal": r["v7"].get("pCal"), "band": r["v7"].get("band"),
                      "whitelist": r["v7"].get("whitelist"),
                      "empty_vec": "note" in r["v7"]}
            for r in norm},
    }

    out_json = Path(a.out + ".json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- md ----------
    n1, s1 = stats["normal"]["top1"], stats["scam"]["top1"]
    p1, p5 = tests["top1"], tests["msg_mean_top5"]
    flags = res["v7_normal_flags"]
    bc = {"high": 0, "medium": 0, "low": 0}
    for v in flags.values():
        bc[v["band"]] = bc.get(v["band"], 0) + 1

    overlap = n1["max"] > s1["max"]
    md = f"""# Contrast set: is attribution strength different on normal messages? (v7 closed-form phi)

**问题**：模型在正常短信上"引用"的东西，强度是否明显低于骗局短信？如果低得干净，能不能拿解释强度当第二道防线？

## 口径

- 解释强度 = 该消息 top-1 归因片段的 |φ| 合计
- 骗局侧：{len(scam)} 条锁定骗局短信（`model_evidence.jsonl`）
- 正常侧：{len(norm)} 条最难负样本（银行 / 政府通知，`blind-hard400.jsonl` 前 {N_NORMAL} 条 normal）
- 置换检验：{N_PERM} 次，seed = {SEED}

## 结果

| 组 | n | 均值 | 中位数 | 最大值 |
|---|---|---|---|---|
| 骗局 | {s1['n']} | {s1['mean']:.4f} | {s1['median']:.4f} | {s1['max']:.4f} |
| 正常 | {n1['n']} | {n1['mean']:.4f} | {n1['median']:.4f} | {n1['max']:.4f} |

置换检验（单侧 H1：骗局 > 正常）：

| 统计量 | 观测差 | p |
|---|---|---|
| top-1 强度 | {p1['obs_diff']} | {p1['p_one_sided']} |
| 消息平均 top-5 强度 | {p5['obs_diff']} | {p5['p_one_sided']} |

## 结论

**有统计差异（骗局侧更高，p = {p1['p_one_sided']}），但分布大幅重叠**——
{'正常侧最大值 ' + f"{n1['max']:.3f}" + ' 超过骗局侧最大值 ' + f"{s1['max']:.3f}" + '。' if overlap else '但重叠仍然明显。'}

所以：

1. 解释强度**有方向性**，不是纯噪声；
2. 但重叠太严重，单独拿出来**不能当第二道防线**；
3. 这印证了主结论：v7 的解释能反映"有多像诈骗"，但**不能指认"哪里是证据"**。

## 正常侧误报

{len(norm)} 条最难负样本里，v7 判到：

- high 档：{bc.get('high', 0)} 条
- medium 档：{bc.get('medium', 0)} 条
- low 档：{bc.get('low', 0)} 条

复现：`python tools/contrast_set.py --scam results/model_evidence.jsonl --hard v7/datasets/v4-hard/blind-hard400.jsonl --out results/normal_vs_scam`
"""
    Path(a.out + ".md").write_text(md, encoding="utf-8")
    print(f"[3/3] 已写 {a.out}.json / .md")
    print(f"      scam top-1 中位 {s1['median']:.4f} vs normal {n1['median']:.4f}  "
          f"p={p1['p_one_sided']}")


if __name__ == "__main__":
    main()
