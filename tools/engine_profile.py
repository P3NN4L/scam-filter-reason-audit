# -*- coding: utf-8 -*-
"""The filter in numbers.

Prints, in six sections: the size of the model, the training corpus, the detection
figures recorded at training time (repeated as recorded, not re-run), the 20-message
HK-ScamBench v1 (re-run here), the 5,000-message hard-negative set broken down by
genre (re-run here), and how often the whitelist fires on the scam side of the
training corpus. "Flagged" means pCal >= 0.35; "high" and "low" are the engine's own
bands. Ratios from small samples come with a 95% Wilson interval.

  python tools/engine_profile.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL = ROOT / "v7" / "models" / "radar.json"
CORPUS = ROOT / "v7" / "training" / "artifacts" / "corpus.jsonl"
HARD = ROOT / "v7" / "datasets" / "v4-hard" / "blind-hard400.jsonl"
BENCH = ROOT / "data" / "hk_scambench_v1.jsonl"

FLAG = 0.35          # benchmark protocol: pCal >= 0.35 counts as "flagged"


def wilson(k, n, z=1.96):
    """95% Wilson interval for a ratio."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / n:.1%}  95% CI [{lo:.1%}, {hi:.1%}]"


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def main():
    from v7.engine import v7_raw

    model = json.loads(MODEL.read_text(encoding="utf-8"))
    labels = model["labels"]
    n_feat = len(model["idf"])
    n_params = n_feat * len(labels) + len(labels)

    # ---------- 1) size ----------
    section("1. 规模（v7/models/radar.json）")
    blob = MODEL.read_bytes()
    by_len = Counter(len(g) for g in model["vocab"])
    print(f"版本 {model['version']}   训练日期 {model['trainedAt'][:10]}   特征 {n_feat:,} 个")
    print("特征按字符数:", "  ".join(f"{k} 字符 {by_len[k]:,}" for k in sorted(by_len)))
    print(f"类别 {len(labels)}:", ", ".join(labels))
    print(f"参数量 {len(labels)} x {n_feat:,} + {len(labels)} = {n_params:,}")
    print(f"权重文件 {len(blob):,} 字节 = {len(blob) / 1e6:.2f} MB   sha256 {hashlib.sha256(blob).hexdigest()[:8]}")
    print(f"归一化 {model['norm']}   n-gram {model['ngrams']}   对数词频 {model['sublinearTf']}")
    print(f"Platt 校准 a={model['platt']['a']:.4f} b={model['platt']['b']:.4f}   档位阈值 {model['bands']}")
    print(f"训练时记录的单条延迟 {model['meta'].get('latencyMs')} ms（原生引擎）")

    # ---------- 2) training corpus ----------
    section("2. 训练语料（v7/training/artifacts/corpus.jsonl）")
    rows = jsonl(CORPUS)
    lab = Counter(r["label"] for r in rows)
    print(f"{len(rows):,} 条:", "  ".join(f"{k} {v:,}" for k, v in lab.most_common()))
    types = Counter(r.get("type", "(未标)") for r in rows if r["label"] == "scam")
    print("诈骗侧类型:", "  ".join(f"{k} {v}" for k, v in types.most_common()))
    ntype = Counter(r.get("type", "(未标)") for r in rows if r["label"] == "normal")
    print("正常侧类型:", "  ".join(f"{k} {v:,}" for k, v in ntype.most_common()))
    groups = Counter(r.get("group") for r in rows)
    multi = sum(1 for v in groups.values() if v > 1)
    lens = sorted(len(r["text"]) for r in rows)
    print(f"对话组 {len(groups):,} 个，其中多轮 {multi} 个（最长 {max(groups.values())} 条）")
    print(f"文本长度: 中位 {lens[len(lens) // 2]}  最短 {lens[0]}  最长 {lens[-1]}  字符")

    # ---------- 3) detection figures recorded at training time ----------
    section("3. 训练时记录的检测效果（radar.json 的 meta，原样转述）")
    meta = model["meta"]
    t = meta["test"]
    print(f"留出集 n={t['n']:,}（诈骗 {t['scam']:,}）")
    for k in ("auc_raw", "recall@mid", "fpr@mid", "recall@high", "fpr@high", "ece", "type_acc"):
        print(f"   {k:<12} {t[k]}")
    blinds = meta["blinds"]
    n_all = sum(b["n"] for b in blinds.values())
    s_all = sum(b["scam"] for b in blinds.values())
    rec = [b["recall@high"] for b in blinds.values()]
    fpr = [b["fpr@high"] for b in blinds.values()]
    print(f"盲测卷 {len(blinds)} 个，合计 {n_all} 条（诈骗 {s_all}）")
    print(f"   高危档召回 {min(rec):.3f} – {max(rec):.3f}    高危档误报 {min(fpr):.3f} – {max(fpr):.3f}")
    print("   （各卷只有 14–40 条，逐卷比率不确定性很大）")

    eng = v7_raw()

    def score_all(items):
        out, times = [], []
        for r in items:
            t0 = time.perf_counter()
            s = eng.score(r["text"])
            times.append((time.perf_counter() - t0) * 1000)
            out.append((r, s))
        return out, sorted(times)

    def report(out, title):
        scam = [(r, s) for r, s in out if r["label"] == "scam"]
        norm = [(r, s) for r, s in out if r["label"] == "normal"]
        print(title)
        rh = sum(1 for _, s in scam if s["band"] == "high")
        rf = sum(1 for _, s in scam if s["pCal"] >= FLAG)
        nl = sum(1 for _, s in norm if s["band"] != "low")
        nf = sum(1 for _, s in norm if s["pCal"] >= FLAG)
        print(f"   诈骗 → 高危档:        {rate(rh, len(scam))}")
        print(f"   诈骗 → 标记 (>= {FLAG}):   {rate(rf, len(scam))}")
        print(f"   正常 → 离开放行档:    {rate(nl, len(norm))}")
        print(f"   正常 → 标记 (>= {FLAG}):   {rate(nf, len(norm))}")
        return scam, norm

    # ---------- 4) HK-ScamBench v1 ----------
    section("4. 公开基准 HK-ScamBench v1（本脚本重跑）")
    out, times = score_all(jsonl(BENCH))
    print(f"本 Python 引擎单条耗时: 中位 {times[len(times) // 2]:.2f} ms")
    scam, norm = report(out, f"n={len(out)}（诈骗 {sum(1 for r, _ in out if r['label'] == 'scam')}，"
                             f"正常 {sum(1 for r, _ in out if r['label'] == 'normal')}）")
    pcs = sorted(s["pCal"] for _, s in scam)
    print(f"   诈骗侧 pCal: 最低 {pcs[0]:.3f}  中位 {pcs[len(pcs) // 2]:.3f}")
    capped = [r["id"] for r, s in norm if s["whitelist"]]
    print(f"   正常侧被白名单压低: {len(capped)}/{len(norm)}  {capped}")

    # ---------- 5) hard negatives ----------
    section("5. 难负样本卷（v7/datasets/v4-hard/blind-hard400.jsonl，本脚本重跑）")
    out, times = score_all(jsonl(HARD))
    print(f"本 Python 引擎单条耗时: 中位 {times[len(times) // 2]:.2f} ms")
    scam, norm = report(out, f"n={len(out)}（诈骗 {sum(1 for r, _ in out if r['label'] == 'scam')}，"
                             f"正常 {sum(1 for r, _ in out if r['label'] == 'normal')}）")
    print("   正常侧按体裁:")
    agg = defaultdict(lambda: [0, 0, 0])
    for r, s in norm:
        a = agg[r["genre"]]
        a[0] += 1
        a[1] += s["pCal"] >= FLAG
        a[2] += s["band"] == "high"
    print(f"   {'体裁':<22}{'n':>6}{'标记':>9}{'高危档':>9}")
    for g, a in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        print(f"   {g:<22}{a[0]:>6}{a[1] / a[0]:>9.1%}{a[2] / a[0]:>9.1%}")
    wl_norm = sum(1 for _, s in norm if s["whitelist"])
    passed = [(r["id"], s["band"]) for r, s in scam if s["band"] == "low"]
    print(f"   正常侧白名单触发: {wl_norm}/{len(norm)}")
    print(f"   诈骗侧落在放行档: {len(passed)}/{len(scam)}  {passed}")

    # ---------- 6) whitelist ----------
    section("6. 白名单在训练语料诈骗侧的表现")
    n_fire = n_off = 0
    for r in rows:
        if r["label"] != "scam":
            continue
        s = eng.score(r["text"])
        if s["whitelist"]:
            n_fire += 1
            n_off += s["band"] != "high"
    print(f"诈骗样本 {lab['scam']:,} 条: 白名单触发 {n_fire} 条，其中被压离高危档 {n_off} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
