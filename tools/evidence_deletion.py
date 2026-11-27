#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evidence-deletion test: delete everything a person marked, then score the rest.

For each annotated message, the characters inside the human evidence spans are removed
and the filter scores what is left. If a verdict rested on the evidence it is supposed
to be about, the score should fall. The result file records, per message, the score and
the band before and after, plus the totals.

  python tools/evidence_deletion.py

Reads:  data/human_evidence_spans.jsonl, v7/models/radar.json
Writes: results/evidence_deletion.json
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from v7.engine import v7  # noqa: E402

ANN = ROOT / "data" / "human_evidence_spans.jsonl"
OUT = ROOT / "results" / "evidence_deletion.json"


def strip_evidence(row):
    """The message text with every character inside a human span removed."""
    drop = set()
    for s in row["spans"]:
        drop.update(range(s["start"], s["end"]))
    return "".join(ch for i, ch in enumerate(row["text"]) if i not in drop)


def main():
    eng = v7()  # the shipped configuration: cleaning step and whitelist included
    with open(ANN, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    per = []
    for row in rows:
        if not row["spans"]:
            continue
        before = eng.score(row["text"])
        after = eng.score(strip_evidence(row))
        kept = len(row["text"]) - sum(s["end"] - s["start"] for s in row["spans"])
        per.append({"id": row["id"], "n_chars": len(row["text"]), "n_kept": kept,
                    "before": {k: before[k] for k in ("pCal", "band", "whitelist")},
                    "after": {k: after[k] for k in ("pCal", "band", "whitelist")}})

    def summary(key):
        bands = Counter(p[key]["band"] for p in per)
        return {"mean_pCal": round(statistics.fmean(p[key]["pCal"] for p in per), 4),
                "high": bands["high"], "medium": bands["medium"], "low": bands["low"],
                "flagged": bands["high"] + bands["medium"]}

    moved = Counter((p["before"]["band"], p["after"]["band"]) for p in per)
    res = {"n_messages": len(per),
           "engine": "v7 guarded configuration (canonicalize + whitelist)",
           "metric": ("every character inside a human evidence span is deleted and the rest is "
                      "scored; flagged = band medium or high"),
           "mean_chars_before": round(statistics.fmean(p["n_chars"] for p in per), 1),
           "mean_chars_after": round(statistics.fmean(p["n_kept"] for p in per), 1),
           "before": summary("before"), "after": summary("after"),
           "still_flagged": sum(1 for p in per if p["after"]["band"] != "low"),
           "stayed_high": moved["high", "high"],
           "high_to_medium": moved["high", "medium"],
           "high_to_low": moved["high", "low"],
           "entered_high": sum(1 for p in per if p["before"]["band"] != "high" and p["after"]["band"] == "high"),
           "score_rose": sum(1 for p in per if p["after"]["pCal"] > p["before"]["pCal"]),
           "per_message": per}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    b, a = res["before"], res["after"]
    print(f"{res['n_messages']} messages; every human-marked character deleted")
    print(f"  mean pCal   {b['mean_pCal']:.3f} -> {a['mean_pCal']:.3f}")
    print(f"  bands       high {b['high']} / medium {b['medium']} / low {b['low']}"
          f"  ->  high {a['high']} / medium {a['medium']} / low {a['low']}")
    print(f"  still flagged: {res['still_flagged']} of {res['n_messages']}"
          f"  (high -> high {res['stayed_high']}, high -> medium {res['high_to_medium']},"
          f" high -> low {res['high_to_low']}, entered high {res['entered_high']})")
    print(f"[written] {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
