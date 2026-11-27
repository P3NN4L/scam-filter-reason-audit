#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-run every script in a scratch copy of the repository and compare with results/.

  python tools/reproduce.py            # everything; about a minute
  python tools/reproduce.py --fast     # skip the slowest step

Each step below prints its numbers and rewrites a JSON file. After the run, every
rewritten file is compared with the published one, field by field; fields that
measure time are ignored. The comparison is on parsed JSON, so line endings and
floating-point noise do not matter.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (name, command line for the Python interpreter, files compared afterwards)
STEPS = [
    ('attribution', ['tools/attribution.py', '--jsonl', 'data/human_evidence_spans.jsonl', '--out', 'results/model_evidence.jsonl'],
     ['results/model_evidence.jsonl']),
    ('agreement', ['tools/agreement.py', '--annotations', 'data/human_evidence_spans.jsonl', '--attributions', 'results/model_evidence.jsonl', '--out', 'results/agreement_and_floors'],
     ['results/agreement_and_floors.json']),
    ('type_breakdown', ['tools/type_breakdown.py', '--annotations', 'data/human_evidence_spans.jsonl', '--attributions', 'results/model_evidence.jsonl', '--out', 'results/breakdown_by_type'],
     ['results/breakdown_by_type.json']),
    ('char_locator', ['tools/char_locator.py'],
     ['results/locator_results.json']),
    ('contrast_set', ['tools/contrast_set.py'],
     ['results/normal_vs_scam.json']),
    ('evidence_deletion', ['tools/evidence_deletion.py'],
     ['results/evidence_deletion.json']),
    ('segment_null', ['tools/segment_null.py'],
     []),
    ('segment_precision', ['tools/segment_precision.py'],
     []),
    ('engine self-test', ['-m', 'v7.engine'],
     []),
    ('engine_profile', ['tools/engine_profile.py'],
     []),
    ('method_comparison', ['tools/method_comparison.py', '--jsonl', 'data/human_evidence_spans.jsonl', '--out', 'results/method_comparison.json'],
     ['results/method_comparison.json']),
]

TIMING = re.compile(r"elapsed_ms|train_s|total_ms|ms_per_item")
TOL = 1e-9


def diff(a, b, path, out):
    """Collect the leaf differences between two parsed JSON values."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'published' if k in a else 'rerun'}")
            elif not TIMING.search(k):
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float):
        if abs(a - b) > TOL * max(1.0, abs(a), abs(b)):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} vs {b!r}")


def load(path):
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.split("\n") if line.strip()]
    return json.loads(text)


def leaves(v):
    if isinstance(v, dict):
        return sum(leaves(x) for x in v.values())
    if isinstance(v, list):
        return sum(leaves(x) for x in v)
    return 1


def ignore(_dir, names):
    return [n for n in names if n in (".git", "__pycache__", ".ipynb_checkpoints")
            or n.endswith(".pyc") or n.startswith("cache_")]


def main():
    ap = argparse.ArgumentParser(description="Re-run everything and compare with results/")
    ap.add_argument("--fast", action="store_true", help="skip the slowest step")
    a = ap.parse_args()

    scratch = Path(tempfile.mkdtemp(prefix="scam-filter-reason-audit-"))
    work = scratch / "repo"
    failures = 0
    try:
        shutil.copytree(ROOT, work, ignore=ignore)
        print(f"{'step':<20}{'result':>6}  compared")
        print("-" * 60)
        for name, args, files in STEPS:
            if a.fast and name == "method_comparison":
                print(f"{name:<20}{'skip':>6}")
                continue
            published = {f: load(ROOT / f) for f in files}
            r = subprocess.run([sys.executable] + args, cwd=work, capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
            diffs, n = [], 0
            for f in files:
                out = []
                diff(published[f], load(work / f), "", out)
                diffs += [f"{f}: {d}" for d in out]
                n += leaves(published[f])
            ok = r.returncode == 0 and not diffs
            failures += not ok
            status = "ok" if ok else "FAIL"
            print(f"{name:<20}{status:>6}  {n} fields" if files else f"{name:<20}{status:>6}")
            if r.returncode != 0:
                print("\n".join("    " + line for line in r.stderr.strip().split("\n")[-6:]))
            for d in diffs[:8]:
                print("    " + d)
            if len(diffs) > 8:
                print(f"    ... {len(diffs) - 8} more")
        print("-" * 60)
        print("REPRODUCE PASS" if not failures else f"REPRODUCE FAIL ({failures} step(s) failed)")
        return 1 if failures else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
