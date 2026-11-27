# -*- coding: utf-8 -*-
"""Character-level evidence locator: the repair.

tools/agreement.py shows that the filter's own evidence points below random. This
script trains a separate, tiny model whose only job is to find the evidence: a
logistic regression that labels every character as evidence or not.

Features (47, all hand-made):
  rule (7)       which of the E1-E7 keyword rules covers the character
  self_type (7)  character type: digit, latin, url symbol, CJK, space, punctuation, other
  ctx (32)       character type 2 positions before and 2 after (7 types + padding, each)
  word (1)       whether the run of same-type characters around it contains a rule hit

Data: data/human_evidence_spans.jsonl (73 messages, 249 spans). The split in
data/frozen_split.json (50 train / 23 test) was frozen before training and is only read
here; it carries the annotation file's fingerprint, which must still match. The 23 test
messages never enter training. Seed 42.

"Before" is the E1-E7 keyword rules alone. For both, runs of predicted characters
shorter than 2 are dropped before scoring.

Metrics (23 test messages): character-level precision / recall / F1 (micro), and span
recall: the share of human spans covered at least 30% by predicted characters.

Usage:
  python tools/char_locator.py

Output: results/locator_results.json (before, after, three ablations, per-message detail).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[1]
# In some environments (Colab, nbclient) stdout is a wrapper without reconfigure
# (ipykernel OutStream / StringIO): call it only when the method exists.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
SEED = 42
ANN = REPO / "data" / "human_evidence_spans.jsonl"
SPLIT = REPO / "data" / "frozen_split.json"
PREV_RULE_EVAL = REPO / "data" / "rule_baseline.jsonl"
OUT = REPO / "results" / "locator_results.json"
COV_T = 0.3  # a human span counts as found when >= 30% of it is predicted

# ---------------------------------------------------------------- E1-E7 rules (the "before" baseline)
# The same patterns pre-highlighted candidate evidence for the annotator, so the rule
# baseline and the human labels are not independent. Keep every literal as it is.
HINT = re.compile(
    r"(https?://\S+|www\.\S+|[\w-]+\.(?:top|xyz|icu|vip|club|shop|live|one|site|online|com|net|org|hk)\b\S*"
    r"|扣費|扣款|扣费|冻结|凍結|限制使用|異常|验证|驗證|24小時|24小时|小時內|小时内|立即|即時|逾期|逾時"
    r"|驗證碼|验证码|一次性密碼|密码|密碼|身份|登入|登錄|登入進行|點擊|点击|連結|连结|鏈接|链接"
    r"|轉賬|转账|匯款|汇款|過數|FPS|confirm|確認|确认|回撥|回电|致電|热线|熱線"
    r"|禮品卡|礼品卡|投資|投资|回報|回报|利潤|利润|兼職|兼职|刷单|刷單|清零|註銷|注销|取消"
    r"|涉嫌|案件|逮捕|拘捕|通緝|公安|警察|海关|海關|快遞|快递|包裹|派件|退回|退貨"
    r"|唔好話俾|不要告訴|保密|家人|老闆|老板|上司|書記|书记)"
)

# The 89 alternatives of HINT, split verbatim into 7 rules (their union covers HINT; checked at run time)
E_RULES = [
    ("E1_url", re.compile(  # links and domains
        r"(https?://\S+|www\.\S+|[\w-]+\.(?:top|xyz|icu|vip|club|shop|live|one|site|online|com|net|org|hk)\b\S*)")),
    ("E2_fund", re.compile(  # money and account actions
        r"(扣費|扣款|扣费|冻结|凍結|限制使用|轉賬|转账|匯款|汇款|過數|FPS|confirm|確認|确认|清零|註銷|注销|取消)")),
    ("E3_auth", re.compile(  # identity, credentials, anomalies
        r"(異常|验证|驗證|驗證碼|验证码|一次性密碼|密码|密碼|身份|登入|登錄|登入進行)")),
    ("E4_urgent", re.compile(  # urgency, deadlines
        r"(24小時|24小时|小時內|小时内|立即|即時|逾期|逾時)")),
    ("E5_click", re.compile(  # click and link actions
        r"(點擊|点击|連結|连结|鏈接|链接)")),
    ("E6_contact", re.compile(  # customer service, call back
        r"(回撥|回电|致電|热线|熱線)")),
    ("E7_theme", re.compile(  # bait, scenario, secrecy
        r"(禮品卡|礼品卡|投資|投资|回報|回报|利潤|利润|兼職|兼职|刷单|刷單"
        r"|涉嫌|案件|逮捕|拘捕|通緝|公安|警察|海关|海關|快遞|快递|包裹|派件|退回|退貨"
        r"|唔好話俾|不要告訴|保密|家人|老闆|老板|上司|書記|书记)")),
]

# ---------------------------------------------------------------- character types
TYPES = ["digit", "latin", "urlsym", "cjk", "space", "punct", "other"]
TID = {t: i for i, t in enumerate(TYPES)}
PAD = len(TYPES)  # sentinel for positions before the start or after the end
URLSYM = set("./:?=&%-_~#+@[]()")


def char_type(ch: str) -> int:
    if ch.isdigit():
        return TID["digit"]
    if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
        return TID["latin"]
    if ch in URLSYM:
        return TID["urlsym"]
    if "\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff":
        return TID["cjk"]
    if ch.isspace():
        return TID["space"]
    if (ch.isascii() and not ch.isalnum()) or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef":
        return TID["punct"]
    return TID["other"]


def word_ids(tids: list[int]) -> np.ndarray:
    """A run of same-type characters is a "word". Return the word id of every character."""
    w = np.zeros(len(tids), dtype=np.int32)
    cur = -1
    prev = -1
    for i, t in enumerate(tids):
        if t != prev:
            cur += 1
            prev = t
        w[i] = cur
    return w


def cover_mask(text: str, rx) -> np.ndarray:
    m = np.zeros(len(text), dtype=bool)
    for hit in rx.finditer(text):
        m[hit.start():hit.end()] = True
    return m


def rule_covers(text: str) -> np.ndarray:
    """(7, n) coverage of every character by each rule class, 0/1."""
    return np.stack([cover_mask(text, rx) for _, rx in E_RULES])


# ---------------------------------------------------------------- features (47)
FEATURE_NAMES = (
    [f"rule:{name}" for name, _ in E_RULES]
    + [f"self:{t}" for t in TYPES]
    + [f"ctx{o:+d}:{t}" for o in (-2, -1, 1, 2) for t in TYPES + ["pad"]]
    + ["word_has_rule"]
)
IDX_RULE = list(range(7))
IDX_SELF = list(range(7, 14))
IDX_CTX = list(range(14, 46))
IDX_WORD = [46]


def featurize(text: str) -> np.ndarray:
    n = len(text)
    tids = [char_type(c) for c in text]
    rc = rule_covers(text)
    any_rule = rc.any(axis=0)
    wids = word_ids(tids)
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.int8)
    X[:, IDX_RULE] = rc.T
    for i, t in enumerate(tids):
        X[i, 7 + t] = 1
    for k, off in enumerate((-2, -1, 1, 2)):
        base = 14 + 8 * k
        for i in range(n):
            j = i + off
            X[i, base + (PAD if j < 0 or j >= n else tids[j])] = 1
    for w in np.unique(wids):
        idx = np.where(wids == w)[0]
        if any_rule[idx].any():
            X[idx, IDX_WORD] = 1
    return X


def gold_chars(text: str, spans) -> np.ndarray:
    g = np.zeros(len(text), dtype=bool)
    for s in spans:
        g[s["start"]:s["end"]] = True
    return g


# ---------------------------------------------------------------- data and split (read-only checks)
def sha256_file(p: Path) -> str:
    """Hash of the content with LF line endings (first 16 hex digits): the same on a CRLF checkout and on an LF one."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk.replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def load_ann():
    rows = [json.loads(l) for l in io.open(ANN, encoding="utf-8") if l.strip()]
    assert len(rows) == 73 and all(r.get("label") == "scam" for r in rows)
    for r in rows:
        for s in r["spans"]:
            assert r["text"][s["start"]:s["end"]] == s["excerpt"], f"excerpt mismatch {r['id']}"
    return {r["id"]: r for r in rows}


def load_split(by_id):
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    tr, te = sp["train_ids"], sp["test_ids"]
    assert sp.get("seed") == SEED and sp["n_train"] == 50 and sp["n_test"] == 23
    assert not (set(tr) & set(te)), "train/test 泄漏"
    assert sorted(tr + te) == sorted(by_id), "切分与标注文件 id 不一致"
    assert sha256_file(ANN) == sp["source_sha256_16"], "标注文件与切分落盘时不一致"
    print(f"[split] 校验通过（只读）: train={len(tr)} test={len(te)} seed={SEED}")
    return tr, te


def sanity_rule_partition(by_id):
    """The union of E1-E7 must cover every HINT hit (HINT's ordered alternatives can cut a word short; the separate patterns are only wider). Fail on any violation."""
    viol, union_only, both = [], 0, 0
    for r in by_id.values():
        h = cover_mask(r["text"], HINT)
        u = np.zeros(len(r["text"]), dtype=bool)
        for _, rx in E_RULES:
            u |= cover_mask(r["text"], rx)
        if (h & ~u).any():
            viol.append(r["id"])
        union_only += int((u & ~h).sum())
        both += int((h & u).sum())
    assert not viol, f"E1-E7 划分漏掉 HINT 命中: {viol}"
    print(f"[sanity] E1-E7 并集 ⊇ HINT 于 73 条全部成立（并集额外字符 {union_only}，交集 {both}）")
    return {"n_violation": 0, "union_only_chars": union_only, "both_chars": both}


def cross_check_rule(by_id, test_ids):
    """Compare the rule spans with the frozen rule baseline, message by message (read-only)."""
    if not PREV_RULE_EVAL.exists():
        return {"checked": False, "reason": "rule_baseline.jsonl is missing"}
    prev = {}
    for l in io.open(PREV_RULE_EVAL, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            prev[r["id"]] = r
    bad = []
    for tid in test_ids:
        mine = [[m.start(), m.end()] for m in HINT.finditer(by_id[tid]["text"])]
        theirs = [[s["start"], s["end"]] for s in prev.get(tid, {}).get("pred", [])]
        if mine != theirs:
            bad.append(tid)
    assert not bad, f"rule spans differ from the frozen rule baseline: {bad}"
    print(f"[xcheck] rule spans on the {len(test_ids)} test messages are identical to rule_baseline.jsonl")
    return {"checked": True, "n": len(test_ids), "mismatch": []}


# ---------------------------------------------------------------- post-processing and scoring (one function for before and after)
def spans_from_bool(mask: np.ndarray):
    """Merge runs of True into spans; runs shorter than 2 are dropped. Returns (spans, the filtered mask)."""
    out = np.zeros_like(mask)
    spans = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= 2:
                spans.append((i, j))
                out[i:j] = True
            i = j
        else:
            i += 1
    return spans, out


def evaluate(masks, rows):
    """Character-level precision / recall / F1 (micro) and the share of human spans covered >= 30%. masks and rows are in the same order."""
    tp = fp = fn = 0
    n_span = n_span_hit = n_pred_span = pred_span_chars = 0
    per = []
    for row, pm in zip(rows, masks):
        gold = gold_chars(row["text"], row["spans"])
        tp += int((pm & gold).sum())
        fp += int((pm & ~gold).sum())
        fn += int((~pm & gold).sum())
        hits = []
        for s in row["spans"]:
            cov = float(pm[s["start"]:s["end"]].mean()) if s["end"] > s["start"] else 0.0
            hits.append(cov >= COV_T)
        n_span += len(hits)
        n_span_hit += sum(hits)
        pspans, _ = spans_from_bool(pm)
        n_pred_span += len(pspans)
        pred_span_chars += int(pm.sum())
        per.append({"id": row["id"], "n_gold_span": len(hits), "n_gold_span_hit": int(sum(hits)),
                    "gold_chars": int(gold.sum()), "pred_chars": int(pm.sum()), "tp": int((pm & gold).sum())})
    P = tp / max(1, tp + fp)
    R = tp / max(1, tp + fn)
    F1 = 2 * P * R / max(1e-9, P + R)
    res = {"P": round(P, 4), "R": round(R, 4), "F1": round(F1, 4),
           "span_hit": round(n_span_hit / max(1, n_span), 4), "n_test": len(rows),
           "char_tp": tp, "char_fp": fp, "char_fn": fn,
           "n_gold_spans": n_span, "n_gold_spans_hit": n_span_hit,
           "n_pred_spans": n_pred_span,
           "pred_span_mean_len": round(pred_span_chars / max(1, n_pred_span), 1)}
    return res, per


def rule_masks(rows):
    """The "before" baseline: HINT hits as a character mask (the same <2 filter, which changes nothing here)."""
    out = []
    for r in rows:
        m = cover_mask(r["text"], HINT)
        _, kept = spans_from_bool(m)
        out.append(kept)
    return out


def train_and_eval(train_rows, test_rows, cols, tag):
    Xtr = np.vstack([featurize(r["text"]) for r in train_rows])[:, cols].astype(np.float64)
    ytr = np.concatenate([gold_chars(r["text"], r["spans"]) for r in train_rows])
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=SEED)
    t0 = time.perf_counter()
    clf.fit(Xtr, ytr)
    dt = round(time.perf_counter() - t0, 2)
    masks, raw_masks = [], []
    for r in test_rows:
        p = clf.predict_proba(featurize(r["text"])[:, cols].astype(np.float64))[:, 1]
        raw_masks.append(p > 0.5)
        _, kept = spans_from_bool(p > 0.5)
        masks.append(kept)
    res, per = evaluate(masks, test_rows)
    res["train_s"] = dt
    res["n_train"] = len(train_rows)
    res["pos_rate_train"] = round(float(ytr.mean()), 4)
    top = sorted(zip([FEATURE_NAMES[i] for i in cols], clf.coef_[0]),
                 key=lambda kv: -abs(kv[1]))[:12]
    res_top = [{"feature": k, "coef": round(float(v), 3)} for k, v in top]
    print(f"[{tag}] F1={res['F1']} P={res['P']} R={res['R']} span_hit={res['span_hit']} "
          f"(train {dt}s, {Xtr.shape[0]} 字符样本 / {len(cols)} 维)")
    return res, res_top, raw_masks


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Character-level evidence locator (the repair)")
    ap.parse_args()

    by_id = load_ann()
    tr, te = load_split(by_id)
    cov_sanity = sanity_rule_partition(by_id)
    xcheck = cross_check_rule(by_id, te)


    train_rows = [by_id[i] for i in tr]
    test_rows = [by_id[i] for i in te]

    # before: the rule baseline
    rule_res, rule_per = evaluate(rule_masks(test_rows), test_rows)
    print(f"[rule ] F1={rule_res['F1']} P={rule_res['P']} R={rule_res['R']} "
          f"span_hit={rule_res['span_hit']} n_pred_spans={rule_res['n_pred_spans']}")

    # after: all features
    full_cols = list(range(len(FEATURE_NAMES)))
    char_res, char_top, raw_masks = train_and_eval(train_rows, test_rows, full_cols, "charloc")
    raw_res, _ = evaluate(raw_masks, test_rows)

    # ablation
    abl_rule, _, _ = train_and_eval(train_rows, test_rows, IDX_RULE, "ablation_rule_only")
    abl_word, _, _ = train_and_eval(train_rows, test_rows, IDX_RULE + IDX_WORD, "ablation_rule_word")
    abl_type, _, _ = train_and_eval(train_rows, test_rows, IDX_RULE + IDX_SELF, "ablation_rule_type")

    # per-message detail (rules against the locator; the raw mask is before post-processing, for comparison)
    rule_masks_ = rule_masks(test_rows)
    per_msg = []
    for row, rm, cm in zip(test_rows, rule_masks_, raw_masks):
        gold = gold_chars(row["text"], row["spans"])
        rh = sum(1 for s in row["spans"] if rm[s["start"]:s["end"]].mean() >= COV_T)
        ch = sum(1 for s in row["spans"] if cm[s["start"]:s["end"]].mean() >= COV_T)
        per_msg.append({"id": row["id"], "n_gold_span": len(row["spans"]),
                        "rule_span_hit": rh, "charloc_span_hit": ch,
                        "gold_chars": int(gold.sum()),
                        "rule_pred_chars": int(rm.sum()), "charloc_pred_chars": int(cm.sum())})

    results = {
        "experiment": "char_locator: character-level evidence locator (pure scikit-learn), before/after",
        "seed": SEED,
        "split": {"file": "data/frozen_split.json", "n_train": 50, "n_test": 23, "readonly": True},
        "metric_defs": {
            "P/R/F1": "字符级：预测 evidence 字符集 vs 人工 span 字符集，23 条 micro 累计（后处理后）",
            "span_hit": "人工 span 被预测 evidence 字符覆盖≥30% 的比例（分母=全部人工 span）",
        },
        "rule": rule_res,
        "charloc": char_res,
        "ablation_rule_only": abl_rule,
        "details": {
            "feature_names": FEATURE_NAMES,
            "n_features": len(FEATURE_NAMES),
            "feature_groups": {"rule": len(IDX_RULE), "self_type": len(IDX_SELF),
                               "ctx_window_pm2": len(IDX_CTX), "word": len(IDX_WORD)},
            "model": {"type": "LogisticRegression", "class_weight": "balanced",
                      "max_iter": 5000, "random_state": SEED},
            "train_chars": {"n": int(sum(len(r["text"]) for r in train_rows)),
                            "pos_rate": char_res["pos_rate_train"]},
            "charloc_raw_no_postprocess": raw_res,
            "ablation_rule_word": abl_word,
            "ablation_rule_type": abl_type,
            "top_features_full": char_top,
            "rule_partition_sanity": cov_sanity,
            "rule_crosscheck_vs_loc_eval_rule": xcheck,
            "per_message": per_msg,
            "prev_rule_baseline_ref": "data/rule_baseline.jsonl eval.rule (the same before row; cross-checked message by message)",
        },
    }
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[done] → {OUT.relative_to(REPO)}")
    print(f"  before(rule)   F1={rule_res['F1']:<6} P={rule_res['P']:<6} R={rule_res['R']:<6} span_hit={rule_res['span_hit']}")
    print(f"  after(charloc) F1={char_res['F1']:<6} P={char_res['P']:<6} R={char_res['R']:<6} span_hit={char_res['span_hit']}")
    print(f"  ablation rule_only F1={abl_rule['F1']} span_hit={abl_rule['span_hit']} | "
          f"rule+word F1={abl_word['F1']} | rule+type F1={abl_type['F1']}")


if __name__ == "__main__":
    main()
