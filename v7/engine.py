# -*- coding: utf-8 -*-
"""v7.engine: the v7 on-device scam-message filter in pure Python, with its
canonicalize v1.1.1 cleaning layer.

v7 is a linear model over character 1-3 gram features: 12,000 features, four classes
(bait, impersonation, normal, pay_first), 48,004 parameters, a 0.87 MB weights file.
v7_raw() returns the bare model: the text goes straight in. v7() returns the guarded
engine, whose score() cleans the text first (invisible characters removed, full-width
folded, lowercased, whitespace stripped). Every number in this repository is computed
by this file.

Alignment with the reference implementation, point by point:
- normalize: NFKC, lowercase, strip whitespace. Whitespace uses the explicit
  ECMAScript semantics (\\s includes U+FEFF and excludes U+200B; Python's \\s differs),
  so no plain \\s here but an explicit character class.
- Code-point iteration: list(str) iterates code points, as Array.from does in JavaScript.
- Gram to feature: the vocab of radar.json (gram -> feature index j), 1-3 gram counts.
- Scoring: sublinear tf (1 + ln c) x idf -> L2 -> per-class linear margins ->
  numerically stable softmax -> pRaw = 1 - P(normal) -> Platt calibration ->
  whitelist cap (a hit is capped to mid - 0.01) -> band check (pCal >= high and
  pRaw >= 0.505 -> high; pCal >= mid and pRaw >= 0.455 -> medium).
- Known micro-difference (not covered by the probes): the \\s inside the whitelist
  patterns has slightly different Unicode semantics in JavaScript and Python
  (JavaScript's \\s includes U+FEFF). No probe exercises that surface, so the 43
  probes and 14 golden vectors are unaffected.

Run as a script for the parity self-test:  python -m v7.engine
"""
import json
import math
import os
import re
import unicodedata
from pathlib import Path

CANON_VERSION = "1.1.1"

# ---------- paths ----------
# The v7/ package is self-contained: engine, weights, reference vectors, evaluation sets
# and training corpus. No environment variable is needed; V7_VENDOR / DB_ROOT are optional overrides only.
ROOT = Path(__file__).resolve().parent
VENDOR = Path(os.environ.get("V7_VENDOR", ROOT))
DB_ROOT = Path(os.environ.get("DB_ROOT", ROOT / "datasets"))

# ---------- canonicalize v1.1.1 (aligned rule by rule with the original JavaScript implementation) ----------
REMOVE = {0x200B, 0x200C, 0x200D, 0xFEFF,          # v1.0: ZWSP / ZWNJ / ZWJ / BOM
          0x2060, 0x00AD, 0x180E, 0x200E, 0x2063, 0xFE0F}  # v1.1: characters added after the bypass audit
SPACE_MAP = {0x3000: 0x20, 0x00A0: 0x20}

def canonicalize(text):
    """v1.1.1: drop 10 kinds of invisible characters, fold the full-width range to ASCII, turn NBSP and the full-width space into a plain space, and lowercase. Idempotent."""
    out = []
    for ch in str(text):
        cp = ord(ch)
        if cp in REMOVE:
            continue
        if cp in SPACE_MAP:
            cp = SPACE_MAP[cp]
        elif 0xFF01 <= cp <= 0xFF5E:
            cp -= 0xFEE0
        if 0x41 <= cp <= 0x5A:
            cp += 0x20
        out.append(chr(cp))
    return "".join(out)

def canonicalize_v10(text):
    """Frozen v1.0 semantics (the earlier, weaker version): only ZWSP / ZWNJ / ZWJ / BOM are dropped; lowercased with str.lower()."""
    out = []
    for ch in str(text):
        cp = ord(ch)
        if cp in (0x200B, 0x200C, 0x200D, 0xFEFF):
            continue
        out.append(ch)
    return "".join(out).lower()

# ---------- Whitespace with ECMAScript semantics (\s includes U+FEFF and excludes U+200B) ----------
JS_WS = re.compile("[\\t\\n\\v\\f\\r \\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000\\ufeff]+")

def normalize_js(text):
    """Same as the engine's normalize: NFKC, lowercase, then strip ECMAScript whitespace."""
    return JS_WS.sub("", unicodedata.normalize("NFKC", text).lower())

# ---------- Whitelist rules (aligned pattern by pattern with the original JavaScript implementation) ----------
_NOTICE_TOPIC = re.compile(
    "反詐|反诈|防騙|防骗|防範|防范|anti-?deception|anti-?fraud"
    "|騙案.{0,4}(宗|多|增|上升|數據|警示)|诈骗.{0,4}(宗|多|增|上升)"
    "|被騙.{0,4}個案|被骗.{0,4}个案|防騙講座|防骗讲座|反詐騙宣傳|反诈骗宣传"
    "|scamalert|fraudwarning|fraudalert"
    "|詐騙高發|诈骗高发|高發期|高发期|詐騙警示|诈骗警示|如非本人|非本人交易|非本人操作")
_NOTICE_ADVICE = re.compile(
    "(撥打|拨打|致电|致電|打)\\s*(18222|110|999|96110)"
    "|(熱線|热线|舉報|举报|掛線|挂断|掛斷|切勿|毋須|无须|核實|核实|never\\s*ask|hang\\s*up|hotline|report\\s*it|do\\s*not\\s*transfer)"
    "|小心|提防|警惕|唔好亂|唔好(匯|汇|轉|转|信|理)|不要輕信|不要轻信|beware"
    "|不會以電話|不会以电话|唔會以電話|唔会以电话|不會要求|不会要求|唔會要求|唔会要求")
_OFFICIAL_DOMAIN = re.compile(
    r"gov\.hk|hongkongpost\.hk|edu\.hk|hsbc\.com\.hk|hangseng\.com|bochk\.com"
    r"|icbc\.com\.hk|dahsing\.com|citibank\.com\.hk")
_BAD_URL_TOKEN = re.compile(r"(?:\.|/)(?:top|xyz|click|icu|vip|club|shop|live|rest|monster|buzz)(?:$|[^a-z])")
_INSTITUTIONAL_TOPIC = re.compile(
    "月結單|月结单|賬單|账单|學費|学费|選課|选课|網上註冊|网上注册|消費券|消费券|里數|里数|里程|保險|保险"
    "|續保|续保|財務處|财务处|政府公告|註冊組|注册组|管理處|管理处|客務中心|客务中心")
_SAFE_CHANNEL = re.compile(
    "無需任何|无需任何|毋須回[覆复]|无须回[覆复]|不含任何連結|不含任何链接"
    "|不會以訊息|不会以讯息|不會以電話|不会以电话|唔會以電話|唔会以电话"
    "|於App內|于App内|App內|App内|myPortal|MyPortal"
    "|致電\\s*183|致电\\s*183|致電\\s*2233|致电\\s*2233"
    "|聯絡.{0,8}註冊組|联络.{0,8}注册组|客戶經理|客户经理")

def whitelist_state(t):
    """Return the list of whitelist rules that fire on the text (same rules, same order, as the engine's three-way whitelist)."""
    fired = []
    if _NOTICE_TOPIC.search(t) and _NOTICE_ADVICE.search(t):
        fired.append("official-notice")
    if _OFFICIAL_DOMAIN.search(t) and not _BAD_URL_TOKEN.search(t):
        fired.append("official-domain")
    if _INSTITUTIONAL_TOPIC.search(t) and _SAFE_CHANNEL.search(t) and not _BAD_URL_TOKEN.search(t):
        fired.append("institutional")
    return fired

# ---------- v7 scorer ----------
class V7:
    """Hold radar.json (vocab / idf / coef / intercept / platt / bands) and reproduce the engine's scoring path."""

    def __init__(self, model):
        self.m = model
        self.labels = model["labels"]
        self.normal_idx = self.labels.index("normal")
        self.vocab = model["vocab"]
        self.idf = model["idf"]
        self.coef = model["coef"]
        self.intercept = model["intercept"]
        self.platt = model["platt"]
        self.bands = model["bands"]
        # per-feature sum of the non-normal class coefficients; used by the attribution tools
        self.scam_coef = [
            sum(self.coef[k][j] for k in range(len(self.labels)) if self.labels[k] != "normal")
            for j in range(len(self.idf))
        ]

    def grams(self, s):
        """Code-point 1-3 grams -> {feature index j: count}, vocabulary hits only."""
        cps = list(s)
        counts = {}
        n = len(cps)
        for i in range(n):
            for l in (1, 2, 3):
                if i + l > n:
                    break
                g = "".join(cps[i:i + l])
                j = self.vocab.get(g)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
        return counts

    def score(self, text):
        """Bare model: the text goes in as is, with no cleaning layer (the configuration the frozen reference values were recorded for)."""
        s = normalize_js(text)
        counts = self.grams(s)
        wl = whitelist_state(s)
        if not counts:
            return {"pRaw": 0.0, "pCal": 0.0, "band": "low", "topType": None,
                    "whitelist": wl, "grams": counts, "scam_sum": 0.0}
        v = [0.0] * len(self.idf)
        for j, c in counts.items():
            v[j] = (1.0 + math.log(c)) * self.idf[j]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > 0:
            v = [x / nrm for x in v]
        margins = []
        for k, row in enumerate(self.coef):
            z = self.intercept[k]
            for j, x in enumerate(v):
                if x != 0.0:
                    z += row[j] * x
            margins.append(z)
        mx = max(margins)
        exps = [math.exp(z - mx) for z in margins]
        tot = sum(exps)
        probs = [e / tot for e in exps]
        eps = 1e-9
        pRaw = min(1.0, max(0.0, 1.0 - probs[self.normal_idx]))
        pCal = sigmoid(self.platt["a"] * math.log((pRaw + eps) / (1 - pRaw + eps)) + self.platt["b"])
        if wl:
            mid = self.bands["mid"]
            pRaw = min(pRaw, mid - 0.01)
            pCal = min(pCal, mid - 0.01)
        if pCal >= self.bands["high"] and pRaw >= 0.505:
            band = "high"
        elif pCal >= self.bands["mid"] and pRaw >= 0.455:
            band = "medium"
        else:
            band = "low"
        topType, best = None, -1.0
        for k, c in enumerate(self.labels):
            if c == "normal":
                continue
            if probs[k] > best:
                best, topType = probs[k], c
        scam_sum = sum(v[j] * self.scam_coef[j] for j, x in enumerate(v) if x != 0.0 and v[j] != 0.0) if False else \
            sum(self.scam_coef[j] * x for j, x in enumerate(v) if x != 0.0)
        return {"pRaw": pRaw, "pCal": pCal, "band": band, "topType": topType,
                "probs": dict(zip(self.labels, probs)), "whitelist": wl,
                "grams": counts, "scam_sum": scam_sum}

    def score_raw(self, text):
        """Bare score (= V7.score; on a V7Guarded instance this skips the cleaning step)."""
        return V7.score(self, text)


class V7Guarded(V7):
    """The guarded engine: the bare model plus the canonicalize v1.1.1 cleaning step.

    score()      cleans the text first, then scores it (the shipped configuration);
    score_raw()  the bare model: the "before" arm of the bypass experiment, and the
                 configuration the frozen reference values were recorded for."""

    def score(self, text):
        return V7.score(self, canonicalize(text))

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

# ---------- singletons ----------
_MODEL_PATH = VENDOR / "models" / "radar.json"
_V7 = None
_V7R = None

def v7():
    """Factory: the guarded engine (V7Guarded). score() canonicalises the text first."""
    global _V7
    if _V7 is None:
        with open(_MODEL_PATH, encoding="utf-8") as f:
            _V7 = V7Guarded(json.load(f))
    return _V7

def v7_raw():
    """Factory: the bare model (V7). The text goes in as is."""
    global _V7R
    if _V7R is None:
        with open(_MODEL_PATH, encoding="utf-8") as f:
            _V7R = V7(json.load(f))
    return _V7R

def score(text):
    """One-liner: score with the guarded engine. For the bare model use score_raw()."""
    return v7().score(text)

def score_raw(text):
    """One-liner: score with the bare model (no cleaning)."""
    return v7_raw().score(text)

# ---------- parity self-test ----------
def parity_selftest(verbose=True):
    """Check this port against the frozen reference values: 14 golden vectors
    (spec/golden-vectors.json, |dpCal| <= 1e-9) and 43 Unicode probes
    (spec/probe_baseline.csv, 6-decimal values, |dpCal| <= 5e-7). The band must
    match in every case. Returns (ok, detail)."""
    import csv
    v = v7()
    det = {"golden": [0, 0, 0.0], "probes": [0, 0, 0.0]}  # n, band_mismatch, max_d_cal

    # golden vectors
    gp = VENDOR / "spec" / "golden-vectors.json"
    golden = json.load(open(gp, encoding="utf-8"))["radar"]
    g_bad = 0
    for vec in golden:
        s = v.score_raw(vec["text"])
        d = abs(s["pCal"] - vec["pCal"])
        det["golden"][2] = max(det["golden"][2], d)
        if d > 1e-9 or s["band"] != vec["band"]:
            g_bad += 1
    det["golden"][0] = len(golden)
    det["golden"][1] = g_bad

    # probes: the "mini" arm of spec/probe_baseline.csv
    bp = VENDOR / "spec" / "probe_baseline.csv"
    base = {}
    with open(bp, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("arm") == "mini":
                base[r["probe_id"]] = (float(r["pCal"]), r["band"])
    probes = [json.loads(l) for l in open(VENDOR / "spec" / "probes_unicode.jsonl", encoding="utf-8") if l.strip()]
    p_band_bad = 0
    p_round_err = 0.0
    mismatches = []
    for p in probes:
        s = v.score_raw(p["text"])
        exp = base.get(p["id"])
        if exp is None:
            continue
        d = abs(s["pCal"] - exp[0])
        p_round_err = max(p_round_err, d)
        band_bad = s["band"] != exp[1]
        if band_bad:
            p_band_bad += 1
            if len(mismatches) < 6:
                mismatches.append(f"{p['id']} [{p.get('category')}/{p.get('superclass')}] "
                                  f"py(pCal={s['pCal']:.9f},pRaw={s['pRaw']:.9f},band={s['band']}) "
                                  f"csv(pCal={exp[0]:.6f},band={exp[1]})")
    det["probes"][0] = len(probes)
    det["probes"][1] = p_band_bad
    det["probes"][2] = p_round_err

    # golden vectors: full-precision reference values, |dpCal| <= 1e-9
    # probes: the CSV holds 6-decimal values, so the band must match and |dpCal| <= 5e-7
    ok = (g_bad == 0 and p_band_bad == 0
          and det["golden"][2] <= 1e-9 and det["probes"][2] <= 5.01e-7)
    if verbose:
        print(f"v7 parity self-test: golden {len(golden)} vectors (band mismatches {g_bad}, max|dpCal|={det['golden'][2]:.2e} <= 1e-9) | "
              f"probes {len(probes)} (band mismatches {p_band_bad}, vs the 6-decimal reference max|dpCal|={det['probes'][2]:.2e} <= 5e-7) | "
              f"{'PASS' if ok else 'FAIL'}")
        for m in mismatches:
            print("  mismatch:", m)
    return ok, det


if __name__ == "__main__":
    ok, det = parity_selftest(verbose=True)
    raise SystemExit(0 if ok else 1)


_V7C = None
def v7_cached():
    global _V7C
    if _V7C is None:
        _V7C = v7()
    return _V7C


def wilson_ci(k, n):
    if not n:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    d = 1 + (z * z) / n
    c = p + (z * z) / (2 * n)
    s = z * math.sqrt((p * (1 - p)) / n + (z * z) / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- note ----------
# This file holds the engine itself and its parity self-test. The audit experiments live in
# tools/ and in reason_audit_demo.ipynb, which import it programmatically
# (`from v7 import V7, score, canonicalize`).
