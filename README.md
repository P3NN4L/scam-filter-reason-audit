# Do scam filters mean what they say?

**Auditing, and repairing, the reasons an on-device scam filter gives.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/P3NN4L/scam-filter-reason-audit/blob/main/reason_audit_demo.ipynb)

A scam-SMS filter runs on the phone: 68 of the 73 scam messages in our benchmark end up in its `high` band (93%), from 0.87 MB of weights, with no network. That is the number a product ships with. This repository is about a number products do not print: **when the filter flags a message, does the evidence it shows actually explain the verdict?**

We asked the filter for its top evidence on 72 scam messages that a person had marked up span by span, and compared. The filter's own evidence overlaps the human marks **less often than spans placed at random** (0.564 against 0.685). We then trained a separate, tiny locator whose only job is to find the evidence. It lifts the F1 from 0.49 to 0.87, without touching the classifier.

Every number on this page is recomputed by the scripts in `tools/`; `python tools/reproduce.py` re-runs all of them and checks the output against `results/`.

## The filter being audited

**v7** is a linear model over character 1–3 gram features: 12,000 features, four classes (`normal`, `bait`, `impersonation`, `pay_first`), 48,004 parameters. Its calibrated score `pCal` is cut into three bands (`low` below 0.35, `medium`, `high` from 0.75), and a whitelist caps messages that read like official notices. It was trained on 13,677 messages; on its own held-out set it reached AUC 0.983 (recorded at training time, not re-measured here).

Because the model is linear, the reason for a verdict can be written down exactly. For every character gram in the message:

    contribution = coefficient x (its value in this message - its average value in normal messages)

That is what the filter's evidence is: the grams with the largest contribution, mapped back to the text. This repository audits those.

## What we found

### 1. The filter's own evidence points below random

| Where the evidence comes from | agreement@5 | agreement@10 |
|---|---|---|
| v7's top grams (exact linear attribution) | **0.564** | **0.600** |
| Same spans at random positions, same lengths (100 repeats) | 0.685 ± 0.020 | 0.689 ± 0.016 |
| LIME-style perturbation (30 samples per message) | 0.592 | 0.635 |
| Occlusion (delete each gram, re-score) | 0.725 | 0.739 |

*agreement@k: the share of the top-k evidence spans that overlap a human-marked span by at least one character, averaged over the 72 messages.*

- Occlusion is the only method above random, by 0.03, and it cost about 113x more time per message than the exact decomposition.
- It is not a few message types pulling the mean down. Span recall@5 per type, against random spans of the same lengths:

| Evidence type | human spans | v7 | random |
|---|---|---|---|
| url | 106 | 0.49 | 0.63 |
| threat | 50 | 0.38 | 0.45 |
| credential | 51 | 0.45 | 0.64 |
| payment | 11 | 0.73 | 0.74 |
| impersonation | 3 | 0.33 | 0.56 |
| other | 28 | 0.43 | 0.40 |

- Random is a strong baseline here, which is exactly why the comparison has to be made: the human marks cover 68% of the characters of the average message, so a blind guess hits often. Losing to that baseline means the evidence carries no information about what a person sees.

### 2. The verdict does not rest on the evidence either

Delete every character a person marked and score what is left (`tools/evidence_deletion.py`). On average 47 of 162 characters survive. The mean score falls from 0.95 to 0.73, but 52 of the 72 messages are still flagged: 44 stay in the `high` band and 5 drop to `medium`. Only 18 drop to `low`. (3 move the other way: the whitelist was capping them, and the phrase that triggered it was part of the deleted evidence.)

### 3. Strength is not location

On 30 hard normal messages (bank and government notices) the strongest evidence is weaker than on the scam messages: median top-1 contribution 0.142 against 0.196, permutation p = 0.0005. So *how strongly* the filter points separates scam from normal, while *where* it points does not track the human evidence. A user reading an alert needs the position.

## The repair: a locator trained on 50 annotated messages

A logistic regression over 47 hand-made character features labels each character as evidence or not: 7 rule-hit indicators, 7 character types, 32 context indicators (the types 2 characters before and after) and 1 word-level flag. The classifier's weights are not touched.

| | char precision | char recall | char F1 | human spans found |
|---|---|---|---|---|
| Before: keyword rules | 0.929 | 0.335 | 0.492 | 39 / 82 (48%) |
| After: locator | 0.865 | 0.874 | **0.870** | **77 / 82 (94%)** |

Scored on 23 messages the locator never saw (82 human spans). The 50/23 split was frozen before training and carries the annotation file's fingerprint.

Ablation, F1 on the same 23 messages: rule features only 0.487; plus the word flag 0.667; plus character types 0.759; all 47 features 0.870. The gain comes from context, not from a smarter regular expression.

## The filter on other messages

`tools/engine_profile.py` prints these, among others:

| Set | Scam messages in `high` | Normal messages that leave `low` |
|---|---|---|
| HK-ScamBench v1 (12 scam, 8 notices) | 12 / 12 | 0 / 8 |
| Hard negatives (12 scam, 4,988 normal) | 10 / 12 | 884 / 4,988 (17.7%) |

The hard negatives are government press releases, regulator alerts and bank education pages. 36.0% of them reach the `flagged` level (pCal >= 0.35), a known weak spot of a model trained on short messages.

The notebook also shows the bypass that started this work: a zero-width character between every character of a phishing message takes the bare model's score from 99.6% to 48.1%, and the message is let through. Cleaning the text before scoring (`canonicalize`, no weight changed) restores the verdict.

## Repository layout

```
reason_audit_demo.ipynb   the walk-through: bypass, evidence, comparison, repair (Chinese)
v7/                       the filter: engine.py, weights, reference vectors, corpora
data/                     human_evidence_spans.jsonl, frozen_split.json, rule_baseline.jsonl, hk_scambench_v1.jsonl
results/                  every number quoted above, as written by the scripts
tools/                    the audit scripts; reproduce.py re-runs all of them
run_notebook.py           runs the notebook cell by cell and stops on the first error
```

## Quick start

```bash
git clone https://github.com/P3NN4L/scam-filter-reason-audit
cd scam-filter-reason-audit
pip install -r requirements.txt
python run_notebook.py          # runs reason_audit_demo.ipynb and prints ALL CELLS PASS
```

Or open the notebook in Colab with the badge above: its first cell clones this repository.

Score one message:

```python
from v7 import v7
v7().score("【集友银行】请点击 bank-verify.top 验证您的账户。")
# -> {"pRaw": ..., "pCal": ..., "band": "high", "topType": "bait", "probs": {...}, "whitelist": [], ...}
```

## Reproduce

Each command prints its numbers and rewrites the JSON file in `results/` that this page quotes.

```bash
python tools/attribution.py --jsonl data/human_evidence_spans.jsonl --out results/model_evidence.jsonl
python tools/agreement.py --annotations data/human_evidence_spans.jsonl --attributions results/model_evidence.jsonl --out results/agreement_and_floors
python tools/type_breakdown.py --annotations data/human_evidence_spans.jsonl --attributions results/model_evidence.jsonl --out results/breakdown_by_type
python tools/char_locator.py
python tools/contrast_set.py
python tools/evidence_deletion.py
python tools/segment_null.py
python tools/segment_precision.py
python -m v7.engine
python tools/engine_profile.py
python tools/method_comparison.py --jsonl data/human_evidence_spans.jsonl --out results/method_comparison.json
python tools/reproduce.py      # all of the above in a scratch copy, compared with results/
```

## Data

- `data/human_evidence_spans.jsonl`: 73 scam messages, never used in training, in Cantonese (20), Mandarin (19), English (17) and mixed (17). One annotator marked the span or spans that make each message a scam: 249 spans on 72 messages; one message has evidence too weak to mark. 42 messages were marked by hand from scratch; 31 were pre-highlighted by the keyword rules and then confirmed. No personal data.
- `data/frozen_split.json`, `data/rule_baseline.jsonl`: the 50/23 split frozen before training, with the annotation file's fingerprint, and the rule spans of the 23 test messages.
- `data/hk_scambench_v1.jsonl`: a 20-message benchmark: 12 scam messages rebuilt from Hong Kong case families and 8 legitimate notices. Each item names its case in `src`.
- `v7/`: the engine and its data; see `v7/PROVENANCE.txt` for sizes and hashes.
- Not included: the 114 fragments transcribed from public anti-fraud pages that an early, discarded experiment used.

## Limitations

- One annotator, no second rater, no agreement statistic. Span boundaries are a judgement.
- The annotator saw rule pre-highlights on 31 of the 73 messages. That may push the benchmark and the "before" condition in the same direction.
- 72 messages, one model, Hong Kong languages. The random baseline is strong because the human marks cover 68% of the characters.
- The locator was evaluated on 23 messages with one frozen split. The intervals in the notebook cover the sampling of those 82 spans, not the choice of split.

## References

See [REFERENCES.md](REFERENCES.md): the two axes for judging an explanation (human alignment, faithfulness), attribution methods judged against a random baseline, and faithfulness against plausibility.

## Contributors

Dekang Lu, Shiyu Zhong, Chenyu Zhao and Zhanjian Li

## License

[MIT](LICENSE). The license file also states its scope, including the third-party texts bundled in the data.

The notebook, and the messages the scripts print while they run, are in Chinese, like the scam messages themselves. The code comments and docstrings are in English.
