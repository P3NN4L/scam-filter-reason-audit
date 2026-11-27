# -*- coding: utf-8 -*-
"""v7: the on-device scam-message filter, in pure Python.

Self-contained. The weights (models/radar.json), the frozen reference vectors (spec/),
the evaluation sets (datasets/) and the training corpus (training/) are all inside the
package; no environment variable is needed.

    from v7 import v7, v7_raw, score, canonicalize
    guarded = v7()            # cleans the text first, then scores
    bare = v7_raw()           # the text goes straight into the model
    guarded.score("短信")     # -> {"pCal": 0..1, "band": "low" / "medium" / "high", ...}

Self-test and helpers:
    from v7 import parity_selftest, wilson_ci, sha256_file
    python -m v7.engine        # parity self-test against the frozen reference values

Provenance and licence: PROVENANCE.txt in this directory; LICENSE at the repository root.
"""
from .engine import (  # noqa: F401
    CANON_VERSION,
    V7,
    V7Guarded,
    canonicalize,
    canonicalize_v10,
    normalize_js,
    whitelist_state,
    score,
    score_raw,
    v7,
    v7_raw,
    v7_cached,
    parity_selftest,
    wilson_ci,
    sha256_file,
)

__version__ = "7.0.0"
__all__ = [
    "CANON_VERSION", "V7", "V7Guarded", "canonicalize", "canonicalize_v10", "normalize_js",
    "whitelist_state", "score", "score_raw", "v7", "v7_raw", "v7_cached", "parity_selftest",
    "wilson_ci", "sha256_file",
]
