"""
forget.py
---------
Forget Set Construction, matching the diagram:
  Low delta    -> Exact Forget    (small, precisely bounded set: the specific
                                    samples most responsible for the drift)
  Medium delta -> Expanded Forget (an entire attack class's contribution
                                    across SOCs)
  High delta   -> Full Forget     (an entire SOC's historical contribution)

IMPORTANT calibration note (flagged in review discussion): the low/medium/
high delta thresholds in drift.classify_severity are placeholders. For the
paper, calibrate them empirically -- e.g. run KS-test deltas across many
known-benign round-to-round transitions (no real drift) to get a null
distribution, then set thresholds at its 90th/99th percentiles so "medium"
and "high" correspond to statistically unusual shifts, not arbitrary cutoffs.

`novelty_score` implements the "Adaptive Forget Policy" box: instead of a
fixed threshold, the tier boundaries drift themselves based on recent
history, so a SOC/environment that is naturally more volatile doesn't get
constantly flagged.
"""
import numpy as np


class AdaptiveForgetPolicy:
    """
    Maintains a rolling history of delta values and adapts the low/high
    thresholds to the recent volatility of the environment (mean +/- k*std),
    instead of using hardcoded constants everywhere.
    """

    def __init__(self, k_low=0.5, k_high=1.5, history_len=20, min_history=5):
        self.k_low = k_low
        self.k_high = k_high
        self.history_len = history_len
        self.min_history = min_history
        self.history = []

    def update_and_classify(self, delta):
        self.history.append(delta)
        if len(self.history) > self.history_len:
            self.history.pop(0)

        if len(self.history) < self.min_history:
            # not enough history yet -> fall back to static thresholds
            from drift import classify_severity
            return classify_severity(delta)

        mu, sigma = np.mean(self.history), np.std(self.history) + 1e-9
        low_thresh = mu + self.k_low * sigma
        high_thresh = mu + self.k_high * sigma
        if delta < low_thresh:
            return "low"
        elif delta < high_thresh:
            return "medium"
        else:
            return "high"


def construct_forget_set(severity, drifted_class_idx, drifted_client_id,
                          X_pool, y_pool, client_id_pool, top_k_fraction=0.1,
                          seed=0):
    """
    Given a severity tier and *which* class/client triggered the drift,
    return (forget_indices, retain_indices) into the pooled (X_pool, y_pool).

    - "low"    -> Exact Forget: a random top-K-fraction sample of the
                   drifted class *from the drifted client* (tightest scope)
    - "medium" -> Expanded Forget: ALL samples of the drifted class, across
                   every client (not just the one that triggered it)
    - "high"   -> Full Forget: every sample belonging to the drifted client,
                   regardless of class

    NOTE: earlier versions of this function selected the "low" tier via
    `candidates[-k:]` as a proxy for "most recent". That assumed X_pool/
    y_pool were ordered chronologically, which they are not anywhere in
    this codebase (they're built by vstack-ing per-client arrays). That
    made the "low" tier's selection effectively arbitrary rather than
    principled. We now draw an unbiased random subsample instead -- still
    not literally "most recent" (this codebase has no per-sample
    timestamps to do that correctly), but at least not silently biased by
    pooling order. If per-sample timestamps become available, swap this
    for a true recency sort.
    """
    n = len(y_pool)
    all_idx = np.arange(n)
    rng = np.random.default_rng(seed)

    if severity == "low":
        mask = (y_pool == drifted_class_idx) & (client_id_pool == drifted_client_id)
        candidates = all_idx[mask]
        k = max(1, int(len(candidates) * top_k_fraction))
        k = min(k, len(candidates))
        forget_idx = rng.choice(candidates, size=k, replace=False) if k > 0 else candidates
    elif severity == "medium":
        mask = (y_pool == drifted_class_idx)
        forget_idx = all_idx[mask]
    else:  # "high"
        mask = (client_id_pool == drifted_client_id)
        forget_idx = all_idx[mask]

    retain_idx = np.setdiff1d(all_idx, forget_idx)
    return forget_idx, retain_idx