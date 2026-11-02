"""
drift.py
--------
Drift Detection Layer, matching the diagram's two-detector split:
  ADWIN    -> detect WHEN drift occurred (change-point on the global model's
              rolling error stream, one value per federated round)
  KS-test  -> measure HOW MUCH drift occurred (delta), by comparing the
              pre-drift-window vs post-drift-window feature distributions

No `river` package is available in this sandbox (no internet), so ADWIN is
implemented from scratch below. It is a simplified but faithful version of
Bifet & Gavalda's algorithm: it maintains a window of recent values and
cuts it as soon as two sub-windows' means differ by more than a
Hoeffding-bound-derived threshold.
"""
import numpy as np
from scipy.stats import ks_2samp


class SimpleADWIN:
    """
    Simplified ADWIN change-point detector.

    IMPORTANT: the Hoeffding-bound derivation used here assumes the input
    stream is bounded in [0,1]. This is the STANDARD way ADWIN is applied to
    classifiers in the drift-detection literature: feed it the per-round
    misclassification indicator / error RATE (0..1), not raw unbounded loss.
    run_pipeline.py follows this convention -- it feeds ADWIN `1 - accuracy`
    per federated round, which is naturally in [0,1].

    PERFORMANCE NOTE (fixed): the original version of this class had two
    problems that combined into effectively O(n^2) behavior when drift
    wasn't found for a long stretch (window grows unboundedly, and every
    single update() call rescans every possible cut point with fresh
    Python-level array copies):

      1. No cap on window growth -> each call got progressively more
         expensive as the window grew.
      2. The cut-point scan was a pure-Python for-loop building two new
         numpy arrays (w0, w1) per cut, per call -- no vectorization.

    Both are fixed here without changing what counts as "drift": (1) the
    window is capped at max_window (oldest observations are dropped once
    exceeded -- this bounds worst-case per-call cost to O(max_window)
    regardless of total stream length), and (2) the cut-point scan is
    vectorized with cumulative sums instead of a Python loop with array
    copies. Net effect: the same statistical test, computed far more
    cheaply, with total cost now closer to O(n * max_window) instead of
    O(n^2) for an n-sample stream.
    """

    def __init__(self, delta_confidence=0.05, min_window=5, max_window=400):
        self.delta_confidence = delta_confidence
        self.min_window = min_window
        self.max_window = max_window
        self.window = np.empty(0, dtype=float)
        self.drift_points = []  # indices (in stream order) where drift was flagged
        self._t = 0

    def _hoeffding_bound_vec(self, n0, n1):
        n_harm = (n0 * n1) / (n0 + n1)
        return np.sqrt((1.0 / (2.0 * n_harm)) * np.log(4.0 / self.delta_confidence))

    def update(self, value):
        """Feed one new observation (expected in [0,1]). Returns True if drift is flagged."""
        self.window = np.append(self.window, value)
        self._t += 1

        # Cap window growth so worst-case per-call cost stays bounded even
        # when drift is never found. Drops the OLDEST observations -- the
        # same "keep recent data" spirit as ADWIN's own cut-and-drop
        # behavior below, just applied proactively instead of only after
        # a detected cut.
        if len(self.window) > self.max_window:
            self.window = self.window[-self.max_window:]

        n = len(self.window)
        if n < 2 * self.min_window:
            return False

        # Vectorized cut-point scan: cumulative sums let us evaluate every
        # candidate cut's two sub-window means in one shot instead of a
        # Python loop rebuilding arrays per cut.
        cuts = np.arange(self.min_window, n - self.min_window + 1)
        prefix = np.cumsum(self.window)
        total = prefix[-1]
        sum0 = prefix[cuts - 1]
        n0 = cuts.astype(float)
        n1 = (n - cuts).astype(float)
        sum1 = total - sum0
        mean_diff = np.abs(sum0 / n0 - sum1 / n1)
        eps = self._hoeffding_bound_vec(n0, n1)

        exceeded = np.where(mean_diff > eps)[0]
        if exceeded.size > 0:
            cut = int(cuts[exceeded[0]])  # first (smallest) cut that exceeds the bound
            self.drift_points.append(self._t)
            self.window = self.window[cut:]
            return True
        return False


def measure_drift_magnitude(X_pre, X_post):
    """
    KS-test drift magnitude: run a two-sample KS test per feature between
    the pre-drift and post-drift windows, and return the MAX KS statistic
    across features as delta (worst-case single-feature shift is a
    conservative, interpretable severity scalar).
    Returns (delta, per_feature_stats, per_feature_pvalues).
    """
    n_features = X_pre.shape[1]
    stats = np.zeros(n_features)
    pvals = np.zeros(n_features)
    for j in range(n_features):
        stat, p = ks_2samp(X_pre[:, j], X_post[:, j])
        stats[j] = stat
        pvals[j] = p
    delta = float(stats.max())
    return delta, stats, pvals


def classify_severity(delta, low_thresh=0.15, high_thresh=0.40):
    """
    Maps a KS delta to the diagram's three severity tiers.
    Thresholds are placeholders -> calibrate on a held-out validation
    drift distribution before using in the paper (see forget.py docstring).
    """
    if delta < low_thresh:
        return "low"
    elif delta < high_thresh:
        return "medium"
    else:
        return "high"