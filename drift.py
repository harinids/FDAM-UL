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
    """

    def __init__(self, delta_confidence=0.05, min_window=5):
        self.delta_confidence = delta_confidence
        self.min_window = min_window
        self.window = []
        self.drift_points = []  # indices (in stream order) where drift was flagged
        self._t = 0

    def _hoeffding_bound(self, n0, n1):
        n_harm = 1.0 / (1.0 / n0 + 1.0 / n1)
        return np.sqrt((1.0 / (2 * n_harm)) * np.log(4.0 / self.delta_confidence))

    def update(self, value):
        """Feed one new observation (expected in [0,1]). Returns True if drift is flagged."""
        self.window.append(value)
        self._t += 1
        n = len(self.window)
        if n < 2 * self.min_window:
            return False

        # Try all split points, cut at the first one exceeding the Hoeffding bound
        for cut in range(self.min_window, n - self.min_window + 1):
            w0 = np.array(self.window[:cut])
            w1 = np.array(self.window[cut:])
            mean_diff = abs(w0.mean() - w1.mean())
            eps = self._hoeffding_bound(len(w0), len(w1))
            if mean_diff > eps:
                self.drift_points.append(self._t)
                # drop the stale sub-window, keep only recent data (classic ADWIN behavior)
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
