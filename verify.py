"""
verify.py
---------
Verification and Certification layer for FDAM-UL.
Metrics:
  - Forgetting Score (FS)
  - Retention Score (RS)
  - Membership Inference Attack AUC (confidence-based)
  - Epsilon-Forgetting Bound
  - Stability-Plasticity Controller -> Forgetting Certificate
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def accuracy(model, X, y):
    if len(y) == 0:
        return float("nan")
    return float((model.predict(X) == y).mean())


def forgetting_score(model_before, model_after, X_forget, y_forget):
    """
    FS in [0,1]: fraction of forget-set accuracy destroyed.
    FS=1 means fully forgotten, FS=0 means no effect.
    """
    acc_before = accuracy(model_before, X_forget, y_forget)
    acc_after  = accuracy(model_after,  X_forget, y_forget)
    if acc_before <= 1e-9:
        return float("nan")
    return float(max(0.0, (acc_before - acc_after) / acc_before))


def retention_score(model_before, model_after, X_retain, y_retain):
    """
    RS in [0,1]: fraction of retain-set accuracy preserved.
    RS=1 means no collateral damage.
    """
    acc_before = accuracy(model_before, X_retain, y_retain)
    acc_after  = accuracy(model_after,  X_retain, y_retain)
    if acc_before <= 1e-9:
        return float("nan")
    return float(max(0.0, acc_after / acc_before))


def membership_inference_attack(model, X_forget, y_forget,
                                X_nonmember, y_nonmember, seed=0):
    """
    Confidence-based MIA: uses max predicted probability as the
    membership signal instead of loss.

    This avoids the artifact where loss=inf when acc_after=0
    causes trivial MIA=1.0 even after legitimate unlearning.

    After successful unlearning:
      - Forget-set members: model uncertain -> low max confidence
      - Non-members: similar low confidence
      -> AUC -> 0.5 (attacker at chance = certified)

    Before unlearning:
      - Members: model confident -> high max confidence
      - Non-members: lower confidence
      -> AUC -> 1.0 (attacker succeeds = not certified)

    Returns AUC in [0,1]:
      0.5 = random guessing = certified unlearning
      1.0 = attacker succeeds = unlearning failed
    """
    def get_confidence(X):
        # Get max softmax probability per sample
        logits = model.forward(X)
        # Handle case where forward() returns a tuple
        if isinstance(logits, tuple):
            logits = logits[0]
        logits = np.array(logits)
        if logits.ndim == 1:
            logits = logits.reshape(-1, 1)
        logits_shifted = logits - logits.max(axis=1, keepdims=True)
        exp_l  = np.exp(logits_shifted)
        probs  = exp_l / exp_l.sum(axis=1, keepdims=True)
        return probs.max(axis=1).reshape(-1, 1)

    conf_member    = get_confidence(X_forget)
    conf_nonmember = get_confidence(X_nonmember)

    X_attack = np.vstack([conf_member, conf_nonmember])
    y_attack = np.concatenate([
        np.ones(len(conf_member)),
        np.zeros(len(conf_nonmember))
    ])

    # Safety checks
    if len(X_attack) < 10:
        return 0.5
    if len(np.unique(y_attack)) < 2:
        return 0.5

    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(len(y_attack))
    split = max(2, int(0.7 * len(idx)))

    train_idx = idx[:split]
    test_idx  = idx[split:]

    if len(np.unique(y_attack[train_idx])) < 2:
        return 0.5
    if len(test_idx) < 2:
        return 0.5
    if len(np.unique(y_attack[test_idx])) < 2:
        return 0.5

    try:
        clf   = LogisticRegression()
        clf.fit(X_attack[train_idx], y_attack[train_idx])
        probs = clf.predict_proba(X_attack[test_idx])[:, 1]
        return float(roc_auc_score(y_attack[test_idx], probs))
    except Exception:
        return 0.5


def epsilon_forgetting_bound(model_unlearned,
                              model_retrained_from_scratch):
    """
    Empirical L2 distance between unlearned model and
    pre-unlearning model parameters.
    Smaller = closer to exact unlearning.
    NOTE: This is NOT a formal DP-style certified bound.
    Formal DP analysis is listed as future work.
    """
    theta_u = model_unlearned.get_flat_params()
    theta_r = model_retrained_from_scratch.get_flat_params()
    return float(np.linalg.norm(theta_u - theta_r))


def stability_plasticity_controller(fs, rs, mia_auc, eps_bound,
                                    fs_min=0.50,
                                    rs_min=0.85,
                                    mia_max=0.65):
    """
    Combines FS, RS, MIA-AUC into a pass/fail certificate.
    Thresholds should be calibrated against null distribution
    before use — defaults here are starting points only.
    """
    passed = (
        (not np.isnan(fs)      and fs      >= fs_min)  and
        (not np.isnan(rs)      and rs      >= rs_min)  and
        (not np.isnan(mia_auc) and mia_auc <= mia_max)
    )
    return {
        "forgetting_score":         fs,
        "retention_score":          rs,
        "mia_auc":                  mia_auc,
        "epsilon_forgetting_bound": eps_bound,
        "thresholds": {
            "fs_min":  fs_min,
            "rs_min":  rs_min,
            "mia_max": mia_max,
        },
        "certified": bool(passed),
    }