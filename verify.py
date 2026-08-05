"""
verify.py
---------
Verification & Certification layer, matching the diagram:
  Forgetting Score (FS)         -> how much forget-set performance collapsed
  Retention Score (RS)          -> how much retain-set performance survived
  Membership Inference Attack   -> can an attacker still tell forget-set
                                    samples were once trained on?
  epsilon-Forgetting Bound      -> empirical proxy for a certified bound
  Stability-Plasticity Controller -> combines the above into a pass/fail
                                    Forgetting Certificate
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
    FS in [0, 1]: fraction of forget-set accuracy that was successfully
    destroyed. FS = 1 means fully forgotten (post-accuracy near chance),
    FS = 0 means unlearning had no effect.
    """
    acc_before = accuracy(model_before, X_forget, y_forget)
    acc_after = accuracy(model_after, X_forget, y_forget)
    if acc_before <= 1e-9:
        return float("nan")
    return float(max(0.0, (acc_before - acc_after) / acc_before))


def retention_score(model_before, model_after, X_retain, y_retain):
    """
    RS in [0, 1]: fraction of retain-set accuracy preserved after
    unlearning. RS = 1 means no collateral damage.
    """
    acc_before = accuracy(model_before, X_retain, y_retain)
    acc_after = accuracy(model_after, X_retain, y_retain)
    if acc_before <= 1e-9:
        return float("nan")
    return float(max(0.0, acc_after / acc_before))


def membership_inference_attack(model, X_forget, y_forget, X_nonmember, y_nonmember, seed=0):
    """
    Simple loss-based (Yeom-style) MIA: train a logistic-regression 'attacker'
    on per-sample loss values to distinguish forget-set members from samples
    the model never trained on. Returns attack AUC.
      AUC ~= 0.5 -> attacker can't tell -> unlearning verified successful
      AUC ~= 1.0 -> forget-set samples are still clearly distinguishable -> FAILED
    """
    loss_member = np.nan_to_num(model.per_sample_loss(X_forget, y_forget), nan=50.0, posinf=50.0).reshape(-1, 1)
    loss_nonmember = np.nan_to_num(model.per_sample_loss(X_nonmember, y_nonmember), nan=50.0, posinf=50.0).reshape(-1, 1)
    X_attack = np.vstack([loss_member, loss_nonmember])
    y_attack = np.concatenate([np.ones(len(loss_member)), np.zeros(len(loss_nonmember))])

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y_attack))
    split = int(0.7 * len(idx))
    train_idx, test_idx = idx[:split], idx[split:]

    clf = LogisticRegression()
    clf.fit(X_attack[train_idx], y_attack[train_idx])
    probs = clf.predict_proba(X_attack[test_idx])[:, 1]
    try:
        auc = roc_auc_score(y_attack[test_idx], probs)
    except ValueError:
        auc = 0.5  # degenerate case (e.g. all-one-class test split)
    return float(auc)


def epsilon_forgetting_bound(model_unlearned, model_retrained_from_scratch):
    """
    Empirical proxy for a certified (epsilon, delta)-style forgetting bound:
    the L2 distance between the unlearned model's parameters and a model
    retrained from scratch WITHOUT the forgotten data. Smaller = closer to
    "as if it never trained on the forgotten data" (the gold-standard
    definition of exact unlearning). This is NOT a formal DP-style
    certified bound -- flag this explicitly in the paper and cite it as an
    empirical proxy; a formal bound would require Lipschitz/strong-convexity
    assumptions this non-convex MLP does not satisfy.
    """
    theta_u = model_unlearned.get_flat_params()
    theta_r = model_retrained_from_scratch.get_flat_params()
    return float(np.linalg.norm(theta_u - theta_r))


def stability_plasticity_controller(fs, rs, mia_auc, eps_bound,
                                     fs_min=0.5, rs_min=0.85, mia_max=0.65):
    """
    Combines FS, RS, MIA-AUC into a pass/fail Forgetting Certificate.
    Thresholds here are placeholders -- calibrate against your own
    acceptable-risk levels before using in the final paper.
    """
    passed = (fs >= fs_min) and (rs >= rs_min) and (mia_auc <= mia_max)
    certificate = {
        "forgetting_score": fs,
        "retention_score": rs,
        "mia_auc": mia_auc,
        "epsilon_forgetting_bound": eps_bound,
        "thresholds": {"fs_min": fs_min, "rs_min": rs_min, "mia_max": mia_max},
        "certified": bool(passed),
    }
    return certificate
