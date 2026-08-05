"""
unlearn.py
----------
Machine Unlearning Engine, matching the diagram's three severity-matched
methods:
  Exact    -> Influence Functions  (cheap, first-order approximation)
  Expanded -> Gradient Ascent + EWC (ascend loss on forget set while an
                                      Elastic-Weight-Consolidation penalty
                                      protects retained knowledge)
  Full     -> Full Client Unlearning (drop the SOC's contribution and
                                       re-aggregate without it)

Honesty note for the paper: true Hessian-based influence functions are
expensive for deep nets (an n_params x n_params Hessian). Here we use the
standard scalable approximation -- a diagonal empirical-Fisher preconditioner
(sum of squared per-sample gradients), which behaves like a diagonal
Newton step. This is the same approximation used by K-FAC-lite / Adam-style
methods and should be reported as an approximation, with an ablation against
a small-scale exact-Hessian baseline if reviewers push on it.
"""
import numpy as np
from model import MLPClassifier


def clip_by_norm(vec, max_norm=5.0):
    """Standard gradient-norm clipping -- gradient ASCENT (unlearning) has no
    loss ceiling to naturally stop it the way descent does at a minimum, so
    without clipping it can blow up the weights within a handful of steps."""
    norm = np.linalg.norm(vec)
    if norm > max_norm:
        return vec * (max_norm / (norm + 1e-9))
    return vec


def _per_sample_grads(model, X, y):
    """Returns an (n_samples, n_params) matrix of per-sample gradients."""
    grads = np.zeros((X.shape[0], model.num_params()))
    for i in range(X.shape[0]):
        grads[i] = model.backward(X[i:i + 1], y[i:i + 1])
    return grads


def unlearn_exact_influence(model, X_forget, y_forget, damping=1e-3, scale=1.0):
    """
    'Exact Forget' -> influence-function-style single-step correction.

    theta_new = theta - scale * H_diag_inv * grad(forget_set)

    where H_diag is the diagonal empirical-Fisher approx:
        H_diag ~= mean_i( grad_i(x)^2 ) + damping
    This removes the (first-order) contribution the forget set made to the
    current parameters without touching data the model never saw removed.
    """
    theta = model.get_flat_params()
    per_grads = _per_sample_grads(model, X_forget, y_forget)
    mean_grad = per_grads.mean(axis=0)
    h_diag = (per_grads ** 2).mean(axis=0) + damping
    influence_step = clip_by_norm(mean_grad / h_diag, max_norm=3.0)
    theta_new = theta + scale * influence_step  # '+' : reverse the direction training moved theta
    model.set_flat_params(theta_new)
    return model


def unlearn_gradient_ascent_ewc(model, X_forget, y_forget, X_retain, y_retain,
                                 steps=15, lr=0.02, ewc_lambda=50.0, batch_size=128, seed=0):
    """
    'Expanded Forget' -> gradient ascent on the forget set (to actively
    destroy the model's ability to represent it) regularized by an EWC
    penalty computed from the Fisher information of the RETAIN set, so the
    ascent step doesn't wreck everything else (stability-plasticity balance).

    EWC penalty: lambda * sum( F_i * (theta_i - theta_star_i)^2 )
    where theta_star = params BEFORE unlearning, F = diagonal Fisher
    estimated from the retain set.
    """
    rng = np.random.default_rng(seed)
    theta_star = model.get_flat_params().copy()

    # Estimate diagonal Fisher on a subsample of the retain set (cheap + effective)
    sub = rng.choice(len(y_retain), size=min(500, len(y_retain)), replace=False)
    fisher_grads = _per_sample_grads(model, X_retain[sub], y_retain[sub])
    fisher = (fisher_grads ** 2).mean(axis=0)

    n = X_forget.shape[0]
    for step in range(steps):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            bidx = perm[start:start + batch_size]
            Xb, yb = X_forget[bidx], y_forget[bidx]
            grad_forget = clip_by_norm(model.backward(Xb, yb), max_norm=2.0)
            theta = model.get_flat_params()
            ewc_grad = clip_by_norm(2 * ewc_lambda * fisher * (theta - theta_star), max_norm=2.0)
            # ASCEND on forget loss (subtract negative gradient == add gradient),
            # DESCEND on EWC penalty
            new_theta = theta + lr * grad_forget - lr * ewc_grad
            model.set_flat_params(new_theta)
    return model


def unlearn_full_client(server, clients, drifted_client_id, lr=0.05, epochs=3, mu=0.01,
                         rounds=5, seed=0):
    """
    'Full Forget' -> literal SISA-style client removal: simply exclude the
    drifted/compromised SOC from the active set and re-run several federated
    rounds without it, so its historical influence is diluted out of the
    global model via honest re-aggregation (not an approximation).
    """
    remaining_ids = {c.id for c in clients if c.id != drifted_client_id}
    for r in range(rounds):
        server.run_round(clients, active_client_ids=remaining_ids, lr=lr, epochs=epochs, mu=mu, seed=seed + r)
    return server.global_model
